"""Ядро NLP-пайплайна гуманизации v2: гибридный конвейер с Writer <-> Critic циклом.

Архитектура выполнения (синтез лучших практик из open-humanizer, humanizer-ru,
avoid-ai-writing-russian, StealthRL и GigaCheck):
- Гигиена текста (`sanitize_text`) — очистка невидимых символов и детекция гомоглифов.
- Нарезка строго по границам абзацев и предложений без разрыва слов и мыслей.
- Агент 1 (Деконструктор) выполняется с ограниченным упреждающим окном
  через `asyncio.Semaphore(max_concurrent_requests)`.
- Агент 2 (Стилист) генерирует `candidate_count` разнообразных кандидатов (Best-of-K),
  каждый оценивается офлайн-критиком (факты + стилометрия) и опционально реальным
  нейросетевым детектором (`none` | `http` | `local-hf` | `gigacheck`).
- При наличии замечаний запускается адресный цикл доводки до `max_refine_rounds` раз
  с монотонным сохранением лучшего варианта (без регрессий).
- Агент 3 (Фактчекер) проводит финальную сверку с монотонным гейтом: правки принимаются,
  только если не потеряны факты и не ухудшились стоп-лист/стиль/детектор.
- После каждого завершённого чанка результат вместе с метриками немедленно дописывается
  в JSONL-checkpoint с `flush()` и `os.fsync()`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from docx import Document
from docx.shared import Pt
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)
from tqdm import tqdm

from config import Settings
from critic import (
    SENTENCE_SPLIT_RE,
    CandidateEvaluation,
    DetectorBackend,
    OpenAIEmbeddingSimilarity,
    SemanticScorer,
    build_detector,
    evaluate_candidate,
    extract_tail_sentences,
    find_homoglyphs,
    mask_non_splitting_dots,
    normalize_text,
    sanitize_text,
    split_paragraph_sentences,
    split_sentences,
)
from prompts import (
    CANDIDATE_STYLE_HINTS,
    DECONSTRUCTOR_SYSTEM_PROMPT,
    FACTCHECKER_SYSTEM_PROMPT,
    REFINER_SYSTEM_PROMPT,
    STYLIST_SYSTEM_PROMPT,
    build_base_completion_prompt,
    build_deconstructor_user_prompt,
    build_factchecker_user_prompt,
    build_refiner_user_prompt,
    build_stylist_user_prompt,
)

logger = logging.getLogger("text_humanizer")

SUPPORTED_EXTENSIONS = frozenset({".txt", ".docx"})


class CheckpointError(RuntimeError):
    """Ошибка целостности или несовместимости файла прогресса (checkpoint)."""


class EmptyResponseError(RuntimeError):
    """Модель вернула пустой ответ (допускает повторную попытку)."""


@dataclass(frozen=True)
class ChunkRecord:
    """Полная запись об обработке одного чанка для сохранения в checkpoint и аудита."""

    index: int
    source_hash: str
    chunk_hash: str
    original: str
    facts: str
    draft: str
    final: str
    rounds_used: int = 1
    metrics: dict[str, Any] = field(default_factory=dict)


def sha256_text(text: str) -> str:
    """Возвращает SHA-256 дайджест строки в UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pack_units_to_chunks(units: list[str], separator: str, max_size: int) -> list[str]:
    """Жадно упаковывает единицы (строки или предложения) в чанки до `max_size` символов."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    sep_len = len(separator)

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        added_len = len(unit) if not current else sep_len + len(unit)
        if current and current_len + added_len > max_size:
            chunks.append(separator.join(current))
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += added_len

    if current:
        chunks.append(separator.join(current))

    return chunks


def _split_oversized_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Режет слишком длинный абзац строго по строкам и предложениям (не рвёт слова и мысли)."""
    raw_lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
    sentences: list[str] = []

    if len(raw_lines) > 1:
        for line in raw_lines:
            sentences.extend(split_paragraph_sentences(line))
    else:
        sentences = split_paragraph_sentences(paragraph)

    for sent in sentences:
        if len(sent) > chunk_size:
            logger.warning(
                "Обнаружено предложение длиннее CHUNK_SIZE (%d > %d символов). "
                "Оставляю его целым чанком, чтобы не рвать мысль.",
                len(sent),
                chunk_size,
            )

    return _pack_units_to_chunks(sentences, separator=" ", max_size=chunk_size)


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """Нарезает исходный текст на чанки строго по границам абзацев и предложений.

    Чанки не перекрываются по исходному тексту: для стыковки используется
    хвост уже переписанного предыдущего чанка (Sliding Window на стороне вывода).
    """
    normalized = normalize_text(text)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    sep = "\n\n"
    sep_len = len(sep)

    def _flush() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append(sep.join(current_parts))
            current_parts = []
            current_len = 0

    for para in paragraphs:
        if len(para) <= chunk_size:
            added_len = len(para) if not current_parts else sep_len + len(para)
            if current_parts and current_len + added_len > chunk_size:
                _flush()
            current_parts.append(para)
            current_len += len(para) if len(current_parts) == 1 else sep_len + len(para)
        else:
            _flush()
            chunks.extend(_split_oversized_paragraph(para, chunk_size))

    _flush()
    return chunks


def load_document(path: Path) -> str:
    """Читает текст из `.txt` или `.docx` файла и очищает невидимые спецсимволы."""
    if not path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {path}")
    if not path.is_file():
        raise ValueError(f"Указанный путь не является файлом: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Неподдерживаемый формат файла: {ext!r}. Допустимые форматы: .txt, .docx"
        )

    if ext == ".txt":
        raw_bytes = path.read_bytes()
        decoded: str | None = None
        for encoding in ("utf-8-sig", "cp1251"):
            try:
                decoded = raw_bytes.decode(encoding)
                if encoding == "cp1251":
                    logger.warning(
                        "Файл %s декодирован как cp1251 (UTF-8 не подошёл).", path.name
                    )
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise UnicodeDecodeError(
                "utf-8",
                raw_bytes,
                0,
                1,
                f"Не удалось декодировать {path} ни в UTF-8, ни в cp1251.",
            )
        text = decoded
    else:
        document = Document(str(path))
        if document.tables:
            logger.warning(
                "В документе %s найдены таблицы (%d шт.). "
                "Пайплайн обрабатывает только абзацы, чтобы не сломать структуру таблиц.",
                path.name,
                len(document.tables),
            )
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        text = "\n\n".join(paragraphs)

    cleaned, removed_artifacts = sanitize_text(text)
    if removed_artifacts:
        logger.info("Очищено %d невидимых/неразрывных символов в %s.", removed_artifacts, path.name)
    src_homoglyphs = find_homoglyphs(cleaned)
    if src_homoglyphs:
        logger.warning(
            "В исходном файле обнаружены смешанные кириллица/латиница слова (гомоглифы): %s",
            ", ".join(src_homoglyphs[:10]),
        )
    return cleaned


def save_document(text: str, path: Path) -> None:
    """Атомарно сохраняет готовый текст в `.txt` или `.docx`."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Неподдерживаемый выходной формат: {ext!r}. Допустимые форматы: .txt, .docx"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    normalized, _ = sanitize_text(text)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=ext, dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if ext == ".txt":
            tmp_path.write_text(normalized + ("\n" if normalized else ""), encoding="utf-8")
        else:
            document = Document()
            blocks = [b.strip() for b in re.split(r"\n\s*\n+", normalized) if b.strip()]
            for block in blocks:
                for line in block.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    paragraph = document.add_paragraph(line)
                    paragraph.paragraph_format.space_after = Pt(6)
            document.save(str(tmp_path))

        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _normalize_for_match(text: str) -> str:
    """Приводит фразу к нижнему регистру без пунктуации для строгого поиска эха хвоста."""
    lowered = text.lower().replace("ё", "е")
    lowered = re.sub(r"[^\w\s]+", " ", lowered, flags=re.UNICODE)
    return re.sub(r"\s+", " ", lowered).strip()


def _strip_repeated_tail_prefix(candidate: str, prev_tail: str) -> str:
    """Страховка от дословного повтора хвоста предыдущего чанка в начале текущего ответа."""
    cleaned = candidate.strip()
    if not cleaned or not prev_tail.strip():
        return cleaned

    tail_sentences = split_sentences(prev_tail)
    cand_sentences = split_sentences(cleaned)
    if not tail_sentences or not cand_sentences:
        return cleaned

    tail_norm = [_normalize_for_match(s) for s in tail_sentences]
    cand_norm = [_normalize_for_match(s) for s in cand_sentences]

    max_overlap = min(len(tail_norm), len(cand_norm) - 1)
    matched = 0
    for k in range(max_overlap, 0, -1):
        if tail_norm[-k:] == cand_norm[:k] and all(tail_norm[-k:]):
            matched = k
            break

    if matched == 0:
        return cleaned

    masked = mask_non_splitting_dots(cleaned)
    boundaries = [m.end() for m in SENTENCE_SPLIT_RE.finditer(masked)]
    if matched <= len(boundaries):
        cut_pos = boundaries[matched - 1]
        trimmed = cleaned[cut_pos:].lstrip()
        if trimmed:
            logger.debug("Удалён дословный повтор %d предл. предыдущего хвоста.", matched)
            return trimmed

    fallback = " ".join(cand_sentences[matched:]).strip()
    if fallback:
        logger.debug("Удалён дословный повтор %d предл. предыдущего хвоста (fallback).", matched)
        return fallback
    return cleaned


class CheckpointStore:
    """Хранилище прогресса в формате JSONL с мгновенным flush + fsync после каждого чанка."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def reset(self) -> None:
        """Удаляет существующий файл прогресса."""
        self.path.unlink(missing_ok=True)

    def load(self, source_hash: str, chunks: list[str]) -> list[ChunkRecord]:
        """Загружает и проверяет целостность сохранённых чанков (совместим со схемой v1)."""
        if not self.path.exists():
            return []

        raw_lines = self.path.read_text(encoding="utf-8").splitlines()
        non_empty = [line for line in raw_lines if line.strip()]
        if not non_empty:
            return []

        records: list[ChunkRecord] = []
        truncated_tail = False

        for line_no, line in enumerate(non_empty):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                if line_no == len(non_empty) - 1:
                    logger.warning(
                        "Обнаружена оборванная последняя строка в checkpoint %s (%s). "
                        "Удаляю битую запись и продолжаю с предыдущего чанка.",
                        self.path,
                        exc,
                    )
                    truncated_tail = True
                    break
                raise CheckpointError(
                    f"Повреждена строка #{line_no + 1} в checkpoint {self.path}: {exc}. "
                    "Удалите файл или запустите с --reset."
                ) from exc

            try:
                metrics_raw = payload.get("metrics")
                record = ChunkRecord(
                    index=int(payload["index"]),
                    source_hash=str(payload["source_hash"]),
                    chunk_hash=str(payload["chunk_hash"]),
                    original=str(payload["original"]),
                    facts=str(payload["facts"]),
                    draft=str(payload["draft"]),
                    final=str(payload["final"]),
                    rounds_used=int(payload.get("rounds_used", 1)),
                    metrics=metrics_raw if isinstance(metrics_raw, dict) else {},
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise CheckpointError(
                    f"Неверный формат записи #{line_no + 1} в checkpoint {self.path}: {exc}. "
                    "Удалите файл или запустите с --reset."
                ) from exc

            if record.index != line_no:
                raise CheckpointError(
                    f"Нарушен порядок индексов в checkpoint {self.path}: "
                    f"ожидался {line_no}, получен {record.index}. "
                    "Удалите файл или запустите с --reset."
                )

            if record.source_hash != source_hash:
                raise CheckpointError(
                    f"Checkpoint {self.path} относится к другому исходному тексту. "
                    "Укажите другой --checkpoint или запустите с флагом --reset."
                )

            if record.index >= len(chunks):
                raise CheckpointError(
                    f"Checkpoint {self.path} содержит больше чанков, чем текущий документ "
                    f"({record.index + 1} > {len(chunks)}). Вероятно, изменился CHUNK_SIZE — "
                    "укажите другой --checkpoint или запустите с --reset."
                )

            expected_chunk_hash = sha256_text(chunks[record.index])
            if record.chunk_hash != expected_chunk_hash:
                raise CheckpointError(
                    f"Хеш чанка #{record.index} в checkpoint не совпадает с текущим разбиением "
                    "(возможно, изменились текст или CHUNK_SIZE). "
                    "Укажите другой --checkpoint или запустите с --reset."
                )

            records.append(record)

        if truncated_tail:
            self._rewrite_all(records)

        return records

    def _rewrite_all(self, records: list[ChunkRecord]) -> None:
        """Перезаписывает checkpoint атомарно после обрезки битой последней строки."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.stem}_", suffix=".jsonl", dir=self.path.parent
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
                for record in records:
                    handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def append(self, record: ChunkRecord) -> None:
        """Немедленно дописывает один готовый чанк в конец JSONL-файла с fsync."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(record), ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def _is_quota_exhausted(exc: BaseException) -> bool:
    """Определяет жёсткое исчерпание биллинговой квоты (повторять бесполезно)."""
    if not isinstance(exc, APIStatusError):
        return False
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code.lower() == "insufficient_quota":
        return True
    message = str(exc).lower()
    return "insufficient_quota" in message or "exceeded your current quota" in message


def _is_retryable_error(exc: BaseException) -> bool:
    """Возвращает True только для временных сетевых ошибок, 429 (без квоты) и 5xx."""
    if isinstance(exc, EmptyResponseError):
        return True
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, RateLimitError):
        return not _is_quota_exhausted(exc)
    if isinstance(exc, InternalServerError):
        return True
    if isinstance(exc, APIStatusError):
        if exc.status_code == 429:
            return not _is_quota_exhausted(exc)
        return exc.status_code == 408 or 500 <= exc.status_code < 600
    return False


def _extract_retry_after(exc: BaseException | None) -> float | None:
    """Пытается прочитать числовой заголовок Retry-After из ответа API."""
    if not isinstance(exc, APIStatusError):
        return None
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        delay = float(raw.strip())
    except ValueError:
        return None
    return delay if delay >= 0 else None


class _RetryAfterWait:
    """Стратегия ожидания tenacity: уважает Retry-After, иначе экспоненциальный backoff с джиттером."""

    def __init__(self, min_wait: float, max_wait: float) -> None:
        self._max_wait = max_wait
        self._fallback = wait_random_exponential(multiplier=1.0, min=min_wait, max=max_wait)

    def __call__(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        retry_after = _extract_retry_after(exc)
        if retry_after is not None:
            return min(max(retry_after, 0.5), self._max_wait)
        return float(self._fallback(retry_state))


def _is_better_candidate(candidate: CandidateEvaluation, current_best: CandidateEvaluation) -> bool:
    """Лексикографический приоритет: гейты -> отсутствие критичных потерь фактов -> композитный скор."""
    if candidate.passed != current_best.passed:
        return candidate.passed
    if candidate.fact_audit.has_hard_fact_gaps != current_best.fact_audit.has_hard_fact_gaps:
        return not candidate.fact_audit.has_hard_fact_gaps
    return candidate.composite_score > current_best.composite_score


def _should_accept_factchecker(
    edited: CandidateEvaluation,
    best_draft: CandidateEvaluation,
) -> bool:
    """Монотонный гейт для Агента 3: жёсткие факты главнее стиля, но без молчаливых регрессий."""
    # Если Агент 3 закрыл потерю чисел/знака/ссылок/гомоглифов — принимаем ради точности фактов
    if best_draft.fact_audit.has_hard_fact_gaps and not edited.fact_audit.has_hard_fact_gaps:
        return True
    # Если Агент 3 сам внёс потерю/выдумку чисел или переворот знака — отклоняем
    if not best_draft.fact_audit.has_hard_fact_gaps and edited.fact_audit.has_hard_fact_gaps:
        return False
    # Не даём Агенту 3 залить текст штампами или уронить детектор ради мелкой правки
    if len(edited.style_audit.cliche_hits) > len(best_draft.style_audit.cliche_hits):
        return False
    if edited.detector is not None and best_draft.detector is not None:
        if edited.detector.ai_prob > best_draft.detector.ai_prob + 0.15:
            return False
    if edited.fact_audit.score > best_draft.fact_audit.score + 0.02:
        return edited.composite_score >= best_draft.composite_score - 12.0
    if edited.fact_audit.score < best_draft.fact_audit.score - 0.02:
        return False
    return edited.composite_score >= best_draft.composite_score - 8.0


def _opening_signature(text: str, words_count: int = 4) -> str:
    """Первые 3–4 слова чанка для межабзацного контроля повторяющихся зачинов."""
    tokens = re.findall(r"[А-ЯЁа-яёA-Za-z]+", text)
    if not tokens:
        return ""
    return " ".join(tokens[:words_count])


class HumanizationPipeline:
    """Гибридный v3-пайплайн: кросс-модельность, base-completion, голос автора, ансамбль детекторов."""

    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        detector: DetectorBackend | None = None,
        *,
        stylist_client: AsyncOpenAI | None = None,
        semantic_scorer: SemanticScorer | None = None,
        style_samples: str = "",
    ) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._owns_detector = detector is None
        self.style_samples = style_samples.strip()
        # max_retries=0 отключает встроенные ретраи SDK, чтобы всем управлял tenacity
        self.client = client or AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )
        # Отдельный клиент для Стилиста/Доводчика (если задан другой провайдер/base_url/ключ)
        has_custom_stylist_endpoint = bool(
            settings.stylist_base_url or settings.stylist_api_key
        )
        if stylist_client is not None:
            self.stylist_client = stylist_client
            self._owns_stylist_client = False
        elif has_custom_stylist_endpoint and client is None:
            self.stylist_client = AsyncOpenAI(
                api_key=settings.stylist_api_key or settings.api_key,
                base_url=settings.stylist_base_url or settings.base_url,
                timeout=settings.request_timeout,
                max_retries=0,
            )
            self._owns_stylist_client = True
        else:
            self.stylist_client = self.client
            self._owns_stylist_client = False

        self.detector = detector or build_detector(
            settings.detector_backend,
            detector_url=settings.detector_url,
            detector_api_key=settings.detector_api_key,
            detector_model=settings.detector_model,
            detector_timeout=settings.detector_timeout,
        )
        if semantic_scorer is not None:
            self.semantic_scorer: SemanticScorer | None = semantic_scorer
        elif settings.embedding_model.strip():
            self.semantic_scorer = OpenAIEmbeddingSimilarity(
                client=self.client,
                model_name=settings.embedding_model.strip(),
            )
        else:
            self.semantic_scorer = None

    async def close(self) -> None:
        """Закрывает внутренние HTTP-клиенты пайплайна, стилиста и детектора."""
        try:
            if self._owns_stylist_client:
                await self.stylist_client.close()
        finally:
            try:
                if self._owns_client:
                    await self.client.close()
            finally:
                if self._owns_detector:
                    await self.detector.close()

    async def _call_llm(
        self,
        *,
        agent_name: str,
        chunk_index: int,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        frequency_penalty: float,
        presence_penalty: float,
        semaphore: asyncio.Semaphore,
        model_override: str = "",
        api_client: AsyncOpenAI | None = None,
        completion_prompt: str | None = None,
    ) -> str:
        """Выполняет chat или base-completion запрос под семафором и с повторами tenacity."""
        active_client = api_client or self.client
        model_name = model_override.strip() or self.settings.model_name

        def _log_retry(retry_state: RetryCallState) -> None:
            exc = retry_state.outcome.exception() if retry_state.outcome else None
            wait_s = retry_state.next_action.sleep if retry_state.next_action else 0.0
            logger.warning(
                "[Чанк %d | %s] Попытка %d/%d завершилась ошибкой: %s. Повтор через %.1f с.",
                chunk_index + 1,
                agent_name,
                retry_state.attempt_number,
                self.settings.max_retries,
                exc,
                wait_s,
            )

        retrying = AsyncRetrying(
            retry=retry_if_exception(_is_retryable_error),
            stop=stop_after_attempt(self.settings.max_retries),
            wait=_RetryAfterWait(self.settings.retry_min_wait, self.settings.retry_max_wait),
            before_sleep=_log_retry,
            reraise=True,
        )

        async for attempt in retrying:
            with attempt:
                async with semaphore:
                    if completion_prompt is not None:
                        comp_kwargs: dict[str, Any] = {
                            "model": model_name,
                            "prompt": completion_prompt,
                            "temperature": temperature,
                            "frequency_penalty": frequency_penalty,
                            "presence_penalty": presence_penalty,
                            "stop": ["\n---\n"],
                        }
                        if self.settings.max_tokens is not None:
                            comp_kwargs["max_tokens"] = self.settings.max_tokens
                        response = await active_client.completions.create(**comp_kwargs)
                        if not response.choices:
                            raise EmptyResponseError("Completion API вернул пустой список choices.")
                        content = response.choices[0].text
                    else:
                        chat_kwargs: dict[str, Any] = {
                            "model": model_name,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            "temperature": temperature,
                            "frequency_penalty": frequency_penalty,
                            "presence_penalty": presence_penalty,
                        }
                        if self.settings.max_tokens is not None:
                            chat_kwargs["max_tokens"] = self.settings.max_tokens
                        response = await active_client.chat.completions.create(**chat_kwargs)
                        if not response.choices:
                            raise EmptyResponseError("API вернул список choices без элементов.")
                        content = response.choices[0].message.content

                if not content or not content.strip():
                    raise EmptyResponseError("API вернул пустое сообщение.")

                return content.strip()

        raise RuntimeError("Недостижимое состояние цикла повторов tenacity.")

    async def _run_deconstructor(
        self,
        chunk_index: int,
        source_chunk: str,
        semaphore: asyncio.Semaphore,
    ) -> str:
        """Агент 1: извлечение сухих фактов, цифр, терминов и логических связей."""
        return await self._call_llm(
            agent_name="Агент 1: Деконструктор",
            chunk_index=chunk_index,
            system_prompt=DECONSTRUCTOR_SYSTEM_PROMPT,
            user_prompt=build_deconstructor_user_prompt(source_chunk),
            temperature=self.settings.deconstructor_temperature,
            frequency_penalty=self.settings.deconstructor_frequency_penalty,
            presence_penalty=self.settings.deconstructor_presence_penalty,
            semaphore=semaphore,
        )

    async def _run_stylist(
        self,
        chunk_index: int,
        facts: str,
        prev_tail: str,
        semaphore: asyncio.Semaphore,
        *,
        candidate_idx: int = 0,
        avoid_openers: list[str] | None = None,
    ) -> str:
        """Агент 2: генерация одного кандидата живого стиля (chat или base completion)."""
        style_hint = (
            CANDIDATE_STYLE_HINTS[candidate_idx % len(CANDIDATE_STYLE_HINTS)]
            if self.settings.candidate_count > 1
            else ""
        )
        temperature = min(1.25, self.settings.temperature + candidate_idx * 0.06)
        label = (
            f"Агент 2: Стилист #{candidate_idx + 1}"
            if self.settings.candidate_count > 1
            else "Агент 2: Стилист"
        )
        use_completion = self.settings.stylist_api_mode.strip().lower() == "completion"
        completion_prompt = (
            build_base_completion_prompt(
                facts=facts,
                prev_tail=prev_tail,
                style_samples=self.style_samples,
            )
            if use_completion
            else None
        )
        return await self._call_llm(
            agent_name=label,
            chunk_index=chunk_index,
            system_prompt=STYLIST_SYSTEM_PROMPT,
            user_prompt=build_stylist_user_prompt(
                facts=facts,
                prev_tail=prev_tail,
                is_first_chunk=(chunk_index == 0),
                style_hint=style_hint,
                style_samples=self.style_samples,
                avoid_openers=avoid_openers,
            ),
            temperature=temperature,
            frequency_penalty=self.settings.frequency_penalty,
            presence_penalty=self.settings.presence_penalty,
            semaphore=semaphore,
            model_override=self.settings.stylist_model,
            api_client=self.stylist_client,
            completion_prompt=completion_prompt,
        )

    async def _run_refiner(
        self,
        chunk_index: int,
        facts: str,
        prev_draft: str,
        critique_feedback: str,
        prev_tail: str,
        round_num: int,
        semaphore: asyncio.Semaphore,
    ) -> str:
        """Агент 2b: адресная доводка (в режиме completion — без chat-шаблона)."""
        use_completion = self.settings.stylist_api_mode.strip().lower() == "completion"
        completion_prompt = (
            build_base_completion_prompt(
                facts=facts,
                prev_tail=prev_tail,
                style_samples=self.style_samples,
            )
            if use_completion
            else None
        )
        return await self._call_llm(
            agent_name=f"Агент 2b: Доводка r{round_num}",
            chunk_index=chunk_index,
            system_prompt=REFINER_SYSTEM_PROMPT,
            user_prompt=build_refiner_user_prompt(
                facts=facts,
                prev_draft=prev_draft,
                critique_feedback=critique_feedback,
                prev_tail=prev_tail,
                is_first_chunk=(chunk_index == 0),
            ),
            temperature=min(1.20, self.settings.temperature + 0.05 * round_num),
            frequency_penalty=self.settings.frequency_penalty,
            presence_penalty=self.settings.presence_penalty,
            semaphore=semaphore,
            model_override=self.settings.stylist_model,
            api_client=self.stylist_client,
            completion_prompt=completion_prompt,
        )

    async def _run_factchecker(
        self,
        chunk_index: int,
        source_chunk: str,
        draft_text: str,
        prev_tail: str,
        semaphore: asyncio.Semaphore,
    ) -> str:
        """Агент 3: сверка фактов с оригиналом и бережная редактура без потери ритма."""
        return await self._call_llm(
            agent_name="Агент 3: Фактчекер",
            chunk_index=chunk_index,
            system_prompt=FACTCHECKER_SYSTEM_PROMPT,
            user_prompt=build_factchecker_user_prompt(
                source_chunk=source_chunk,
                draft_text=draft_text,
                prev_tail=prev_tail,
            ),
            temperature=self.settings.factchecker_temperature,
            frequency_penalty=self.settings.factchecker_frequency_penalty,
            presence_penalty=self.settings.factchecker_presence_penalty,
            semaphore=semaphore,
            model_override=self.settings.factchecker_model,
        )

    async def _prepare_and_evaluate(
        self,
        source_chunk: str,
        raw_text: str,
        prev_tail: str,
    ) -> CandidateEvaluation:
        """Очищает артефакты, снимает дословное эхо хвоста и прогоняет критика/семантику/детектор."""
        cleaned, _ = sanitize_text(raw_text)
        deduped = _strip_repeated_tail_prefix(cleaned, prev_tail)
        return await evaluate_candidate(
            source_chunk=source_chunk,
            candidate_text=deduped,
            detector=self.detector,
            min_burstiness_cv=self.settings.min_burstiness_cv,
            target_ai_prob=self.settings.target_ai_prob,
            semantic_scorer=self.semantic_scorer,
            min_similarity=self.settings.min_similarity,
        )

    async def process_chunks(
        self,
        chunks: list[str],
        source_text: str,
        checkpoint: CheckpointStore,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        disable_progress_bar: bool = False,
    ) -> list[ChunkRecord]:
        """Обрабатывает все чанки с сохранением порядка, Writer <-> Critic циклом и прогрессом."""
        if not chunks:
            return []

        source_hash = sha256_text(normalize_text(source_text))
        records = checkpoint.load(source_hash=source_hash, chunks=chunks)
        start_idx = len(records)

        if start_idx == len(chunks):
            logger.info("Все %d чанков уже обработаны в checkpoint %s.", len(chunks), checkpoint.path)
            return records

        if start_idx > 0:
            logger.info(
                "Возобновление работы из %s: готово %d/%d чанков.",
                checkpoint.path,
                start_idx,
                len(chunks),
            )

        prev_tail = (
            extract_tail_sentences(records[-1].final, self.settings.overlap_sentences)
            if records
            else ""
        )
        recent_openers = [
            op for op in (_opening_signature(r.final) for r in records[-4:]) if op
        ]

        semaphore = asyncio.Semaphore(self.settings.max_concurrent_requests)
        prefetch_window = max(1, self.settings.max_concurrent_requests)
        deconstruct_tasks: dict[int, asyncio.Task[str]] = {}

        progress_bar = tqdm(
            total=len(chunks),
            initial=start_idx,
            desc="Гуманизация чанков",
            unit="чанк",
            dynamic_ncols=True,
            disable=disable_progress_bar,
        )

        try:
            for idx in range(start_idx, len(chunks)):
                window_end = min(len(chunks), idx + prefetch_window)
                for prefetch_idx in range(idx, window_end):
                    if prefetch_idx not in deconstruct_tasks:
                        deconstruct_tasks[prefetch_idx] = asyncio.create_task(
                            self._run_deconstructor(
                                chunk_index=prefetch_idx,
                                source_chunk=chunks[prefetch_idx],
                                semaphore=semaphore,
                            ),
                            name=f"deconstruct-{prefetch_idx}",
                        )

                # Шаг 1: сухие тезисы (с ограниченной предвыборкой)
                facts = await deconstruct_tasks.pop(idx)

                # Шаг 2: Best-of-K генерация кандидатов стилистом
                raw_candidates = await asyncio.gather(
                    *(
                        self._run_stylist(
                            chunk_index=idx,
                            facts=facts,
                            prev_tail=prev_tail,
                            semaphore=semaphore,
                            candidate_idx=cand_idx,
                            avoid_openers=recent_openers,
                        )
                        for cand_idx in range(self.settings.candidate_count)
                    )
                )

                evaluations = await asyncio.gather(
                    *(
                        self._prepare_and_evaluate(chunks[idx], raw_cand, prev_tail)
                        for raw_cand in raw_candidates
                    )
                )

                best_eval = evaluations[0]
                for cand_eval in evaluations[1:]:
                    if _is_better_candidate(cand_eval, best_eval):
                        best_eval = cand_eval

                rounds_used = 1

                # Шаг 2b: итеративный Writer <-> Critic цикл по конкретным замечаниям
                for refine_round in range(1, self.settings.max_refine_rounds + 1):
                    if best_eval.passed:
                        break
                    feedback = best_eval.build_feedback(
                        min_burstiness_cv=self.settings.min_burstiness_cv,
                        target_ai_prob=self.settings.target_ai_prob,
                        min_similarity=self.settings.min_similarity,
                    )
                    if not feedback.strip():
                        break

                    logger.debug(
                        "[Чанк %d] Раунд доводки %d/%d (score=%.1f, cv=%.2f, cliches=%d).",
                        idx + 1,
                        refine_round,
                        self.settings.max_refine_rounds,
                        best_eval.composite_score,
                        best_eval.style_audit.burstiness_cv,
                        len(best_eval.style_audit.cliche_hits),
                    )
                    refined_raw = await self._run_refiner(
                        chunk_index=idx,
                        facts=facts,
                        prev_draft=best_eval.text,
                        critique_feedback=feedback,
                        prev_tail=prev_tail,
                        round_num=refine_round,
                        semaphore=semaphore,
                    )
                    refined_eval = await self._prepare_and_evaluate(
                        chunks[idx], refined_raw, prev_tail
                    )
                    rounds_used += 1
                    if _is_better_candidate(refined_eval, best_eval):
                        best_eval = refined_eval

                # Шаг 3: финальный Фактчекер с монотонным гейтом качества.
                # Если подключён реальный нейросетевой детектор и детерминированный аудит фактов
                # уже полностью чист, пропускаем low-temp сглаживание (оно повышает ai_prob!).
                has_real_detector = self.detector.name != "none"
                if (
                    has_real_detector
                    and self.settings.skip_factchecker_when_clean
                    and not best_eval.fact_audit.has_critical_gaps
                ):
                    logger.debug(
                        "[Чанк %d] Пропуск сглаживающего Агента 3 (факты чисты, активен детектор %s).",
                        idx + 1,
                        self.detector.name,
                    )
                    final_eval = best_eval
                else:
                    factchecked_raw = await self._run_factchecker(
                        chunk_index=idx,
                        source_chunk=chunks[idx],
                        draft_text=best_eval.text,
                        prev_tail=prev_tail,
                        semaphore=semaphore,
                    )
                    edited_eval = await self._prepare_and_evaluate(
                        chunks[idx], factchecked_raw, prev_tail
                    )
                    if _should_accept_factchecker(edited_eval, best_eval):
                        final_eval = edited_eval
                    else:
                        logger.debug(
                            "[Чанк %d] Гейт отклонил правку Агента 3 (fact %.2f->%.2f, "
                            "score %.1f->%.1f, cliches %d->%d) — оставлен лучший черновик.",
                            idx + 1,
                            best_eval.fact_audit.score,
                            edited_eval.fact_audit.score,
                            best_eval.composite_score,
                            edited_eval.composite_score,
                            len(best_eval.style_audit.cliche_hits),
                            len(edited_eval.style_audit.cliche_hits),
                        )
                        final_eval = best_eval

                record = ChunkRecord(
                    index=idx,
                    source_hash=source_hash,
                    chunk_hash=sha256_text(chunks[idx]),
                    original=chunks[idx],
                    facts=facts,
                    draft=best_eval.text,
                    final=final_eval.text,
                    rounds_used=rounds_used,
                    metrics=final_eval.to_metrics_dict(),
                )
                checkpoint.append(record)
                records.append(record)

                prev_tail = extract_tail_sentences(final_eval.text, self.settings.overlap_sentences)
                opener = _opening_signature(final_eval.text)
                if opener:
                    recent_openers = (recent_openers + [opener])[-4:]
                progress_bar.update(1)
                if on_progress is not None:
                    on_progress(idx + 1, len(chunks))

            return records
        finally:
            progress_bar.close()
            pending = list(deconstruct_tasks.values())
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)


def assemble_output(records: list[ChunkRecord]) -> str:
    """Собирает финальный текст в строгом порядке индексов чанков."""
    ordered = sorted(records, key=lambda item: item.index)
    return "\n\n".join(item.final.strip() for item in ordered if item.final.strip())


def build_audit_report(records: list[ChunkRecord], *, detector_backend: str = "none") -> dict[str, Any]:
    """Строит сводный отчёт качества и рисковых мест по всему документу."""
    ordered = sorted(records, key=lambda item: item.index)
    metrics_list = [r.metrics for r in ordered if r.metrics]

    def _avg(key: str) -> float | None:
        vals = [float(m[key]) for m in metrics_list if isinstance(m.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    ai_probs = [
        float(m["detector"]["ai_prob"])
        for m in metrics_list
        if isinstance(m.get("detector"), dict) and isinstance(m["detector"].get("ai_prob"), (int, float))
    ]
    flagged_chunks: list[dict[str, Any]] = []
    total_cliches = 0

    for record in ordered:
        m = record.metrics
        if not m:
            continue
        cliches = m.get("cliche_hits") or []
        total_cliches += len(cliches)
        issues: list[str] = []
        if m.get("missing_numbers"):
            issues.append(f"пропущены числа: {m['missing_numbers']}")
        if m.get("sign_flips"):
            issues.append(f"перевёрнут знак: {m['sign_flips']}")
        if m.get("new_numbers"):
            issues.append(f"новые числа: {m['new_numbers']}")
        if m.get("missing_citations"):
            issues.append(f"пропущены ссылки: {m['missing_citations']}")
        if m.get("missing_acronyms"):
            issues.append(f"пропущены аббревиатуры: {m['missing_acronyms']}")
        if m.get("missing_entities"):
            issues.append(f"пропущены сущности: {m['missing_entities']}")
        if m.get("missing_markers"):
            issues.append(f"пропущены оговорки: {m['missing_markers']}")
        if m.get("homoglyphs"):
            issues.append(f"гомоглифы: {m['homoglyphs']}")
        if cliches:
            issues.append(f"штампы: {cliches}")
        if issues:
            flagged_chunks.append(
                {
                    "chunk": record.index + 1,
                    "rounds_used": record.rounds_used,
                    "composite_score": m.get("composite_score"),
                    "issues": issues,
                }
            )

    return {
        "total_chunks": len(ordered),
        "detector_backend": detector_backend,
        "note": (
            "Метрики style_score/burstiness_cv — локальная эвристика, а не вердикт коммерческого детектора."
            if not ai_probs
            else "ai_prob получен от подключённого нейросетевого бэкенда/ансамбля."
        ),
        "avg_composite_score": _avg("composite_score"),
        "avg_fact_score": _avg("fact_score"),
        "avg_style_score": _avg("style_score"),
        "avg_semantic_similarity": _avg("semantic_similarity"),
        "avg_burstiness_cv": _avg("burstiness_cv"),
        "avg_em_dash_per_100w": _avg("em_dash_per_100w"),
        "avg_mattr": _avg("mattr"),
        "avg_ai_prob": round(sum(ai_probs) / len(ai_probs), 4) if ai_probs else None,
        "max_ai_prob": round(max(ai_probs), 4) if ai_probs else None,
        "total_residual_cliches": total_cliches,
        "avg_rounds_used": round(sum(r.rounds_used for r in ordered) / len(ordered), 2) if ordered else 0.0,
        "flagged_chunks": flagged_chunks,
    }


def save_audit_report(report: dict[str, Any], path: Path) -> None:
    """Атомарно сохраняет сводный JSON-отчёт аудита."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".json", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
