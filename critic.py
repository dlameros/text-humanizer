"""Офлайн-критик v3, санитайзер, факт-гардиан, семантика и ансамбль детекторов.

Синтез лучших проверенных решений 2025–2026:
- Гигиена текста, очистка невидимых символов и поиск гомоглифов (humanizer-ru).
- Детерминированный `audit_facts`: числа/проценты/знак (+/-), ГОСТ-ссылки,
  аббревиатуры, именованные сущности (с заглавной внутри фразы), прямые цитаты
  и логические ограничители.
- Анти-нейрослоп и анти-«хуманайзер-слоп» стилометрия (`score_stylometry`):
  burstiness CV, оптимальный коридор коротких фраз (без рубки под LinkedIn),
  MATTR, плотность длинных тире `—`, канцелярит/отглагольные существительные,
  английские кальки и штампы псевдо-гуманизации.
- Подключаемый ансамбль реальных детекторов (`EnsembleDetector`):
  - `modernbert-onnx` (`toiletsandpaper/russian-ai-text-detector-modernbert` — CPU INT8 ONNX, ~0.993 ROC AUC на LLMTrace RU)
  - `gigacheck` (`ai-forever/gigacheck` через `MistralDetector`, с разбором `classification_head_probs` и `ai_intervals`)
  - `local-hf` (любой локальный классификатор Hugging Face)
  - `http` (любой REST-сервис / Fast-DetectGPT / Binoculars обёртка)
- Опциональная проверка семантической близости (`cosine` через OpenAI `/embeddings`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

logger = logging.getLogger("text_humanizer")

# Невидимые мусорные символы (zero-width, soft-hyphen, BOM)
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_WEIRD_SPACES_RE = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]")

# Двойники (гомоглифы) латиница <-> кириллица
_LATIN_CONFUSABLES = frozenset("aceopxyABCEHKMOPTX")
_CYRILLIC_CONFUSABLES = frozenset("асеорхуАВСЕНКМОРТХ")
_MIXED_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")

# Разбиение предложений (единый источник для critic и pipeline)
_ALWAYS_ABBR_RE = re.compile(
    r"(?<!\w)(?:"
    r"н\.\s*э|до\s+н\.\s*э|"
    r"см|рис|табл|гл|разд|ст|пп|стр|ул|пер|просп|пр-т|бул|наб|пл|шос|обл|р-н|"
    r"им|акад|проф|доц|д-р|канд|инж|тов|гр|тел|факс|экз|ред|изд|вып|сб|ср|прим|"
    r"напр|ок|прибл|св|эт|кв|корп|оф|дом|лит|"
    r"e\.\s*g|i\.\s*e|vs|Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|Ave|Inc|Ltd|Co|Corp|Fig|No|Vol|pp"
    r")\.",
    flags=re.IGNORECASE,
)
_COMPOUND_ABBR_INNER_RE = re.compile(r"(?<!\w)т\.\s*(?=[дпекч]\.)", flags=re.IGNORECASE)
_SOFT_ABBR_RE = re.compile(
    r"(?<!\w)(?i:"
    r"т\.\s*д|т\.\s*п|т\.\s*е|т\.\s*к|т\.\s*ч|"
    r"д|п|с|к|пр|др|г|гг|в|вв|э|руб|коп|тыс|млн|млрд|трлн|км|мм|кг|мин|сек|ч|англ|рус|лат|etc"
    r")\.\s+(?=[a-zа-яё0-9(\[«„\"'])",
)
_CITY_ABBR_RE = re.compile(r"(?<!\d\s)(?<!\d)(?<!\w)г\.\s+(?=[А-ЯЁA-Z])")
_INITIALS_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(«„\"']))(?:[А-ЯЁA-Z]\.\s*){1,2}(?=[А-ЯЁA-Z][а-яёa-z])"
)
_PROTECTED_SPAN_RE = re.compile(
    r"(?i:https?://\S+?)(?=[.,!?;:)\]]*(?:\s|$))"
    r"|(?i:www\.\S+?)(?=[.,!?;:)\]]*(?:\s|$))"
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"
    r"|\b\d+(?:\.\d+)+\b",
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])(?:[»”\"')\]])*\s+(?=[А-ЯЁA-Z0-9«„\"'(\[])")

# Стилометрия
_WORD_RE = re.compile(r"[А-ЯЁа-яёA-Za-z]+(?:-[А-ЯЁа-яёA-Za-z]+)*")
_VERBAL_NOUN_RE = re.compile(
    r"^[а-яё]{3,}(?:ени|ани|еств|ост|аци|яци)(?:е|я|ю|ем|ей|и|й|ям|ями|ях)$",
    flags=re.IGNORECASE,
)

# Стоп-паттерны: классический ИИ-канцелярит + кальки + «псевдо-хуманайзер» штампы
_CLICHE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("в современном мире", re.compile(r"\bв\s+современном\s+мире\b", re.IGNORECASE)),
    ("таким образом", re.compile(r"\bтаким\s+образом\b", re.IGNORECASE)),
    ("подводя итог", re.compile(r"\bподводя\s+итог\w*", re.IGNORECASE)),
    ("является", re.compile(r"\bявля(?:ется|ются|лся|лась|лось|лись|ться)\b", re.IGNORECASE)),
    # Исключаем существительное «данные/данных/данным» в контексте анализа информации
    # (например «диагностические данные», «контрольных данных»), чтобы не ложно штрафовать научный текст
    (
        "данный",
        re.compile(
            r"(?<!диагностические\s)(?<!контрольных\s)(?<!исходных\s)(?<!полученных\s)"
            r"(?<!статистических\s)(?<!эмпирических\s)(?<!доступных\s)(?<!новых\s)"
            r"\bданн(?:ый|ая|ое|ого|ой|ому|ым|ом|ыми|ую|ые|ых)\b"
            r"(?!\s+(?:получен\w*|собран\w*|отсутству\w*|не\s+сохранил\w*|показыва\w*|подтвержда\w*))",
            re.IGNORECASE,
        ),
    ),
    ("важно отметить", re.compile(r"\bважно\s+отметить\b", re.IGNORECASE)),
    (
        "ключевую роль",
        re.compile(r"\b(?:ключев|решающ|важн)(?:ую|ой|ая)\s+рол[ьи]\b", re.IGNORECASE),
    ),
    ("необходимо подчеркнуть", re.compile(r"\bнеобходимо\s+подчеркнуть\b", re.IGNORECASE)),
    ("следует отметить", re.compile(r"\bследует\s+отметить\b", re.IGNORECASE)),
    ("стоит отметить", re.compile(r"\bстоит\s+отметить\b", re.IGNORECASE)),
    ("кроме того", re.compile(r"\bкроме\s+того\b", re.IGNORECASE)),
    ("более того", re.compile(r"\bболее\s+того\b", re.IGNORECASE)),
    ("в свою очередь", re.compile(r"\bв\s+свою\s+очередь\b", re.IGNORECASE)),
    ("в рамках", re.compile(r"\bв\s+рамках\b", re.IGNORECASE)),
    ("на сегодняшний день", re.compile(r"\bна\s+сегодняшний\s+день\b", re.IGNORECASE)),
    ("не секрет, что", re.compile(r"\bне\s+секрет,?\s+что\b", re.IGNORECASE)),
    ("как известно", re.compile(r"\bкак\s+известно\b", re.IGNORECASE)),
    ("представляет собой", re.compile(r"\bпредставля(?:ет|ют)\s+собой\b", re.IGNORECASE)),
    (
        "осуществлять",
        re.compile(r"\bосуществл(?:я\w*|ени\w*|ён\w*|ен\w*)\b", re.IGNORECASE),
    ),
    ("в заключение", re.compile(r"\bв\s+заключени[еи]\b", re.IGNORECASE)),
    ("резюмируя", re.compile(r"\bрезюмируя\b", re.IGNORECASE)),
    (
        "калька «не просто X, а Y»",
        re.compile(r"\bне\s+просто\s+[^.!?\n]{2,70},?\s+а\b", re.IGNORECASE),
    ),
    (
        "калька «это не X, а Y»",
        re.compile(r"\bэто\s+не\s+[^.!?\n]{2,70},?\s+а\b", re.IGNORECASE),
    ),
    # Штампы самих «гуманизаторов» 2025–2026 (отчётливо палятся редакторами и ImBD-классификаторами)
    ("штамп «дело в другом»", re.compile(r"\bдело\s+в\s+другом\b", re.IGNORECASE)),
    ("штамп «тут есть нюанс»", re.compile(r"\b(?:но\s+)?(?:тут|здесь)\s+есть\s+нюанс\b", re.IGNORECASE)),
    ("штамп «вот почему это важно»", re.compile(r"\bвот\s+почему\s+это\s+важно\b", re.IGNORECASE)),
    ("штамп «давайте разберёмся»", re.compile(r"\bдавайте\s+разбер[её]мся\b", re.IGNORECASE)),
    ("штамп «на практике всё жёстче»", re.compile(r"\bна\s+практике\s+вс[её]\s+ж[её]стче\b", re.IGNORECASE)),
    ("штамп «спойлер:»", re.compile(r"\bспойлер\s*:", re.IGNORECASE)),
)

# Детерминированная проверка фактов
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё\d])([+\-−]?)\s*(\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(\s*%)?(?![A-Za-zА-Яа-яЁё\d])"
)
_CITATION_RE = re.compile(
    r"\[\s*\d+(?:\s*[,;–-]\s*(?:(?:с|стр|p|pp)\.\s*)?\d+)*\s*\]"
    r"|\([А-ЯЁA-Z][а-яёa-zA-Z-]+(?:\s+и\s+др\.|\s+et\s+al\.)?,\s*\d{4}[а-яa-z]?\)"
)
_ACRONYM_RE = re.compile(r"(?<![A-Za-zА-Яа-яЁё])[A-ZА-ЯЁ]{2,8}(?![A-Za-zА-Яа-яЁё])")
_ACRONYM_STOPLIST = frozenset(
    {
        "НЕ", "НИ", "ДА", "НО", "ИЛИ", "ТО", "ЭТО", "ВСЕ", "ВСЁ", "ИМ", "ОНИ",
        "ОН", "ОНА", "МЫ", "ВЫ", "БЕЗ", "ДЛЯ", "ПРИ", "УЖЕ", "КАК", "ЧТО",
        "ТАК", "ГДЕ", "ЧТОБЫ", "ТОЛЬКО", "КРОМЕ", "ВАЖНО", "СТОП", "ИТОГ", "ТЕСТ",
        "NO", "OR", "AND", "THE", "NOT", "ALL",
    }
)
# Именованные сущности / техтермины с заглавной внутри предложения (Сбер, Иванов, Redis, Kubernetes)
_MID_ENTITY_RE = re.compile(
    r"(?<=[а-яёa-z,;:])\s+([А-ЯЁA-Z][а-яёA-Za-z]{2,}(?:-[А-ЯЁA-Zа-яёA-Za-z]{2,})?)"
)
_ENTITY_STOPLIST = frozenset(
    {
        "Этот", "Эта", "Эти", "Здесь", "Там", "Когда", "Если", "Хотя", "Однако",
        "Также", "После", "Перед", "Через", "Около", "Между", "Потому", "Поэтому",
        "Можно", "Нужно", "Важно", "Сначала", "Затем", "Потом", "Впрочем",
        "The", "This", "That", "These", "Those", "When", "Where", "With", "From",
    }
)
_QUOTE_RE = re.compile(r"«([^»\n]{12,240})»|\"([^\"\n]{12,240})\"")
_LIMIT_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("не менее", re.compile(r"\bне\s+менее\b", re.IGNORECASE)),
    ("не более", re.compile(r"\bне\s+более\b", re.IGNORECASE)),
    ("не ниже", re.compile(r"\bне\s+ниже\b", re.IGNORECASE)),
    ("не выше", re.compile(r"\bне\s+выше\b", re.IGNORECASE)),
    ("не позднее", re.compile(r"\bне\s+позднее\b", re.IGNORECASE)),
    ("не ранее", re.compile(r"\bне\s+ранее\b", re.IGNORECASE)),
    ("только", re.compile(r"\bтолько\b", re.IGNORECASE)),
    ("исключительно", re.compile(r"\bисключительно\b", re.IGNORECASE)),
    ("за исключением", re.compile(r"\bза\s+исключением\b", re.IGNORECASE)),
    # Исключаем вводный штамп «кроме того» / «кроме этого», чтобы удаление клише
    # не считалось потерей логического ограничения
    ("кроме", re.compile(r"\bкроме\b(?!\s+(?:того|этого)\b)", re.IGNORECASE)),
    ("при условии", re.compile(r"\bпри\s+условии\b", re.IGNORECASE)),
    ("без", re.compile(r"\bбез\b", re.IGNORECASE)),
    ("ни один", re.compile(r"\bни\s+од(?:ин|на|но|ного|ной|ному|ним|ном|ними)\b", re.IGNORECASE)),
    ("никогда", re.compile(r"\bникогда\b", re.IGNORECASE)),
    ("запрещено", re.compile(r"\bзапрещен\w*", re.IGNORECASE)),
    ("нельзя", re.compile(r"\bнельзя\b", re.IGNORECASE)),
    ("обязательно", re.compile(r"\bобязательн\w*", re.IGNORECASE)),
)


def normalize_text(text: str) -> str:
    """Нормализует переводы строк и убирает лишние пробелы на краях."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def sanitize_text(text: str) -> tuple[str, int]:
    """Удаляет невидимые символы и нормализует неразрывные/экзотические пробелы."""
    cleaned, invis_count = _INVISIBLE_CHARS_RE.subn("", text)
    cleaned, space_count = _WEIRD_SPACES_RE.subn(" ", cleaned)
    return normalize_text(cleaned), invis_count + space_count


def find_homoglyphs(text: str) -> list[str]:
    """Возвращает уникальные слова, где смешаны кириллица и латиница-двойник."""
    suspicious: list[str] = []
    seen: set[str] = set()
    for match in _MIXED_WORD_RE.finditer(text):
        word = match.group(0)
        has_cyr = any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in word)
        has_lat = any("a" <= ch.lower() <= "z" for ch in word)
        if not (has_cyr and has_lat):
            continue
        has_confusable = any(ch in _LATIN_CONFUSABLES for ch in word) and any(
            ch in _CYRILLIC_CONFUSABLES for ch in word
        )
        if has_confusable and word not in seen:
            seen.add(word)
            suspicious.append(word)
    return suspicious


def mask_non_splitting_dots(text: str) -> str:
    """Теневая копия строки той же длины с заменёнными на \\x00 не-разделительными точками."""
    masked = list(text)

    def _mask_span(start: int, end: int) -> None:
        for pos in range(start, end):
            if masked[pos] == ".":
                masked[pos] = "\x00"

    for pattern in (
        _PROTECTED_SPAN_RE,
        _COMPOUND_ABBR_INNER_RE,
        _ALWAYS_ABBR_RE,
        _SOFT_ABBR_RE,
        _CITY_ABBR_RE,
        _INITIALS_RE,
    ):
        for match in pattern.finditer(text):
            _mask_span(match.start(), match.end())

    return "".join(masked)


def split_paragraph_sentences(paragraph: str) -> list[str]:
    """Режет один абзац на предложения без разрыва сокращений, инициалов, чисел и URL."""
    cleaned = paragraph.strip()
    if not cleaned:
        return []

    masked = mask_non_splitting_dots(cleaned)
    sentences: list[str] = []
    start = 0

    for match in SENTENCE_SPLIT_RE.finditer(masked):
        part = cleaned[start : match.start()].strip()
        if part:
            sentences.append(part)
        start = match.end()

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)

    return sentences


def split_sentences(text: str) -> list[str]:
    """Разбивает многоабзацный текст на список предложений в исходном порядке."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    result: list[str] = []
    for line in re.split(r"\n+", normalized):
        line = line.strip()
        if not line:
            continue
        result.extend(split_paragraph_sentences(line))
    return result


def extract_tail_sentences(text: str, count: int) -> str:
    """Возвращает последние `count` предложений переписанного текста как контекст стыка."""
    if count <= 0 or not text.strip():
        return ""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    return " ".join(sentences[-count:])


def _canonical_number(raw: str, pct: str | None) -> str:
    compact = re.sub(r"[ \u00a0]+", "", raw).replace(",", ".")
    return f"{compact}%" if pct else compact


def _extract_signed_numbers(text: str) -> tuple[list[str], list[str], dict[str, str]]:
    """Возвращает (строгие числа, одиночные цифры, карта знаков для отрицательных/положительных)."""
    hard: list[str] = []
    soft: list[str] = []
    signs: dict[str, str] = {}
    seen_hard: set[str] = set()
    seen_soft: set[str] = set()

    for match in _NUMBER_TOKEN_RE.finditer(text):
        sign_raw = match.group(1)
        token = _canonical_number(match.group(2), match.group(3))
        base_val = token.rstrip("%")
        if sign_raw in ("-", "−"):
            signs[base_val] = "-"
        elif sign_raw == "+":
            signs[base_val] = "+"
        is_hard = bool(match.group(3)) or ("." in token) or len(base_val) >= 2
        if is_hard:
            if token not in seen_hard:
                seen_hard.add(token)
                hard.append(token)
        elif token not in seen_soft:
            seen_soft.add(token)
            soft.append(token)

    return hard, soft, signs


def _extract_all_numeric_values(text: str) -> set[str]:
    values: set[str] = set()
    for match in _NUMBER_TOKEN_RE.finditer(text):
        values.add(re.sub(r"[ \u00a0]+", "", match.group(2)).replace(",", "."))
    return values


def _extract_citations(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _CITATION_RE.finditer(text):
        normalized = re.sub(r"\s+", " ", match.group(0)).strip()
        if normalized not in seen:
            seen.add(normalized)
            found.append(normalized)
    return found


def _extract_acronyms(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _ACRONYM_RE.finditer(text):
        token = match.group(0)
        if token in _ACRONYM_STOPLIST or token in seen:
            continue
        seen.add(token)
        found.append(token)
    return found


def _entity_stem(word: str) -> str:
    """Грубая основа слова (первые 4–5 букв) для учёта русских падежей имён и брендов."""
    low = word.lower().replace("ё", "е")
    if len(low) <= 4:
        return low
    if len(low) <= 6:
        return low[:4]
    return low[:5]


def _extract_entities(text: str) -> list[str]:
    """Извлекает имена/бренды/техтермины с заглавной буквы внутри предложений."""
    found: list[str] = []
    seen_stems: set[str] = set()
    for sentence in split_sentences(text):
        for match in _MID_ENTITY_RE.finditer(sentence):
            token = match.group(1)
            if token in _ENTITY_STOPLIST or token.isupper():
                continue
            stem = _entity_stem(token)
            if stem not in seen_stems:
                seen_stems.add(stem)
                found.append(token)
    return found


def _extract_long_quotes(text: str) -> list[str]:
    quotes: list[str] = []
    for match in _QUOTE_RE.finditer(text):
        body = (match.group(1) or match.group(2) or "").strip()
        if len(body.split()) >= 3:
            quotes.append(body)
    return quotes


def _normalize_quote_cmp(text: str) -> str:
    return re.sub(r"[^\w\s]+", " ", text.lower().replace("ё", "е")).strip()


@dataclass(frozen=True)
class FactAudit:
    """Результат детерминированной сверки фактов (включая сущности, знак и семантику)."""

    score: float  # 0.0 .. 1.0
    missing_numbers: list[str] = field(default_factory=list)
    sign_flips: list[str] = field(default_factory=list)
    soft_missing_digits: list[str] = field(default_factory=list)
    new_numbers: list[str] = field(default_factory=list)
    missing_citations: list[str] = field(default_factory=list)
    missing_acronyms: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    missing_markers: list[str] = field(default_factory=list)
    missing_quotes: list[str] = field(default_factory=list)
    homoglyphs: list[str] = field(default_factory=list)
    semantic_similarity: float | None = None

    @property
    def has_hard_fact_gaps(self) -> bool:
        """Критичные искажения, которые нельзя перекрыть красивым стилем."""
        return bool(
            self.missing_numbers
            or self.sign_flips
            or self.new_numbers
            or self.missing_citations
            or self.homoglyphs
        )

    @property
    def has_critical_gaps(self) -> bool:
        return bool(
            self.has_hard_fact_gaps
            or self.missing_acronyms
            or self.missing_entities
            or self.missing_markers
        )

    def to_feedback_lines(self, *, min_similarity: float = 0.0) -> list[str]:
        lines: list[str] = []
        if self.missing_numbers:
            lines.append("Потеряны точные числа/проценты/даты: " + ", ".join(self.missing_numbers))
        if self.sign_flips:
            lines.append("Перевёрнут знак у значений (проверь рост/падение!): " + ", ".join(self.sign_flips))
        if self.new_numbers:
            lines.append(
                "Появились числа, которых НЕ было в оригинале (возможная галлюцинация): "
                + ", ".join(self.new_numbers)
            )
        if self.missing_citations:
            lines.append("Потеряны ссылки/цитирования: " + ", ".join(self.missing_citations))
        if self.missing_acronyms:
            lines.append("Потеряны аббревиатуры/термины: " + ", ".join(self.missing_acronyms))
        if self.missing_entities:
            lines.append("Потеряны имена/бренды/названия: " + ", ".join(self.missing_entities))
        if self.missing_markers:
            lines.append("Потеряны логические ограничения/оговорки: " + ", ".join(self.missing_markers))
        if self.missing_quotes:
            preview = "; ".join(f"«{q[:45]}…»" if len(q) > 45 else f"«{q}»" for q in self.missing_quotes)
            lines.append("Потеряны или переиначены прямые цитаты: " + preview)
        if self.soft_missing_digits:
            lines.append(
                "Проверь однозначные числа (если не переведены в слова): "
                + ", ".join(self.soft_missing_digits)
            )
        if self.homoglyphs:
            lines.append("Смешанные кириллица/латиница слова (гомоглифы): " + ", ".join(self.homoglyphs))
        if self.semantic_similarity is not None and self.semantic_similarity < min_similarity:
            lines.append(
                f"Смысловая близость с оригиналом упала (cosine={self.semantic_similarity:.2f}, "
                f"нужно >= {min_similarity:.2f}) — верни точную причинно-следственную связь и тезисы."
            )
        return lines


def audit_facts(
    source: str,
    candidate: str,
    *,
    semantic_similarity: float | None = None,
    min_similarity: float = 0.78,
) -> FactAudit:
    """Сравнивает факты, числа, знаки, сущности, ссылки, оговорки и опциональную близость."""
    src_hard_nums, src_soft_nums, src_signs = _extract_signed_numbers(source)
    cand_hard_nums, _, cand_signs = _extract_signed_numbers(candidate)
    src_all_vals = _extract_all_numeric_values(source)
    cand_all_vals = _extract_all_numeric_values(candidate)

    missing_numbers: list[str] = []
    for num in src_hard_nums:
        base_val = num.rstrip("%")
        if num.endswith("%"):
            pct_words = re.search(rf"(?<!\d){re.escape(base_val)}\s*(?:%|процент)", candidate, re.IGNORECASE)
            if not pct_words:
                missing_numbers.append(num)
        elif base_val not in cand_all_vals:
            missing_numbers.append(num)

    # Ловим явный разворот знака: в оригинале `-35`, а в кандидате `+35` (и наоборот)
    sign_flips: list[str] = []
    for val, s_sign in src_signs.items():
        c_sign = cand_signs.get(val)
        if c_sign is not None and c_sign != s_sign:
            sign_flips.append(f"{s_sign}{val} -> {c_sign}{val}")

    soft_missing_digits = [d for d in src_soft_nums if d not in cand_all_vals]
    new_numbers = [num for num in cand_hard_nums if num.rstrip("%") not in src_all_vals]

    src_citations = _extract_citations(source)
    cand_citations_norm = {re.sub(r"\s+", " ", c).strip() for c in _extract_citations(candidate)}
    missing_citations = [c for c in src_citations if c not in cand_citations_norm]

    src_acronyms = _extract_acronyms(source)
    missing_acronyms = [
        acr
        for acr in src_acronyms
        if not re.search(rf"(?<![A-Za-zА-Яа-яЁё]){re.escape(acr)}(?![A-Za-zА-Яа-яЁё])", candidate)
    ]

    # Именованные сущности проверяем по основе слова (учитывая русские падежи)
    src_entities = _extract_entities(source)
    cand_low_words = [w.lower().replace("ё", "е") for w in _WORD_RE.findall(candidate)]
    missing_entities = [
        ent
        for ent in src_entities
        if not any(cw.startswith(_entity_stem(ent)) for cw in cand_low_words)
    ]

    missing_markers = [
        label
        for label, pattern in _LIMIT_MARKERS
        if pattern.search(source) and not pattern.search(candidate)
    ]

    src_quotes = _extract_long_quotes(source)
    cand_norm_full = _normalize_quote_cmp(candidate)
    missing_quotes = [q for q in src_quotes if _normalize_quote_cmp(q) not in cand_norm_full]

    homoglyphs = find_homoglyphs(candidate)

    score = 1.0
    if src_hard_nums:
        score -= 0.45 * (len(missing_numbers) / len(src_hard_nums))
    if sign_flips:
        score -= min(0.40, 0.25 * len(sign_flips))
    if new_numbers:
        score -= min(0.35, 0.18 * len(new_numbers))
    if src_citations:
        score -= 0.25 * (len(missing_citations) / len(src_citations))
    if src_acronyms:
        score -= 0.18 * (len(missing_acronyms) / len(src_acronyms))
    if src_entities:
        score -= 0.15 * (len(missing_entities) / len(src_entities))
    if missing_markers:
        score -= min(0.20, 0.08 * len(missing_markers))
    if missing_quotes:
        score -= min(0.20, 0.10 * len(missing_quotes))
    if homoglyphs:
        score -= 0.25
    if semantic_similarity is not None and semantic_similarity < min_similarity:
        score -= min(0.30, (min_similarity - semantic_similarity) * 1.2)
    score = max(0.0, min(1.0, round(score, 4)))

    return FactAudit(
        score=score,
        missing_numbers=missing_numbers,
        sign_flips=sign_flips,
        soft_missing_digits=soft_missing_digits,
        new_numbers=new_numbers,
        missing_citations=missing_citations,
        missing_acronyms=missing_acronyms,
        missing_entities=missing_entities,
        missing_markers=missing_markers,
        missing_quotes=missing_quotes,
        homoglyphs=homoglyphs,
        semantic_similarity=round(semantic_similarity, 4) if semantic_similarity is not None else None,
    )


def _compute_mattr(tokens: list[str], window: int = 50) -> float:
    if not tokens:
        return 0.0
    lowered = [t.lower().replace("ё", "е") for t in tokens]
    n = len(lowered)
    if n <= window:
        return len(set(lowered)) / n

    counts = Counter(lowered[:window])
    total_ratio = len(counts) / window
    steps = 1
    for i in range(window, n):
        outgoing = lowered[i - window]
        counts[outgoing] -= 1
        if counts[outgoing] == 0:
            del counts[outgoing]
        counts[lowered[i]] += 1
        total_ratio += len(counts) / window
        steps += 1
    return total_ratio / steps


@dataclass(frozen=True)
class StylometryAudit:
    """Локальная эвристическая оценка живого ритма и отсутствия ИИ-/хуманайзер-штампов."""

    score: float  # 0.0 .. 100.0
    sentence_count: int
    word_count: int
    burstiness_cv: float
    short_sentence_ratio: float
    mattr: float
    verbal_noun_ratio: float
    em_dash_per_100w: float
    max_flat_run: int
    repeated_openers: list[str] = field(default_factory=list)
    cliche_hits: list[str] = field(default_factory=list)
    flat_run_excerpt: str = ""

    def passes(self, *, min_burstiness_cv: float) -> bool:
        if self.cliche_hits:
            return False
        if self.sentence_count >= 4 and self.burstiness_cv < min_burstiness_cv:
            return False
        if self.sentence_count >= 4 and self.max_flat_run >= 3:
            return False
        if self.sentence_count >= 4 and self.short_sentence_ratio > 0.60:
            return False
        if self.word_count >= 30 and self.em_dash_per_100w > 6.5:
            return False
        if self.word_count >= 50 and self.em_dash_per_100w > 4.5:
            return False
        if self.repeated_openers:
            return False
        return True

    def to_feedback_lines(self, *, min_burstiness_cv: float) -> list[str]:
        lines: list[str] = []
        if self.cliche_hits:
            lines.append("Убери найденные штампы/кальки: " + ", ".join(self.cliche_hits))
        if self.sentence_count >= 4 and self.burstiness_cv < min_burstiness_cv:
            lines.append(
                f"Низкий burstiness (CV={self.burstiness_cv:.2f}, нужно >= {min_burstiness_cv:.2f}): "
                "чередуй короткие фразы (4–7 слов) с развёрнутыми предложениями."
            )
        if self.sentence_count >= 4 and self.short_sentence_ratio > 0.60:
            lines.append(
                f"Слишком много рубленых фраз подряд ({self.short_sentence_ratio:.0%}) — "
                "объедини часть коротких предложений в связные развёрнутые периоды."
            )
        if self.sentence_count >= 4 and self.max_flat_run >= 3:
            excerpt = f" Пример участка: «{self.flat_run_excerpt}»" if self.flat_run_excerpt else ""
            lines.append(
                f"Подряд {self.max_flat_run} предложений почти одинаковой длины — сломай монотонный ритм.{excerpt}"
            )
        if (self.word_count >= 50 and self.em_dash_per_100w > 4.5) or (
            self.word_count >= 30 and self.em_dash_per_100w > 6.5
        ):
            lines.append(
                f"Перебор с длинными тире «—» ({self.em_dash_per_100w:.1f} на 100 слов) — "
                "замени часть на запятые, двоеточия, скобки или точки."
            )
        if self.repeated_openers:
            lines.append(
                "Повторяются начала предложений: " + ", ".join(f"«{w}»" for w in self.repeated_openers)
            )
        if self.word_count >= 35 and self.verbal_noun_ratio > 0.08:
            lines.append(
                f"Высокая доля канцелярских существительных на -ение/-ость/-ация "
                f"({self.verbal_noun_ratio:.0%}) — замени часть активными глаголами."
            )
        return lines


def score_stylometry(text: str) -> StylometryAudit:
    """Рассчитывает стилометрию русского текста, включая защиту от псевдо-хуманайзер слопа."""
    sentences = split_sentences(text)
    words = _WORD_RE.findall(text)
    word_count = len(words)
    sent_lengths = [len(_WORD_RE.findall(s)) for s in sentences]
    sent_lengths = [length for length in sent_lengths if length > 0]
    sent_count = len(sent_lengths)

    if sent_count >= 2:
        mean_len = sum(sent_lengths) / sent_count
        variance = sum((x - mean_len) ** 2 for x in sent_lengths) / sent_count
        burstiness_cv = math.sqrt(variance) / mean_len if mean_len > 0 else 0.0
    else:
        burstiness_cv = 0.0

    short_ratio = sum(1 for x in sent_lengths if x <= 7) / sent_count if sent_count else 0.0
    mattr = _compute_mattr(words)
    verbal_count = sum(1 for w in words if len(w) >= 7 and _VERBAL_NOUN_RE.match(w))
    verbal_ratio = verbal_count / word_count if word_count else 0.0
    em_dash_count = text.count("—")
    em_dash_per_100w = (em_dash_count / word_count * 100.0) if word_count else 0.0

    max_flat_run = 1 if sent_count else 0
    flat_end_idx = 0
    cur_run = 1
    for i in range(1, sent_count):
        if abs(sent_lengths[i] - sent_lengths[i - 1]) <= 3:
            cur_run += 1
            if cur_run > max_flat_run:
                max_flat_run = cur_run
                flat_end_idx = i
        else:
            cur_run = 1

    flat_excerpt = ""
    if max_flat_run >= 3 and flat_end_idx < len(sentences):
        start_i = max(0, flat_end_idx - max_flat_run + 1)
        flat_excerpt = " ".join(s[:45] for s in sentences[start_i : flat_end_idx + 1])

    openers: list[str] = []
    for s in sentences:
        sent_words = _WORD_RE.findall(s)
        if sent_words:
            openers.append(sent_words[0].lower().replace("ё", "е"))
    repeated_openers: list[str] = []
    opener_counts = Counter(openers)
    for opener, cnt in opener_counts.items():
        if sent_count >= 4 and cnt >= 3:
            repeated_openers.append(opener)
    for i in range(1, len(openers)):
        if openers[i] == openers[i - 1] and openers[i] not in repeated_openers:
            repeated_openers.append(openers[i])

    cliche_hits = [label for label, pattern in _CLICHE_PATTERNS if pattern.search(text)]

    # Оптимальная доля коротких предложений: 15%..45% (выше 55% — уже искусственная «рубка»)
    if sent_count < 4:
        short_component = 0.8
    elif short_ratio < 0.15:
        short_component = short_ratio / 0.15
    elif short_ratio <= 0.45:
        short_component = 1.0
    else:
        short_component = max(0.2, 1.0 - (short_ratio - 0.45) * 1.8)

    burst_component = min(1.0, burstiness_cv / 0.65) if sent_count >= 3 else 0.75
    mattr_component = min(1.0, max(0.0, (mattr - 0.45) / 0.35))
    score = 100.0 * (0.45 * burst_component + 0.35 * mattr_component + 0.20 * short_component)
    score -= 10.0 * len(cliche_hits)
    if sent_count >= 4 and max_flat_run >= 3:
        score -= 7.0 * (max_flat_run - 2)
    if (word_count >= 50 and em_dash_per_100w > 4.5) or (word_count >= 30 and em_dash_per_100w > 6.5):
        score -= min(15.0, (em_dash_per_100w - 4.5) * 3.0)
    score -= 4.0 * len(repeated_openers)
    if word_count >= 35 and verbal_ratio > 0.08:
        score -= min(18.0, (verbal_ratio - 0.08) * 180.0)
    score = max(0.0, min(100.0, round(score, 2)))

    return StylometryAudit(
        score=score,
        sentence_count=sent_count,
        word_count=word_count,
        burstiness_cv=round(burstiness_cv, 4),
        short_sentence_ratio=round(short_ratio, 4),
        mattr=round(mattr, 4),
        verbal_noun_ratio=round(verbal_ratio, 4),
        em_dash_per_100w=round(em_dash_per_100w, 2),
        max_flat_run=max_flat_run,
        repeated_openers=repeated_openers,
        cliche_hits=cliche_hits,
        flat_run_excerpt=flat_excerpt,
    )


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class SemanticScorer(Protocol):
    """Опциональный расчёт косинусной смысловой близости (защита от semantic drift)."""

    async def similarity(self, source: str, candidate: str) -> float | None: ...


class NullSemanticScorer:
    async def similarity(self, source: str, candidate: str) -> float | None:
        return None


class OpenAIEmbeddingSimilarity:
    """Считает cosine(source, candidate) через OpenAI-совместимый `/embeddings` эндпоинт."""

    def __init__(self, client: Any, model_name: str) -> None:
        self._client = client
        self._model_name = model_name
        self._source_cache: dict[str, list[float]] = {}

    async def similarity(self, source: str, candidate: str) -> float | None:
        src_vec = self._source_cache.get(source)
        if src_vec is None:
            resp = await self._client.embeddings.create(model=self._model_name, input=[source, candidate])
            src_vec = list(resp.data[0].embedding)
            cand_vec = list(resp.data[1].embedding)
            self._source_cache[source] = src_vec
            return _cosine_similarity(src_vec, cand_vec)
        resp = await self._client.embeddings.create(model=self._model_name, input=[candidate])
        return _cosine_similarity(src_vec, list(resp.data[0].embedding))


@dataclass(frozen=True)
class DetectorResult:
    """Результат нейросетевого ИИ-детектора или ансамбля детекторов."""

    ai_prob: float  # 0.0 (человек) .. 1.0 (ИИ)
    backend: str
    label: str = ""
    flagged_spans: list[str] = field(default_factory=list)
    breakdown: dict[str, float] = field(default_factory=dict)


class DetectorBackend(Protocol):
    name: str

    async def score(self, text: str) -> DetectorResult | None: ...

    async def close(self) -> None: ...


class NullDetector:
    name = "none"

    async def score(self, text: str) -> DetectorResult | None:
        return None

    async def close(self) -> None:
        return None


class HttpDetector:
    """Универсальный REST-адаптер для любого внешнего/локального детектора (Fast-DetectGPT, Binoculars, API)."""

    def __init__(self, url: str, api_key: str = "", timeout: float = 30.0) -> None:
        self.name = "http"
        self._url = url
        self._api_key = api_key
        self._timeout = timeout
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import httpx

            headers = {"Content-Type": "application/json"}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.AsyncClient(timeout=self._timeout, headers=headers)
        return self._client

    @staticmethod
    def _extract_ai_prob(payload: dict[str, Any]) -> float:
        for key in ("ai_prob", "ai_probability", "probability", "score"):
            value = payload.get(key)
            if isinstance(value, (int, float)):
                prob = float(value)
                if prob > 1.0:
                    prob /= 100.0
                return max(0.0, min(1.0, prob))
        raise ValueError(
            f"Ответ HTTP-детектора не содержит числового поля ai_prob/score: {list(payload.keys())}"
        )

    async def score(self, text: str) -> DetectorResult | None:
        client = self._get_client()
        response = await client.post(self._url, json={"text": text})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError(f"Ожидался JSON-объект от HTTP-детектора, получено: {type(payload)}")

        ai_prob = self._extract_ai_prob(payload)
        raw_spans = payload.get("flagged_spans") or payload.get("ai_spans") or []
        flagged_spans: list[str] = []
        if isinstance(raw_spans, list):
            for item in raw_spans:
                if isinstance(item, str) and item.strip():
                    flagged_spans.append(item.strip()[:220])
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    start, end = int(item[0]), int(item[1])
                    if 0 <= start < end <= len(text):
                        flagged_spans.append(text[start:end].strip()[:220])

        return DetectorResult(
            ai_prob=round(ai_prob, 4),
            backend=self.name,
            label=str(payload.get("label", "")),
            flagged_spans=flagged_spans,
        )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _resolve_ai_class_index(id2label: dict[Any, str] | None, *, default_idx: int = 1) -> int:
    """Находит индекс класса ИИ в `id2label`, чтобы не перепутать классы местами."""
    if not id2label:
        return default_idx
    for raw_key, raw_label in id2label.items():
        low = str(raw_label).lower()
        if any(tag in low for tag in ("ai", "machine", "generated", "fake", "bot")):
            return int(raw_key)
    for raw_key, raw_label in id2label.items():
        if str(raw_label).lower() == "label_1":
            return int(raw_key)
    return default_idx


class ModernBertOnnxDetector:
    """Локальный CPU-детектор для русского на базе RuModernBERT (INT8 ONNX, контекст 8192).

    По умолчанию использует `toiletsandpaper/russian-ai-text-detector-modernbert`
    (~0.993 ROC AUC на русскоязычном корпусе LLMTrace).
    """

    def __init__(
        self,
        model_id: str = "toiletsandpaper/russian-ai-text-detector-modernbert",
        onnx_filename: str = "model_int8.onnx",
        max_length: int = 512,
    ) -> None:
        self.name = "modernbert-onnx"
        self._model_id = model_id
        self._onnx_filename = onnx_filename
        self._max_length = max_length
        self._session: Any = None
        self._tokenizer: Any = None
        self._id2label: dict[int, str] = {}
        self._ai_idx = 1
        self._normalize_rules: list[tuple[re.Pattern[str], str]] = []
        self._load_lock = threading.Lock()

    def _load(self) -> None:
        if self._session is not None:
            return
        with self._load_lock:
            if self._session is not None:
                return
            self._load_locked()

    def _load_locked(self) -> None:
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Для --detector modernbert-onnx установите: "
                "pip install onnxruntime huggingface-hub transformers numpy"
            ) from exc

        from pathlib import Path

        logger.info("Загрузка %s (%s) для CPU-инференса...", self._model_id, self._onnx_filename)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_id)
        try:
            cfg_path = hf_hub_download(repo_id=self._model_id, filename="config.json")
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            raw_map = cfg.get("id2label") or {}
            self._id2label = {int(k): str(v) for k, v in raw_map.items()}
            self._ai_idx = _resolve_ai_class_index(self._id2label, default_idx=1)
        except Exception as exc:
            logger.warning("Не удалось прочитать id2label из config.json (%s), использую {0: human, 1: ai}.", exc)
            self._id2label = {0: "human", 1: "ai"}
            self._ai_idx = 1

        try:
            inf_path = hf_hub_download(repo_id=self._model_id, filename="inference.json")
            inf_cfg = json.loads(Path(inf_path).read_text(encoding="utf-8"))
            if isinstance(inf_cfg.get("max_length"), int):
                self._max_length = inf_cfg["max_length"]
            rules: list[tuple[re.Pattern[str], str]] = []
            for item in inf_cfg.get("normalize") or []:
                pat = item.get("pattern")
                repl = item.get("replacement", "")
                if isinstance(pat, str) and isinstance(repl, str):
                    rules.append((re.compile(pat, flags=re.MULTILINE), repl))
            self._normalize_rules = rules
        except Exception:
            self._normalize_rules = []

        candidates = (
            self._onnx_filename,
            "model_int8.onnx",
            "model.onnx",
            "onnx/model_int8.onnx",
            "onnx/model.onnx",
        )
        model_path: str | None = None
        last_err: Exception | None = None
        for fname in dict.fromkeys(candidates):
            try:
                model_path = hf_hub_download(repo_id=self._model_id, filename=fname)
                break
            except Exception as exc:
                last_err = exc
        if model_path is None:
            raise RuntimeError(
                f"Не найден ONNX-файл в репозитории {self._model_id} (проверялись: {list(dict.fromkeys(candidates))})."
            ) from last_err

        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def _normalize_input(self, text: str) -> str:
        result = text
        for pattern, repl in self._normalize_rules:
            result = pattern.sub(repl, result)
        return result.strip()

    def _predict_sync(self, text: str) -> DetectorResult:
        import numpy as np

        self._load()
        cleaned = self._normalize_input(text)
        inputs = self._tokenizer(
            cleaned,
            truncation=True,
            max_length=self._max_length,
            return_tensors="np",
        )
        valid_names = {inp.name for inp in self._session.get_inputs()}
        ort_inputs = {
            k: v.astype(np.int64) for k, v in inputs.items() if k in valid_names
        }
        logits = self._session.run(None, ort_inputs)[0][0]
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        ai_prob = float(probs[self._ai_idx])
        best_idx = int(np.argmax(probs))
        label = self._id2label.get(best_idx, str(best_idx))
        return DetectorResult(ai_prob=round(max(0.0, min(1.0, ai_prob)), 4), backend=self.name, label=label)

    async def score(self, text: str) -> DetectorResult | None:
        return await asyncio.to_thread(self._predict_sync, text)

    async def close(self) -> None:
        self._session = None
        self._tokenizer = None


class LocalHFDetector:
    """Ленивый адаптер локального Hugging Face классификатора (например, RuBERT)."""

    def __init__(self, model_name: str, ai_label_hint: str = "ai") -> None:
        self.name = "local-hf"
        self._model_name = model_name
        self._ai_label_hint = ai_label_hint.lower()
        self._pipe: Any = None
        self._load_lock = threading.Lock()

    def _load(self) -> Any:
        if self._pipe is None:
            with self._load_lock:
                if self._pipe is None:
                    try:
                        from transformers import pipeline
                    except ImportError as exc:
                        raise RuntimeError(
                            "Для --detector local-hf установите пакеты: pip install transformers torch"
                        ) from exc
                    logger.info("Загрузка локального классификатора %s...", self._model_name)
                    self._pipe = pipeline(
                        "text-classification",
                        model=self._model_name,
                        truncation=True,
                        top_k=None,
                    )
        return self._pipe

    def _predict_sync(self, text: str) -> DetectorResult:
        pipe = self._load()
        raw = pipe(text)
        rows = raw[0] if raw and isinstance(raw[0], list) else raw
        ai_prob = 0.0
        best_label = ""
        best_score = -1.0
        for row in rows:
            label = str(row.get("label", ""))
            score_val = float(row.get("score", 0.0))
            if score_val > best_score:
                best_score = score_val
                best_label = label
            lowered = label.lower()
            if (
                self._ai_label_hint in lowered
                or "machine" in lowered
                or "generated" in lowered
                or "fake" in lowered
                or lowered == "label_1"
            ):
                ai_prob = max(ai_prob, score_val)
        return DetectorResult(ai_prob=round(ai_prob, 4), backend=self.name, label=best_label)

    async def score(self, text: str) -> DetectorResult | None:
        return await asyncio.to_thread(self._predict_sync, text)

    async def close(self) -> None:
        self._pipe = None


def parse_gigacheck_output(
    raw_output: Any,
    text: str,
    id2label: dict[Any, str] | None = None,
) -> DetectorResult:
    """Надёжный разбор ответа `ai-forever/gigacheck` (`MistralDetector` и `AutoModel`).

    Поддерживает реальные поля GigaCheck: `pred_label`, `classification_head_probs`
    и `ai_intervals: [[start_char, end_char, conf], ...]`.
    """
    payload = raw_output[0] if isinstance(raw_output, list) and raw_output else raw_output
    ai_prob = 0.0
    label = ""
    spans: list[str] = []

    if isinstance(payload, dict):
        label = str(payload.get("pred_label") or payload.get("label") or "")
        cls_probs = payload.get("classification_head_probs")
        if isinstance(cls_probs, dict):
            for key, val in cls_probs.items():
                if isinstance(val, (int, float)) and any(
                    tag in str(key).lower() for tag in ("ai", "mixed", "generated", "machine")
                ):
                    ai_prob = max(ai_prob, float(val))
        elif isinstance(cls_probs, (list, tuple)) and cls_probs:
            probs = [float(x) for x in cls_probs]
            if id2label:
                ai_prob = sum(
                    probs[int(idx)]
                    for idx, name in id2label.items()
                    if int(idx) < len(probs)
                    and any(tag in str(name).lower() for tag in ("ai", "mixed", "generated", "machine"))
                )
            elif len(probs) == 2:
                ai_prob = probs[1]
            elif len(probs) >= 3:
                ai_prob = sum(probs[1:])
        else:
            for key in ("ai_prob", "pred_prob", "prob", "score"):
                val = payload.get(key)
                if isinstance(val, (int, float)):
                    ai_prob = float(val)
                    break

        raw_spans = payload.get("ai_intervals") or payload.get("intervals") or []
        max_span_conf = 0.0
        if isinstance(raw_spans, list):
            for interval in raw_spans:
                if isinstance(interval, (list, tuple)) and len(interval) >= 2:
                    s, e = int(interval[0]), int(interval[1])
                    if len(interval) >= 3 and isinstance(interval[2], (int, float)):
                        max_span_conf = max(max_span_conf, float(interval[2]))
                    if 0 <= s < e <= len(text):
                        spans.append(text[s:e].strip()[:220])

        # Если вероятностей головы классификации не было, опираемся на метку/интервалы
        if ai_prob == 0.0:
            low_label = label.lower()
            if max_span_conf > 0.0:
                ai_prob = max_span_conf
            elif "ai" in low_label:
                ai_prob = 0.90
            elif "mixed" in low_label:
                ai_prob = 0.55
            elif spans:
                ai_prob = 0.65
            elif label and "human" not in low_label:
                raise ValueError(
                    f"Неизвестный формат ответа GigaCheck (ключи={list(payload.keys())}, pred_label={label!r})."
                )
    elif isinstance(payload, (int, float)):
        ai_prob = float(payload)
    else:
        raise ValueError(f"Неожиданный тип ответа GigaCheck: {type(payload)}")

    return DetectorResult(
        ai_prob=round(max(0.0, min(1.0, ai_prob)), 4),
        backend="gigacheck",
        label=label,
        flagged_spans=spans,
    )


class GigaCheckLocalDetector:
    """Исправленный адаптер для `ai-forever/gigacheck` через `MistralDetector`."""

    def __init__(self, model_name: str = "iitolstykh/GigaCheck-Detector-Multi") -> None:
        self.name = "gigacheck"
        self._model_name = model_name
        self._model: Any = None
        self._id2label: dict[Any, str] = {}
        self._use_call_interface = False
        self._load_lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    self._load_locked()
        return self._model

    def _load_locked(self) -> Any:
        try:
            import torch
            from transformers import AutoConfig
        except ImportError as exc:
            raise RuntimeError(
                "Для --detector gigacheck установите torch, transformers и "
                "`pip install git+https://github.com/ai-forever/gigacheck`."
            ) from exc

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        config = AutoConfig.from_pretrained(self._model_name)
        self._id2label = dict(getattr(config, "id2label", None) or {})
        try:
            from gigacheck.inference.src.mistral_detector import MistralDetector

            logger.info("Загрузка GigaCheck MistralDetector (%s) на %s...", self._model_name, device)
            self._model = MistralDetector(
                max_seq_len=config.max_length,
                with_detr=config.with_detr,
                id2label=config.id2label,
                device=device,
            ).from_pretrained(self._model_name)
            self._use_call_interface = False
        except ImportError:
            from transformers import AutoModel

            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            logger.info("Загрузка GigaCheck AutoModel (%s) на %s...", self._model_name, device)
            self._model = AutoModel.from_pretrained(
                self._model_name,
                trust_remote_code=True,
                device_map=device,
                torch_dtype=dtype,
            )
            self._use_call_interface = True
        return self._model

    def _predict_sync(self, text: str) -> DetectorResult:
        model = self._load()
        cleaned = text.replace("\n", " ")
        if self._use_call_interface and not hasattr(model, "predict"):
            raw = model([cleaned], conf_interval_thresh=0.5)
        else:
            raw = model.predict(cleaned)
        return parse_gigacheck_output(raw, cleaned, id2label=self._id2label)

    async def score(self, text: str) -> DetectorResult | None:
        return await asyncio.to_thread(self._predict_sync, text)

    async def close(self) -> None:
        self._model = None


class EnsembleDetector:
    """Ансамбль нескольких детекторов (вдохновлён StealthRL против переобучения на один скорер).

    Агрегирует риск как `0.6 * max(p_i) + 0.4 * mean(p_i)` — чтобы кандидат не мог
    «проскочить» за счёт обмана одного слабого детектора при провале на сильном.
    """

    def __init__(self, detectors: list[DetectorBackend]) -> None:
        self._detectors = detectors
        self.name = "+".join(d.name for d in detectors)

    async def score(self, text: str) -> DetectorResult | None:
        results = await asyncio.gather(*(d.score(text) for d in self._detectors))
        active = [r for r in results if r is not None]
        if not active:
            return None
        if len(active) == 1:
            return active[0]

        probs = [r.ai_prob for r in active]
        agg_prob = 0.6 * max(probs) + 0.4 * (sum(probs) / len(probs))
        spans: list[str] = []
        seen_spans: set[str] = set()
        breakdown: dict[str, float] = {}
        for r in active:
            breakdown[r.backend] = r.ai_prob
            for span in r.flagged_spans:
                if span not in seen_spans:
                    seen_spans.add(span)
                    spans.append(span)
        worst = max(active, key=lambda item: item.ai_prob)
        return DetectorResult(
            ai_prob=round(agg_prob, 4),
            backend=self.name,
            label=worst.label,
            flagged_spans=spans,
            breakdown=breakdown,
        )

    async def close(self) -> None:
        await asyncio.gather(*(d.close() for d in self._detectors), return_exceptions=True)


def _build_single_detector(
    mode: str,
    *,
    detector_url: str,
    detector_api_key: str,
    detector_model: str,
    detector_timeout: float,
) -> DetectorBackend:
    if mode in ("", "none", "off"):
        return NullDetector()
    if mode == "http":
        if not detector_url.strip():
            raise ValueError("Для DETECTOR_BACKEND=http необходимо указать DETECTOR_URL.")
        return HttpDetector(
            url=detector_url.strip(),
            api_key=detector_api_key.strip(),
            timeout=detector_timeout,
        )
    if mode == "modernbert-onnx":
        return ModernBertOnnxDetector(
            model_id=detector_model.strip() or "toiletsandpaper/russian-ai-text-detector-modernbert",
            onnx_filename="model_int8.onnx",
        )
    if mode == "bert-onnx":
        det = ModernBertOnnxDetector(
            model_id=detector_model.strip() or "toiletsandpaper/russian-ai-text-detector-bert",
            onnx_filename="model.onnx",
        )
        det.name = "bert-onnx"
        return det
    if mode == "frida-onnx":
        det = ModernBertOnnxDetector(
            model_id=detector_model.strip() or "toiletsandpaper/russian-ai-text-detector-mini-frida",
            onnx_filename="model_int8.onnx",
        )
        det.name = "frida-onnx"
        return det
    if mode == "local-hf":
        if not detector_model.strip():
            raise ValueError("Для DETECTOR_BACKEND=local-hf необходимо указать DETECTOR_MODEL.")
        return LocalHFDetector(model_name=detector_model.strip())
    if mode == "gigacheck":
        return GigaCheckLocalDetector(
            model_name=detector_model.strip() or "iitolstykh/GigaCheck-Detector-Multi"
        )
    raise ValueError(
        f"Неизвестный DETECTOR_BACKEND={mode!r}. "
        "Допустимы: none, modernbert-onnx, bert-onnx, frida-onnx, gigacheck, local-hf, http (можно через запятую)."
    )


def build_detector(
    backend: str,
    *,
    detector_url: str = "",
    detector_api_key: str = "",
    detector_model: str = "",
    detector_timeout: float = 30.0,
) -> DetectorBackend:
    """Фабрика одиночного детектора или ансамбля (через запятую, например `modernbert-onnx,gigacheck`)."""
    modes = [item.strip().lower() for item in backend.split(",") if item.strip()]
    active_modes = [m for m in modes if m not in ("none", "off")]
    if not active_modes:
        return NullDetector()
    if len(active_modes) == 1:
        return _build_single_detector(
            active_modes[0],
            detector_url=detector_url,
            detector_api_key=detector_api_key,
            detector_model=detector_model,
            detector_timeout=detector_timeout,
        )
    return EnsembleDetector(
        [
            _build_single_detector(
                mode,
                detector_url=detector_url,
                detector_api_key=detector_api_key,
                # В режиме ансамбля каждый локальный детектор берёт свою дефолтную модель,
                # чтобы один флаг --detector-model не сломал второй бэкенд
                detector_model="",
                detector_timeout=detector_timeout,
            )
            for mode in active_modes
        ]
    )


@dataclass(frozen=True)
class CandidateEvaluation:
    """Сводная оценка кандидата с приоритетом точности фактов."""

    text: str
    fact_audit: FactAudit
    style_audit: StylometryAudit
    detector: DetectorResult | None
    composite_score: float  # 0.0 .. 100.0
    passed: bool

    def build_feedback(
        self,
        *,
        min_burstiness_cv: float,
        target_ai_prob: float,
        min_similarity: float = 0.78,
    ) -> str:
        items: list[str] = []
        items.extend(self.fact_audit.to_feedback_lines(min_similarity=min_similarity))
        items.extend(self.style_audit.to_feedback_lines(min_burstiness_cv=min_burstiness_cv))
        if self.detector is not None and self.detector.ai_prob > target_ai_prob:
            detail = (
                f" ({', '.join(f'{k}={v:.0%}' for k, v in self.detector.breakdown.items())})"
                if self.detector.breakdown
                else ""
            )
            items.append(
                f"Детектор ({self.detector.backend}) дал вероятность ИИ "
                f"{self.detector.ai_prob:.0%}{detail} (цель <= {target_ai_prob:.0%}). "
                "Пересобери синтаксическую структуру, порядок тезисов и глагольную сетку."
            )
            if self.detector.flagged_spans:
                preview = "; ".join(f"«{span}»" for span in self.detector.flagged_spans[:3])
                items.append("Наиболее подозрительные фрагменты: " + preview)
        return "\n".join(f"- {line}" for line in items)

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "composite_score": self.composite_score,
            "passed": self.passed,
            "fact_score": self.fact_audit.score,
            "style_score": self.style_audit.score,
            "semantic_similarity": self.fact_audit.semantic_similarity,
            "burstiness_cv": self.style_audit.burstiness_cv,
            "short_sentence_ratio": self.style_audit.short_sentence_ratio,
            "em_dash_per_100w": self.style_audit.em_dash_per_100w,
            "mattr": self.style_audit.mattr,
            "verbal_noun_ratio": self.style_audit.verbal_noun_ratio,
            "max_flat_run": self.style_audit.max_flat_run,
            "cliche_hits": list(self.style_audit.cliche_hits),
            "repeated_openers": list(self.style_audit.repeated_openers),
            "missing_numbers": list(self.fact_audit.missing_numbers),
            "sign_flips": list(self.fact_audit.sign_flips),
            "new_numbers": list(self.fact_audit.new_numbers),
            "missing_citations": list(self.fact_audit.missing_citations),
            "missing_acronyms": list(self.fact_audit.missing_acronyms),
            "missing_entities": list(self.fact_audit.missing_entities),
            "missing_markers": list(self.fact_audit.missing_markers),
            "homoglyphs": list(self.fact_audit.homoglyphs),
            "detector": asdict(self.detector) if self.detector is not None else None,
        }


def compute_composite_score(
    fact_audit: FactAudit,
    style_audit: StylometryAudit,
    detector: DetectorResult | None,
) -> float:
    """Композитный скор 0..100 с доминированием сохранности фактов."""
    fact_100 = fact_audit.score * 100.0
    if detector is not None:
        evade_100 = (1.0 - detector.ai_prob) * 100.0
        raw = 0.45 * fact_100 + 0.35 * evade_100 + 0.20 * style_audit.score
    else:
        raw = 0.65 * fact_100 + 0.35 * style_audit.score
    # Дополнительный жёсткий штраф за потерю/выдумку чисел и переворот знака
    if fact_audit.has_hard_fact_gaps:
        raw -= 25.0
    return round(max(0.0, min(100.0, raw)), 2)


async def evaluate_candidate(
    source_chunk: str,
    candidate_text: str,
    *,
    detector: DetectorBackend,
    min_burstiness_cv: float,
    target_ai_prob: float,
    semantic_scorer: SemanticScorer | None = None,
    min_similarity: float = 0.78,
    target_fact_score: float = 0.99,
) -> CandidateEvaluation:
    """Полная оценка кандидата: факты (+ опц. embeddings) + стилометрия + (опц.) детектор."""
    similarity: float | None = None
    if semantic_scorer is not None:
        similarity = await semantic_scorer.similarity(source_chunk, candidate_text)

    fact_audit = audit_facts(
        source_chunk,
        candidate_text,
        semantic_similarity=similarity,
        min_similarity=min_similarity,
    )
    style_audit = score_stylometry(candidate_text)
    detector_result = await detector.score(candidate_text)
    composite = compute_composite_score(fact_audit, style_audit, detector_result)
    detector_ok = detector_result is None or detector_result.ai_prob <= target_ai_prob
    sim_ok = similarity is None or similarity >= min_similarity
    passed = (
        fact_audit.score >= target_fact_score
        and not fact_audit.has_critical_gaps
        and sim_ok
        and style_audit.passes(min_burstiness_cv=min_burstiness_cv)
        and detector_ok
    )
    return CandidateEvaluation(
        text=candidate_text,
        fact_audit=fact_audit,
        style_audit=style_audit,
        detector=detector_result,
        composite_score=composite,
        passed=passed,
    )
