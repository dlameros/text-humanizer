"""Конфигурация пайплайна гуманизации текстов.

Параметры загружаются из файла `.env` (если он есть) и/или переменных окружения.
Явные переменные окружения имеют приоритет над значениями из `.env`.
Если переменные не заданы, используются значения по умолчанию ниже.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Загружаем .env рядом с config.py и из текущей рабочей директории (без перезаписи окружения)
_MODULE_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _MODULE_ENV_PATH.exists():
    load_dotenv(dotenv_path=_MODULE_ENV_PATH, override=False)
load_dotenv(override=False)

# Заглушки для быстрого старта — можно поменять прямо здесь или через .env
DEFAULT_API_KEY = "YOUR_API_KEY_HERE"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
# Примеры для других OpenAI-совместимых провайдеров:
#   OpenRouter: https://openrouter.ai/api/v1
#   DeepSeek:   https://api.deepseek.com/v1
#   Groq:       https://api.groq.com/openai/v1
#   Ollama:     http://localhost:11434/v1
DEFAULT_MODEL_NAME = "gpt-4o-mini"


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Переменная окружения {name} должна быть целым числом, получено: {raw!r}"
        ) from exc


def _env_optional_int(name: str, default: int | None) -> int | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Переменная окружения {name} должна быть целым числом, получено: {raw!r}"
        ) from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip().replace(",", "."))
    except ValueError as exc:
        raise ValueError(
            f"Переменная окружения {name} должна быть числом, получено: {raw!r}"
        ) from exc


@dataclass(frozen=True)
class Settings:
    """Иммутабельный набор параметров для API, генерации, чанкинга и ретраев."""

    # Подключение к OpenAI-совместимому API
    api_key: str
    base_url: str
    model_name: str

    # Основные параметры генерации (применяются к Агенту 2 — Стилисту)
    temperature: float = 0.88
    frequency_penalty: float = 0.4
    presence_penalty: float = 0.3

    # Более строгие параметры для Агента 1 (Деконструктора) и Агента 3 (Фактчекера),
    # чтобы снизить риск потери цифр, терминов и галлюцинаций
    deconstructor_temperature: float = 0.2
    deconstructor_frequency_penalty: float = 0.0
    deconstructor_presence_penalty: float = 0.0

    factchecker_temperature: float = 0.4
    factchecker_frequency_penalty: float = 0.2
    factchecker_presence_penalty: float = 0.1

    # Ограничение на число одновременных HTTP-запросов (семафор для контроля RPM)
    max_concurrent_requests: int = 3

    # Настройки нарезки текста и скользящего окна контекста
    chunk_size: int = 1500
    overlap_sentences: int = 2

    # Параметры v2-цикла Writer <-> Critic и Best-of-K отбора (по мотивам StealthRL / open-humanizer)
    candidate_count: int = 1
    max_refine_rounds: int = 2
    min_burstiness_cv: float = 0.45
    target_ai_prob: float = 0.25

    # Опциональный внешний/локальный нейросетевой детектор (можно через запятую для ансамбля):
    # none | modernbert-onnx | bert-onnx | frida-onnx | gigacheck | local-hf | http
    detector_backend: str = "none"
    detector_url: str = ""
    detector_api_key: str = ""
    detector_model: str = ""
    detector_timeout: float = 30.0
    save_report: bool = True
    # Эмпирически подтверждённая настройка v4: при активном нейросетевом детекторе и чистых
    # фактах пропускать сглаживающий low-temp проход Агента 3 (он задирает ai_prob на RuModernBERT!)
    skip_factchecker_when_clean: bool = True

    # v3: кросс-модельная маршрутизация, base-model completion и клонирование голоса автора
    # Позволяет гнать Деконструктор/Фактчекер на дешёвой chat-модели, а Стилиста — на другом
    # семействе моделей или на невыровненной base-модели (/v1/completions)
    stylist_model: str = ""
    stylist_base_url: str = ""
    stylist_api_key: str = ""
    stylist_api_mode: str = "chat"  # chat | completion
    factchecker_model: str = ""
    style_samples_path: str = ""

    # v3: опциональная проверка семантической близости через OpenAI-совместимый /embeddings
    embedding_model: str = ""
    min_similarity: float = 0.78

    # Настройки сети, лимитов токенов и повторов при 429 / 5xx
    max_tokens: int | None = None
    request_timeout: float = 120.0
    max_retries: int = 5
    retry_min_wait: float = 2.0
    retry_max_wait: float = 60.0

    def validate(self, *, require_api_key: bool = True) -> None:
        """Проверяет корректность значений конфигурации до запуска пайплайна."""
        if require_api_key:
            placeholder_values = {
                "",
                DEFAULT_API_KEY,
                "sk-...",
                "your-api-key",
            }
            if self.api_key.strip() in placeholder_values:
                raise ValueError(
                    "Не задан API_KEY. Укажите реальный ключ в файле .env, "
                    "в переменной окружения API_KEY или в config.py (DEFAULT_API_KEY)."
                )

        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"BASE_URL должен начинаться с http:// или https://, получено: {self.base_url!r}"
            )
        if not self.model_name.strip():
            raise ValueError("MODEL_NAME не может быть пустым.")

        for label, temp in (
            ("TEMPERATURE", self.temperature),
            ("DECONSTRUCTOR_TEMPERATURE", self.deconstructor_temperature),
            ("FACTCHECKER_TEMPERATURE", self.factchecker_temperature),
        ):
            if not 0.0 <= temp <= 2.0:
                raise ValueError(f"{label} должен быть в диапазоне [0.0, 2.0], получено: {temp}")

        for label, penalty in (
            ("FREQUENCY_PENALTY", self.frequency_penalty),
            ("PRESENCE_PENALTY", self.presence_penalty),
            ("DECONSTRUCTOR_FREQUENCY_PENALTY", self.deconstructor_frequency_penalty),
            ("DECONSTRUCTOR_PRESENCE_PENALTY", self.deconstructor_presence_penalty),
            ("FACTCHECKER_FREQUENCY_PENALTY", self.factchecker_frequency_penalty),
            ("FACTCHECKER_PRESENCE_PENALTY", self.factchecker_presence_penalty),
        ):
            if not -2.0 <= penalty <= 2.0:
                raise ValueError(
                    f"{label} должен быть в диапазоне [-2.0, 2.0], получено: {penalty}"
                )

        if self.max_concurrent_requests < 1:
            raise ValueError(
                f"MAX_CONCURRENT_REQUESTS должен быть >= 1, получено: {self.max_concurrent_requests}"
            )
        if self.chunk_size < 100:
            raise ValueError(f"CHUNK_SIZE должен быть >= 100 символов, получено: {self.chunk_size}")
        if self.overlap_sentences < 0:
            raise ValueError(
                f"OVERLAP_SENTENCES должен быть >= 0, получено: {self.overlap_sentences}"
            )
        if self.candidate_count < 1:
            raise ValueError(
                f"CANDIDATE_COUNT должен быть >= 1, получено: {self.candidate_count}"
            )
        if self.max_refine_rounds < 0:
            raise ValueError(
                f"MAX_REFINE_ROUNDS должен быть >= 0, получено: {self.max_refine_rounds}"
            )
        if not 0.0 <= self.min_burstiness_cv <= 2.0:
            raise ValueError(
                f"MIN_BURSTINESS_CV должен быть в диапазоне [0.0, 2.0], получено: {self.min_burstiness_cv}"
            )
        if not 0.0 <= self.target_ai_prob <= 1.0:
            raise ValueError(
                f"TARGET_AI_PROB должен быть в диапазоне [0.0, 1.0], получено: {self.target_ai_prob}"
            )
        allowed_detectors = {"none", "off", "", "modernbert-onnx", "bert-onnx", "frida-onnx", "http", "local-hf", "gigacheck"}
        for token in self.detector_backend.split(","):
            if token.strip().lower() not in allowed_detectors:
                raise ValueError(
                    f"Неизвестный DETECTOR_BACKEND={token.strip()!r}. "
                    "Допустимы: none, modernbert-onnx, bert-onnx, frida-onnx, gigacheck, local-hf, http (можно через запятую)."
                )
        if self.stylist_api_mode.strip().lower() not in {"chat", "completion"}:
            raise ValueError(
                f"STYLIST_API_MODE должен быть 'chat' или 'completion', получено: {self.stylist_api_mode!r}"
            )
        if self.stylist_base_url and not self.stylist_base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"STYLIST_BASE_URL должен начинаться с http:// или https://, получено: {self.stylist_base_url!r}"
            )
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ValueError(
                f"MIN_SIMILARITY должен быть в диапазоне [0.0, 1.0], получено: {self.min_similarity}"
            )
        if self.detector_timeout <= 0:
            raise ValueError(
                f"DETECTOR_TIMEOUT должен быть > 0, получено: {self.detector_timeout}"
            )
        if self.max_tokens is not None and self.max_tokens < 64:
            raise ValueError(f"MAX_TOKENS должен быть >= 64, получено: {self.max_tokens}")
        if self.request_timeout <= 0:
            raise ValueError(f"REQUEST_TIMEOUT должен быть > 0, получено: {self.request_timeout}")
        if self.max_retries < 1:
            raise ValueError(f"MAX_RETRIES должен быть >= 1, получено: {self.max_retries}")
        if self.retry_min_wait < 0 or self.retry_max_wait < self.retry_min_wait:
            raise ValueError(
                "Некорректные границы ожидания ретраев: "
                f"min={self.retry_min_wait}, max={self.retry_max_wait}"
            )


def load_settings() -> Settings:
    """Создаёт экземпляр Settings из переменных окружения и файла `.env`."""
    api_key = os.getenv("API_KEY")
    if not api_key or not api_key.strip():
        api_key = os.getenv("OPENAI_API_KEY") or DEFAULT_API_KEY
    api_key = api_key.strip()

    return Settings(
        api_key=api_key,
        base_url=_env_str("BASE_URL", DEFAULT_BASE_URL),
        model_name=_env_str("MODEL_NAME", DEFAULT_MODEL_NAME),
        temperature=_env_float("TEMPERATURE", 0.88),
        frequency_penalty=_env_float("FREQUENCY_PENALTY", 0.4),
        presence_penalty=_env_float("PRESENCE_PENALTY", 0.3),
        deconstructor_temperature=_env_float("DECONSTRUCTOR_TEMPERATURE", 0.2),
        deconstructor_frequency_penalty=_env_float("DECONSTRUCTOR_FREQUENCY_PENALTY", 0.0),
        deconstructor_presence_penalty=_env_float("DECONSTRUCTOR_PRESENCE_PENALTY", 0.0),
        factchecker_temperature=_env_float("FACTCHECKER_TEMPERATURE", 0.4),
        factchecker_frequency_penalty=_env_float("FACTCHECKER_FREQUENCY_PENALTY", 0.2),
        factchecker_presence_penalty=_env_float("FACTCHECKER_PRESENCE_PENALTY", 0.1),
        max_concurrent_requests=_env_int("MAX_CONCURRENT_REQUESTS", 3),
        chunk_size=_env_int("CHUNK_SIZE", 1500),
        overlap_sentences=_env_int("OVERLAP_SENTENCES", 2),
        candidate_count=_env_int("CANDIDATE_COUNT", 1),
        max_refine_rounds=_env_int("MAX_REFINE_ROUNDS", 2),
        min_burstiness_cv=_env_float("MIN_BURSTINESS_CV", 0.45),
        target_ai_prob=_env_float("TARGET_AI_PROB", 0.25),
        detector_backend=_env_str("DETECTOR_BACKEND", "none"),
        detector_url=_env_str("DETECTOR_URL", ""),
        detector_api_key=_env_str("DETECTOR_API_KEY", ""),
        detector_model=_env_str("DETECTOR_MODEL", ""),
        detector_timeout=_env_float("DETECTOR_TIMEOUT", 30.0),
        save_report=os.getenv("SAVE_REPORT", "1").strip().lower() not in ("0", "false", "no"),
        skip_factchecker_when_clean=os.getenv("SKIP_FACTCHECKER_WHEN_CLEAN", "1").strip().lower()
        not in ("0", "false", "no"),
        stylist_model=_env_str("STYLIST_MODEL", ""),
        stylist_base_url=_env_str("STYLIST_BASE_URL", ""),
        stylist_api_key=_env_str("STYLIST_API_KEY", ""),
        stylist_api_mode=_env_str("STYLIST_API_MODE", "chat").lower(),
        factchecker_model=_env_str("FACTCHECKER_MODEL", ""),
        style_samples_path=_env_str("STYLE_SAMPLES_PATH", ""),
        embedding_model=_env_str("EMBEDDING_MODEL", ""),
        min_similarity=_env_float("MIN_SIMILARITY", 0.78),
        max_tokens=_env_optional_int("MAX_TOKENS", None),
        request_timeout=_env_float("REQUEST_TIMEOUT", 120.0),
        max_retries=_env_int("MAX_RETRIES", 5),
        retry_min_wait=_env_float("RETRY_MIN_WAIT", 2.0),
        retry_max_wait=_env_float("RETRY_MAX_WAIT", 60.0),
    )


# Удобные константы верхнего уровня для быстрого импорта и проверки настроек
settings = load_settings()
API_KEY = settings.api_key
BASE_URL = settings.base_url
MODEL_NAME = settings.model_name
CHUNK_SIZE = settings.chunk_size
OVERLAP_SENTENCES = settings.overlap_sentences
