"""Точка входа CLI для пайплайна глубокой гуманизации текстов.

Примеры запуска:
  python main.py input.txt
  python main.py book.docx -o book_humanized.docx --concurrency 3
  python main.py article.txt --dry-run
  python main.py article.txt --reset -v
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from dataclasses import replace
from pathlib import Path

from openai import APIStatusError, AuthenticationError, OpenAIError
from tqdm import tqdm

from config import Settings, load_settings
from pipeline import (
    CheckpointError,
    CheckpointStore,
    HumanizationPipeline,
    assemble_output,
    build_audit_report,
    chunk_text,
    load_document,
    save_audit_report,
    save_document,
)


class _TqdmLoggingHandler(logging.Handler):
    """Выводит логи через tqdm.write, чтобы не ломать отрисовку прогресс-бара."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handler = _TqdmLoggingHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
    root = logging.getLogger("text_humanizer")
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False


def _configure_stdio_utf8() -> None:
    """Настраивает UTF-8 вывод в терминалах Windows, чтобы корректно отображать кириллицу."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Трёхэтапная гуманизация и переработка больших текстов (.txt / .docx) "
        "через OpenAI-совместимый API с сохранением прогресса.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Путь к исходному файлу (.txt или .docx).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Путь к выходному файлу (.txt или .docx). "
        "По умолчанию: <имя>_humanized<расширение> рядом с исходным.",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=Path,
        default=None,
        help="Путь к JSONL-файлу прогресса. "
        "По умолчанию: <output>.checkpoint.jsonl рядом с выходным файлом.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Переопределяет CHUNK_SIZE из config.py / .env (в символах).",
    )
    parser.add_argument(
        "--overlap-sentences",
        type=int,
        default=None,
        help="Переопределяет OVERLAP_SENTENCES (число предложений хвоста для стыка).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Переопределяет MAX_CONCURRENT_REQUESTS (семафор RPM).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Переопределяет TEMPERATURE для Агента 2 (Стилиста).",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=None,
        help="Число кандидатов Best-of-K на первом раунде стилиста (по умолчанию 1).",
    )
    parser.add_argument(
        "--refine-rounds",
        type=int,
        default=None,
        help="Максимум итераций доводки Writer <-> Critic (по умолчанию 2; 0 — отключить).",
    )
    parser.add_argument(
        "--min-burstiness",
        type=float,
        default=None,
        help="Целевой коэффициент вариации длины предложений CV (по умолчанию 0.45).",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default=None,
        help="Детектор или ансамбль через запятую: none | modernbert-onnx | bert-onnx | frida-onnx | gigacheck | local-hf | http.",
    )
    parser.add_argument(
        "--detector-url",
        type=str,
        default=None,
        help="URL HTTP-детектора при --detector http.",
    )
    parser.add_argument(
        "--detector-model",
        type=str,
        default=None,
        help="Имя модели HF/ONNX при --detector modernbert-onnx, local-hf или gigacheck.",
    )
    parser.add_argument(
        "--target-ai-prob",
        type=float,
        default=None,
        help="Целевой порог вероятности ИИ для детектора (по умолчанию 0.25).",
    )
    parser.add_argument(
        "--stylist-model",
        type=str,
        default=None,
        help="Отдельная модель для Агента 2 (кросс-модельная схема или base-модель).",
    )
    parser.add_argument(
        "--stylist-mode",
        choices=("chat", "completion"),
        default=None,
        help="Режим Агента 2: chat (по умолчанию) или completion (для невыровненных base-моделей).",
    )
    parser.add_argument(
        "--style-samples",
        type=Path,
        default=None,
        help="Файл .txt/.docx с 2–4 примерами вашего живого стиля (few-shot голос автора).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Модель `/embeddings` для контроля семантической близости (опционально).",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Минимальный порог косинусной близости при включённом --embedding-model (по умолчанию 0.78).",
    )
    parser.add_argument(
        "--force-factchecker",
        action="store_true",
        help="Всегда вызывать Агента 3 даже при активном детекторе и чистом аудите фактов.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Не сохранять JSON-отчёт аудита <output>.report.json.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Удалить существующий checkpoint и начать обработку заново.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Проверить чтение и нарезку текста на чанки без запросов к API.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Включить подробные DEBUG-логи.",
    )
    return parser


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    input_path = args.input.expanduser().resolve()
    if args.output is not None:
        output_path = args.output.expanduser().resolve()
    else:
        output_path = input_path.with_name(f"{input_path.stem}_humanized{input_path.suffix}")

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint.expanduser().resolve()
    else:
        checkpoint_path = Path(f"{output_path}.checkpoint.jsonl")

    return input_path, output_path, checkpoint_path


def _apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    updates: dict[str, int | float | str | bool] = {}
    if args.chunk_size is not None:
        updates["chunk_size"] = args.chunk_size
    if args.overlap_sentences is not None:
        updates["overlap_sentences"] = args.overlap_sentences
    if args.concurrency is not None:
        updates["max_concurrent_requests"] = args.concurrency
    if args.temperature is not None:
        updates["temperature"] = args.temperature
    if args.candidates is not None:
        updates["candidate_count"] = args.candidates
    if args.refine_rounds is not None:
        updates["max_refine_rounds"] = args.refine_rounds
    if args.min_burstiness is not None:
        updates["min_burstiness_cv"] = args.min_burstiness
    if args.detector is not None:
        updates["detector_backend"] = args.detector
    if args.detector_url is not None:
        updates["detector_url"] = args.detector_url
    if args.detector_model is not None:
        updates["detector_model"] = args.detector_model
    if args.target_ai_prob is not None:
        updates["target_ai_prob"] = args.target_ai_prob
    if args.stylist_model is not None:
        updates["stylist_model"] = args.stylist_model
    if args.stylist_mode is not None:
        updates["stylist_api_mode"] = args.stylist_mode
    if args.style_samples is not None:
        updates["style_samples_path"] = str(args.style_samples.expanduser().resolve())
    if args.embedding_model is not None:
        updates["embedding_model"] = args.embedding_model
    if args.min_similarity is not None:
        updates["min_similarity"] = args.min_similarity
    if args.force_factchecker:
        updates["skip_factchecker_when_clean"] = False
    if args.no_report:
        updates["save_report"] = False
    return replace(settings, **updates) if updates else settings


def _print_dry_run_summary(input_path: Path, chunks: list[str], settings: Settings) -> None:
    sizes = [len(c) for c in chunks]
    print(f"Файл: {input_path}")
    print(f"Всего чанков: {len(chunks)}")
    print(
        f"Параметры: CHUNK_SIZE={settings.chunk_size}, "
        f"OVERLAP_SENTENCES={settings.overlap_sentences}, "
        f"MAX_CONCURRENT_REQUESTS={settings.max_concurrent_requests}, "
        f"TEMPERATURE={settings.temperature}, "
        f"best-of-{settings.candidate_count}, refine<={settings.max_refine_rounds}, "
        f"detector={settings.detector_backend}, stylist_mode={settings.stylist_api_mode}"
    )
    if sizes:
        print(
            f"Размер чанков (символы): min={min(sizes)}, "
            f"avg={sum(sizes) // len(sizes)}, max={max(sizes)}"
        )
        print("\nПредпросмотр границ чанков:")
        for idx, chunk in enumerate(chunks, start=1):
            first_line = chunk.splitlines()[0][:80]
            last_line = chunk.splitlines()[-1][-80:]
            print(f"  [{idx:03d}] {len(chunk):4d} симв. | «{first_line}...» -> «...{last_line}»")


async def _run_async(args: argparse.Namespace) -> int:
    logger = logging.getLogger("text_humanizer")
    settings = _apply_cli_overrides(load_settings(), args)
    settings.validate(require_api_key=not args.dry_run)

    input_path, output_path, checkpoint_path = _resolve_paths(args)
    source_text = load_document(input_path)
    if not source_text:
        logger.warning("Исходный файл %s пуст — нечего обрабатывать.", input_path)
        return 0

    chunks = chunk_text(source_text, chunk_size=settings.chunk_size)
    if args.dry_run:
        _print_dry_run_summary(input_path, chunks, settings)
        return 0

    checkpoint = CheckpointStore(checkpoint_path)
    if args.reset:
        checkpoint.reset()
        logger.info("Checkpoint очищен: %s", checkpoint_path)

    logger.info(
        "Старт: %s (%d симв., %d чанк.) | модель=%s | concurrency=%d | "
        "best-of-%d | refine<=%d | detector=%s",
        input_path.name,
        len(source_text),
        len(chunks),
        settings.model_name,
        settings.max_concurrent_requests,
        settings.candidate_count,
        settings.max_refine_rounds,
        settings.detector_backend,
    )
    logger.info("Checkpoint: %s | Результат: %s", checkpoint_path, output_path)

    style_samples = ""
    if settings.style_samples_path:
        samples_path = Path(settings.style_samples_path).expanduser().resolve()
        style_samples = load_document(samples_path)
        logger.info("Загружены образцы стиля автора: %s (%d симв.).", samples_path.name, len(style_samples))

    pipeline = HumanizationPipeline(settings=settings, style_samples=style_samples)
    try:
        records = await pipeline.process_chunks(
            chunks=chunks,
            source_text=source_text,
            checkpoint=checkpoint,
        )
    except asyncio.CancelledError:
        logger.warning(
            "Выполнение прервано. Уже готовые чанки сохранены в %s — "
            "повторите команду, чтобы продолжить с места остановки.",
            checkpoint_path,
        )
        return 130
    except AuthenticationError as exc:
        logger.error("Ошибка авторизации API (проверьте API_KEY и BASE_URL): %s", exc)
        return 1
    except APIStatusError as exc:
        logger.error(
            "API вернул неустранимую ошибку (HTTP %s). "
            "Готовые чанки сохранены в %s — после устранения причины запустите снова. Детали: %s",
            exc.status_code,
            checkpoint_path,
            exc,
        )
        return 1
    except OpenAIError as exc:
        logger.error(
            "Ошибка соединения или квоты API. "
            "Готовые чанки сохранены в %s — запустите команду снова для продолжения. Детали: %s",
            checkpoint_path,
            exc,
        )
        return 1
    finally:
        await pipeline.close()

    final_text = assemble_output(records)
    save_document(final_text, output_path)
    report = build_audit_report(records, detector_backend=settings.detector_backend)
    logger.info(
        "Готово! Чанков=%d | fact=%.2f | style=%.1f | burstiness_cv=%.2f | "
        "штампов=%d | ср.раундов=%.2f | файл=%s",
        len(records),
        report["avg_fact_score"] or 0.0,
        report["avg_style_score"] or 0.0,
        report["avg_burstiness_cv"] or 0.0,
        report["total_residual_cliches"],
        report["avg_rounds_used"],
        output_path,
    )
    if report["avg_ai_prob"] is not None:
        logger.info(
            "Детектор (%s): avg_ai_prob=%.1f%%, max_ai_prob=%.1f%%",
            settings.detector_backend,
            report["avg_ai_prob"] * 100.0,
            (report["max_ai_prob"] or 0.0) * 100.0,
        )
    if report["flagged_chunks"]:
        logger.warning(
            "Чанков с остаточными замечаниями для беглой проверки вручную: %d из %d.",
            len(report["flagged_chunks"]),
            len(records),
        )
    if settings.save_report:
        report_path = Path(f"{output_path}.report.json")
        save_audit_report(report, report_path)
        logger.info("Отчёт аудита сохранён: %s", report_path)
    logger.info("Checkpoint оставлен для аудита/повторной сборки: %s", checkpoint_path)
    return 0


def main() -> None:
    _configure_stdio_utf8()
    parser = _build_arg_parser()
    args = parser.parse_args()
    _configure_logging(args.verbose)
    logger = logging.getLogger("text_humanizer")

    try:
        exit_code = asyncio.run(_run_async(args))
    except KeyboardInterrupt:
        logger.warning(
            "Остановлено пользователем (Ctrl+C). Завершённые чанки сохранены в checkpoint — "
            "повторите запуск той же команды, чтобы продолжить."
        )
        exit_code = 130
    except (ValueError, FileNotFoundError, UnicodeDecodeError, CheckpointError) as exc:
        logger.error("%s", exc)
        exit_code = 1
    except Exception as exc:
        logger.error("Непредвиденная ошибка: %s", exc, exc_info=args.verbose)
        exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
