"""Generate a reproducible, hash-unique corpus for live ingestion benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from docx import Document
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
PDF_SEEDS = (
    ROOT / "demo_data" / "api_gateway_operations.pdf",
    ROOT / "demo_data" / "customer_onboarding_sop.pdf",
    ROOT / "demo_data" / "database_backup_standard.pdf",
    ROOT / "demo_data" / "privacy_request_sop.pdf",
    ROOT / "demo_data" / "quality_release_checklist.pdf",
)


def _content(run_id: str, index: int, paragraphs: int) -> list[str]:
    marker = f"RESUME-QUANT-{run_id}-{index:03d}"
    return [
        (
            f"{marker} 段落 {number:03d}。文档上传后依次经过 MinIO 持久化、RabbitMQ "
            "解析任务、结构化切分、向量生成与 Milvus 入库；该标记只用于测试追踪。"
        )
        for number in range(1, paragraphs + 1)
    ]


def _write_text(path: Path, lines: list[str], *, markdown: bool) -> None:
    heading = f"# {path.stem}\n\n" if markdown else f"{path.stem}\n\n"
    path.write_text(heading + "\n\n".join(lines) + "\n", encoding="utf-8")


def _write_docx(path: Path, lines: list[str]) -> None:
    document = Document()
    document.add_heading(path.stem, level=1)
    for line in lines:
        document.add_paragraph(line)
    document.core_properties.subject = "resume quant ingestion benchmark"
    document.save(path)


def _write_pdf_variant(path: Path, seed: Path, *, run_id: str, index: int) -> None:
    reader = PdfReader(seed)
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    metadata = {str(key): str(value) for key, value in (reader.metadata or {}).items() if value is not None}
    metadata.update(
        {
            "/Title": path.stem,
            "/Subject": "resume quant ingestion benchmark",
            "/BenchmarkRun": run_id,
            "/BenchmarkIndex": str(index),
        }
    )
    writer.add_metadata(metadata)
    with path.open("wb") as handle:
        writer.write(handle)


def generate(output_dir: Path, *, run_id: str, count_per_format: int) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    extensions = ("txt", "md", "docx", "pdf")
    for format_index, extension in enumerate(extensions):
        for item_index in range(count_per_format):
            global_index = format_index * count_per_format + item_index
            path = output_dir / f"benchmark-{run_id}-{global_index:03d}.{extension}"
            paragraphs = 4 + (item_index * 4)
            lines = _content(run_id, global_index, paragraphs)
            source: str | None = None
            if extension == "txt":
                _write_text(path, lines, markdown=False)
            elif extension == "md":
                _write_text(path, lines, markdown=True)
            elif extension == "docx":
                _write_docx(path, lines)
            else:
                seed = PDF_SEEDS[item_index % len(PDF_SEEDS)]
                if not seed.is_file():
                    raise FileNotFoundError(seed)
                _write_pdf_variant(path, seed, run_id=run_id, index=global_index)
                source = str(seed.relative_to(ROOT))

            payload = path.read_bytes()
            records.append(
                {
                    "path": str(path.resolve()),
                    "format": extension,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "paragraphs_requested": paragraphs if extension != "pdf" else None,
                    "source": source,
                }
            )

    hashes = [str(record["sha256"]) for record in records]
    return {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "count_per_format": count_per_format,
        "documents": len(records),
        "all_hashes_unique": len(hashes) == len(set(hashes)),
        "records": records,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count-per-format", type=int, default=5)
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.count_per_format < 1:
        raise ValueError("--count-per-format must be positive")
    manifest = generate(
        args.output_dir.resolve(),
        run_id=args.run_id,
        count_per_format=args.count_per_format,
    )
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("run_id", "documents", "all_hashes_unique")}, indent=2))
    return 0 if manifest["all_hashes_unique"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
