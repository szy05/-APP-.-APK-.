#!/usr/bin/env python3
"""Fail closed unless every registered training source has reviewed provenance."""

import argparse
import csv
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse


REQUIRED_COLUMNS = {
    "source_id",
    "source_url",
    "dataset_name",
    "modality",
    "license_id",
    "license_url",
    "training_permission",
    "terms_reviewed",
    "robots_compliant",
    "personal_data_review",
    "approval_status",
    "reviewer",
    "reviewed_at",
    "accessed_at",
    "local_path",
    "content_sha256",
}
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
ALLOWED_MODALITIES = {"text", "image", "audio", "video", "multimodal"}


def valid_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def valid_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def validate_row(row: dict[str, str], line_number: int) -> list[str]:
    errors = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(f"line {line_number}: {message}")

    require(bool(row["source_id"].strip()), "source_id is required")
    require(bool(row["dataset_name"].strip()), "dataset_name is required")
    require(row["modality"].strip().lower() in ALLOWED_MODALITIES,
            "modality must be text, image, audio, video, or multimodal")
    require(valid_http_url(row["source_url"].strip()),
            "source_url must be an http(s) URL")
    require(bool(row["license_id"].strip()), "license_id is required")
    require(valid_http_url(row["license_url"].strip()),
            "license_url must point to an http(s) license or terms page")
    require(row["training_permission"].strip().lower() == "granted",
            "training_permission must be granted")
    require(row["terms_reviewed"].strip().lower() == "yes",
            "terms_reviewed must be yes")
    require(row["robots_compliant"].strip().lower() in {"yes", "not_applicable"},
            "robots_compliant must be yes or not_applicable")
    require(row["personal_data_review"].strip().lower() in {"passed", "not_applicable"},
            "personal_data_review must be passed or not_applicable")
    require(row["approval_status"].strip().lower() == "approved",
            "approval_status must be approved")
    require(bool(row["reviewer"].strip()), "reviewer is required")
    require(valid_date(row["reviewed_at"].strip()),
            "reviewed_at must use YYYY-MM-DD")
    require(valid_date(row["accessed_at"].strip()),
            "accessed_at must use YYYY-MM-DD")
    require(bool(row["local_path"].strip()), "local_path is required")
    require(bool(SHA256_PATTERN.fullmatch(row["content_sha256"].strip())),
            "content_sha256 must be a 64-character SHA-256 hex digest")
    return errors


def validate_registry(path: Path) -> list[str]:
    if not path.is_file():
        return [f"registry file does not exist: {path}"]

    with path.open(newline="", encoding="utf-8-sig") as source_file:
        reader = csv.DictReader(source_file)
        if reader.fieldnames is None:
            return ["registry is empty or has no CSV header"]

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            return ["missing required columns: " + ", ".join(sorted(missing_columns))]

        errors = []
        seen_ids = set()
        row_count = 0
        for line_number, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue
            row_count += 1
            source_id = (row.get("source_id") or "").strip()
            if source_id and source_id in seen_ids:
                errors.append(f"line {line_number}: duplicate source_id {source_id!r}")
            seen_ids.add(source_id)
            errors.extend(validate_row(row, line_number))

        if row_count == 0:
            errors.append("no approved data sources are registered")
        return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate that registered datasets are cleared for model training."
    )
    parser.add_argument(
        "registry",
        nargs="?",
        type=Path,
        default=Path("data/sources.csv"),
        help="CSV registry path (default: data/sources.csv)",
    )
    args = parser.parse_args()

    errors = validate_registry(args.registry)
    if errors:
        print("Training data gate: BLOCKED", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print("Training data gate: passed (all registered sources reviewed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
