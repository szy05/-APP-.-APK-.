#!/usr/bin/env python3
"""Discover Hugging Face dataset candidates without downloading dataset files."""

import argparse
import json
import sys
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://huggingface.co/api/datasets"
HUB_URL = "https://huggingface.co/datasets/"
USER_AGENT = "mobile-training-data-discovery/1.0"


def candidate_from_metadata(item: dict) -> dict:
    card_data = item.get("cardData")
    if not isinstance(card_data, dict):
        card_data = {}

    license_value = card_data.get("license")
    if isinstance(license_value, list):
        license_value = ", ".join(str(value) for value in license_value)
    if not isinstance(license_value, str):
        license_value = None

    tags = item.get("tags", [])
    if not isinstance(tags, list):
        tags = []

    dataset_id = item.get("id")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("Hub result is missing a dataset id")

    return {
        "dataset_id": dataset_id,
        "dataset_url": HUB_URL + dataset_id,
        "license_id_from_card": license_value,
        "tags": tags,
        "downloads": item.get("downloads"),
        "likes": item.get("likes"),
        "manual_review_required": True,
        "approval_status": "candidate_only",
        "training_permission": "unverified",
        "warning": (
            "Hub metadata is not legal clearance. Review the dataset card, "
            "license, upstream source terms, privacy, and collection method."
        ),
    }


def discover(query: str, limit: int = 20, timeout: int = 20) -> dict:
    if not query.strip():
        raise ValueError("search query must not be empty")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")

    url = f"{API_URL}?{urlencode({'search': query, 'limit': limit, 'full': 'true'})}"
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Hugging Face API returned an unexpected response")

    candidates = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        candidates.append(candidate_from_metadata(item))

    return {
        "query": query,
        "searched_at": datetime.now(timezone.utc).isoformat(),
        "source_catalog": "Hugging Face Hub public dataset API",
        "dataset_files_downloaded": False,
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Search Hugging Face's public dataset catalog. "
            "This does not download data or approve sources for training."
        )
    )
    parser.add_argument("query", help="dataset search query")
    parser.add_argument("--limit", type=int, default=20, help="max results (1-100)")
    parser.add_argument("--timeout", type=int, default=20, help="HTTP timeout seconds")
    parser.add_argument("--output", help="write JSON results to this path")
    args = parser.parse_args()

    try:
        result = discover(args.query, args.limit, args.timeout)
        rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with open(args.output, "w", encoding="utf-8") as output_file:
                output_file.write(rendered)
        else:
            print(rendered, end="")
    except (HTTPError, URLError, TimeoutError, ValueError, OSError) as error:
        print(f"Dataset discovery failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
