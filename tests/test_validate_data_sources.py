import csv
import tempfile
import unittest
from pathlib import Path

from tools.validate_data_sources import REQUIRED_COLUMNS, validate_registry


VALID_ROW = {
    "source_id": "sample-dataset",
    "source_url": "https://example.org/dataset",
    "dataset_name": "Sample dataset",
    "modality": "text",
    "license_id": "Example-Training-License-1.0",
    "license_url": "https://example.org/license",
    "training_permission": "granted",
    "terms_reviewed": "yes",
    "robots_compliant": "yes",
    "personal_data_review": "passed",
    "approval_status": "approved",
    "reviewer": "reviewer",
    "reviewed_at": "2026-12-21",
    "accessed_at": "2026-12-21",
    "local_path": "datasets/sample",
    "content_sha256": "a" * 64,
    "notes": "Test fixture only; not a real approved source.",
}


class ValidateDataSourcesTests(unittest.TestCase):
    def write_registry(self, row):
        temporary = tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", delete=False
        )
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        with temporary:
            writer = csv.DictWriter(
                temporary,
                fieldnames=sorted(REQUIRED_COLUMNS | {"notes"}),
            )
            writer.writeheader()
            writer.writerow(row)
        return Path(temporary.name)

    def test_accepts_fully_reviewed_source(self):
        errors = validate_registry(self.write_registry(VALID_ROW))
        self.assertEqual(errors, [])

    def test_blocks_unclear_training_permission(self):
        row = dict(VALID_ROW, training_permission="unclear")
        errors = validate_registry(self.write_registry(row))
        self.assertTrue(any("training_permission must be granted" in error
                            for error in errors))

    def test_blocks_missing_license_url(self):
        row = dict(VALID_ROW, license_url="")
        errors = validate_registry(self.write_registry(row))
        self.assertTrue(any("license_url must point" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
