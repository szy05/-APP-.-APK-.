import unittest
from unittest.mock import patch

from tools.discover_hf_datasets import candidate_from_metadata, discover


class DiscoverHfDatasetsTests(unittest.TestCase):
    def test_candidate_remains_unapproved_even_with_license_metadata(self):
        candidate = candidate_from_metadata({
            "id": "owner/example",
            "cardData": {"license": "cc-by-4.0"},
            "tags": ["task_categories:text-generation"],
            "downloads": 12,
            "likes": 3,
        })

        self.assertEqual(candidate["license_id_from_card"], "cc-by-4.0")
        self.assertEqual(candidate["approval_status"], "candidate_only")
        self.assertEqual(candidate["training_permission"], "unverified")
        self.assertTrue(candidate["manual_review_required"])

    def test_candidate_without_license_is_marked_unknown(self):
        candidate = candidate_from_metadata({"id": "owner/no-license"})
        self.assertIsNone(candidate["license_id_from_card"])
        self.assertEqual(candidate["training_permission"], "unverified")

    def test_rejects_empty_query_and_out_of_range_limit(self):
        with self.assertRaises(ValueError):
            discover(" ")
        with self.assertRaises(ValueError):
            discover("text", limit=101)

    def test_discovery_does_not_fetch_any_dataset_files(self):
        response = unittest.mock.MagicMock()
        response.read.return_value = (
            b'[{"id":"owner/example","cardData":{"license":"apache-2.0"}}]'
        )
        response.__enter__.return_value = response
        with patch("tools.discover_hf_datasets.urlopen", return_value=response):
            result = discover("licensed text", limit=1)

        self.assertFalse(result["dataset_files_downloaded"])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(
            result["candidates"][0]["approval_status"],
            "candidate_only",
        )


if __name__ == "__main__":
    unittest.main()
