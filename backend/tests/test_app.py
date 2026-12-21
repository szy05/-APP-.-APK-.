import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException


_test_data = tempfile.TemporaryDirectory(prefix="mobile-training-api-test-")
_original_data_dir = os.environ.get("MOBILE_TRAINING_DATA_DIR")
os.environ["MOBILE_TRAINING_DATA_DIR"] = _test_data.name
from backend.app import app, require_bearer_token  # noqa: E402

if _original_data_dir is None:
    os.environ.pop("MOBILE_TRAINING_DATA_DIR", None)
else:
    os.environ["MOBILE_TRAINING_DATA_DIR"] = _original_data_dir


class ApiContractTests(unittest.TestCase):
    def test_training_routes_are_registered(self):
        routes = {
            (route.path, method)
            for route in app.routes
            for method in getattr(route, "methods", set())
        }

        self.assertTrue(
            {
                ("/v1/health", "GET"),
                ("/v1/models", "POST"),
                ("/v1/datasets", "POST"),
                ("/v1/jobs", "POST"),
                ("/v1/jobs/{job_id}/cancel", "POST"),
                ("/v1/jobs/{job_id}/artifacts/{kind}", "GET"),
            }.issubset(routes)
        )

    def test_bearer_auth_rejects_missing_invalid_and_short_server_tokens(self):
        with patch.dict(os.environ, {"MODEL_TRAINING_API_TOKEN": "x" * 40}):
            for authorization, expected_status in (
                (None, 401),
                ("Bearer " + "y" * 40, 403),
            ):
                with (
                    self.subTest(authorization=authorization),
                    self.assertRaises(HTTPException) as caught,
                ):
                    require_bearer_token(authorization)
                self.assertEqual(caught.exception.status_code, expected_status)

            require_bearer_token("Bearer " + "x" * 40)

        with patch.dict(os.environ, {"MODEL_TRAINING_API_TOKEN": "short"}):
            with self.assertRaises(HTTPException) as caught:
                require_bearer_token("Bearer " + "short")
            self.assertEqual(caught.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
