import json
import tempfile
import time
import unittest
import uuid
from pathlib import Path

from backend.jobs import JobManager


class JobManagerFailureTests(unittest.TestCase):
    def test_artifact_lookup_uses_the_export_subdirectory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "jobs"
            manager = JobManager(root, lambda **_kwargs: {})
            job_id = uuid.uuid4().hex
            adapter = root / job_id / "artifacts" / "adapter_gguf" / "adapter.gguf"
            adapter.parent.mkdir(parents=True)
            adapter.write_bytes(b"GGUF")
            manager.jobs[job_id] = {
                "id": job_id,
                "status": "completed",
                "result": {"adapter_gguf": "adapter.gguf"},
            }
            try:
                self.assertEqual(manager.artifact_path(job_id, "adapter_gguf"), adapter)
            finally:
                manager.executor.shutdown(wait=True)

    def test_success_shaped_result_without_export_files_is_rejected(self):
        def claim_success(**_kwargs):
            return {
                "adapter_gguf": "adapter.gguf",
                "merged_gguf": "merged.gguf",
                "architecture": "qwen2",
                "adapter_tensor_count": 1,
                "merged_tensor_count": 1,
                "steps_completed": 1,
                "loss_start": 1.0,
                "loss_end": 0.5,
                "updated_parameter": "lora_B",
                "training_dataset_rows": 1,
            }

        with tempfile.TemporaryDirectory() as temp:
            manager = JobManager(Path(temp) / "jobs", claim_success)
            job = manager.create(
                model_id=uuid.uuid4().hex,
                dataset_id=uuid.uuid4().hex,
                model_path=Path(temp) / "model.gguf",
                dataset_path=Path(temp) / "data.jsonl",
                model_metadata={
                    "license": "test-license",
                    "source": "local test input",
                    "sha256": "a" * 64,
                },
                dataset_metadata={
                    "license": "test-license",
                    "source": "local test input",
                    "sha256": "b" * 64,
                },
                config={},
            )
            try:
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    job = manager.get(job["id"])
                    if job["status"] in {"failed", "completed"}:
                        break
                    time.sleep(0.01)

                self.assertEqual(job["status"], "failed")
                self.assertIn("missing the adapter_gguf file", job["error"])
                self.assertIsNone(job["result"])
            finally:
                manager.executor.shutdown(wait=True)

    def test_worker_failure_is_reported_as_failed_not_completed(self):
        def fail_training(**_kwargs):
            raise RuntimeError("CUDA is unavailable.")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "jobs"
            manager = JobManager(root, fail_training)
            job = manager.create(
                model_id=uuid.uuid4().hex,
                dataset_id=uuid.uuid4().hex,
                model_path=Path(temp) / "model.gguf",
                dataset_path=Path(temp) / "data.jsonl",
                model_metadata={
                    "license": "test-license",
                    "source": "local test input",
                    "sha256": "a" * 64,
                },
                dataset_metadata={
                    "license": "test-license",
                    "source": "local test input",
                    "sha256": "b" * 64,
                },
                config={},
            )
            try:
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    job = manager.get(job["id"])
                    if job["status"] in {"failed", "completed"}:
                        break
                    time.sleep(0.01)

                self.assertEqual(job["status"], "failed")
                self.assertIn("CUDA is unavailable", job["error"])
                self.assertIsNone(job["result"])
            finally:
                manager.executor.shutdown(wait=True)

    def test_interrupted_job_is_persisted_as_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "jobs"
            job_id = uuid.uuid4().hex
            directory = root / job_id
            directory.mkdir(parents=True)
            (directory / "job.json").write_text(
                json.dumps({"id": job_id, "status": "training"}),
                encoding="utf-8",
            )

            manager = JobManager(root, lambda **_kwargs: {})
            try:
                job = manager.get(job_id)
                self.assertEqual(job["status"], "failed")
                self.assertIn("restarted", job["error"])
            finally:
                manager.executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
