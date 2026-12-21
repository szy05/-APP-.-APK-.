import json
import math
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


TERMINAL_STATES = {"completed", "failed", "cancelled"}
ACTIVE_STATES = {"queued", "loading", "training", "exporting", "cancelling"}


class JobConflictError(RuntimeError):
    pass


class JobNotFoundError(LookupError):
    pass


class JobManager:
    def __init__(
        self,
        root: Path,
        trainer: Callable[..., dict[str, Any]],
    ) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.trainer = trainer
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lora-train")
        self.cancel_events: dict[str, threading.Event] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self._load_interrupted_jobs()

    def _job_path(self, job_id: str) -> Path:
        return self.root / job_id / "job.json"

    def _load_interrupted_jobs(self) -> None:
        for state_file in self.root.glob("*/job.json"):
            try:
                job = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            job_id = job.get("id")
            if not isinstance(job_id, str) or not re.fullmatch(r"[a-f0-9]{32}", job_id):
                continue
            if job.get("status") in ACTIVE_STATES:
                job["status"] = "failed"
                job["error"] = "Training service restarted; this job was interrupted."
                job["updated_at"] = _timestamp()
                state_file.write_text(json.dumps(job, indent=2), encoding="utf-8")
            self.jobs[job["id"]] = job

    def create(
        self,
        model_id: str,
        dataset_id: str,
        model_path: Path,
        dataset_path: Path,
        model_metadata: dict[str, Any],
        dataset_metadata: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        with self.lock:
            if any(job["status"] in ACTIVE_STATES for job in self.jobs.values()):
                raise JobConflictError("A training job is already active.")

            job_id = uuid.uuid4().hex
            job = {
                "id": job_id,
                "status": "queued",
                "stage": "queued",
                "step": 0,
                "total_steps": None,
                "loss": None,
                "model_file": model_path.name,
                "dataset_file": dataset_path.name,
                "model_id": model_id,
                "dataset_id": dataset_id,
                "model_license": model_metadata["license"],
                "model_source": model_metadata["source"],
                "model_sha256": model_metadata["sha256"],
                "dataset_license": dataset_metadata["license"],
                "dataset_source": dataset_metadata["source"],
                "dataset_sha256": dataset_metadata["sha256"],
                "config": config,
                "created_at": _timestamp(),
                "updated_at": _timestamp(),
                "error": None,
                "result": None,
            }
            self.jobs[job_id] = job
            self.cancel_events[job_id] = threading.Event()
            self._persist(job)
            self.executor.submit(
                self._run,
                job_id,
                model_path,
                dataset_path,
                config,
                self.cancel_events[job_id],
            )
            return dict(job)

    def erase(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if job["status"] in ACTIVE_STATES:
                raise JobConflictError("Cancel and finish the active job before deleting its files.")
            model_id = job["model_id"]
            dataset_id = job["dataset_id"]
            for other in self.jobs.values():
                if other["status"] in ACTIVE_STATES and (
                    other.get("model_id") == model_id or
                    other.get("dataset_id") == dataset_id
                ):
                    raise JobConflictError("Uploaded files are being used by another active job.")
            shutil.rmtree(self.root / job_id, ignore_errors=False)
            model_record = self.root.parent / "models" / f"{model_id}.json"
            dataset_record = self.root.parent / "datasets" / f"{dataset_id}.json"
            _delete_asset_record(model_record)
            _delete_asset_record(dataset_record)
            del self.jobs[job_id]
            self.cancel_events.pop(job_id, None)

    def get(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            return dict(job)

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if job["status"] in TERMINAL_STATES:
                return dict(job)
            self.cancel_events[job_id].set()
            job["status"] = "cancelling"
            job["stage"] = "cancelling"
            job["updated_at"] = _timestamp()
            self._persist(job)
            return dict(job)

    def artifact_path(self, job_id: str, kind: str) -> Path:
        job = self.get(job_id)
        if job["status"] != "completed":
            raise JobConflictError("Artifacts are available only after successful validation.")
        name = (job.get("result") or {}).get(kind)
        if not isinstance(name, str) or Path(name).name != name:
            raise JobNotFoundError(kind)
        directory = {
            "adapter_gguf": "adapter_gguf",
            "merged_gguf": "merged_gguf",
        }.get(kind)
        if directory is None:
            raise JobNotFoundError(kind)
        artifact = self.root / job_id / "artifacts" / directory / name
        if not artifact.is_file():
            raise JobNotFoundError(kind)
        return artifact

    def _run(
        self,
        job_id: str,
        model_path: Path,
        dataset_path: Path,
        config: dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        self._update(job_id, status="loading", stage="loading_model")

        def progress(**values: Any) -> None:
            current = self.get(job_id)
            if current["status"] == "cancelling":
                return
            self._update(job_id, status=values.pop("status", "training"), **values)

        try:
            result = self.trainer(
                model_path=model_path,
                dataset_path=dataset_path,
                output_dir=self.root / job_id / "artifacts",
                config=config,
                cancel_event=cancel_event,
                progress=progress,
            )
            if cancel_event.is_set():
                raise TrainingCancelled()
            _validate_training_result(result, self.root / job_id / "artifacts")
            self._update(
                job_id,
                status="completed",
                stage="completed",
                result=result,
                error=None,
            )
        except TrainingCancelled:
            self._update(
                job_id,
                status="cancelled",
                stage="cancelled",
                error="Training was cancelled.",
            )
        except Exception as error:
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error=str(error)[:2000] or error.__class__.__name__,
            )
        finally:
            with self.lock:
                self.cancel_events.pop(job_id, None)

    def _update(self, job_id: str, **values: Any) -> None:
        with self.lock:
            job = self.jobs[job_id]
            job.update(values)
            job["updated_at"] = _timestamp()
            self._persist(job)

    def _persist(self, job: dict[str, Any]) -> None:
        path = self._job_path(job["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, indent=2), encoding="utf-8")
        temporary.replace(path)


class TrainingCancelled(Exception):
    pass


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _delete_asset_record(record_path: Path) -> None:
    if not record_path.is_file():
        return
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not validate uploaded asset for deletion: {error}") from error
    file_name = record.get("file")
    if not isinstance(file_name, str) or Path(file_name).name != file_name:
        raise RuntimeError("Uploaded asset record has an invalid file path.")
    (record_path.parent / file_name).unlink(missing_ok=True)
    record_path.unlink()


def _validate_training_result(result: Any, artifacts: Path) -> None:
    required_result = {
        "adapter_gguf",
        "merged_gguf",
        "architecture",
        "adapter_tensor_count",
        "merged_tensor_count",
        "steps_completed",
        "loss_start",
        "loss_end",
        "updated_parameter",
        "training_dataset_rows",
    }
    if not isinstance(result, dict) or not required_result.issubset(result):
        raise RuntimeError(
            "Training completed without the required verified GGUF result manifest."
        )
    if result["architecture"] != "qwen2":
        raise RuntimeError("Training result manifest has an unsupported architecture.")
    for key, directory in (
        ("adapter_gguf", "adapter_gguf"),
        ("merged_gguf", "merged_gguf"),
    ):
        name = result[key]
        if not isinstance(name, str) or Path(name).name != name:
            raise RuntimeError(f"Training result manifest has an invalid {key} path.")
        if not (artifacts / directory / name).is_file():
            raise RuntimeError(f"Training result manifest is missing the {key} file.")
    for key in (
        "adapter_tensor_count",
        "merged_tensor_count",
        "steps_completed",
        "training_dataset_rows",
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RuntimeError(f"Training result manifest has an invalid {key}.")
    for key in ("loss_start", "loss_end"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(f"Training result manifest has an invalid {key}.")
        if not math.isfinite(value):
            raise RuntimeError(f"Training result manifest has a non-finite {key}.")
    if not isinstance(result["updated_parameter"], str) or not result["updated_parameter"]:
        raise RuntimeError("Training result manifest does not identify an updated parameter.")
