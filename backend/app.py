import hmac
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.jobs import JobConflictError, JobManager, JobNotFoundError
from backend.trainer import train_qwen_gguf_lora
from backend.validation import (
    ValidationError,
    inspect_qwen_gguf,
    require_gguf_training_transformers,
    validate_jsonl_dataset,
    validate_training_config,
)


ROOT = Path(os.environ.get("MOBILE_TRAINING_DATA_DIR", "training-data")).resolve()
MAX_GGUF_BYTES = 100 * 1024**3
MAX_DATASET_BYTES = 2 * 1024**3
CHUNK_BYTES = 8 * 1024**2

for directory in (ROOT / "models", ROOT / "datasets", ROOT / "jobs"):
    directory.mkdir(parents=True, exist_ok=True)

jobs = JobManager(ROOT / "jobs", train_qwen_gguf_lora)
app = FastAPI(
    title="Qwen GGUF LoRA Training Service",
    version="1.0.0",
    description="Runs actual Qwen2/Qwen2.5 LoRA updates on a CUDA GPU.",
)


class CreateJobRequest(BaseModel):
    model_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    dataset_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    config: dict[str, Any]


def require_bearer_token(
    authorization: str | None = Header(default=None),
) -> None:
    expected = os.environ.get("MODEL_TRAINING_API_TOKEN", "")
    if len(expected) < 32:
        raise HTTPException(
            status_code=503,
            detail="Training API is not configured with a 32-character token.",
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A bearer token is required.")
    provided = authorization.removeprefix("Bearer ")
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Invalid bearer token.")


@app.get("/v1/health", dependencies=[Depends(require_bearer_token)])
def health() -> dict[str, str]:
    try:
        import torch
        import transformers
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"GPU training runtime is not installed: {error}",
        ) from error
    try:
        require_gguf_training_transformers(transformers.__version__)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    try:
        from unsloth import FastLanguageModel
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"GPU training runtime is not installed: {error}",
        ) from error
    if not torch.cuda.is_available():
        raise HTTPException(
            status_code=503,
            detail="No CUDA GPU is available; actual training cannot start.",
        )
    free_memory, _ = torch.cuda.mem_get_info()
    return {
        "status": "ready",
        "training": "qwen2-qwen2.5-lora",
        "cuda_available": "true",
        "free_gpu_memory_bytes": str(int(free_memory)),
    }


@app.post("/v1/models", dependencies=[Depends(require_bearer_token)])
async def upload_model(
    file: UploadFile = File(...),
    license_name: str = Form(..., min_length=1, max_length=200),
    source: str = Form(..., min_length=1, max_length=1000),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".gguf"):
        raise HTTPException(status_code=400, detail="Select a .gguf model file.")
    if not license_name.strip() or not source.strip():
        raise HTTPException(status_code=400, detail="Model license and source are required.")
    asset_id = uuid.uuid4().hex
    model_path = ROOT / "models" / f"{asset_id}.gguf"
    try:
        size, sha256 = await _save_upload(file, model_path, MAX_GGUF_BYTES)
        metadata = inspect_qwen_gguf(model_path)
    except UploadTooLarge as error:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail=str(error)) from error
    except ValidationError as error:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except OSError as error:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not store model: {error}") from error

    record = {
        "id": asset_id,
        "file": model_path.name,
        "original_name": Path(file.filename).name,
        "size_bytes": size,
        "sha256": sha256,
        "architecture": metadata["architecture"],
        "license": license_name.strip(),
        "source": source.strip(),
    }
    try:
        _write_record(ROOT / "models" / f"{asset_id}.json", record)
    except OSError as error:
        model_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not store model metadata: {error}") from error
    return record


@app.post("/v1/datasets", dependencies=[Depends(require_bearer_token)])
async def upload_dataset(
    file: UploadFile = File(...),
    license_name: str = Form(..., min_length=1, max_length=200),
    source: str = Form(..., min_length=1, max_length=1000),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".jsonl"):
        raise HTTPException(status_code=400, detail="Select a .jsonl training dataset.")
    if not license_name.strip() or not source.strip():
        raise HTTPException(status_code=400, detail="Dataset license and source are required.")
    asset_id = uuid.uuid4().hex
    dataset_path = ROOT / "datasets" / f"{asset_id}.jsonl"
    try:
        size, sha256 = await _save_upload(file, dataset_path, MAX_DATASET_BYTES)
        rows = validate_jsonl_dataset(dataset_path)
    except UploadTooLarge as error:
        dataset_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail=str(error)) from error
    except ValidationError as error:
        dataset_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OSError as error:
        dataset_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not store dataset: {error}") from error

    record = {
        "id": asset_id,
        "file": dataset_path.name,
        "original_name": Path(file.filename).name,
        "size_bytes": size,
        "sha256": sha256,
        "rows": rows,
        "license": license_name.strip(),
        "source": source.strip(),
    }
    try:
        _write_record(ROOT / "datasets" / f"{asset_id}.json", record)
    except OSError as error:
        dataset_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not store dataset metadata: {error}") from error
    return record


@app.post("/v1/jobs", status_code=202, dependencies=[Depends(require_bearer_token)])
def create_job(request: CreateJobRequest) -> dict[str, Any]:
    try:
        config = validate_training_config(request.config)
        model_record = _read_record(ROOT / "models" / f"{request.model_id}.json")
        dataset_record = _read_record(ROOT / "datasets" / f"{request.dataset_id}.json")
        job = jobs.create(
            model_id=request.model_id,
            dataset_id=request.dataset_id,
            model_path=ROOT / "models" / model_record["file"],
            dataset_path=ROOT / "datasets" / dataset_record["file"],
            model_metadata=model_record,
            dataset_metadata=dataset_record,
            config=config,
        )
    except ValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Model or dataset upload not found.") from error
    except JobConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return job


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(require_bearer_token)])
def get_job(job_id: str) -> dict[str, Any]:
    try:
        return jobs.get(job_id)
    except JobNotFoundError as error:
        raise HTTPException(status_code=404, detail="Training job not found.") from error


@app.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_bearer_token)])
def cancel_job(job_id: str) -> dict[str, Any]:
    try:
        return jobs.cancel(job_id)
    except JobNotFoundError as error:
        raise HTTPException(status_code=404, detail="Training job not found.") from error


@app.delete("/v1/jobs/{job_id}", dependencies=[Depends(require_bearer_token)])
def erase_job(job_id: str) -> dict[str, bool]:
    try:
        jobs.erase(job_id)
    except JobNotFoundError as error:
        raise HTTPException(status_code=404, detail="Training job not found.") from error
    except JobConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (OSError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=f"Could not erase training files: {error}") from error
    return {"deleted": True}


@app.get(
    "/v1/jobs/{job_id}/artifacts/{kind}",
    dependencies=[Depends(require_bearer_token)],
)
def download_artifact(job_id: str, kind: str) -> FileResponse:
    if kind not in {"adapter_gguf", "merged_gguf"}:
        raise HTTPException(status_code=404, detail="Unknown artifact type.")
    try:
        path = jobs.artifact_path(job_id, kind)
    except JobConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except JobNotFoundError as error:
        raise HTTPException(status_code=404, detail="Artifact not found.") from error
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=path.name,
    )


class UploadTooLarge(ValueError):
    pass


async def _save_upload(upload: UploadFile, destination: Path, limit: int) -> tuple[int, str]:
    total = 0
    digest = hashlib.sha256()
    try:
        with destination.open("wb") as target:
            while chunk := await upload.read(CHUNK_BYTES):
                total += len(chunk)
                if total > limit:
                    raise UploadTooLarge(f"Upload exceeds the {limit}-byte limit.")
                digest.update(chunk)
                target.write(chunk)
        if total == 0:
            raise ValidationError("Uploaded file is empty.")
        return total, digest.hexdigest()
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def _read_record(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_record(path: Path, record: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
