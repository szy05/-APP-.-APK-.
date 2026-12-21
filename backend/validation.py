import json
import re
from pathlib import Path
from typing import Any

MAX_JSONL_LINE_CHARACTERS = 1_000_000
MIN_TRANSFORMERS_GGUF_VERSION = "5.18.0"


class ValidationError(ValueError):
    pass


def require_gguf_training_transformers(version: str) -> None:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9.-]+)?", version)
    if match is None:
        raise RuntimeError(
            f"Could not determine Transformers version '{version}'."
        )
    installed = tuple(int(part) for part in match.groups())
    minimum = tuple(int(part) for part in MIN_TRANSFORMERS_GGUF_VERSION.split("."))
    if installed < minimum:
        raise RuntimeError(
            "Packed GGUF training requires Transformers "
            f">={MIN_TRANSFORMERS_GGUF_VERSION}; found {version}."
        )


def inspect_qwen_gguf(path: Path) -> dict[str, Any]:
    metadata = read_gguf_metadata(path)
    if metadata["type"].lower() == "adapter":
        raise ValidationError("Select a base model GGUF, not a LoRA adapter GGUF.")
    if metadata["architecture"] != "qwen2":
        raise ValidationError(
            f"Unsupported GGUF architecture '{metadata['architecture'] or 'unknown'}'; "
            "this release supports Qwen2 and Qwen2.5 text models only."
        )
    return metadata


def read_gguf_metadata(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".gguf":
        raise ValidationError("Model file must have a .gguf extension.")
    if path.stat().st_size < 8:
        raise ValidationError("GGUF file is truncated.")
    with path.open("rb") as model_file:
        if model_file.read(4) != b"GGUF":
            raise ValidationError("File does not contain a GGUF header.")

    try:
        from gguf import GGUFReader
    except ImportError as error:
        raise RuntimeError(
            "GGUF metadata support is missing; install backend/requirements-gpu.txt."
        ) from error

    try:
        reader = GGUFReader(str(path), mode="r")
        architecture = _metadata_string(reader.fields, "general.architecture")
        model_type = _metadata_string(reader.fields, "general.type", default="model")
        tensor_count = len(reader.tensors)
    except Exception as error:
        raise ValidationError(f"GGUF metadata could not be read: {error}") from error

    if tensor_count == 0:
        raise ValidationError("GGUF contains no tensors.")
    return {
        "architecture": architecture,
        "type": model_type,
        "tensor_count": tensor_count,
    }


def _metadata_string(fields: dict[str, Any], key: str, default: str = "") -> str:
    field = fields.get(key)
    if field is None:
        return default
    value = field.contents()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def validate_jsonl_dataset(path: Path) -> int:
    if path.suffix.lower() != ".jsonl":
        raise ValidationError("Training data must be a .jsonl file.")

    row_count = 0
    try:
        with path.open("r", encoding="utf-8") as dataset_file:
            line_number = 0
            while line := dataset_file.readline(MAX_JSONL_LINE_CHARACTERS + 1):
                line_number += 1
                if len(line) > MAX_JSONL_LINE_CHARACTERS:
                    raise ValidationError(
                        f"Line {line_number} exceeds the 1,000,000-character limit."
                    )
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValidationError(
                        f"Invalid JSON on line {line_number}: {error.msg}."
                    ) from error
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValidationError(
                        f"Line {line_number} must be an object with a text string."
                    )
                if not row["text"].strip():
                    raise ValidationError(f"Line {line_number} has empty text.")
                row_count += 1
    except UnicodeDecodeError as error:
        raise ValidationError("JSONL file must be UTF-8 encoded.") from error

    if row_count == 0:
        raise ValidationError("JSONL file contains no usable text rows.")
    return row_count


def validate_training_config(config: dict[str, Any]) -> dict[str, Any]:
    integer_fields = {
        "epochs": (int, 1, 10),
        "batch_size": (int, 1, 8),
        "gradient_accumulation_steps": (int, 1, 128),
        "max_seq_length": (int, 32, 4096),
        "rank": (int, 1, 64),
        "lora_alpha": (int, 1, 128),
    }
    allowed = set(integer_fields) | {"learning_rate", "merged_quantization"}
    unknown = set(config) - allowed
    if unknown:
        raise ValidationError(
            f"Unsupported training configuration fields: {', '.join(sorted(unknown))}."
        )
    normalized = {}
    for key, (kind, minimum, maximum) in integer_fields.items():
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, kind):
            raise ValidationError(f"'{key}' must be an integer.")
        if not minimum <= value <= maximum:
            raise ValidationError(
                f"'{key}' must be between {minimum} and {maximum}."
            )
        normalized[key] = value

    learning_rate = config.get("learning_rate")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
        raise ValidationError("'learning_rate' must be a number.")
    if not 1e-6 <= learning_rate <= 5e-3:
        raise ValidationError("'learning_rate' must be between 0.000001 and 0.005.")
    normalized["learning_rate"] = float(learning_rate)

    quantization = config.get("merged_quantization", "q4_k_m")
    if not isinstance(quantization, str) or quantization not in {
        "q4_k_m",
        "q5_k_m",
        "q8_0",
        "f16",
    }:
        raise ValidationError("Unsupported merged GGUF quantization.")
    normalized["merged_quantization"] = quantization
    return normalized
