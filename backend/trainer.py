import gc
import itertools
import json
import math
from pathlib import Path
from threading import Event
from typing import Any, Callable, Iterator

from backend.jobs import TrainingCancelled
from backend.validation import (
    ValidationError,
    inspect_qwen_gguf,
    require_gguf_training_transformers,
    read_gguf_metadata,
    validate_jsonl_dataset,
)


ProgressCallback = Callable[..., None]


def train_qwen_gguf_lora(
    *,
    model_path: Path,
    dataset_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    cancel_event: Event,
    progress: ProgressCallback,
) -> dict[str, Any]:
    metadata = inspect_qwen_gguf(model_path)
    row_count = validate_jsonl_dataset(dataset_path)

    try:
        import torch
        import transformers
    except ImportError as error:
        raise RuntimeError(
            "The GPU training runtime is not installed. Follow backend/README.md."
        ) from error

    require_gguf_training_transformers(transformers.__version__)
    try:
        from unsloth import FastLanguageModel
    except ImportError as error:
        raise RuntimeError(
            "The GPU training runtime is not installed. Follow backend/README.md."
        ) from error
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for actual LoRA training; no GPU training was started."
        )
    if cancel_event.is_set():
        raise TrainingCancelled()

    free_memory, total_memory = torch.cuda.mem_get_info()
    progress(
        status="loading",
        stage="loading_model",
        free_gpu_memory_bytes=int(free_memory),
        total_gpu_memory_bytes=int(total_memory),
    )

    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(model_path.parent),
            gguf_file=model_path.name,
            gguf_packed=True,
            max_seq_length=config["max_seq_length"],
            load_in_4bit=False,
            device_map="cuda",
            local_files_only=True,
        )
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            "GPU memory is insufficient to load this GGUF; no training was started."
        ) from error
    except Exception as error:
        raise RuntimeError(
            "The selected Qwen GGUF could not be loaded by the packed-GGUF training "
            f"runtime: {error}"
        ) from error

    if cancel_event.is_set():
        raise TrainingCancelled()
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    if model_type != "qwen2":
        raise ValidationError(
            f"Loaded model type '{model_type or 'unknown'}' is not supported."
        )
    if tokenizer is None:
        raise RuntimeError("The GGUF did not provide a usable tokenizer.")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has neither a padding token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=config["rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    model.train()
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("LoRA setup produced no trainable parameters.")

    probe_name, probe_parameter = next(
        (
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and "lora_B" in name
        ),
        (None, None),
    )
    if probe_parameter is None:
        raise RuntimeError("Could not find a LoRA output parameter to verify updates.")
    probe_before = probe_parameter.detach().float().cpu().clone()

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config["learning_rate"],
        weight_decay=0.01,
    )
    batches_per_epoch = math.ceil(row_count / config["batch_size"])
    updates_per_epoch = math.ceil(
        batches_per_epoch / config["gradient_accumulation_steps"]
    )
    total_steps = updates_per_epoch * config["epochs"]
    global_step = 0
    first_loss = None
    last_loss = None
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    progress(
        status="training",
        stage="training",
        step=0,
        total_steps=total_steps,
        dataset_rows=row_count,
        model_architecture=metadata["architecture"],
    )
    try:
        for epoch in range(config["epochs"]):
            batch_iterator = _iter_encoded_batches(
                dataset_path,
                tokenizer,
                batch_size=config["batch_size"],
                max_seq_length=config["max_seq_length"],
            )
            while True:
                accumulation_group = list(
                    itertools.islice(
                        batch_iterator,
                        config["gradient_accumulation_steps"],
                    )
                )
                if not accumulation_group:
                    break
                if cancel_event.is_set():
                    raise TrainingCancelled()

                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.0
                group_tokens = sum(
                    int(attention_mask[:, 1:].sum().item())
                    for _, attention_mask in accumulation_group
                )
                for input_ids, attention_mask in accumulation_group:
                    input_ids = input_ids.to("cuda")
                    attention_mask = attention_mask.to("cuda")
                    labels = input_ids.clone()
                    labels[attention_mask == 0] = -100
                    result = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = result.loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            "Training produced a non-finite loss; no successful result was exported."
                        )
                    target_tokens = int(attention_mask[:, 1:].sum().item())
                    group_loss += float(loss.detach().item()) * target_tokens
                    (loss * target_tokens / group_tokens).backward()

                torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
                optimizer.step()
                global_step += 1
                last_loss = group_loss / group_tokens
                if first_loss is None:
                    first_loss = last_loss
                progress(
                    status="training",
                    stage="training",
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch + 1,
                    loss=last_loss,
                )

            model.save_pretrained(checkpoint_dir / f"epoch-{epoch + 1}")

        if cancel_event.is_set():
            raise TrainingCancelled()
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            "GPU memory was insufficient for this model/configuration. Reduce sequence "
            "length or rank, or use a GPU with more available memory."
        ) from error

    if global_step == 0 or first_loss is None or last_loss is None:
        raise RuntimeError("No training updates completed; refusing to export a model.")
    probe_after = dict(model.named_parameters())[probe_name].detach().float().cpu()
    if torch.equal(probe_before, probe_after):
        raise RuntimeError(
            "The LoRA verification parameter did not change; refusing to report training success."
        )

    adapter_directory = output_dir / "adapter"
    adapter_directory.mkdir(exist_ok=True)
    model.save_pretrained(adapter_directory)
    tokenizer.save_pretrained(adapter_directory)

    if cancel_event.is_set():
        raise TrainingCancelled()
    progress(
        status="exporting",
        stage="exporting_adapter",
        step=global_step,
        total_steps=total_steps,
        loss=last_loss,
    )
    adapter_export = output_dir / "adapter_gguf"
    adapter_export.mkdir(exist_ok=True)
    try:
        model.save_pretrained_gguf(
            str(adapter_export),
            tokenizer,
            save_method="lora",
            quantization_method="f16",
        )
    except Exception as error:
        raise RuntimeError(f"LoRA adapter GGUF export failed: {error}") from error
    adapter_file = _one_gguf_file(adapter_export, "LoRA adapter")
    adapter_metadata = read_gguf_metadata(adapter_file)
    if adapter_metadata["type"].lower() != "adapter":
        raise RuntimeError(
            "Adapter export did not identify itself as a GGUF adapter; refusing publication."
        )

    if cancel_event.is_set():
        raise TrainingCancelled()
    progress(
        status="exporting",
        stage="exporting_merged_model",
        step=global_step,
        total_steps=total_steps,
        loss=last_loss,
    )
    merged_export = output_dir / "merged_gguf"
    merged_export.mkdir(exist_ok=True)
    try:
        model.save_pretrained_gguf(
            str(merged_export),
            tokenizer,
            quantization_method=config["merged_quantization"],
        )
    except Exception as error:
        raise RuntimeError(f"Merged GGUF export failed: {error}") from error
    merged_file = _one_gguf_file(merged_export, "Merged model")
    merged_metadata = inspect_qwen_gguf(merged_file)

    if cancel_event.is_set():
        raise TrainingCancelled()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    _verify_merged_model_loads(
        merged_file,
        max_seq_length=config["max_seq_length"],
        tokenizer=tokenizer,
    )
    if cancel_event.is_set():
        raise TrainingCancelled()
    progress(
        status="exporting",
        stage="validated",
        step=global_step,
        total_steps=total_steps,
        loss=last_loss,
    )

    return {
        "adapter_gguf": adapter_file.name,
        "merged_gguf": merged_file.name,
        "architecture": merged_metadata["architecture"],
        "adapter_tensor_count": adapter_metadata["tensor_count"],
        "merged_tensor_count": merged_metadata["tensor_count"],
        "steps_completed": global_step,
        "loss_start": first_loss,
        "loss_end": last_loss,
        "updated_parameter": probe_name,
        "training_dataset_rows": row_count,
    }


def _iter_encoded_batches(
    dataset_path: Path,
    tokenizer: Any,
    *,
    batch_size: int,
    max_seq_length: int,
) -> Iterator[tuple[Any, Any]]:
    import torch

    batch: list[str] = []
    with dataset_path.open("r", encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            batch.append(row["text"])
            if len(batch) == batch_size:
                yield _encode_batch(tokenizer, batch, max_seq_length, torch, line_number)
                batch = []
    if batch:
        yield _encode_batch(tokenizer, batch, max_seq_length, torch, line_number)


def _encode_batch(
    tokenizer: Any,
    texts: list[str],
    max_seq_length: int,
    torch: Any,
    line_number: int,
) -> tuple[Any, Any]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_length,
    )
    attention_mask = encoded["attention_mask"]
    if bool(torch.any(attention_mask.sum(dim=1) < 2)):
        raise ValidationError(
            f"Training text near JSONL line {line_number} must tokenize to at least two tokens."
        )
    return encoded["input_ids"], attention_mask


def _one_gguf_file(directory: Path, label: str) -> Path:
    files = sorted(directory.glob("*.gguf"))
    if len(files) != 1:
        raise RuntimeError(
            f"{label} export produced {len(files)} GGUF files; expected exactly one."
        )
    return files[0]


def _verify_merged_model_loads(
    model_path: Path,
    *,
    max_seq_length: int,
    tokenizer: Any,
) -> None:
    import torch
    from unsloth import FastLanguageModel

    try:
        model, _ = FastLanguageModel.from_pretrained(
            model_name=str(model_path.parent),
            gguf_file=model_path.name,
            gguf_packed=True,
            max_seq_length=max_seq_length,
            load_in_4bit=False,
            device_map="cuda",
            local_files_only=True,
        )
        model.eval()
        tokens = tokenizer(
            "GGUF export validation",
            return_tensors="pt",
            truncation=True,
            max_length=max_seq_length,
        )
        tokens = {name: value.to("cuda") for name, value in tokens.items()}
        with torch.no_grad():
            logits = model(**tokens).logits
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Exported model returned non-finite inference values.")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as error:
        raise RuntimeError(
            f"Merged GGUF failed the post-export inference-load check: {error}"
        ) from error
