# GPU training service

This service runs real Qwen2/Qwen2.5 text LoRA training from a supported
GGUF base model. The Android app is a client; it does not train the model on
the phone. No synthetic trainer or success-shaped fallback is provided.

## Requirements

- Linux x86_64, Python 3.12, an NVIDIA CUDA 12.8 GPU, and sufficient free GPU
  memory and disk for the selected model, optimizer state, checkpoints, and
  two GGUF exports.
- Packed-GGUF training requires Transformers 5.18.0 or newer; the GPU
  requirements pin the version used by Unsloth's current GGUF training path.
- A Qwen2 or Qwen2.5 text model in a GGUF quantization supported by Unsloth's
  packed GGUF loader. Qwen2.5 GGUF files identify their architecture as
  `qwen2`. Other architectures and adapter-only GGUF files are rejected.
- A UTF-8 JSONL dataset with one `{"text":"..."}` training example per line.
  Blank lines are ignored. The source and training license must be declared
  at upload; this is a user attestation, not a legal review.

## Install and start

Install on the GPU host:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements-gpu.txt
export MODEL_TRAINING_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(40))')"
export MOBILE_TRAINING_DATA_DIR="$HOME/mobile-training-data"
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The service requires a bearer token of at least 32 characters. Keep port 8000
private. To connect the Android app from another device, put an HTTPS reverse
proxy in front of this loopback service and configure the app with that HTTPS
URL and the token. Do not expose the unencrypted service port to the public
internet.

## Real training and outputs

Upload the base GGUF and JSONL dataset, provide their source/license
information, then create a job. The worker loads the actual GGUF with
Unsloth's packed-model path, attaches trainable LoRA weights, computes causal
language-model loss from the uploaded text, and updates those weights on the
CUDA GPU. A run fails explicitly if CUDA is unavailable, the input cannot be
loaded, memory is insufficient, the adapter did not change, or export
validation fails.

Successful jobs provide:

- `adapter_gguf`: a LoRA adapter GGUF that still requires its base model.
- `merged_gguf`: a standalone merged Qwen GGUF in the selected output
  quantization.

The service only reports completion after confirming that both files have
GGUF metadata and that the merged result reloads and produces finite model
outputs. Merging and quantizing can require substantial extra disk space and
GPU memory. GGUF quantization is lossy; fine-tuning cannot restore precision
discarded when the base model was quantized.

The API accepts one active training job at a time, model files up to 100 GiB,
datasets up to 2 GiB, and JSONL rows up to 1,000,000 characters. Dataset rows
are not crawled from the internet.
Users are responsible for permission to train on both uploaded model and
dataset contents. Uploaded inputs and job outputs remain on the configured
server until the job is deleted from the Android app or its files are removed
from the service data directory.

## API

All `/v1` routes require `Authorization: Bearer <MODEL_TRAINING_API_TOKEN>`.

- `GET /v1/health`
- `POST /v1/models` multipart fields: `file`, `license_name`, `source`
- `POST /v1/datasets` multipart fields: `file`, `license_name`, `source`
- `POST /v1/jobs` JSON: `model_id`, `dataset_id`, `config`
- `GET /v1/jobs/{job_id}`
- `POST /v1/jobs/{job_id}/cancel`
- `DELETE /v1/jobs/{job_id}` (removes that job's uploads, checkpoints, and outputs)
- `GET /v1/jobs/{job_id}/artifacts/adapter_gguf`
- `GET /v1/jobs/{job_id}/artifacts/merged_gguf`

`config` supports `epochs` (1–10), `batch_size` (1–8),
`gradient_accumulation_steps` (1–128), `max_seq_length` (32–4096),
`rank` (1–64), `lora_alpha` (1–128), `learning_rate` (0.000001–0.005), and
`merged_quantization` (`q4_k_m`, `q5_k_m`, `q8_0`, or `f16`).

## GPU end-to-end check

To run a real training/export/reload test, set `QWEN_GGUF_E2E_MODEL` to a
local supported Qwen2/Qwen2.5 GGUF on a CUDA host with the installed training
environment, then run:

```sh
python -m unittest backend.tests.test_gpu_training -v
```

The test is skipped when no model path or CUDA GPU is available. It does not
replace a real GPU run.

The repository also provides a manual **Real GGUF LoRA end-to-end** workflow.
It requires a trusted self-hosted GitHub Actions runner labelled `linux`,
`x64`, and `cuda`; enter the model's absolute path on that runner when starting
the workflow (for example, `/models/qwen2.5.gguf`). A GitHub repository URL is
not a model path; the GGUF must already exist on the runner. Register the
runner under the repository's **Settings → Actions → Runners**, install a
working NVIDIA driver so `nvidia-smi` succeeds, and add the `cuda` label. Keep
the runner limited to trusted workflows and never share its registration token
or machine credentials. The model stays on the runner and is not uploaded to
GitHub.
