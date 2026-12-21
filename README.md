# Qwen GGUF LoRA Training

This repository contains an Android client and a separate GPU training
service. Actual training runs on a configured Linux PC or cloud host with an
NVIDIA CUDA GPU; the Android device selects files, submits jobs, monitors real
progress, cancels jobs, and downloads validated outputs. The Android app does
not claim to train the model locally.

The previous synthetic benchmark and random-initialized toy training path have
been removed from the app. It has no demo-success fallback.

## Supported first release

- Text-only Qwen2/Qwen2.5 GGUF base models supported by Unsloth's packed GGUF
  LoRA loader. Qwen2.5 GGUF models identify their architecture as `qwen2`.
- Actual LoRA updates on the configured CUDA GPU from user-provided UTF-8
  JSONL (`{"text":"..."}` per non-empty row).
- Two validated outputs: a LoRA adapter GGUF that requires the base model and
  a standalone merged GGUF.
- Unsupported architecture/quantization, missing CUDA, invalid input,
  insufficient GPU resources, failed training, and failed export are reported
  as errors. They are never represented as completed training.

This release is not a from-scratch large-model pretrainer and does not train
on the phone. Vision, audio, video, and architectures other than Qwen2 are
out of scope. GGUF quantization is lossy; fine-tuning a quantized base cannot
recover precision discarded before import.

## GPU service setup

The GPU host requirements, pinned packages, service startup, HTTPS and bearer
token configuration, API routes, dataset format, and real GPU end-to-end test
are documented in [`backend/README.md`](backend/README.md).

Do not expose the training service over public unencrypted HTTP. The Android
client accepts HTTPS endpoints only and does not persist the bearer token.
Model and dataset upload requires source and license information. User
attestation does not replace checking the model and dataset terms.

## Android app

The Android client uses the system document picker to select a GGUF and JSONL
file. Configure an HTTPS URL for the GPU service and its bearer token, test
the connection, then submit a training job. The app displays service-reported
job state, actual optimizer steps/loss, and explicit error text. Completed
adapter and merged GGUF files can be saved using Android's document picker.
The app does not save the bearer token. A completed job can be erased from the
service, including its uploaded model/data, checkpoints, and results.

Build a debug APK with Android SDK 35 and JDK 17:

```sh
./gradlew assembleDebug
```

GitHub Actions runs the data/backend validation tests and builds the Android
APK. The APK is a sideloadable debug build, not a Play Store release.

## Validation

Run the local checks:

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s backend/tests -v
```

The GPU integration test is skipped unless `QWEN_GGUF_E2E_MODEL` points to a
local supported Qwen GGUF and CUDA is available. A passing CPU/unit-test run
does not claim that a real GPU training job has been run.
