# Android mobile training benchmark

中文说明：

- App 支持在“中文”和“English”之间切换。
- 切换语言会保存到本机，重新打开时继续使用上次选择。
- App 界面和导出的 CSV 表头会随语言切换。
- 默认语言为中文。

English documentation:

This repository provides an Android benchmark application for investigating
on-device training feasibility. It now includes a small CPU FP32 Transformer
training core with causal attention, RMSNorm, GELU MLP, cross-entropy loss,
backward gradients and AdamW updates. It is an experiment and correctness
baseline, not a guarantee of 100 effective token/s.

## Build requirements

- Android SDK 35
- Android NDK 26 or newer
- CMake 3.22.1
- JDK 17

## Target

- iQOO Neo10 Pro+ (16GB)
- arm64-v8a
- Android 12 or newer

## MVP scope

- Compose benchmark UI
- JNI/C++ native workload
- Foreground service and partial wake lock
- Native infrastructure benchmark and real training-core result display
- Configurable training inputs and CSV export with device/battery metadata
- No dataset upload or cloud service

## Native training benchmark

The first real-model benchmark is a random-initialized one-block decoder:
128-token vocabulary, 16 hidden dimensions, 64-token sequence and 200 updates.
It reports initial/final loss, elapsed time and effective token/s:

`effective_tokens_per_second = iterations × (sequence_length - 1) / elapsed_seconds`

The result counts causal next-token labels and includes forward, backward and
AdamW update work. It does not include image processing.
