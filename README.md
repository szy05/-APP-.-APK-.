# Android mobile training benchmark

中文说明：

- App 支持在“中文”和“English”之间切换。
- 切换语言会保存到本机，重新打开时继续使用上次选择。
- App 界面和导出的 CSV 表头会随语言切换。
- 默认语言为中文。
- 最新测试 APK：[`artifacts/mobile-training-debug.apk`](artifacts/mobile-training-debug.apk)。
- 这是调试测试版，不是 Google Play 发布版。

English documentation:

This repository provides an Android benchmark application for investigating
on-device training feasibility. It now includes a small CPU FP32 Transformer
training core with causal attention, RMSNorm, GELU MLP, cross-entropy loss,
backward gradients and AdamW updates. It is an experiment and correctness
baseline, not a guarantee of 100 effective token/s.

## Training data / 训练数据

Training data must be explicitly permitted for machine-learning training.
Publicly accessible does not by itself mean reusable. Review the dataset
license and source terms, respect `robots.txt` and request limits, exclude
personal or sensitive data, and retain source, license, review, and content
hash metadata.

训练数据必须有明确的机器学习训练许可。“网上公开可访问”不代表允许训练或再发布。
请审核数据集许可证和来源条款，遵守 `robots.txt` 与访问频率限制，排除个人或敏感
信息，并保存来源、许可、审核记录和内容哈希。

Before a source is used for training, add a reviewed row to `data/sources.csv`
and run:

```sh
python3 tools/validate_data_sources.py
python3 -m unittest tests.test_validate_data_sources
```

The validator fails closed when permission, terms review, robots handling,
privacy review, reviewer, dates, local path, or SHA-256 metadata is missing.
It validates recorded metadata; it does not determine legal rights or crawl
websites. Sources with unclear permissions must not be added as approved.

To find review candidates in the Hugging Face public dataset catalog:

```sh
python3 tools/discover_hf_datasets.py "text corpus" --limit 20 --output candidates.json
```

This sends the search query to the Hugging Face public API and returns catalog
metadata only. It does not download dataset contents, approve a dataset, or
write to the approved-source registry. Manually review each dataset card,
license, upstream data terms, privacy and collection rules before registering
it. Missing license metadata means the candidate is not cleared for training.

## Build requirements

- Android SDK 35
- Android NDK 26 or newer
- CMake 3.22.1
- JDK 17

Build a debug APK locally with:

```sh
./gradlew assembleDebug
```

Every push to `main` and manual workflow run also builds an APK in GitHub
Actions. Download the `mobile-training-debug-apk` artifact from the completed
workflow run. This debug APK is for testing and is not a Play Store release.

## Target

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

The training step reuses preallocated activation, gradient, and attention
scratch buffers, including per-token softmax scratch; it does not allocate
those vectors inside the training loop. Native builds use `-O3` with floating
point contraction enabled so the ARM64 compiler can apply its SIMD
auto-vectorizer. The benchmark reports forward/loss, backward, and AdamW
times separately. The independent synthetic microbenchmark reports synthetic
work units per second, **not token/s**, and must not be compared to training
throughput.

These are initial CPU-side optimizations, not measured speedup claims. Always
compare release-like builds on the same device, with the same model, sequence,
warm-up, thermal state, and run duration.

The JNI training call now runs on a background dispatcher so larger test
configurations do not block the Compose UI thread. A single native call runs
the complete training loop; it does not call back into Kotlin per step.
