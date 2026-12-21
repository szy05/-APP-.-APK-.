# Android mobile training benchmark

This repository starts an Android benchmark application for investigating
on-device training feasibility. The first native target is a C++ smoke
benchmark; it does **not** implement model forward/backward passes or claim a
100 token/s training result.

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
- Native benchmark result display
- No dataset upload or real model training
