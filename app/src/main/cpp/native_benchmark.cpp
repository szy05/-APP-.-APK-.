#include <jni.h>

#include <chrono>
#include <cstdint>
#include <vector>

extern "C" JNIEXPORT jobject JNICALL
Java_com_mobiletraining_app_BenchmarkNative_runSmokeBenchmark(
    JNIEnv* env,
    jobject /* this */,
    jint matrix_size,
    jint iterations,
    jint synthetic_tokens_per_iteration
) {
    if (matrix_size <= 0 || iterations <= 0 ||
        synthetic_tokens_per_iteration <= 0) {
        return nullptr;
    }

    const std::int32_t n = matrix_size;
    std::vector<float> input(static_cast<std::size_t>(n), 1.0f);
    std::vector<float> output(static_cast<std::size_t>(n), 0.0f);
    std::uint64_t checksum = 0;

    const auto start = std::chrono::steady_clock::now();
    for (std::int32_t step = 0; step < iterations; ++step) {
        const float scale = 1.0f + static_cast<float>(step % 64) * 0.0001f;
        for (std::int32_t row = 0; row < n; ++row) {
            float value = 0.0f;
            for (std::int32_t column = 0; column < n; ++column) {
                value += input[static_cast<std::size_t>(column)] * scale *
                         (1.0f + static_cast<float>((row + column) & 31) *
                                      0.00001f);
            }
            output[static_cast<std::size_t>(row)] = value;
        }
        checksum += static_cast<std::uint64_t>(
            static_cast<std::int64_t>(output[step % n] * 1000.0f)
        );
    }
    const auto end = std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(end - start).count();
    const std::int64_t processed =
        static_cast<std::int64_t>(iterations) *
        synthetic_tokens_per_iteration;
    const double throughput =
        elapsed > 0.0 ? static_cast<double>(processed) / elapsed : 0.0;

    jclass resultClass = env->FindClass(
        "com/mobiletraining/app/BenchmarkNative$BenchmarkResult"
    );
    jmethodID constructor = env->GetMethodID(
        resultClass,
        "<init>",
        "(DJDJ)V"
    );
    return env->NewObject(
        resultClass,
        constructor,
        elapsed,
        static_cast<jlong>(processed),
        throughput,
        static_cast<jlong>(checksum)
    );
}
