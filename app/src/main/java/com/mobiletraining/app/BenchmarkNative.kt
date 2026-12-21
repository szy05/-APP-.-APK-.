package com.mobiletraining.app

object BenchmarkNative {
    init {
        System.loadLibrary("mobile_training")
    }

    external fun runSmokeBenchmark(
        matrixSize: Int,
        iterations: Int,
        syntheticTokensPerIteration: Int,
    ): BenchmarkResult

    data class BenchmarkResult(
        val elapsedSeconds: Double,
        val processedSyntheticTokens: Long,
        val syntheticTokensPerSecond: Double,
        val checksum: Long,
    )
}
