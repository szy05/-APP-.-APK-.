package com.mobiletraining.app

object BenchmarkNative {
    init {
        System.loadLibrary("mobile_training")
    }

    external fun runSmokeBenchmark(
        matrixSize: Int,
        iterations: Int,
        syntheticUnitsPerIteration: Int,
    ): BenchmarkResult

    external fun runTransformerBenchmark(
        vocabSize: Int,
        hiddenSize: Int,
        sequenceLength: Int,
        iterations: Int,
    ): TrainingResult

    external fun resetTrainingCancellation()

    external fun requestTrainingCancellation()

    data class BenchmarkResult(
        val elapsedSeconds: Double,
        val processedSyntheticUnits: Long,
        val syntheticUnitsPerSecond: Double,
        val checksum: Long,
    )

    data class TrainingResult(
        val elapsedSeconds: Double,
        val effectiveTokens: Long,
        val effectiveTokensPerSecond: Double,
        val lossStart: Double,
        val lossEnd: Double,
        val forwardSeconds: Double,
        val backwardSeconds: Double,
        val optimizerSeconds: Double,
        val checksum: Long,
        val completedIterations: Int,
        val cancelled: Boolean,
    )
}
