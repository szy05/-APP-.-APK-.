package com.mobiletraining.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

class MainActivity : ComponentActivity() {
    private val notificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val status = remember { mutableStateOf("Ready") }
            val result = remember { mutableStateOf<BenchmarkNative.BenchmarkResult?>(null) }
            val trainingResult = remember { mutableStateOf<BenchmarkNative.TrainingResult?>(null) }

            MaterialTheme {
                Column(
                    modifier = Modifier.fillMaxSize().padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    Text("Mobile Training Benchmark", style = MaterialTheme.typography.headlineSmall)
                    Text(
                        "Infrastructure benchmark only. This is not model training or a 100 token/s training claim.",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Button(onClick = {
                        status.value = "Running native smoke benchmark"
                        result.value = BenchmarkNative.runSmokeBenchmark(
                            matrixSize = 128,
                            iterations = 200,
                            syntheticTokensPerIteration = 128,
                        )
                        status.value = "Complete"
                    }) {
                        Text("Run native benchmark")
                    }
                    Button(onClick = {
                        status.value = "Running one-layer Transformer training"
                        trainingResult.value = BenchmarkNative.runTransformerBenchmark(
                            vocabSize = 128,
                            hiddenSize = 16,
                            sequenceLength = 64,
                            iterations = 200,
                        )
                        status.value = "Training complete"
                    }) {
                        Text("Run real training core")
                    }
                    Button(onClick = {
                        requestNotificationPermission()
                        startForegroundService(
                            Intent(this@MainActivity, TrainingService::class.java),
                        )
                        status.value = "Training service started"
                    }) {
                        Text("Start foreground service")
                    }
                    Text(status.value)
                    result.value?.let {
                        Text(
                            "Elapsed: %.3f s\nSynthetic throughput: %.1f token/s\nChecksum: %d"
                                .format(
                                    it.elapsedSeconds,
                                    it.syntheticTokensPerSecond,
                                    it.checksum,
                                ),
                        )
                    }
                    trainingResult.value?.let {
                        Text(
                            "Elapsed: %.3f s\nEffective token/s: %.1f\nLoss: %.4f -> %.4f\nChecksum: %d"
                                .format(
                                    it.elapsedSeconds,
                                    it.effectiveTokensPerSecond,
                                    it.lossStart,
                                    it.lossEnd,
                                    it.checksum,
                                ),
                        )
                    }
                }
            }
        }
    }

    private fun requestNotificationPermission() {
        if (
            Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }
}
