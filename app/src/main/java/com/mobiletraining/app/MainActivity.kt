package com.mobiletraining.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.BatteryManager
import android.os.PowerManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.OutlinedTextField
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : ComponentActivity() {
    private var pendingCsv: String? = null

    private val notificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    private val csvExport =
        registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
            val csv = pendingCsv ?: return@registerForActivityResult
            if (uri != null) {
                contentResolver.openOutputStream(uri)?.use { stream ->
                    stream.write(csv.toByteArray(Charsets.UTF_8))
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val status = remember { mutableStateOf("Ready") }
            val result = remember { mutableStateOf<BenchmarkNative.BenchmarkResult?>(null) }
            val trainingResult = remember { mutableStateOf<BenchmarkNative.TrainingResult?>(null) }
            val vocabSize = remember { mutableStateOf("128") }
            val hiddenSize = remember { mutableStateOf("16") }
            val sequenceLength = remember { mutableStateOf("64") }
            val iterations = remember { mutableStateOf("200") }

            MaterialTheme {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(20.dp)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    Text("Mobile Training Benchmark", style = MaterialTheme.typography.headlineSmall)
                    Text(
                        "The native training benchmark executes a real C++ training step. Current mobile support is CPU FP32; GPU and checkpointing are not enabled.",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    OutlinedTextField(
                        value = vocabSize.value,
                        onValueChange = { vocabSize.value = it },
                        label = { Text("Vocabulary size") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = hiddenSize.value,
                        onValueChange = { hiddenSize.value = it },
                        label = { Text("Hidden size") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = sequenceLength.value,
                        onValueChange = { sequenceLength.value = it },
                        label = { Text("Sequence length") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = iterations.value,
                        onValueChange = { iterations.value = it },
                        label = { Text("Training iterations") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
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
                        val parsed = parseTrainingConfig(
                            vocabSize.value,
                            hiddenSize.value,
                            sequenceLength.value,
                            iterations.value,
                        )
                        if (parsed == null) {
                            status.value = "Invalid training config"
                        } else {
                            status.value = "Running one-layer Transformer training"
                            trainingResult.value = BenchmarkNative.runTransformerBenchmark(
                                vocabSize = parsed[0],
                                hiddenSize = parsed[1],
                                sequenceLength = parsed[2],
                                iterations = parsed[3],
                            )
                            status.value = "Training complete"
                        }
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
                            "Elapsed: %.3f s\nEffective tokens: %d\nEffective token/s: %.1f\nLoss: %.4f -> %.4f\nChecksum: %d"
                                .format(
                                    it.elapsedSeconds,
                                    it.effectiveTokens,
                                    it.effectiveTokensPerSecond,
                                    it.lossStart,
                                    it.lossEnd,
                                    it.checksum,
                                ),
                        )
                    }
                    Button(
                        enabled = trainingResult.value != null,
                        onClick = {
                            val nativeResult = trainingResult.value ?: return@Button
                            val timestamp =
                                SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US)
                                    .format(Date())
                            val csv = buildCsvRow(
                                timestamp = timestamp,
                                vocabSize = vocabSize.value,
                                hiddenSize = hiddenSize.value,
                                sequenceLength = sequenceLength.value,
                                iterations = iterations.value,
                                result = nativeResult,
                            )
                            pendingCsv = csv
                            csvExport.launch(
                                "mobile-training-${timestamp.replace(':', '-')}.csv"
                            )
                        },
                    ) {
                        Text("Export training result CSV")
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

    private fun batteryStatus(): Pair<Int, Boolean> {
        val intent = registerReceiver(
            null,
            IntentFilter(Intent.ACTION_BATTERY_CHANGED),
        )
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val percent = if (level >= 0 && scale > 0) {
            (level * 100 / scale)
        } else {
            -1
        }
        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        return percent to charging
    }

    private fun buildCsvRow(
        timestamp: String,
        vocabSize: String,
        hiddenSize: String,
        sequenceLength: String,
        iterations: String,
        result: BenchmarkNative.TrainingResult,
    ): String {
        val header = listOf(
            "timestamp",
            "device_model",
            "android_version",
            "app_version",
            "backend",
            "precision",
            "vocab_size",
            "hidden_size",
            "sequence_length",
            "iterations",
            "elapsed_seconds",
            "effective_tokens",
            "effective_tokens_per_second",
            "loss_start",
            "loss_end",
            "checksum",
            "battery_percent",
            "charging",
            "runtime_max_memory_mb",
        ).joinToString(",")

        val (batteryPercent, charging) = batteryStatus()
        val runtimeMaxMemoryMb =
            Runtime.getRuntime().maxMemory() / 1024L / 1024L
        val values = listOf(
            timestamp,
            Build.MODEL,
            Build.VERSION.RELEASE,
            packageManager.getPackageInfo(packageName, 0).versionName ?: "unknown",
            "cpu_cpp_fp32",
            "fp32",
            vocabSize,
            hiddenSize,
            sequenceLength,
            iterations,
            "%.6f".format(Locale.US, result.elapsedSeconds),
            result.effectiveTokens.toString(),
            "%.3f".format(Locale.US, result.effectiveTokensPerSecond),
            "%.6f".format(Locale.US, result.lossStart),
            "%.6f".format(Locale.US, result.lossEnd),
            result.checksum.toString(),
            batteryPercent.toString(),
            charging.toString(),
            runtimeMaxMemoryMb.toString(),
        ).joinToString(",") { csvEscape(it) }
        return "$header\n$values\n"
    }

    private fun csvEscape(value: String): String =
        if (value.contains(',') || value.contains('"') || value.contains('\n')) {
            "\"${value.replace("\"", "\"\"")}\""
        } else {
            value
        }

    private fun parseTrainingConfig(
        vocabSize: String,
        hiddenSize: String,
        sequenceLength: String,
        iterations: String,
    ): IntArray? {
        val parsed = listOf(
            vocabSize,
            hiddenSize,
            sequenceLength,
            iterations,
        ).map { it.toIntOrNull() }
        if (parsed.any { it == null }) return null
        val values = parsed.map { it ?: return null }.toIntArray()
        if (
            values[0] < 8 ||
            values[1] < 4 ||
            values[1] % 4 != 0 ||
            values[2] < 8 ||
            values[3] < 1
        ) {
            return null
        }
        return values
    }
}
