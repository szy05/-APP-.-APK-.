package com.mobiletraining.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.BatteryManager
import android.content.IntentFilter
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.lifecycleScope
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class AppLanguage(val code: String) {
    ZH("zh"),
    EN("en");

    companion object {
        fun fromCode(code: String): AppLanguage =
            if (code.equals("en", ignoreCase = true)) EN else ZH
    }
}

class MainActivity : ComponentActivity() {
    private var pendingCsv: String? = null
    private val preferences by lazy {
        getSharedPreferences("mobile_training_preferences", MODE_PRIVATE)
    }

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
        val language = AppLanguage.fromCode(
            preferences.getString("language", "zh") ?: "zh",
        )
        setContent {
            val languageState = remember {
                mutableStateOf(language)
            }
            val languageCode = languageState.value.code
            val status = remember { mutableStateOf(
                if (languageCode == "zh") "准备就绪" else "Ready",
            ) }
            val result = remember { mutableStateOf<BenchmarkNative.BenchmarkResult?>(null) }
            val trainingResult = remember { mutableStateOf<BenchmarkNative.TrainingResult?>(null) }
            val vocabSize = remember { mutableStateOf("128") }
            val hiddenSize = remember { mutableStateOf("16") }
            val sequenceLength = remember { mutableStateOf("64") }
            val iterations = remember { mutableStateOf("200") }
            val isRunning = remember { mutableStateOf(false) }

            MaterialTheme {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(20.dp)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    Text(
                        if (languageState.value == AppLanguage.ZH)
                            "语言 / Language"
                        else
                            "Language / 语言",
                        style = MaterialTheme.typography.labelLarge,
                    )
                    androidx.compose.foundation.layout.Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Start,
                    ) {
                        Button(onClick = {
                            languageState.value = AppLanguage.ZH
                            preferences.edit().putString("language", "zh").apply()
                            status.value = "准备就绪"
                        }) {
                            Text("中文")
                        }
                        androidx.compose.foundation.layout.Spacer(
                            modifier = Modifier.padding(horizontal = 4.dp),
                        )
                        Button(onClick = {
                            languageState.value = AppLanguage.EN
                            preferences.edit().putString("language", "en").apply()
                            status.value = "Ready"
                        }) {
                            Text("English")
                        }
                    }

                    Text(
                        if (languageState.value == AppLanguage.ZH)
                            "手机训练基准测试"
                        else
                            "Mobile Training Benchmark",
                        style = MaterialTheme.typography.headlineSmall,
                    )
                    Text(
                        if (languageState.value == AppLanguage.ZH)
                            "原生基准可执行真实 C++ 训练步骤。当前仅支持手机 CPU FP32；GPU 和检查点续训尚未启用。"
                        else
                            "The native training benchmark executes a real C++ training step. Current mobile support is CPU FP32; GPU and checkpointing are not enabled.",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    OutlinedTextField(
                        value = vocabSize.value,
                        onValueChange = { vocabSize.value = it },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "词表大小"
                                else
                                    "Vocabulary size",
                            )
                        },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = hiddenSize.value,
                        onValueChange = { hiddenSize.value = it },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "隐藏维度"
                                else
                                    "Hidden size",
                            )
                        },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = sequenceLength.value,
                        onValueChange = { sequenceLength.value = it },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "序列长度"
                                else
                                    "Sequence length",
                            )
                        },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = iterations.value,
                        onValueChange = { iterations.value = it },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "训练迭代次数"
                                else
                                    "Training iterations",
                            )
                        },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    Button(
                        enabled = !isRunning.value,
                        onClick = {
                            lifecycleScope.launch {
                                isRunning.value = true
                                status.value =
                                    if (languageState.value == AppLanguage.ZH)
                                        "正在运行原生冒烟基准"
                                    else
                                        "Running native smoke benchmark"
                                try {
                                    result.value = withContext(Dispatchers.Default) {
                                        BenchmarkNative.runSmokeBenchmark(
                                            matrixSize = 128,
                                            iterations = 200,
                                            syntheticUnitsPerIteration = 128,
                                        )
                                    }
                                    status.value =
                                        if (languageState.value == AppLanguage.ZH)
                                            "完成"
                                        else
                                            "Complete"
                                } finally {
                                    isRunning.value = false
                                }
                            }
                        },
                    ) {
                        Text(
                            if (languageState.value == AppLanguage.ZH)
                                "运行原生基准"
                            else
                                "Run native benchmark",
                        )
                    }
                    Button(
                        enabled = !isRunning.value,
                        onClick = {
                            val parsed = parseTrainingConfig(
                                vocabSize.value,
                                hiddenSize.value,
                                sequenceLength.value,
                                iterations.value,
                            )
                            if (parsed == null) {
                                status.value =
                                    if (languageState.value == AppLanguage.ZH)
                                        "训练配置无效"
                                    else
                                        "Invalid training config"
                            } else {
                                lifecycleScope.launch {
                                    isRunning.value = true
                                    status.value =
                                        if (languageState.value == AppLanguage.ZH)
                                            "正在运行单层 Transformer 训练"
                                        else
                                            "Running one-layer Transformer training"
                                    try {
                                        trainingResult.value =
                                            withContext(Dispatchers.Default) {
                                                BenchmarkNative.runTransformerBenchmark(
                                                    vocabSize = parsed[0],
                                                    hiddenSize = parsed[1],
                                                    sequenceLength = parsed[2],
                                                    iterations = parsed[3],
                                                )
                                            }
                                        status.value =
                                            if (languageState.value == AppLanguage.ZH)
                                                "训练完成"
                                            else
                                                "Training complete"
                                    } finally {
                                        isRunning.value = false
                                    }
                                }
                            }
                        },
                    ) {
                        Text(
                            if (languageState.value == AppLanguage.ZH)
                                "运行真实训练核心"
                            else
                                "Run real training core",
                        )
                    }
                    Button(onClick = {
                        requestNotificationPermission()
                        startForegroundService(
                            Intent(this@MainActivity, TrainingService::class.java),
                        )
                        status.value =
                            if (languageState.value == AppLanguage.ZH)
                                "训练前台服务已启动"
                            else
                                "Training service started"
                    }) {
                        Text(
                            if (languageState.value == AppLanguage.ZH)
                                "启动前台服务"
                            else
                                "Start foreground service",
                        )
                    }
                    Text(status.value)
                    result.value?.let {
                        if (languageState.value == AppLanguage.ZH) {
                            Text(
                                "合成微基准（不可与训练 token/s 比较）\n耗时：%.3f 秒\n合成单位/秒：%.1f\n校验和：%d"
                                    .format(
                                        it.elapsedSeconds,
                                        it.syntheticUnitsPerSecond,
                                        it.checksum,
                                    ),
                            )
                        } else {
                            Text(
                                "Synthetic microbenchmark (not comparable to training token/s)\nElapsed: %.3f s\nSynthetic units/s: %.1f\nChecksum: %d"
                                    .format(
                                        it.elapsedSeconds,
                                        it.syntheticUnitsPerSecond,
                                        it.checksum,
                                    ),
                            )
                        }
                    }
                    trainingResult.value?.let {
                        if (languageState.value == AppLanguage.ZH) {
                            Text(
                                "训练耗时：%.3f 秒\n有效 token 数：%d\n有效 token/s：%.1f\nLoss：%.4f -> %.4f\n前向：%.3f 秒\n反向：%.3f 秒\nAdamW：%.3f 秒\n校验和：%d"
                                    .format(
                                        it.elapsedSeconds,
                                        it.effectiveTokens,
                                        it.effectiveTokensPerSecond,
                                        it.lossStart,
                                        it.lossEnd,
                                        it.forwardSeconds,
                                        it.backwardSeconds,
                                        it.optimizerSeconds,
                                        it.checksum,
                                    ),
                            )
                        } else {
                            Text(
                                "Training time: %.3f s\nEffective tokens: %d\nEffective token/s: %.1f\nLoss: %.4f -> %.4f\nForward: %.3f s\nBackward: %.3f s\nAdamW: %.3f s\nChecksum: %d"
                                    .format(
                                        it.elapsedSeconds,
                                        it.effectiveTokens,
                                        it.effectiveTokensPerSecond,
                                        it.lossStart,
                                        it.lossEnd,
                                        it.forwardSeconds,
                                        it.backwardSeconds,
                                        it.optimizerSeconds,
                                        it.checksum,
                                    ),
                            )
                        }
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
                                language = languageState.value,
                            )
                            pendingCsv = csv
                            csvExport.launch(
                                "mobile-training-${timestamp.replace(':', '-')}.csv"
                            )
                        },
                    ) {
                        Text(
                            if (languageState.value == AppLanguage.ZH)
                                "导出训练结果 CSV"
                            else
                                "Export training result CSV",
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
        language: AppLanguage,
    ): String {
        val header = if (language == AppLanguage.ZH) {
            listOf(
                "时间戳",
                "Android版本",
                "App版本",
                "训练后端",
                "精度",
                "词表大小",
                "隐藏维度",
                "序列长度",
                "迭代次数",
                "耗时秒",
                "有效token数",
                "有效token每秒",
                "初始loss",
                "最终loss",
                "前向秒",
                "反向秒",
                "优化器秒",
                "校验和",
                "电量百分比",
                "充电中",
                "运行时最大内存MB",
            )
        } else {
            listOf(
                "timestamp",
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
                "forward_seconds",
                "backward_seconds",
                "optimizer_seconds",
                "checksum",
                "battery_percent",
                "charging",
                "runtime_max_memory_mb",
            )
        }.joinToString(",")

        val (batteryPercent, charging) = batteryStatus()
        val runtimeMaxMemoryMb =
            Runtime.getRuntime().maxMemory() / 1024L / 1024L
        val values = listOf(
            timestamp,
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
            "%.6f".format(Locale.US, result.forwardSeconds),
            "%.6f".format(Locale.US, result.backwardSeconds),
            "%.6f".format(Locale.US, result.optimizerSeconds),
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
