package com.mobiletraining.app

import android.Manifest
import android.content.ClipData
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.BatteryManager
import android.content.IntentFilter
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.lifecycleScope
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.io.IOException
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
    private val lastCsvUri = mutableStateOf<Uri?>(null)
    private val serviceActive = mutableStateOf(false)
    private val preferences by lazy {
        getSharedPreferences("mobile_training_preferences", MODE_PRIVATE)
    }

    private val notificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    private val csvExport =
        registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
            val csv = pendingCsv ?: return@registerForActivityResult
            pendingCsv = null
            if (uri == null) {
                Toast.makeText(
                    this,
                    if (AppLanguage.fromCode(preferences.getString("language", "zh") ?: "zh") ==
                        AppLanguage.ZH
                    ) "已取消导出" else "Export cancelled",
                    Toast.LENGTH_SHORT,
                ).show()
                return@registerForActivityResult
            }
            try {
                val output = contentResolver.openOutputStream(uri)
                    ?: throw IOException("Could not open the selected destination")
                output.use { it.write(csv.toByteArray(Charsets.UTF_8)) }
                lastCsvUri.value = uri
                Toast.makeText(
                    this,
                    if (AppLanguage.fromCode(preferences.getString("language", "zh") ?: "zh") ==
                        AppLanguage.ZH
                    ) "CSV 已保存" else "CSV saved",
                    Toast.LENGTH_SHORT,
                ).show()
            } catch (error: IOException) {
                Toast.makeText(
                    this,
                    if (AppLanguage.fromCode(preferences.getString("language", "zh") ?: "zh") ==
                        AppLanguage.ZH
                    ) "导出失败：${error.localizedMessage ?: "写入文件失败"}"
                    else "Export failed: ${error.localizedMessage ?: "Could not write file"}",
                    Toast.LENGTH_LONG,
                ).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val language = AppLanguage.fromCode(
            preferences.getString("language", "zh") ?: "zh",
        )
        serviceActive.value = preferences.getBoolean("service_active", false)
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
            val vocabSize = remember {
                mutableStateOf(preferences.getString("vocab_size", "128") ?: "128")
            }
            val hiddenSize = remember {
                mutableStateOf(preferences.getString("hidden_size", "16") ?: "16")
            }
            val sequenceLength = remember {
                mutableStateOf(preferences.getString("sequence_length", "64") ?: "64")
            }
            val iterations = remember {
                mutableStateOf(preferences.getString("iterations", "200") ?: "200")
            }
            val isRunning = remember { mutableStateOf(false) }
            val isTrainingRunning = remember { mutableStateOf(false) }
            val applyPreset: (String, String, String, String) -> Unit =
                { vocab, hidden, sequence, steps ->
                    vocabSize.value = vocab
                    hiddenSize.value = hidden
                    sequenceLength.value = sequence
                    iterations.value = steps
                    preferences.edit()
                        .putString("vocab_size", vocab)
                        .putString("hidden_size", hidden)
                        .putString("sequence_length", sequence)
                        .putString("iterations", steps)
                        .apply()
                }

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
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Start,
                    ) {
                        Button(
                            enabled = !isRunning.value,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (languageState.value == AppLanguage.ZH)
                                    MaterialTheme.colorScheme.primary
                                else
                                    MaterialTheme.colorScheme.surfaceVariant,
                                contentColor = if (languageState.value == AppLanguage.ZH)
                                    MaterialTheme.colorScheme.onPrimary
                                else
                                    MaterialTheme.colorScheme.onSurfaceVariant,
                            ),
                            onClick = {
                                languageState.value = AppLanguage.ZH
                                preferences.edit().putString("language", "zh").apply()
                                if (!isRunning.value) status.value = "准备就绪"
                            },
                        ) {
                            Text("中文")
                        }
                        Spacer(
                            modifier = Modifier.padding(horizontal = 4.dp),
                        )
                        Button(
                            enabled = !isRunning.value,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (languageState.value == AppLanguage.EN)
                                    MaterialTheme.colorScheme.primary
                                else
                                    MaterialTheme.colorScheme.surfaceVariant,
                                contentColor = if (languageState.value == AppLanguage.EN)
                                    MaterialTheme.colorScheme.onPrimary
                                else
                                    MaterialTheme.colorScheme.onSurfaceVariant,
                            ),
                            onClick = {
                                languageState.value = AppLanguage.EN
                                preferences.edit().putString("language", "en").apply()
                                if (!isRunning.value) status.value = "Ready"
                            },
                        ) {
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
                            "训练在后台线程运行。当前支持 CPU FP32；GPU 与检查点续训尚未启用。"
                        else
                            "Training runs off the UI thread. CPU FP32 is supported; GPU and checkpointing are not enabled.",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        if (languageState.value == AppLanguage.ZH)
                            "实验配置"
                        else
                            "Experiment configuration",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            enabled = !isRunning.value,
                            onClick = { applyPreset("128", "16", "64", "200") },
                        ) {
                            Text(if (languageState.value == AppLanguage.ZH) "小型" else "Small")
                        }
                        OutlinedButton(
                            enabled = !isRunning.value,
                            onClick = { applyPreset("256", "32", "128", "200") },
                        ) {
                            Text(if (languageState.value == AppLanguage.ZH) "中型" else "Medium")
                        }
                        OutlinedButton(
                            enabled = !isRunning.value,
                            onClick = { applyPreset("512", "64", "256", "200") },
                        ) {
                            Text(if (languageState.value == AppLanguage.ZH) "大型" else "Large")
                        }
                        OutlinedButton(
                            enabled = !isRunning.value,
                            onClick = { applyPreset("128", "16", "64", "200") },
                        ) {
                            Text(if (languageState.value == AppLanguage.ZH) "重置" else "Reset")
                        }
                    }
                    OutlinedTextField(
                        value = vocabSize.value,
                        onValueChange = {
                            val value = it.filter(Char::isDigit).take(5)
                            vocabSize.value = value
                            preferences.edit().putString("vocab_size", value).apply()
                        },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "词表大小"
                                else
                                    "Vocabulary size",
                            )
                        },
                        supportingText = {
                            Text(if (languageState.value == AppLanguage.ZH) "范围：8–4096" else "Range: 8–4096")
                        },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        enabled = !isRunning.value,
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = hiddenSize.value,
                        onValueChange = {
                            val value = it.filter(Char::isDigit).take(3)
                            hiddenSize.value = value
                            preferences.edit().putString("hidden_size", value).apply()
                        },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "隐藏维度"
                                else
                                    "Hidden size",
                            )
                        },
                        supportingText = {
                            Text(if (languageState.value == AppLanguage.ZH) "范围：4–256，且必须是 4 的倍数" else "Range: 4–256, multiple of 4")
                        },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        enabled = !isRunning.value,
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = sequenceLength.value,
                        onValueChange = {
                            val value = it.filter(Char::isDigit).take(3)
                            sequenceLength.value = value
                            preferences.edit().putString("sequence_length", value).apply()
                        },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "序列长度"
                                else
                                    "Sequence length",
                            )
                        },
                        supportingText = {
                            Text(if (languageState.value == AppLanguage.ZH) "范围：8–512" else "Range: 8–512")
                        },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        enabled = !isRunning.value,
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = iterations.value,
                        onValueChange = {
                            val value = it.filter(Char::isDigit).take(5)
                            iterations.value = value
                            preferences.edit().putString("iterations", value).apply()
                        },
                        label = {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "训练迭代次数"
                                else
                                    "Training iterations",
                            )
                        },
                        supportingText = {
                            Text(if (languageState.value == AppLanguage.ZH) "范围：1–10000" else "Range: 1–10000")
                        },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                        enabled = !isRunning.value,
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
                                    isTrainingRunning.value = true
                                    BenchmarkNative.resetTrainingCancellation()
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
                                                if (trainingResult.value?.cancelled == true)
                                                    "训练已取消"
                                                else
                                                    "训练完成"
                                            else
                                                if (trainingResult.value?.cancelled == true)
                                                    "Training cancelled"
                                                else
                                                    "Training complete"
                                    } finally {
                                        isTrainingRunning.value = false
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
                    if (isTrainingRunning.value) {
                        OutlinedButton(
                            onClick = {
                                BenchmarkNative.requestTrainingCancellation()
                                status.value =
                                    if (languageState.value == AppLanguage.ZH)
                                        "正在请求取消；将在当前训练步结束后停止"
                                    else
                                        "Cancellation requested; stopping after current step"
                            },
                        ) {
                            Text(
                                if (languageState.value == AppLanguage.ZH)
                                    "取消训练"
                                else
                                    "Cancel training",
                            )
                        }
                    }
                    Button(
                        enabled = !isRunning.value,
                        onClick = {
                            if (serviceActive.value) {
                                stopService(Intent(this@MainActivity, TrainingService::class.java))
                                serviceActive.value = false
                                preferences.edit().putBoolean("service_active", false).apply()
                                status.value =
                                    if (languageState.value == AppLanguage.ZH)
                                        "前台服务已停止"
                                    else
                                        "Foreground service stopped"
                            } else {
                                requestNotificationPermission()
                                startForegroundService(
                                    Intent(this@MainActivity, TrainingService::class.java),
                                )
                                serviceActive.value = true
                                preferences.edit().putBoolean("service_active", true).apply()
                                status.value =
                                    if (languageState.value == AppLanguage.ZH)
                                        "演示前台服务已启动（不代表正在训练）"
                                    else
                                        "Foreground demo started (training has not started)"
                            }
                        },
                    ) {
                        Text(
                            when {
                                languageState.value == AppLanguage.ZH && serviceActive.value ->
                                    "停止前台服务"
                                languageState.value == AppLanguage.ZH ->
                                    "启动前台服务演示"
                                serviceActive.value -> "Stop foreground service"
                                else -> "Start foreground service demo"
                            },
                        )
                    }
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(
                                if (languageState.value == AppLanguage.ZH) "运行状态" else "Run status",
                                style = MaterialTheme.typography.titleMedium,
                            )
                            Text(status.value)
                            if (isRunning.value) {
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            }
                        }
                    }
                    result.value?.let {
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(
                                modifier = Modifier.padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Text(
                                    if (languageState.value == AppLanguage.ZH)
                                        "原生合成基准"
                                    else
                                        "Synthetic native benchmark",
                                    style = MaterialTheme.typography.titleMedium,
                                )
                                Text(
                                    if (languageState.value == AppLanguage.ZH)
                                        "合成单位/秒不是训练 token/s，不可与真实训练吞吐比较。"
                                    else
                                        "Synthetic units/s is not training token/s and cannot be compared to real training throughput.",
                                    style = MaterialTheme.typography.bodySmall,
                                )
                                Text(
                                    if (languageState.value == AppLanguage.ZH)
                                        "耗时：%.3f 秒\n合成单位/秒：%.1f\n校验和：%d"
                                            .format(
                                                it.elapsedSeconds,
                                                it.syntheticUnitsPerSecond,
                                                it.checksum,
                                            )
                                    else
                                        "Elapsed: %.3f s\nSynthetic units/s: %.1f\nChecksum: %d"
                                    .format(
                                        it.elapsedSeconds,
                                        it.syntheticUnitsPerSecond,
                                        it.checksum,
                                    ),
                                )
                            }
                        }
                    }
                    trainingResult.value?.let {
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(
                                modifier = Modifier.padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Text(
                                    if (languageState.value == AppLanguage.ZH)
                                        "真实训练核心"
                                    else
                                        "Real training core",
                                    style = MaterialTheme.typography.titleMedium,
                                )
                                Text(
                                    if (languageState.value == AppLanguage.ZH)
                                        "已完成：${it.completedIterations} 步${if (it.cancelled) "（已取消）" else ""}"
                                    else
                                        "Completed: ${it.completedIterations} steps${if (it.cancelled) " (cancelled)" else ""}",
                                    style = MaterialTheme.typography.bodySmall,
                                )
                                Text(
                                    if (languageState.value == AppLanguage.ZH)
                                        "耗时：%.3f 秒\n有效 token 数：%d\n有效 token/s：%.1f\nLoss：%.4f → %.4f\n前向与 loss：%.3f 秒\n反向：%.3f 秒\nAdamW：%.3f 秒\n校验和：%d"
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
                                            )
                                    else
                                        "Elapsed: %.3f s\nEffective tokens: %d\nEffective token/s: %.1f\nLoss: %.4f → %.4f\nForward + loss: %.3f s\nBackward: %.3f s\nAdamW: %.3f s\nChecksum: %d"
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
                    OutlinedButton(
                        enabled = lastCsvUri.value != null,
                        onClick = {
                            val uri = lastCsvUri.value ?: return@OutlinedButton
                            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                                type = "text/csv"
                                putExtra(Intent.EXTRA_STREAM, uri)
                                clipData = ClipData.newUri(contentResolver, "Training CSV", uri)
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            startActivity(
                                Intent.createChooser(
                                    shareIntent,
                                    if (languageState.value == AppLanguage.ZH)
                                        "分享训练 CSV"
                                    else
                                        "Share training CSV",
                                ),
                            )
                        },
                    ) {
                        Text(
                            if (languageState.value == AppLanguage.ZH)
                                "分享最近导出的 CSV"
                            else
                                "Share latest exported CSV",
                        )
                    }
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        serviceActive.value = preferences.getBoolean("service_active", false)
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
                "已完成迭代次数",
                "已取消",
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
                "completed_iterations",
                "cancelled",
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
            result.completedIterations.toString(),
            result.cancelled.toString(),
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
            values[0] > 4096 ||
            values[1] < 4 ||
            values[1] > 256 ||
            values[1] % 4 != 0 ||
            values[2] < 8 ||
            values[2] > 512 ||
            values[3] < 1 ||
            values[3] > 10000
        ) {
            return null
        }
        return values
    }
}
