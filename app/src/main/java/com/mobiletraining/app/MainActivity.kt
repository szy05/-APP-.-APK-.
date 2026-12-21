package com.mobiletraining.app

import android.net.Uri
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONException
import org.json.JSONObject
import java.io.IOException

private enum class AppLanguage {
    ZH,
    EN,
}

class MainActivity : ComponentActivity() {
    private val modelUri = mutableStateOf<Uri?>(null)
    private val datasetUri = mutableStateOf<Uri?>(null)
    private val job = mutableStateOf<JSONObject?>(null)
    private var pendingArtifactKind: String? = null
    private var sessionToken = ""
    private val preferences by lazy {
        getSharedPreferences("mobile_training_preferences", MODE_PRIVATE)
    }

    private val modelPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            modelUri.value = uri?.also(::persistReadPermission)
        }

    private val datasetPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            datasetUri.value = uri?.also(::persistReadPermission)
        }

    private val artifactSaver =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/octet-stream")) { uri ->
            val kind = pendingArtifactKind
            pendingArtifactKind = null
            val currentJobId = job.value?.optString("id").orEmpty()
            if (uri == null || kind == null || currentJobId.isBlank()) return@registerForActivityResult
            lifecycleScope.launch {
                try {
                    withContext(Dispatchers.IO) {
                        val output = contentResolver.openOutputStream(uri)
                            ?: throw IOException("Could not open the selected destination.")
                        output.use {
                            newApi(
                                preferences.getString("server_url", "").orEmpty(),
                                sessionToken,
                            ).downloadArtifact(currentJobId, kind, it)
                        }
                    }
                    showToast(if (isChinese()) "GGUF 已保存" else "GGUF saved")
                } catch (error: IOException) {
                    showToast(
                        (if (isChinese()) "下载失败：" else "Download failed: ") +
                            (error.message ?: error.javaClass.simpleName),
                    )
                } catch (error: IllegalArgumentException) {
                    showToast(errorMessage(error, isChinese()))
                } catch (error: SecurityException) {
                    showToast(
                        errorMessage(error, isChinese()),
                    )
                } catch (error: JSONException) {
                    showToast(errorMessage(error, isChinese()))
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            val language = remember {
                mutableStateOf(
                    if (preferences.getString("language", "zh") == "en") {
                        AppLanguage.EN
                    } else {
                        AppLanguage.ZH
                    },
                )
            }
            val endpoint = remember {
                mutableStateOf(preferences.getString("server_url", "") ?: "")
            }
            val token = remember { mutableStateOf("") }
            val modelLicense = remember { mutableStateOf("") }
            val modelSource = remember { mutableStateOf("") }
            val datasetLicense = remember { mutableStateOf("") }
            val datasetSource = remember { mutableStateOf("") }
            val epochs = remember { mutableStateOf("1") }
            val batchSize = remember { mutableStateOf("1") }
            val sequenceLength = remember { mutableStateOf("512") }
            val accumulation = remember { mutableStateOf("8") }
            val rank = remember { mutableStateOf("8") }
            val learningRate = remember { mutableStateOf("0.0002") }
            val busy = remember { mutableStateOf(false) }
            val confirmErase = remember { mutableStateOf(false) }
            val status = remember {
                mutableStateOf(if (language.value == AppLanguage.ZH) "尚未连接训练服务" else "Training service not connected")
            }
            val currentJob = job.value
            val currentStatus = currentJob?.optString("status").orEmpty()
            val isActive = currentStatus in setOf(
                "queued",
                "loading",
                "training",
                "exporting",
                "cancelling",
            )
            val finished = currentStatus == "completed"
            val terminal = currentStatus in setOf("completed", "failed", "cancelled")
            val chinese = language.value == AppLanguage.ZH

            MaterialTheme {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(20.dp)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            colors = languageButtonColors(chinese, true),
                            onClick = {
                                language.value = AppLanguage.ZH
                                preferences.edit().putString("language", "zh").apply()
                            },
                        ) {
                            Text("中文")
                        }
                        Button(
                            colors = languageButtonColors(chinese, false),
                            onClick = {
                                language.value = AppLanguage.EN
                                preferences.edit().putString("language", "en").apply()
                            },
                        ) {
                            Text("English")
                        }
                    }
                    Text(
                        if (chinese) "Qwen GGUF 真正 LoRA 训练" else "Qwen GGUF LoRA Training",
                        style = MaterialTheme.typography.headlineSmall,
                    )
                    Text(
                        if (chinese) {
                            "训练在你配置的 PC/云端 CUDA GPU 上真实执行；手机仅负责管理。只接受支持的 Qwen2/Qwen2.5 文本 GGUF，不提供演示训练。"
                        } else {
                            "Training runs on the configured PC/cloud CUDA GPU; this phone manages jobs only. Supported Qwen2/Qwen2.5 text GGUFs only. No demo training."
                        },
                        style = MaterialTheme.typography.bodyMedium,
                    )

                    OutlinedTextField(
                        value = endpoint.value,
                        onValueChange = { endpoint.value = it },
                        modifier = Modifier.fillMaxWidth(),
                        label = { Text(if (chinese) "训练服务 HTTPS 地址" else "Training service HTTPS URL") },
                        placeholder = { Text("https://your-training-host.example") },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                        enabled = !busy.value,
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = token.value,
                        onValueChange = {
                            token.value = it
                            sessionToken = it
                        },
                        modifier = Modifier.fillMaxWidth(),
                        label = { Text(if (chinese) "服务访问令牌（不会保存）" else "Service token (not saved)") },
                        visualTransformation = PasswordVisualTransformation(),
                        enabled = !busy.value,
                        singleLine = true,
                    )
                    OutlinedButton(
                        enabled = !busy.value,
                        onClick = {
                            lifecycleScope.launch {
                                try {
                                    val api = newApi(endpoint.value, token.value)
                                    val response = withContext(Dispatchers.IO) { api.health() }
                                    val info = response.optString("training")
                                    val freeMemoryGb =
                                        response.optLong("free_gpu_memory_bytes") /
                                            1024.0 / 1024.0 / 1024.0
                                    status.value =
                                        if (chinese) {
                                            "训练服务和 CUDA 已就绪：$info · 可用 GPU 内存 %.1f GB".format(freeMemoryGb)
                                        } else {
                                            "Training service and CUDA are ready: $info · %.1f GB free GPU memory".format(freeMemoryGb)
                                        }
                                    preferences.edit().putString("server_url", endpoint.value.trim()).apply()
                                } catch (error: IOException) {
                                    status.value = errorMessage(error, chinese)
                                } catch (error: IllegalArgumentException) {
                                    status.value = errorMessage(error, chinese)
                                } catch (error: SecurityException) {
                                    status.value = errorMessage(error, chinese)
                                } catch (error: JSONException) {
                                    status.value = errorMessage(error, chinese)
                                }
                            }
                        },
                    ) {
                        Text(if (chinese) "测试真实训练服务" else "Test training service")
                    }

                    Text(
                        if (chinese) "模型文件与许可信息" else "Model file and license",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    OutlinedButton(
                        enabled = !busy.value,
                        onClick = { modelPicker.launch(arrayOf("application/octet-stream", "*/*")) },
                    ) {
                        Text(
                            modelUri.value?.let { displayName(it) }
                                ?: if (chinese) "选择 Qwen GGUF" else "Select Qwen GGUF",
                        )
                    }
                    OutlinedTextField(
                        value = modelLicense.value,
                        onValueChange = { modelLicense.value = it },
                        label = { Text(if (chinese) "模型许可证" else "Model license") },
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !busy.value,
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = modelSource.value,
                        onValueChange = { modelSource.value = it },
                        label = { Text(if (chinese) "模型来源" else "Model source") },
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !busy.value,
                        singleLine = true,
                    )

                    Text(
                        if (chinese) "JSONL 训练数据与许可信息" else "JSONL training data and license",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    OutlinedButton(
                        enabled = !busy.value,
                        onClick = { datasetPicker.launch(arrayOf("application/json", "text/*", "*/*")) },
                    ) {
                        Text(
                            datasetUri.value?.let { displayName(it) }
                                ?: if (chinese) "选择 UTF-8 JSONL" else "Select UTF-8 JSONL",
                        )
                    }
                    OutlinedTextField(
                        value = datasetLicense.value,
                        onValueChange = { datasetLicense.value = it },
                        label = { Text(if (chinese) "数据许可证" else "Dataset license") },
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !busy.value,
                        singleLine = true,
                    )
                    OutlinedTextField(
                        value = datasetSource.value,
                        onValueChange = { datasetSource.value = it },
                        label = { Text(if (chinese) "数据来源" else "Dataset source") },
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !busy.value,
                        singleLine = true,
                    )
                    Text(
                        if (chinese) "JSONL 每行必须含有非空 text 字段；仅使用你有权用于训练的数据。" else "Each JSONL line must contain non-empty text. Use only data you are authorized to train on.",
                        style = MaterialTheme.typography.bodySmall,
                    )

                    Text(
                        if (chinese) "LoRA 参数" else "LoRA parameters",
                        style = MaterialTheme.typography.titleMedium,
                    )
                    NumericField(epochs.value, { epochs.value = it }, if (chinese) "轮数（1–10）" else "Epochs (1–10)", busy.value)
                    NumericField(batchSize.value, { batchSize.value = it }, if (chinese) "批次大小（1–8）" else "Batch size (1–8)", busy.value)
                    NumericField(sequenceLength.value, { sequenceLength.value = it }, if (chinese) "序列长度（32–4096）" else "Sequence length (32–4096)", busy.value)
                    NumericField(accumulation.value, { accumulation.value = it }, if (chinese) "梯度累积（1–128）" else "Gradient accumulation (1–128)", busy.value)
                    NumericField(rank.value, { rank.value = it }, if (chinese) "LoRA rank（1–64）" else "LoRA rank (1–64)", busy.value)
                    OutlinedTextField(
                        value = learningRate.value,
                        onValueChange = { learningRate.value = it },
                        label = { Text(if (chinese) "学习率（0.000001–0.005）" else "Learning rate (0.000001–0.005)") },
                        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                        modifier = Modifier.fillMaxWidth(),
                        enabled = !busy.value,
                        singleLine = true,
                    )

                    Button(
                        enabled = !busy.value && !isActive,
                        onClick = {
                            val model = modelUri.value
                            val dataset = datasetUri.value
                            if (model == null || dataset == null) {
                                status.value = if (chinese) "请先选择模型和数据文件" else "Select both a model and dataset first"
                                return@Button
                            }
                            if (modelLicense.value.isBlank() || modelSource.value.isBlank() ||
                                datasetLicense.value.isBlank() || datasetSource.value.isBlank()
                            ) {
                                status.value = if (chinese) "请填写模型和数据的许可证及来源" else "Provide the model and dataset licenses and sources"
                                return@Button
                            }
                            val config = createTrainingConfig(
                                epochs.value,
                                batchSize.value,
                                sequenceLength.value,
                                accumulation.value,
                                rank.value,
                                learningRate.value,
                            )
                            if (config == null) {
                                status.value = if (chinese) "训练参数格式错误或超出范围" else "Invalid or out-of-range training parameters"
                                return@Button
                            }
                            lifecycleScope.launch {
                                busy.value = true
                                status.value =
                                    if (chinese) "正在检查 GPU 训练服务…" else "Checking GPU training service…"
                                try {
                                    val api = newApi(endpoint.value, token.value)
                                    withContext(Dispatchers.IO) { api.health() }
                                    preferences.edit()
                                        .putString("server_url", endpoint.value.trim())
                                        .apply()
                                    sessionToken = token.value
                                    status.value =
                                        if (chinese) "GPU 就绪，正在上传模型和训练数据…" else "GPU ready; uploading model and training data…"
                                    val modelRecord = withContext(Dispatchers.IO) {
                                        api.uploadModel(contentResolver, model, modelLicense.value, modelSource.value)
                                    }
                                    val datasetRecord = withContext(Dispatchers.IO) {
                                        api.uploadDataset(contentResolver, dataset, datasetLicense.value, datasetSource.value)
                                    }
                                    val created = withContext(Dispatchers.IO) {
                                        api.createJob(
                                            modelRecord.getString("id"),
                                            datasetRecord.getString("id"),
                                            config,
                                        )
                                    }
                                    job.value = created
                                    preferences.edit().putString("last_job_id", created.getString("id")).apply()
                                    pollJob(api, created.getString("id"), status, chinese)
                                } catch (error: IOException) {
                                    status.value = errorMessage(error, chinese)
                                } catch (error: IllegalArgumentException) {
                                    status.value = errorMessage(error, chinese)
                                } catch (error: SecurityException) {
                                    status.value = errorMessage(error, chinese)
                                } catch (error: JSONException) {
                                    status.value = errorMessage(error, chinese)
                                } finally {
                                    busy.value = false
                                }
                            }
                        },
                    ) {
                        Text(if (chinese) "上传并开始真实 LoRA 训练" else "Upload and start real LoRA training")
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(
                            enabled = isActive,
                            onClick = {
                                val jobId = job.value?.optString("id").orEmpty()
                                lifecycleScope.launch {
                                    try {
                                        val response = withContext(Dispatchers.IO) {
                                            newApi(endpoint.value, token.value).cancelJob(jobId)
                                        }
                                        job.value = response
                                        status.value = if (chinese) "已向训练服务发送取消请求" else "Cancellation requested from training service"
                                    } catch (error: IOException) {
                                        status.value = errorMessage(error, chinese)
                                    } catch (error: IllegalArgumentException) {
                                        status.value = errorMessage(error, chinese)
                                    } catch (error: SecurityException) {
                                        status.value = errorMessage(error, chinese)
                                    } catch (error: JSONException) {
                                        status.value = errorMessage(error, chinese)
                                    }
                                }
                            },
                        ) {
                            Text(if (chinese) "取消训练" else "Cancel training")
                        }
                        OutlinedButton(
                            enabled = !busy.value &&
                                (job.value != null ||
                                    !preferences.getString("last_job_id", "").isNullOrBlank()),
                            onClick = {
                                val jobId = job.value?.optString("id")
                                    ?: preferences.getString("last_job_id", "").orEmpty()
                                lifecycleScope.launch {
                                    try {
                                        val response = withContext(Dispatchers.IO) {
                                            newApi(endpoint.value, token.value).getJob(jobId)
                                        }
                                        job.value = response
                                        status.value = formatJobStatus(response, chinese)
                                    } catch (error: IOException) {
                                        status.value = errorMessage(error, chinese)
                                    } catch (error: IllegalArgumentException) {
                                        status.value = errorMessage(error, chinese)
                                    } catch (error: SecurityException) {
                                        status.value = errorMessage(error, chinese)
                                    } catch (error: JSONException) {
                                        status.value = errorMessage(error, chinese)
                                    }
                                }
                            },
                        ) {
                            Text(if (chinese) "刷新任务状态" else "Refresh job status")
                        }
                    }

                    if (busy.value || isActive) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    }
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Text(
                                if (chinese) "训练服务状态" else "Training service status",
                                style = MaterialTheme.typography.titleMedium,
                            )
                            Text(status.value)
                            currentJob?.let { Text(formatJobStatus(it, chinese)) }
                        }
                    }
                    if (finished) {
                        Text(
                            if (chinese) "训练输出（服务端已完成 GGUF 格式和加载检查）" else "Training outputs (GGUF validation and load check passed on the server)",
                            style = MaterialTheme.typography.titleMedium,
                        )
                        OutlinedButton(
                            onClick = { saveArtifact("adapter_gguf", "qwen-lora-adapter.gguf") },
                        ) {
                            Text(if (chinese) "保存 LoRA adapter GGUF" else "Save LoRA adapter GGUF")
                        }
                        OutlinedButton(
                            onClick = { saveArtifact("merged_gguf", "qwen-merged.gguf") },
                        ) {
                            Text(if (chinese) "保存独立运行的合并 GGUF" else "Save standalone merged GGUF")
                        }
                    }
                    if (terminal) {
                        OutlinedButton(onClick = { confirmErase.value = true }) {
                            Text(
                                if (chinese) {
                                    "清理服务器上的模型、数据和结果"
                                } else {
                                    "Delete server model, data, and results"
                                },
                            )
                        }
                    }
                    if (confirmErase.value) {
                        AlertDialog(
                            onDismissRequest = { confirmErase.value = false },
                            title = {
                                Text(if (chinese) "删除服务器文件？" else "Delete server files?")
                            },
                            text = {
                                Text(
                                    if (chinese) {
                                        "这会删除该任务上传的 GGUF、JSONL、训练检查点和导出结果；此操作无法撤销。"
                                    } else {
                                        "This removes the uploaded GGUF, JSONL, training checkpoints, and exported results for this job. This cannot be undone."
                                    },
                                )
                            },
                            confirmButton = {
                                Button(
                                    onClick = {
                                        confirmErase.value = false
                                        val jobId = job.value?.optString("id").orEmpty()
                                        lifecycleScope.launch {
                                            try {
                                                withContext(Dispatchers.IO) {
                                                    newApi(endpoint.value, token.value).eraseJob(jobId)
                                                }
                                                job.value = null
                                                preferences.edit().remove("last_job_id").apply()
                                                status.value =
                                                    if (chinese) "服务器上的任务文件已删除" else "Server job files deleted"
                                            } catch (error: IOException) {
                                                status.value = errorMessage(error, chinese)
                                            } catch (error: IllegalArgumentException) {
                                                status.value = errorMessage(error, chinese)
                                            } catch (error: SecurityException) {
                                                status.value = errorMessage(error, chinese)
                                            } catch (error: JSONException) {
                                                status.value = errorMessage(error, chinese)
                                            }
                                        }
                                    },
                                ) {
                                    Text(if (chinese) "删除" else "Delete")
                                }
                            },
                            dismissButton = {
                                OutlinedButton(onClick = { confirmErase.value = false }) {
                                    Text(if (chinese) "取消" else "Cancel")
                                }
                            },
                        )
                    }
                }
            }
        }
    }

    private suspend fun pollJob(
        api: TrainingApi,
        jobId: String,
        status: androidx.compose.runtime.MutableState<String>,
        chinese: Boolean,
    ) {
        while (true) {
            val response = withContext(Dispatchers.IO) { api.getJob(jobId) }
            job.value = response
            status.value = formatJobStatus(response, chinese)
            when (response.optString("status")) {
                "completed", "failed", "cancelled" -> return
            }
            delay(2_000)
        }
    }

    private fun saveArtifact(kind: String, fileName: String) {
        pendingArtifactKind = kind
        artifactSaver.launch(fileName)
    }

    private fun newApi(url: String, accessToken: String): TrainingApi {
        require(accessToken.length >= 32) {
            if (isChinese()) "访问令牌至少需要 32 个字符" else "Access token must be at least 32 characters"
        }
        return TrainingApi(url, accessToken)
    }

    private fun formatJobStatus(job: JSONObject, chinese: Boolean): String {
        val rawStatus = job.optString("status", "unknown")
        val step = job.optInt("step", 0)
        val total = job.optInt("total_steps", 0)
        val loss = if (job.isNull("loss")) null else job.optDouble("loss")
        val freeGpuMemory = job.optLong("free_gpu_memory_bytes", 0L)
        val statusLabel = when (rawStatus) {
            "queued" -> if (chinese) "排队中" else "Queued"
            "loading" -> if (chinese) "正在加载模型" else "Loading model"
            "training" -> if (chinese) "训练中" else "Training"
            "exporting" -> if (chinese) "正在导出并验证 GGUF" else "Exporting and validating GGUF"
            "cancelling" -> if (chinese) "正在取消" else "Cancelling"
            "completed" -> if (chinese) "训练与导出完成" else "Training and export complete"
            "cancelled" -> if (chinese) "已取消" else "Cancelled"
            "failed" -> if (chinese) "失败" else "Failed"
            else -> rawStatus
        }
        return buildString {
            append(statusLabel)
            if (total > 0) append(" · $step/$total")
            if (loss != null && loss.isFinite()) append(" · loss %.5f".format(loss))
            if (freeGpuMemory > 0) {
                append(" · ")
                append(if (chinese) "可用 GPU 内存 " else "Free GPU memory ")
                append("%.1f GB".format(freeGpuMemory / 1024.0 / 1024.0 / 1024.0))
            }
            if (rawStatus == "failed") {
                val error = job.optString("error")
                if (error.isNotBlank()) append("\n$error")
            }
            if (rawStatus == "completed") {
                val result = job.optJSONObject("result")
                result?.let {
                    append("\n")
                    append(if (chinese) "模型架构：" else "Architecture: ")
                    append(it.optString("architecture"))
                    append(" · ")
                    append(if (chinese) "训练步数：" else "Steps: ")
                    append(it.optInt("steps_completed"))
                }
            }
        }
    }

    private fun createTrainingConfig(
        epochs: String,
        batchSize: String,
        sequenceLength: String,
        accumulation: String,
        rank: String,
        learningRate: String,
    ): JSONObject? {
        val parsed = listOf(
            epochs.toIntOrNull(),
            batchSize.toIntOrNull(),
            sequenceLength.toIntOrNull(),
            accumulation.toIntOrNull(),
            rank.toIntOrNull(),
        )
        val lr = learningRate.toDoubleOrNull()
        if (parsed.any { it == null } || lr == null || !lr.isFinite()) return null
        val values = parsed.map { it ?: return null }
        if (
            values[0] !in 1..10 || values[1] !in 1..8 ||
            values[2] !in 32..4096 || values[3] !in 1..128 ||
            values[4] !in 1..64 || lr !in 0.000001..0.005
        ) return null
        return JSONObject()
            .put("epochs", values[0])
            .put("batch_size", values[1])
            .put("max_seq_length", values[2])
            .put("gradient_accumulation_steps", values[3])
            .put("rank", values[4])
            .put("lora_alpha", values[4] * 2)
            .put("learning_rate", lr)
            .put("merged_quantization", "q4_k_m")
    }

    private fun persistReadPermission(uri: Uri): Uri {
        try {
            contentResolver.takePersistableUriPermission(
                uri,
                android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        } catch (_: SecurityException) {
            // Some document providers grant a temporary read permission only.
        }
        return uri
    }

    private fun displayName(uri: Uri): String =
        uri.lastPathSegment?.substringAfterLast('/') ?: uri.toString()

    private fun showToast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }

    private fun isChinese(): Boolean =
        preferences.getString("language", "zh") != "en"

    private fun errorMessage(error: Exception, chinese: Boolean): String =
        (if (chinese) "操作失败：" else "Operation failed: ") +
            (error.message ?: error.javaClass.simpleName)

    @androidx.compose.runtime.Composable
    private fun languageButtonColors(chinese: Boolean, zhButton: Boolean) =
        ButtonDefaults.buttonColors(
            containerColor = if (chinese == zhButton) {
                MaterialTheme.colorScheme.primary
            } else {
                MaterialTheme.colorScheme.surfaceVariant
            },
            contentColor = if (chinese == zhButton) {
                MaterialTheme.colorScheme.onPrimary
            } else {
                MaterialTheme.colorScheme.onSurfaceVariant
            },
        )

}

@androidx.compose.runtime.Composable
private fun NumericField(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    disabled: Boolean,
) {
    OutlinedTextField(
        value = value,
        onValueChange = { onValueChange(it.filter(Char::isDigit).take(5)) },
        label = { Text(label) },
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
        modifier = Modifier.fillMaxWidth(),
        enabled = !disabled,
        singleLine = true,
    )
}
