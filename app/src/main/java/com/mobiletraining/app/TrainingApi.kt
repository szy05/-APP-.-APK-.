package com.mobiletraining.app

import android.content.ContentResolver
import android.net.Uri
import org.json.JSONException
import org.json.JSONObject
import java.io.DataOutputStream
import java.io.IOException
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.charset.StandardCharsets

class TrainingApi(
    baseUrl: String,
    private val token: String,
) {
    private val baseUrl = normalizeBaseUrl(baseUrl)

    fun health(): JSONObject = requestJson("GET", "/v1/health")

    fun uploadModel(
        resolver: ContentResolver,
        uri: Uri,
        license: String,
        source: String,
    ): JSONObject =
        upload(
            resolver = resolver,
            uri = uri,
            route = "/v1/models",
            license = license,
            source = source,
        )

    fun uploadDataset(
        resolver: ContentResolver,
        uri: Uri,
        license: String,
        source: String,
    ): JSONObject =
        upload(
            resolver = resolver,
            uri = uri,
            route = "/v1/datasets",
            license = license,
            source = source,
        )

    fun createJob(modelId: String, datasetId: String, config: JSONObject): JSONObject =
        requestJson(
            method = "POST",
            route = "/v1/jobs",
            body = JSONObject()
                .put("model_id", modelId)
                .put("dataset_id", datasetId)
                .put("config", config),
        )

    fun getJob(jobId: String): JSONObject =
        requestJson("GET", "/v1/jobs/${encodePathSegment(jobId)}")

    fun cancelJob(jobId: String): JSONObject =
        requestJson("POST", "/v1/jobs/${encodePathSegment(jobId)}/cancel")

    fun eraseJob(jobId: String): JSONObject =
        requestJson("DELETE", "/v1/jobs/${encodePathSegment(jobId)}")

    fun downloadArtifact(
        jobId: String,
        kind: String,
        output: OutputStream,
    ) {
        require(kind == "adapter_gguf" || kind == "merged_gguf") {
            "Unknown GGUF artifact."
        }
        val connection = openConnection(
            "GET",
            "/v1/jobs/${encodePathSegment(jobId)}/artifacts/$kind",
        )
        try {
            checkResponse(connection)
            connection.inputStream.use { input -> input.copyTo(output, DEFAULT_BUFFER_SIZE) }
            output.flush()
        } finally {
            connection.disconnect()
        }
    }

    private fun upload(
        resolver: ContentResolver,
        uri: Uri,
        route: String,
        license: String,
        source: String,
    ): JSONObject {
        require(license.isNotBlank()) { "Model and dataset license are required." }
        require(source.isNotBlank()) { "Model and dataset source are required." }
        val boundary = "MobileTraining-${System.nanoTime()}"
        val connection = openConnection("POST", route).apply {
            doOutput = true
            setChunkedStreamingMode(CHUNK_BYTES)
            setRequestProperty(
                "Content-Type",
                "multipart/form-data; boundary=$boundary",
            )
        }
        try {
            DataOutputStream(connection.outputStream).use { output ->
                writeField(output, boundary, "license_name", license)
                writeField(output, boundary, "source", source)
                val fileName = safeFileName(uri)
                output.writeBytes("--$boundary\r\n")
                output.writeBytes(
                    "Content-Disposition: form-data; name=\"file\"; filename=\"$fileName\"\r\n",
                )
                output.writeBytes("Content-Type: application/octet-stream\r\n\r\n")
                val input = resolver.openInputStream(uri)
                    ?: throw IOException("The selected file could not be opened.")
                input.use { it.copyTo(output, CHUNK_BYTES) }
                output.writeBytes("\r\n--$boundary--\r\n")
            }
            return readJsonResponse(connection)
        } finally {
            connection.disconnect()
        }
    }

    private fun writeField(
        output: DataOutputStream,
        boundary: String,
        name: String,
        value: String,
    ) {
        val safeValue = value.trim()
        require(!safeValue.contains('\r') && !safeValue.contains('\n')) {
            "Metadata fields cannot contain line breaks."
        }
        output.writeBytes("--$boundary\r\n")
        output.writeBytes("Content-Disposition: form-data; name=\"$name\"\r\n\r\n")
        output.write(safeValue.toByteArray(StandardCharsets.UTF_8))
        output.writeBytes("\r\n")
    }

    private fun requestJson(
        method: String,
        route: String,
        body: JSONObject? = null,
    ): JSONObject {
        val connection = openConnection(method, route)
        try {
            if (body != null) {
                connection.doOutput = true
                connection.setRequestProperty("Content-Type", "application/json")
                connection.outputStream.use {
                    it.write(body.toString().toByteArray(StandardCharsets.UTF_8))
                }
            }
            return readJsonResponse(connection)
        } finally {
            connection.disconnect()
        }
    }

    private fun openConnection(method: String, route: String): HttpURLConnection {
        val connection = URL("$baseUrl$route").openConnection() as HttpURLConnection
        connection.requestMethod = method
        connection.connectTimeout = CONNECT_TIMEOUT_MS
        connection.readTimeout = READ_TIMEOUT_MS
        connection.setRequestProperty("Authorization", "Bearer $token")
        connection.setRequestProperty("Accept", "application/json")
        return connection
    }

    private fun readJsonResponse(connection: HttpURLConnection): JSONObject {
        checkResponse(connection)
        val body = connection.inputStream.bufferedReader(StandardCharsets.UTF_8).use {
            it.readText()
        }
        return JSONObject(body)
    }

    private fun checkResponse(connection: HttpURLConnection) {
        val code = connection.responseCode
        if (code in 200..299) return
        val response = connection.errorStream?.bufferedReader(StandardCharsets.UTF_8)?.use {
            it.readText()
        }.orEmpty()
        val detail = try {
            JSONObject(response).optString("detail").ifBlank { response }
        } catch (_: JSONException) {
            response
        }
        throw IOException("Training service returned HTTP $code: ${detail.ifBlank { "Request failed" }}")
    }

    private fun safeFileName(uri: Uri): String {
        val name = uri.lastPathSegment
            ?.substringAfterLast('/')
            ?.replace("\"", "_")
            ?.replace("\r", "_")
            ?.replace("\n", "_")
            ?.takeLast(120)
            .orEmpty()
        return name.ifBlank { "upload.bin" }
    }

    private fun normalizeBaseUrl(value: String): String {
        val normalized = value.trim().trimEnd('/')
        val url = Uri.parse(normalized)
        require(url.scheme.equals("https", ignoreCase = true) && !url.host.isNullOrBlank()) {
            "Training server URL must use HTTPS and include a valid host."
        }
        require(
            (url.path.isNullOrBlank() || url.path == "/") &&
                url.query == null &&
                url.fragment == null &&
                url.userInfo == null,
        ) {
            "Training server URL must contain only an HTTPS scheme and host."
        }
        return normalized
    }

    private fun encodePathSegment(value: String): String =
        Uri.encode(value)

    companion object {
        private const val CHUNK_BYTES = 64 * 1024
        private const val CONNECT_TIMEOUT_MS = 30_000
        private const val READ_TIMEOUT_MS = 120_000
    }
}
