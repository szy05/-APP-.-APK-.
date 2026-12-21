import json
import tempfile
import unittest
from pathlib import Path

from backend.validation import (
    ValidationError,
    inspect_qwen_gguf,
    validate_jsonl_dataset,
    validate_training_config,
)


class DatasetValidationTests(unittest.TestCase):
    def test_accepts_nonempty_text_rows_and_ignores_blank_lines(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "train.jsonl"
            path.write_text(
                '\n{"text":"First actual sentence."}\n{"text":"Second sentence."}\n',
                encoding="utf-8",
            )

            self.assertEqual(validate_jsonl_dataset(path), 2)

    def test_rejects_malformed_or_empty_examples(self):
        cases = (
            ("{invalid json}\n", "Invalid JSON on line 1"),
            ('{"prompt":"missing text"}\n', "must be an object with a text string"),
            ('{"text":"  "}\n', "has empty text"),
            (" \n", "contains no usable text rows"),
        )
        for contents, expected_message in cases:
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "train.jsonl"
                path.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(ValidationError, expected_message):
                    validate_jsonl_dataset(path)

    def test_rejects_oversized_jsonl_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.jsonl"
            path.write_text(
                json.dumps({"text": "x" * 1_000_001}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValidationError, "1,000,000-character limit"):
                validate_jsonl_dataset(path)


class TrainingConfigTests(unittest.TestCase):
    def test_accepts_supported_config(self):
        result = validate_training_config(
            {
                "epochs": 1,
                "batch_size": 2,
                "gradient_accumulation_steps": 8,
                "max_seq_length": 512,
                "rank": 8,
                "lora_alpha": 16,
                "learning_rate": 0.0002,
                "merged_quantization": "q4_k_m",
            }
        )

        self.assertEqual(result["merged_quantization"], "q4_k_m")
        self.assertEqual(result["learning_rate"], 0.0002)

    def test_rejects_bool_integer_out_of_range_and_unknown_quantization(self):
        valid = {
            "epochs": 1,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_seq_length": 512,
            "rank": 8,
            "lora_alpha": 16,
            "learning_rate": 0.0002,
        }
        for key, value in (
            ("epochs", True),
            ("rank", 65),
            ("learning_rate", 0.0),
            ("merged_quantization", "made_up"),
            ("merged_quantization", ["q4_k_m"]),
            ("unexpected", True),
        ):
            config = dict(valid)
            config[key] = value
            with self.subTest(key=key), self.assertRaises(ValidationError):
                validate_training_config(config)


class GgufHeaderValidationTests(unittest.TestCase):
    def test_rejects_non_gguf_before_loading_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.gguf"
            path.write_bytes(b"NOPE-not-a-gguf")

            with self.assertRaisesRegex(ValidationError, "GGUF header"):
                inspect_qwen_gguf(path)

    def test_rejects_wrong_extension(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.bin"
            path.write_bytes(b"GGUFxxxx")

            with self.assertRaisesRegex(ValidationError, r"\.gguf"):
                inspect_qwen_gguf(path)


if __name__ == "__main__":
    unittest.main()
