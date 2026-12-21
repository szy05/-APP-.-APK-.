import os
import tempfile
import threading
import unittest
from pathlib import Path


MODEL_PATH = os.environ.get("QWEN_GGUF_E2E_MODEL", "")


@unittest.skipUnless(MODEL_PATH, "Set QWEN_GGUF_E2E_MODEL on a CUDA training host.")
class RealGpuTrainingTests(unittest.TestCase):
    def test_real_lora_update_exports_and_reloads_both_gguf_outputs(self):
        import torch

        from backend.trainer import train_qwen_gguf_lora

        if not torch.cuda.is_available():
            self.skipTest("A CUDA GPU is required for actual GGUF LoRA training.")
        model_path = Path(MODEL_PATH).resolve()
        if not model_path.is_file():
            self.fail(f"QWEN_GGUF_E2E_MODEL does not exist: {model_path}")

        with tempfile.TemporaryDirectory() as temp:
            dataset = Path(temp) / "train.jsonl"
            dataset.write_text(
                '{"text":"The capital of France is Paris."}\n'
                '{"text":"Water freezes at zero degrees Celsius."}\n',
                encoding="utf-8",
            )
            progress = []
            result = train_qwen_gguf_lora(
                model_path=model_path,
                dataset_path=dataset,
                output_dir=Path(temp) / "artifacts",
                config={
                    "epochs": 1,
                    "batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "max_seq_length": 64,
                    "rank": 4,
                    "lora_alpha": 8,
                    "learning_rate": 0.0002,
                    "merged_quantization": "q4_k_m",
                },
                cancel_event=threading.Event(),
                progress=lambda **values: progress.append(values),
            )
            artifacts = Path(temp) / "artifacts"

            self.assertGreater(result["steps_completed"], 0)
            self.assertTrue(result["updated_parameter"])
            self.assertGreater(result["adapter_tensor_count"], 0)
            self.assertGreater(result["merged_tensor_count"], 0)
            self.assertTrue((artifacts / "adapter_gguf" / result["adapter_gguf"]).is_file())
            self.assertTrue((artifacts / "merged_gguf" / result["merged_gguf"]).is_file())
            self.assertTrue(any(event.get("stage") == "training" for event in progress))


if __name__ == "__main__":
    unittest.main()
