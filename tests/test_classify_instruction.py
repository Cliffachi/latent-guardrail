import unittest
from unittest.mock import patch

import torch

from src.detection.classify_instruction import classify_with_loaded_model
from src.detection.latent_guard import LatentGuard


class ClassifyInstructionTests(unittest.TestCase):
    def test_extracts_and_classifies_one_instruction(self) -> None:
        harmful = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        harmless = torch.tensor([[[-1.0, 0.0], [-1.0, 0.0]]])
        guard = LatentGuard().fit(harmful, harmless, model_id="test-model")
        payload = {
            "model_id": "test-model",
            "position_order": ("t_inst", "t_post_inst"),
            "activations": torch.tensor([
                [[-1.0, 0.0], [-1.0, 0.0]],
                [[-1.0, 0.0], [-1.0, 0.0]],
            ]),
        }
        with patch("src.detection.classify_instruction.extract_hidden_states", return_value=payload) as mocked:
            result = classify_with_loaded_model("example instruction", guard, object(), object())

        mocked.assert_called_once()
        self.assertEqual(result["label"], "harmless")
        self.assertEqual(result["model_id"], "test-model")


if __name__ == "__main__":
    unittest.main()
