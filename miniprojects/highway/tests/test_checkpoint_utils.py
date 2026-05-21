from __future__ import annotations

import unittest

from checkpoint_utils import make_checkpoint, split_checkpoint


class CheckpointUtilsTest(unittest.TestCase):
    def test_split_new_checkpoint(self):
        checkpoint = make_checkpoint(
            state_dict={"weight": object()},
            model_name="resnet50",
            class_to_id={"car": 1},
            epoch=3,
            val_f1=0.75,
        )

        state_dict, model_name, class_to_id = split_checkpoint(checkpoint, fallback_model_name="small")

        self.assertEqual(state_dict, checkpoint["state_dict"])
        self.assertEqual(model_name, "resnet50")
        self.assertEqual(class_to_id, {"car": 1})

    def test_split_legacy_state_dict(self):
        legacy = {"layer.weight": object()}

        state_dict, model_name, class_to_id = split_checkpoint(legacy, fallback_model_name="small")

        self.assertEqual(state_dict, legacy)
        self.assertEqual(model_name, "small")
        self.assertIsNone(class_to_id)


if __name__ == "__main__":
    unittest.main()
