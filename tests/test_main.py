import unittest

from main import _resolve_linear_pretraining_grad_clip


class MainTests(unittest.TestCase):
    def test_high_resolution_pretraining_gets_safe_default_clip(self):
        self.assertEqual(
            _resolve_linear_pretraining_grad_clip([3, 480, 640], None),
            1.0,
        )

    def test_default_clip_preserves_small_input_behavior_and_allows_override(self):
        self.assertIsNone(
            _resolve_linear_pretraining_grad_clip([3, 32, 32], None)
        )
        self.assertEqual(
            _resolve_linear_pretraining_grad_clip([3, 480, 640], 0.5),
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
