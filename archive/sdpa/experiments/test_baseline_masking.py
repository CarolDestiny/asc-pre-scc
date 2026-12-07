import unittest

import numpy as np

from baseline_masking import apply_mask


class MaskTest(unittest.TestCase):
    def test_strided_broadcast_preserves_bias_and_inputs(self):
        scores = np.arange(60, dtype=np.float64).reshape(2, 2, 3, 5)
        for dt in ('<f2', '>f2', '<f4', '>f4', '<f8', '>f8'):
            with self.subTest(dtype=dt):
                row = np.array([10000., -10000., -np.inf, -0., .123456789012345], dt)[::-1]
                mask = np.broadcast_to(row, (1, 2, 3, 5))
                old_scores, old_mask = scores.copy(), mask.copy()
                expected = scores + mask.astype(np.float64)
                np.testing.assert_array_equal(apply_mask(scores, attn_mask=mask), expected)
                np.testing.assert_array_equal(apply_mask(scores, attn_mask=mask, is_causal=True),
                                              np.where(np.arange(5) <= np.arange(3)[:, None], expected, -np.inf))
                np.testing.assert_array_equal(scores, old_scores)
                np.testing.assert_array_equal(mask, old_mask)

    def test_rejects_last_unreachable_key(self):
        scores = np.zeros((1, 1, 1, 32769))
        for bad in (np.nan, np.inf, np.nextafter(10000., np.inf), np.nextafter(-10000., -np.inf)):
            mask = np.full((32769,), -np.inf, '>f8')[::-1]
            mask[-1] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                apply_mask(scores, attn_mask=mask, is_causal=True)

    def test_scalar_empty_boolean_and_shape(self):
        scores = np.zeros((2, 1, 1, 3))
        self.assertIs(apply_mask(scores), scores)
        np.testing.assert_array_equal(apply_mask(scores, attn_mask=-np.inf), np.full_like(scores, -np.inf))
        np.testing.assert_array_equal(apply_mask(scores, attn_mask=False), np.full_like(scores, -np.inf))
        empty = scores[..., :0]
        self.assertEqual(apply_mask(empty, attn_mask=empty).shape, empty.shape)
        with self.assertRaises(ValueError):
            apply_mask(scores, attn_mask=np.zeros(4))
        with self.assertRaises(TypeError):
            apply_mask(scores, attn_mask=1)


if __name__ == '__main__':
    unittest.main()
