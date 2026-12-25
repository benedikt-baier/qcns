"""Independent checks of compiled symplectic decoding and sampling contracts."""
from itertools import product
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_qec import repetition_code, repetition_decoder
from qcns.python.components.qubit.qec import StabilizerPauliCode


class BatchedQECTests(unittest.TestCase):
    def test_all_five_qubit_patterns_match_scalar_reference(self) -> None:
        errors = np.array(list(product(range(4), repeat=5)), dtype=np.uint8)
        reference = StabilizerPauliCode('five_qubit')
        expected = [reference.decode_error(row) for row in errors]
        for method in ('exact', 'sample'):
            code = StabilizerPauliCode('five_qubit', method=method, batch_size=37)
            np.testing.assert_array_equal(code.decode_errors(errors), expected)

    def test_binary_and_packed_paths_match_independent_majority_decoder(self) -> None:
        for length in (63, 64, 65, 257):
            code = repetition_code(f'boundary_{length}', length, method='sample', decoder=repetition_decoder, batch_size=23)
            errors = np.random.default_rng(7).integers(0, 4, (80, length), dtype=np.uint8)
            # Only odd blocks have a unique majority. Even blocks use the same
            # explicit tie convention: correction begins with x_0=0.
            x = (errors == 1) | (errors == 2)
            z = (errors == 2) | (errors == 3)
            majority = x.sum(axis=1) > length // 2
            if length % 2 == 0:
                majority = np.where(x.sum(axis=1) == length//2, x[:, 0], majority)
            frame = majority.astype(int) | ((z.sum(axis=1).astype(int) & 1) << 1)
            np.testing.assert_array_equal(code.decode_errors(errors), np.array([0, 1, 3, 2])[frame])
            self.assertIsNone(code._indices)
            self.assertIsNone(code._corrections)

    def test_correlated_input_trajectories_are_not_factorized(self) -> None:
        code = StabilizerPauliCode('five_qubit', method='sample')
        errors = np.tile([1, 1, 1, 1, 1], (100, 1))  # Logical X, not five independent errors.
        np.testing.assert_array_equal(code.decode_errors(errors), np.ones(100))

    def test_decoder_is_called_once_per_distinct_cached_syndrome(self) -> None:
        decoder = Mock(side_effect=repetition_decoder)
        code = repetition_code('cached', 65, method='sample', decoder=decoder, decoder_cache_size=2)
        errors = np.zeros((100, 65), dtype=np.uint8)
        code.decode_errors(errors)
        code.decode_errors(errors)
        self.assertEqual(decoder.call_count, 1)
        for position in range(4):
            error = np.zeros((1, 65), dtype=np.uint8)
            error[0, position] = 1
            code.decode_errors(error)
        self.assertLessEqual(len(code._decoder_frames), 2)
        code.decode_errors(errors)
        self.assertEqual(decoder.call_count, 6)

    def test_invalid_decoder_and_noise_fail_on_batched_path(self) -> None:
        code = repetition_code('bad_batch', 65, method='sample', decoder=lambda bits: 'I'*65)
        errors = np.zeros((1, 65), dtype=np.uint8)
        errors[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'syndrome'):
            code.decode_errors(errors)
        for invalid in (np.zeros((2, 64), dtype=int), np.zeros((2, 65)), np.full((2, 65), 4)):
            with self.assertRaises(ValueError):
                code.decode_errors(invalid)

    def test_working_budget_rejects_before_decoder_tables(self) -> None:
        with patch.object(StabilizerPauliCode, '_make_decoder') as build:
            with self.assertRaisesRegex(ValueError, 'working memory'):
                StabilizerPauliCode('steane', max_working_bytes=1)
            build.assert_not_called()

    def test_sample_statistics_and_rng_replay(self) -> None:
        exact = StabilizerPauliCode('five_qubit')
        sampled = StabilizerPauliCode('five_qubit', method='sample', shots=50000)
        noise = np.tile([.91, .03, .03, .03], (5, 1))
        estimate = sampled.estimate_channel(noise, rng=np.random.default_rng(71))
        self.assertEqual(estimate.shots, 50000)
        np.testing.assert_array_equal(estimate.probabilities, sampled.logical_channel(noise, rng=np.random.default_rng(71)))
        error = np.abs(estimate.probabilities - exact.logical_channel(noise))
        self.assertTrue(np.all(error < 6 * estimate.standard_errors + 1/estimate.shots))
        with self.assertRaisesRegex(ValueError, 'sample'):
            exact.estimate_channel(noise)

    def test_empty_batch_and_disabled_decoder_cache(self) -> None:
        decoder = Mock(side_effect=repetition_decoder)
        code = repetition_code('no_cache', 3, method='sample', decoder=decoder, decoder_cache_size=0)
        self.assertEqual(code.decode_errors(np.empty((0, 3), dtype=int)).shape, (0,))
        for _ in range(2):
            code.decode_errors(np.zeros((2, 3), dtype=int))
        self.assertEqual(decoder.call_count, 2)


if __name__ == '__main__':
    unittest.main()
