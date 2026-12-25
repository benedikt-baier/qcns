"""Joint logical channels and scalable [[n,k]] Pauli trajectories."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from test_protocols import Node, Packet, Simulation
from qcns.python.components.network.qprotocol import L2_QEC, L4_QEC
from qcns.python.components.qubit.qec import StabilizerPauliCode


def decode_422(bits: tuple[int, ...]) -> str:
    return { (0, 0): 'IIII', (1, 0): 'ZIII', (0, 1): 'XIII', (1, 1): 'YIII'}[bits]


def code_422(method: str = 'exact', **options: object) -> StabilizerPauliCode:
    return StabilizerPauliCode('four_two', ('XXXX', 'ZZZZ'), ('XXII', 'XIXI'),
                               ('ZIZI', 'ZZII'), distance=2, decoder=decode_422,
                               method=method, **options)


def identity_code(k: int, **options: object) -> StabilizerPauliCode:
    xs = tuple('I'*i + 'X' + 'I'*(k-i-1) for i in range(k))
    zs = tuple('I'*i + 'Z' + 'I'*(k-i-1) for i in range(k))
    return StabilizerPauliCode('identity', (), xs, zs, distance=1, **options)


def reference_422(error: tuple[int, ...]) -> tuple[int, int]:
    # Independent bit-vector calculation using the explicit decoder above.
    x = np.array([p in (1, 2) for p in error], dtype=int)
    z = np.array([p in (2, 3) for p in error], dtype=int)
    x[0] ^= int(x.sum()) % 2
    z[0] ^= int(z.sum()) % 2
    lx = ((x[0]+x[2]) % 2, (x[0]+x[1]) % 2)
    lz = ((z[0]+z[1]) % 2, (z[0]+z[2]) % 2)
    return tuple((0, 1, 3, 2)[int(a + 2*b)] for a, b in zip(lx, lz))


class MultipleLogicalTests(unittest.TestCase):
    def test_exhaustive_errors_and_joint_exact_distribution(self) -> None:
        code = code_422()
        errors = np.array(list(product(range(4), repeat=4)))
        expected = np.array([reference_422(tuple(row)) for row in errors])
        np.testing.assert_array_equal(code.decode_errors(errors), expected)
        np.testing.assert_array_equal([code.decode_error(row) for row in errors], expected[:, 0]+4*expected[:, 1])
        noise = np.random.default_rng(7).dirichlet([8, 1, 2, 3], size=4)
        weights = np.prod(noise[np.arange(4), errors], axis=1)
        joint = np.bincount(expected[:, 0]+4*expected[:, 1], weights=weights, minlength=16)
        np.testing.assert_allclose(code.logical_channel(noise), joint, atol=1e-14)
        np.testing.assert_allclose(code.logical_channel(np.full((4, 4), .25)), np.full(16, 1/16))

    def test_correlated_logical_outputs_stay_joint(self) -> None:
        code = code_422('sample')
        # IXXI = logical X_0 X_1. Neither IX nor XI occurs in this ensemble.
        errors = np.array([[0, 0, 0, 0], [0, 1, 1, 0]] * 30)
        np.testing.assert_array_equal(code.decode_errors(errors), [[0, 0], [1, 1]] * 30)

    def test_product_five_qubit_code_corrects_all_single_errors(self) -> None:
        base = StabilizerPauliCode('five_qubit')
        checks = tuple(row+'IIIII' for row in base.stabilizers) + tuple('IIIII'+row for row in base.stabilizers)
        code = StabilizerPauliCode('ten_two_three', checks, ('XXXXXIIIII', 'IIIIIXXXXX'),
                                  ('ZZZZZIIIII', 'IIIIIZZZZZ'), distance=3)
        for position, value in product(range(10), range(1, 4)):
            error = np.zeros(10, dtype=int)
            error[position] = value
            self.assertEqual(code.decode_error(error), 0)
        self.assertEqual(code.decode_error([1]*5+[0]*5), 1)
        self.assertEqual(code.decode_error([0]*5+[3]*5), 12)

    def test_sampled_joint_channel_and_replay(self) -> None:
        sampled = code_422('sample', shots=60000, batch_size=83)
        noise = np.tile([.8, .09, .07, .04], (4, 1))
        first = sampled.estimate_channel(noise, rng=np.random.default_rng(42))
        trajectories = np.concatenate(list(sampled.iter_logical_errors(noise, rng=np.random.default_rng(42))))
        counts = np.bincount(trajectories[:, 0]+4*trajectories[:, 1], minlength=16)
        np.testing.assert_array_equal(first.counts, counts)
        exact = code_422().logical_channel(noise)
        tolerance = 6*np.sqrt(exact*(1-exact)/sampled.shots) + 2/sampled.shots
        self.assertTrue(np.all(np.abs(first.probabilities-exact) < tolerance))

    def test_large_k_streams_without_exponential_distribution(self) -> None:
        for k in (31, 32, 33, 65):
            code = identity_code(k, method='sample', batch_size=7, shots=19)
            errors = np.random.default_rng(3).integers(0, 4, (20, k))
            np.testing.assert_array_equal(code.decode_errors(errors), errors)
            noise = np.eye(4)[errors[0]]
            batches = list(code.iter_logical_errors(noise, rng=np.random.default_rng(5)))
            self.assertEqual([len(batch) for batch in batches], [7, 7, 5])
            np.testing.assert_array_equal(np.concatenate(batches), np.tile(errors[0], (19, 1)))
            with self.assertRaisesRegex(ValueError, 'iter_logical_errors'):
                code.logical_channel(noise)
        with self.assertRaisesRegex(ValueError, 'working memory'):
            identity_code(32)

    def test_invalid_logical_bases_and_distance(self) -> None:
        with self.assertRaisesRegex(ValueError, 'anticommute'):
            StabilizerPauliCode('bad', ('XXXX', 'ZZZZ'), ('XXII', 'XXII'), ('ZIZI', 'ZZII'))
        for distance in (0, 5, True, 1.5):
            with self.assertRaisesRegex(ValueError, 'distance'):
                StabilizerPauliCode('bad', ('XXXX', 'ZZZZ'), ('XXII', 'XIXI'),
                                   ('ZIZI', 'ZZII'), distance=distance)
        with self.assertRaisesRegex(ValueError, 'method'):
            list(code_422().iter_logical_errors(np.tile([1, 0, 0, 0], (4, 1))))

    def test_multiword_frames_with_nonzero_syndromes(self) -> None:
        # A three-qubit repetition block plus 32 unprotected logical qubits.
        # This exercises a syndrome following more than 64 logical frame bits.
        suffix = identity_code(32, method='sample')
        xs = ('XXX'+'I'*32,) + tuple('III'+row for row in suffix.logical_x)
        zs = ('ZII'+'I'*32,) + tuple('III'+row for row in suffix.logical_z)
        corrections = {(0, 0): 'III', (1, 0): 'XII', (1, 1): 'IXI', (0, 1): 'IIX'}
        code = StabilizerPauliCode('mixed', ('ZZI'+'I'*32, 'IZZ'+'I'*32), xs, zs,
                                  method='sample', decoder=lambda bits: corrections[bits]+'I'*32)
        errors = np.random.default_rng(17).integers(0, 4, (100, 35))
        decoded = code.decode_errors(errors)
        np.testing.assert_array_equal(decoded[:, 1:], errors[:, 3:])
        x = np.isin(errors[:, :3], (1, 2)).sum(axis=1) > 1
        z = np.isin(errors[:, :3], (2, 3)).sum(axis=1) % 2
        np.testing.assert_array_equal(decoded[:, 0], np.array([0, 1, 3, 2])[x+2*z])

    def test_network_rejects_before_mutating_pairs(self) -> None:
        model = code_422()
        with patch('qcns.python.components.network.node.get_qec_code', return_value=model):
            with self.assertRaisesRegex(NotImplementedError, 'one pair'):
                Node(0, Simulation()).apply_qec([], model)
        with patch('qcns.python.components.network.qprotocol.get_qec_code', return_value=model):
            for protocol, packet in ((L2_QEC(), Packet(0, 1, l2_code='five_qubit')),
                                     (L4_QEC(), Packet(0, 1, l4_code='five_qubit'))):
                with self.assertRaisesRegex(NotImplementedError, 'multiple logical outputs'):
                    protocol.input_block_size(packet)


if __name__ == '__main__':
    unittest.main()
