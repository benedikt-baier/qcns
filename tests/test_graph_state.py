"""Compact measurement-based repeater models and independent reference checks."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from test_protocols import Simulation, Node, Packet, L3_QFP
from test_qec import repetition_decoder
from qcns.python.components.qubit.qec import get_qec_code
from qcns.python.components.qubit.graph_state import (
    MeasurementBasedCode, MeasurementBasedRepeaterModel, StabilizerResource,
    BellMeasurementRecord, compose_pauli_channels, depolarizing_channel,
)

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
PHI = np.array([1, 0, 0, 1]) / np.sqrt(2)


def small_resource_vector(resource):
    # Independent Hilbert-space reference, used only for small tests.
    rng = np.random.default_rng(912)
    state = rng.normal(size=2**resource.num_qubits) + 1j*rng.normal(size=2**resource.num_qubits)
    for x, z in resource.generators:
        operator = np.array([[1.]])
        for position in range(resource.num_qubits):
            label = ((x >> position) & 1) | (((z >> position) & 1) << 1)
            operator = np.kron(operator, (I, X, Z, Y)[label])
        state = (state + operator @ state) / 2
    return state / np.linalg.norm(state)


def project_bell(state, labels, first, second, outcome):
    positions = (labels.index(first), labels.index(second))
    remaining = [index for index in range(len(labels)) if index not in positions]
    matrix = np.transpose(state.reshape([2]*len(labels)), positions + tuple(remaining)).reshape(4, -1)
    # Conventional BSM outcome: low bit ZZ parity, high bit XX parity.
    bell = (np.array([1, 0, 0, 1]), np.array([0, 1, 1, 0]),
            np.array([1, 0, 0, -1]), np.array([0, 1, -1, 0]))[outcome] / np.sqrt(2)
    return bell.conj() @ matrix, [labels[index] for index in remaining]


class GraphResourceTests(unittest.TestCase):
    def test_packed_resource_has_complete_commuting_independent_generators(self):
        model = MeasurementBasedRepeaterModel(get_qec_code('five_qubit'))
        for resource in (model.prepare_resource(), StabilizerResource.distillation(model.code)):
            self.assertEqual(len(resource.generators), resource.num_qubits)
            pivots = {}
            for x, z in resource.generators:
                row = x | (z << resource.num_qubits)
                while row and row.bit_length() in pivots:
                    row ^= pivots[row.bit_length()]
                self.assertNotEqual(row, 0)
                pivots[row.bit_length()] = row
                for a, b in resource.generators:
                    self.assertEqual(((x & b) ^ (z & a)).bit_count() & 1, 0)

    def test_recovery_with_y_logicals_matches_small_state_vector_reference(self):
        code = MeasurementBasedCode('y_code', ('YY',), ('XX',), ('YI',))
        model = MeasurementBasedRepeaterModel(code)
        resource = small_resource_vector(StabilizerResource.distillation(code))
        initial = np.kron(np.kron(np.kron(resource, resource), PHI), PHI)
        labels = ['a0', 'a1', 'aout', 'b0', 'b1', 'bout', 'c0', 'd0', 'c1', 'd1']
        accepted = 0
        for outcomes in product(range(4), repeat=4):
            state, current = initial, labels
            for first, second, result in zip(('a0', 'a1', 'b0', 'b1'),
                                              ('c0', 'c1', 'd0', 'd1'), outcomes):
                state, current = project_bell(state, current, first, second, result)
            norm = np.linalg.norm(state)
            if norm < 1e-10:
                continue
            first = BellMeasurementRecord([outcomes[0] >> 1, outcomes[1] >> 1],
                                          [outcomes[0] & 1, outcomes[1] & 1])
            second = BellMeasurementRecord([outcomes[2] >> 1, outcomes[3] >> 1],
                                           [outcomes[2] & 1, outcomes[3] & 1])
            recovery = model.recover(first, second)
            np.testing.assert_array_equal(recovery.syndrome, [False])
            correction = np.eye(2)
            if recovery.bit_flips[0]:
                correction = X @ correction
            if recovery.phase_flips[0]:
                correction = Z @ correction
            corrected = np.kron(I, correction) @ (state/norm)
            self.assertAlmostEqual(abs(np.vdot(PHI, corrected))**2, 1.)
            accepted += 1
        self.assertGreater(accepted, 0)

    def test_large_resource_and_samples_require_no_quantum_system(self):
        n = 65
        checks = tuple('I'*i + 'ZZ' + 'I'*(n-i-2) for i in range(n-1))
        code = MeasurementBasedCode('large_repeat', checks, 'X'*n, 'Z'+'I'*(n-1),
                                    decoder=repetition_decoder)
        node = Node(1, Simulation())
        with patch('qcns.python.components.qubit.qubit.QSystem.__init__', side_effect=AssertionError('No density matrix')), \
             patch('qcns.python.components.network.node.combine_state', side_effect=AssertionError('No combined state')):
            resource = node.prepare_graph_state_resource(code)
            samples = node.simulate_graph_state_segment(code, shots=8, seed=12)
        self.assertEqual(resource.num_qubits, 130)
        self.assertEqual(len(resource.generators), 130)
        np.testing.assert_array_equal(samples.bit_flips, np.zeros((8, 1)))
        self.assertIsNone(code._corrections)


class GraphNoiseTests(unittest.TestCase):
    def test_noise_composition_matches_paper_error_probability(self):
        model = MeasurementBasedRepeaterModel(get_qec_code('five_qubit'))
        r, b, m = .012, .021, .007
        f = lambda x, y: x+y-4*x*y/3
        single = f(f(r, b), m)
        expected = f(single, single)
        channel = model.effective_channel(resource_error_rate=r, bell_error_rate=b,
                                          measurement_error_rate=m)
        np.testing.assert_allclose(channel[:, 0], 1-expected)
        np.testing.assert_allclose(channel[:, 1:], expected/3)

    def test_supplied_bell_pair_noise_is_not_counted_twice(self):
        model = MeasurementBasedRepeaterModel(get_qec_code('five_qubit'))
        channels = np.random.default_rng(9).dirichlet([8, 1, 2, 3], size=5)
        np.testing.assert_allclose(model.effective_channel(bell_probabilities=channels), channels)
        with self.assertRaises(ValueError):
            model.effective_channel(bell_probabilities=channels, bell_error_rate=.1)

    def test_sampling_agrees_with_exact_existing_decoder(self):
        code = get_qec_code('five_qubit')
        model = MeasurementBasedRepeaterModel(code)
        channels = np.tile([.96, .01, .02, .01], (5, 1))
        samples = model.simulate_segment(bell_probabilities=channels, shots=30000, seed=7)
        np.testing.assert_allclose(samples.bell_marginals()[0], code.logical_channel(channels), atol=.005)
        self.assertGreater(samples.joint_fidelity, .96)

    def test_multiple_logical_outputs_retain_correlated_errors(self):
        code = MeasurementBasedCode('422', ('XXXX', 'ZZZZ'),
                                    ('XXII', 'XIXI'), ('ZIZI', 'ZZII'))
        model = MeasurementBasedRepeaterModel(code)
        noise = np.tile([1., 0, 0, 0], (4, 1))
        noise[3] = [.9, .1, 0, 0]
        samples = model.simulate_segment(bell_probabilities=noise, shots=4000, seed=5)
        np.testing.assert_array_equal(samples.bit_flips[:, 0], samples.bit_flips[:, 1])
        np.testing.assert_array_equal(samples.phase_flips, np.zeros((4000, 2)))
        self.assertEqual(set(samples.joint_counts()), {(0, 0, 0, 0), (1, 1, 0, 0)})
        marginals = samples.bell_marginals()
        self.assertGreater(samples.joint_fidelity, np.prod(marginals[:, 0]) + .05)

    def test_chain_composes_independent_segments(self):
        code = MeasurementBasedCode('uncoded', (), ('X',), ('Z',))
        model = MeasurementBasedRepeaterModel(code)
        first = depolarizing_channel(.1)
        expected = first
        for _ in range(2):
            expected = compose_pauli_channels(expected, first)
        samples = model.simulate_chain(3, shots=30000, seed=15, bell_probabilities=first)
        np.testing.assert_allclose(samples.bell_marginals()[0], expected, atol=.01)

    def test_invalid_inputs_fail_explicitly(self):
        model = MeasurementBasedRepeaterModel(get_qec_code('five_qubit'))
        with self.assertRaises(ValueError):
            model.effective_channel(resource_error_rate=1.1)
        with self.assertRaises(ValueError):
            model.recover(BellMeasurementRecord([0]*4, [0]*5), BellMeasurementRecord([0]*5, [0]*5))
        with self.assertRaises(ValueError):
            model.simulate_segment(shots=0)


class GraphProtocolTests(unittest.TestCase):
    def test_node_recovers_then_l3_forwards_known_frame(self):
        sim = Simulation()
        node, peer = Node(1, sim), Node(2, sim)
        node.set_packet_connection(peer)
        protocol = L3_QFP({2: 2})
        protocol.host = node
        code = MeasurementBasedCode('uncoded', (), ('X',), ('Z',))
        packet = Packet(0, 2, l3_src=0, l3_dst=2, l3_needed=1)
        recovery = protocol.swap_entanglement_graph_state(
            packet, code=code, first_record=BellMeasurementRecord([1], [0]),
            second_record=BellMeasurementRecord([0], [1]))
        np.testing.assert_array_equal(recovery.bit_flips, [1])
        np.testing.assert_array_equal(recovery.phase_flips, [1])
        received = peer._channels['pc'][1][1].get()
        self.assertEqual(received.l3_hop_count, 1)
        np.testing.assert_array_equal(received.l3_x_count, [1])
        np.testing.assert_array_equal(received.l3_z_count, [1])

    def test_ordinary_memory_reservation_is_not_used_as_encoded_resource(self):
        node = Node(1, Simulation())
        packet = Packet(0, 2, l3_src=0, l3_dst=2, l3_needed=1)
        with self.assertRaises(NotImplementedError):
            node.apply_entanglement_swapping_graph_state(packet, offset_index=1)
        np.testing.assert_array_equal(packet.l3_x_count, [0])
