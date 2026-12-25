"""Pauli decoder and packet-selected QEC handshake regressions."""
from itertools import product
import unittest
from unittest.mock import patch
import numpy as np
from test_protocols import (Simulation, Node, Packet, QProtocolStack, L1_EGP, L3_QFP,
                            L2_FIP, PQM_Model, SRC_Model, L3C_Model, TPSC_Model, BSMC_Model, FSC_Model, connect, bell_pair)
from qcns.python.components.qubit.qec import get_qec_code, StabilizerPauliCode, register_qec_code


class DecoderTests(unittest.TestCase):
    def test_every_single_pauli_error_is_corrected(self):
        for name in ('five_qubit', 'steane'):
            code = get_qec_code(name)
            self.assertEqual(code.decode_error([0] * code.length), 0)
            for position, value in product(range(code.length), range(1, 4)):
                error = [0] * code.length
                error[position] = value
                self.assertEqual(code.decode_error(error), 0, (name, error))
                noise = np.eye(4)[error]
                np.testing.assert_allclose(code.logical_channel(noise), [1, 0, 0, 0])

    def test_probability_convolution_matches_enumeration(self):
        code = get_qec_code('five_qubit')
        noise = np.random.default_rng(123).dirichlet([9, 1, 2, 3], size=5)
        expected = np.zeros(4)
        for error in product(range(4), repeat=5):
            expected[code.decode_error(error)] += np.prod(noise[np.arange(5), error])
        np.testing.assert_allclose(code.logical_channel(noise), expected, atol=1e-12)

    def test_low_noise_improves_but_improvement_is_not_guaranteed(self):
        for name in ('five_qubit', 'steane'):
            code = get_qec_code(name)
            low = np.tile([.99, .01/3, .01/3, .01/3], (code.length, 1))
            self.assertGreater(code.logical_channel(low)[0], .99)
            mixed = np.full((code.length, 4), .25)
            np.testing.assert_allclose(code.logical_channel(mixed), [.25] * 4)

    def test_invalid_noise_and_code_are_rejected(self):
        with self.assertRaises(ValueError):
            get_qec_code('unknown')
        code = get_qec_code('five_qubit')
        with self.assertRaises(ValueError):
            code.logical_channel(np.full((5, 4), .3))
        with self.assertRaises(ValueError):
            code.logical_channel(np.full((5, 4), np.nan))


    def test_custom_shor_code_corrects_every_single_pauli_error(self):
        code = StabilizerPauliCode(
            'shor_test', ('ZZIIIIIII', 'IZZIIIIII', 'IIIZZIIII', 'IIIIZZIII',
                          'IIIIIIZZI', 'IIIIIIIZZ', 'XXXXXXIII', 'IIIXXXXXX'),
            'ZIIZIIZII', 'XXXIIIIII')
        for position, value in product(range(9), range(1, 4)):
            error = [0] * 9
            error[position] = value
            self.assertEqual(code.decode_error(error), 0, (position, value))

    def test_default_decoder_handles_errors_beyond_weight_two(self):
        code = repetition_code('repeat7_test', 7)
        for positions in product((0, 1), repeat=7):
            if sum(positions) <= 3:
                self.assertEqual(code.decode_error(positions), 0)

    def test_invalid_stabilizers_and_logical_operators_are_rejected(self):
        cases = [
            (('ZZI', 'ZZI'), 'XXX', 'ZII'),  # dependent generators
            (('XXI', 'ZII'), 'XXX', 'ZII'),  # noncommuting generators
            (('ZZI', 'IZZ'), 'XII', 'ZII'),  # logical fails to commute
            (('ZZI', 'IZZ'), 'XXX', 'XXX'),  # logicals commute
            (('ZZI',), 'XXX', 'ZII'),        # more than one logical output
            (('ZZI', 'IZ?'), 'XXX', 'ZII'),  # invalid Pauli string
        ]
        for generators, x, z in cases:
            with self.assertRaises(ValueError):
                StabilizerPauliCode('invalid', generators, x, z)

    def test_custom_decoder_sampling_agrees_with_exact_channel(self):
        exact = repetition_code('repeat3_exact_test', 3)
        sampled = repetition_code('repeat3_sample_test', 3, decoder=repetition_decoder,
                                  method='sample', shots=40000, seed=123)
        noise = np.tile([.88, .08, .02, .02], (3, 1))
        np.testing.assert_allclose(sampled.logical_channel(noise), exact.logical_channel(noise), atol=.008)
        np.testing.assert_array_equal(sampled.logical_channel(noise, rng=np.random.default_rng(42)),
                                      sampled.logical_channel(noise, rng=np.random.default_rng(42)))

    def test_large_code_samples_without_exponential_tables(self):
        code = repetition_code('repeat65_test', 65, decoder=repetition_decoder,
                               method='sample', shots=100, seed=12)
        self.assertIsNone(code._indices)
        self.assertIsNone(code._corrections)
        noise = np.tile([1, 0, 0, 0], (65, 1))
        np.testing.assert_array_equal(code.logical_channel(noise), [1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, 'Large codes'):
            repetition_code('repeat65_exact', 65)

    def test_invalid_decoder_correction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'syndrome'):
            repetition_code('bad_decoder', 3, decoder=lambda bits: 'III')


def repetition_decoder(bits):
    # Syndrome s_i = x_i XOR x_(i+1); choose the less-weight candidate.
    errors = [0]
    for bit in bits:
        errors.append(errors[-1] ^ bit)
    if sum(errors) > len(errors) // 2:
        errors = [value ^ 1 for value in errors]
    return ''.join('X' if value else 'I' for value in errors)


def repetition_code(name, length, **kwargs):
    generators = tuple('I' * index + 'ZZ' + 'I' * (length - index - 2)
                       for index in range(length - 1))
    return StabilizerPauliCode(name, generators, 'X' * length,
                              'Z' + 'I' * (length - 1), **kwargs)


class QECProtocolTests(unittest.TestCase):
    def nodes(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP('srp', reattempt=False),
                                l2_qprotocol=L2_FIP('qecp', reattempt=False))
        a, b = Node(1, sim, qprotocols=config), Node(2, sim, qprotocols=config)
        connect(a, b)
        return a, b

    def stage_inputs(self, a, b, name, identifier, outputs=1):
        code = get_qec_code(name)
        request = Packet(1, 2, l2_requested=outputs,
                         l2_needed=outputs * code.length, l2_code=name,
                         request_id=identifier)
        for _ in range(outputs * code.length):
            left, _ = bell_pair(a, b, 1)
            left.state = code.bell_state([.99, .01/3, .01/3, .01/3])
        return request

    def drain(self, a, b):
        for _ in range(10):
            active = False
            for node, neighbor in ((a, b), (b, a)):
                channel = node._channels['pc'][neighbor.id][1]
                while not channel.empty():
                    node.handle_packet(channel.get())
                    active = True
            if not active:
                return
        self.fail('QEC handshake did not settle')

    def test_two_endpoints_correct_once_without_combining_pairs(self):
        for name in ('five_qubit', 'steane'):
            a, b = self.nodes()
            request = self.stage_inputs(a, b, name, 101, outputs=2)
            with patch.object(a, 'apply_gate', side_effect=AssertionError('No block gates')), \
                 patch.object(b, 'apply_gate', side_effect=AssertionError('No block gates')):
                a.l2_qprotocol.on_qubits_ready(2, 0, request.l2_needed, 101, request=request)
                # Peer readiness can arrive before the local generation notice.
                b.handle_packet(b._channels['pc'][1][1].get())
                self.assertEqual(b.l3_num_qubits(1, 1), 0)
                b.l2_qprotocol.on_qubits_ready(1, 1, request.l2_needed, 101, request=request)
                self.drain(a, b)
            self.assertEqual(a.l3_num_qubits(2, 0), 2)
            self.assertEqual(b.l3_num_qubits(1, 1), 2)
            self.assertEqual(a.l2_num_qubits(2, 0), 0)
            self.assertEqual(b.l2_num_results(1, 1), 0)
            code = get_qec_code(name)
            expected = code.logical_channel(np.tile([.99, .01/3, .01/3, .01/3], (code.length, 1)))
            for _ in range(2):
                left, right = a.l3_retrieve_qubit(2, 0), b.l3_retrieve_qubit(1, 1)
                self.assertIs(left.qsystem, right.qsystem)
                self.assertEqual(left.state.shape, (4, 4))
                np.testing.assert_allclose(code.bell_probabilities(left), expected, atol=.02)

    def test_reordered_qec_batches_use_node_buffers(self):
        a, b = self.nodes()
        for identifier in (101, 102):
            request = self.stage_inputs(a, b, 'five_qubit', identifier)
            a.l2_qprotocol.on_qubits_ready(2, 0, 5, identifier, request=request)
            b.l2_qprotocol.on_qubits_ready(1, 1, 5, identifier, request=request)
        packets = [b._channels['pc'][1][1].get() for _ in range(2)]
        b.handle_packet(packets[1])
        self.assertEqual(b.l3_num_qubits(1, 1), 0)
        self.assertTrue(b.l2_check_packets(1, 1, request_id=102))
        b.handle_packet(packets[0])
        self.drain(a, b)
        self.assertEqual(a.l3_num_qubits(2, 0), 2)
        self.assertEqual(b.l3_num_qubits(1, 1), 2)
        for _ in range(2):
            self.assertIs(a.l3_retrieve_qubit(2, 0).qsystem, b.l3_retrieve_qubit(1, 1).qsystem)
        self.assertNotIn('_pending', vars(a.l2_qprotocol))
        self.assertNotIn('_remote_results', vars(a.l2_qprotocol))

    def test_invalid_batch_preserves_node_buffers(self):
        a, b = self.nodes()
        request = self.stage_inputs(a, b, 'five_qubit', 101)
        a.l2_qprotocol.on_qubits_ready(2, 0, 5, 101, request=request)
        peer = Packet(2, 1, l2_requested=1, l2_needed=7, l2_code='steane', request_id=101)
        peer.l2_set_complete()
        with self.assertRaises(ValueError):
            a.handle_packet(peer)
        self.assertTrue(a.l2_check_results(2, 0, request_id=101))
        self.assertTrue(a.l2_check_packets(2, 0, request_id=101))
        a.reset()
        self.assertFalse(a.l2_check_results(2, 0))
        self.assertFalse(a.l2_check_packets(2, 0))

    def test_coherent_and_correlated_inputs_are_rejected(self):
        a, b = self.nodes()
        inputs = [bell_pair(a, b, 1)[0] for _ in range(5)]
        code = get_qec_code('five_qubit')
        a.apply_gate('T', inputs[0])
        with self.assertRaisesRegex(ValueError, 'Bell-diagonal'):
            a.apply_qec(inputs, code)
        with self.assertRaisesRegex(ValueError, 'Correlated'):
            a.apply_qec([inputs[1]] * 5, code)

    def test_qec_header_copy_resize_and_validation(self):
        packet = Packet(1, 2, l2_requested=2, l2_needed=10, l2_code='five_qubit')
        self.assertEqual(packet.l2_protocol, 1)
        self.assertEqual(len(packet.l2_success), 2)
        packet.l2_success = [True, False]
        copied = packet.copy()
        copied.l2_set_complete()
        copied.l2_success[0] = False
        self.assertFalse(packet.l2_complete)
        self.assertTrue(packet.l2_success[0])
        packet.l2_needed = 15
        np.testing.assert_array_equal(packet.l2_success, [True, False, False])
        with self.assertRaises(ValueError):
            packet.l2_code = 'unknown'
        self.assertEqual(packet.l2_code, 'five_qubit')
        with self.assertRaisesRegex(ValueError, 'block size'):
            L2_FIP('qecp').request_entanglement(packet)

    def test_l3_refill_uses_packet_selected_code(self):
        a, b = self.nodes()
        forwarding = L3_QFP({2: 2})
        forwarding.host = a
        forwarding.prev_protocol = a.l2_qprotocol
        request = Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=2, l2_code='steane')
        with patch.object(a.l1_qprotocol, 'request_entanglement') as generate:
            forwarding._request_missing(2, 2, request=request)
        args, kwargs = generate.call_args
        self.assertEqual(args, (2, 14, True))
        self.assertEqual(kwargs['request'].l2_code, 'steane')
        self.assertEqual(kwargs['request'].l2_requested, 2)

    def test_registered_custom_code_works_through_l2(self):
        name = 'packet_repeat3_test'
        code = repetition_code(name, 3)
        register_qec_code(code)
        self.assertIs(get_qec_code(name), code)
        with self.assertRaisesRegex(ValueError, 'registered'):
            register_qec_code(code)
        a, b = self.nodes()
        request = self.stage_inputs(a, b, name, 303)
        a.l2_qprotocol.on_qubits_ready(2, 0, 3, 303, request=request)
        b.l2_qprotocol.on_qubits_ready(1, 1, 3, 303, request=request)
        self.drain(a, b)
        left, right = a.l3_retrieve_qubit(2, 0), b.l3_retrieve_qubit(1, 1)
        self.assertIs(left.qsystem, right.qsystem)
        expected = code.logical_channel(np.tile([.99, .01/3, .01/3, .01/3], (3, 1)))
        np.testing.assert_allclose(code.bell_probabilities(left), expected, atol=.02)

    def test_registered_sampled_code_works_through_l2(self):
        name = 'packet_sampled_repeat3_test'
        code = repetition_code(name, 3, decoder=repetition_decoder,
                               method='sample', shots=2000, seed=17)
        register_qec_code(code)
        a, b = self.nodes()
        request = self.stage_inputs(a, b, name, 404)
        a.l2_qprotocol.on_qubits_ready(2, 0, 3, 404, request=request)
        b.l2_qprotocol.on_qubits_ready(1, 1, 3, 404, request=request)
        self.drain(a, b)
        left, right = a.l3_retrieve_qubit(2, 0), b.l3_retrieve_qubit(1, 1)
        self.assertIs(left.qsystem, right.qsystem)
        expected = code.logical_channel(np.tile([.99, .01/3, .01/3, .01/3], (3, 1)))
        np.testing.assert_allclose(code.bell_probabilities(left), expected, atol=.02)

    def test_node_purification_owns_gates_and_stages_survivors(self):
        a, b = self.nodes()
        first, _ = bell_pair(a, b, 1)
        bell_pair(a, b, 1)
        with patch.object(a, 'apply_gate', wraps=a.apply_gate) as gates:
            results, qubits = a.l2_purify_inputs(2, 0, 1)
        self.assertEqual(results.shape, (1,))
        self.assertEqual(qubits, [first])
        self.assertEqual(gates.call_args_list[0].args[0], 'CNOT')
        self.assertEqual(gates.call_args_list[1].args[0], 'measure')
        self.assertEqual(a.l1_num_qubits(2, 0), 0)
        self.assertEqual(a.l2_num_qubits(2, 0), 1)

    def test_packet_selects_code_and_l1_generates_required_inputs(self):
        for mode, model_type in (('srp', SRC_Model), ('l3cp', L3C_Model),
                                  ('tpsp', TPSC_Model), ('bsmp', BSMC_Model), ('fsp', FSC_Model)):
            for name in ('five_qubit', 'steane'):
                sim = Simulation()
                code = get_qec_code(name)
                config = QProtocolStack(l1_qprotocol=L1_EGP(mode, 'create', False),
                                        l2_qprotocol=L2_FIP('qecp', False))
                class Sender(Node):
                    async def run(self):
                        request = Packet(1, 2, l2_requested=1, l2_needed=code.length, l2_code=name)
                        self.l2_qprotocol.request_entanglement(request)
                        for _ in range(4 if mode == 'tpsp' else 3):
                            self.handle_packet(await self.receive_packet(time_out=1))
                class Receiver(Node):
                    async def run(self):
                        for _ in range(3 if mode == 'tpsp' else 2):
                            self.handle_packet(await self.receive_packet(time_out=1))
                a, b = Sender(1, sim, qprotocols=config), Receiver(2, sim, qprotocols=config)
                model = model_type(num_sources=code.length)
                a.set_eqs_connection(b, model, model, PQM_Model(), PQM_Model())
                sim.run()
                self.assertEqual(a.l3_num_qubits(2, 0), 1, (mode, name))
                self.assertEqual(b.l3_num_qubits(1, 1), 1, (mode, name))
                left, right = a.l3_retrieve_qubit(2, 0), b.l3_retrieve_qubit(1, 1)
                self.assertIs(left.qsystem, right.qsystem)
                np.testing.assert_allclose(code.bell_probabilities(left), [1, 0, 0, 0], atol=1e-10)
