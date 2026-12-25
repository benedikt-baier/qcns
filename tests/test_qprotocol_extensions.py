"""Public strategy classes and user-defined header/operation integration."""
from copy import copy
import unittest
from unittest.mock import Mock

import numpy as np

from test_protocols import Simulation, Node, Packet, connect, bell_pair, BELL
from qcns.python.components.packet import protocol as headers
from qcns.python.components.network import qprotocol as operations


class ExperimentHeader(headers.L2_EPP):
    def __init__(self, src, dst, requested, needed, code=None, *, tag='experiment'):
        super().__init__(src, dst, requested, needed)
        self.protocol = 99
        self.tag = tag


class ExperimentPurification(operations.L2_EP):
    """Same physical EPP operation with a user-defined classical header."""
    fip_mode = 'experiment'

    def __init__(self, *, tag):
        super().__init__(reattempt=False)
        self.tags = [tag]

    def create_header(self, src, dst, requested, needed, code=None, *, request=None):
        tag = request.layer2.tag if request is not None else self.tags[0]
        return ExperimentHeader(src, dst, requested, needed, tag=tag)

    def _validate_mode(self, packet):
        operations.L2_QProtocol._validate_mode(self, packet)
        if not isinstance(packet.layer2, ExperimentHeader):
            raise ValueError('Expected an experiment header')


class ExperimentApplication(operations.L7_QProtocol):
    def __init__(self, *, label):
        super().__init__()
        self.label = label
        self.received = []

    def reset(self):
        self.received.clear()

    def _handle_payload(self, packet):
        self.received.append(packet.payload)
        return self.label, packet.payload


class QuantumProtocolExtensionTests(unittest.TestCase):
    def test_legacy_constructors_select_concrete_classes_and_copy(self):
        groups = [
            (operations.L1_EGP, (), {'srp': operations.L1_SR, 'tpsp': operations.L1_TPS,
                                    'bsmp': operations.L1_BSM, 'fsp': operations.L1_FS,
                                    'l3cp': operations.L1_L3C}),
            (operations.L2_FIP, (), {'epp': operations.L2_EP, 'qecp': operations.L2_QEC,
                                    'necp': operations.L2_NEC}),
            (operations.L3_QFP, ({},), {'crp': operations.L3_CR, 'frp': operations.L3_FR,
                                       'erp': operations.L3_ER}),
            (operations.L4_FIP, (), {'epp': operations.L4_EP, 'qecp': operations.L4_QEC,
                                    'necp': operations.L4_NEC}),
        ]
        for factory, args, modes in groups:
            for mode, concrete in modes.items():
                selected = factory(*args, mode)
                self.assertIs(type(selected), concrete)
                self.assertIs(type(copy(selected)), concrete)
                self.assertIs(type(concrete(*args)), concrete)
            with self.assertRaises(ValueError):
                factory(*args, 'unknown')
        self.assertIs(operations.L7_TPP, operations.L7_TP)

    def test_custom_header_uses_shared_bilateral_workflow(self):
        sim = Simulation()
        configuration = operations.QProtocolStack(
            l1_qprotocol=operations.L1_SR(reattempt=False),
            l2_qprotocol=ExperimentPurification(tag='configured'))
        left, right = Node(1, sim, qprotocols=configuration), Node(2, sim, qprotocols=configuration)
        connect(left, right)
        left.l2_qprotocol.tags.append('local')
        self.assertEqual(right.l2_qprotocol.tags, ['configured'])
        request = Packet(1, 2, layer2=ExperimentHeader(1, 2, 1, 2, tag='request'))
        bell_pair(left, right, 1)
        bell_pair(left, right, 1)
        left.l2_qprotocol.on_qubits_ready(2, 0, 2, request.request_id, request=request)
        peer = right._channels['pc'][1][1].get()
        self.assertEqual(peer.layer2.tag, 'request')
        self.assertEqual(peer.l2_protocol, 99)
        right.handle_packet(peer)  # Peer data arrives before the local result.
        self.assertEqual(right.l3_num_qubits(1, 1), 0)
        right.l2_qprotocol.on_qubits_ready(1, 1, 2, request.request_id, request=request)
        left.handle_packet(left._channels['pc'][2][1].get())
        self.assertEqual(left.l3_num_qubits(2, 0), 1)
        self.assertEqual(right.l3_num_qubits(1, 1), 1)
        a, b = left.l3_retrieve_qubit(2, 0), right.l3_retrieve_qubit(1, 1)
        self.assertIs(a.qsystem, b.qsystem)
        np.testing.assert_allclose(a.state, BELL, atol=1e-10)

    def test_generation_handoff_preserves_custom_request(self):
        generation = operations.L1_SR(reattempt=False)
        generation.next_protocol = Mock()
        request = Packet(1, 2, layer2=ExperimentHeader(1, 2, 1, 2))
        generation._notify_link_protocol(2, 0, 2, request.request_id, request)
        generation.next_protocol.on_qubits_ready.assert_called_once_with(
            2, 0, 2, request.request_id, request=request)

    def test_custom_application_clones_and_dispatches_unknown_header_id(self):
        sim = Simulation()
        custom = ExperimentApplication(label='received')
        custom.received.append('configuration is not runtime state')
        configuration = operations.QProtocolStack(l7_qprotocol=custom)
        left, right = Node(1, sim, qprotocols=configuration), Node(2, sim, qprotocols=configuration)
        left.set_packet_connection(right)
        packet = Packet(1, 2, l3_src=1, l3_dst=2)
        packet.layer7 = headers.L7_Protocol(0, 99, ['data'])
        packet.l3_set_cf()
        left.send_packet(packet)
        result = right.handle_packet(right._channels['pc'][1][1].get())
        self.assertEqual(result, ('received', ['data']))
        self.assertEqual(left.l7_qprotocol.received, [])
        self.assertEqual(right.l7_qprotocol.received, [['data']])
        self.assertEqual(custom.received, ['configuration is not runtime state'])

    def test_custom_layer_can_declare_no_lower_layer_dependency(self):
        class ClassicalRouter(operations.L3_QProtocol):
            required_layers = ()

        node = Node(1, Simulation(), qprotocols=operations.QProtocolStack(
            l3_qprotocol=ClassicalRouter({})))
        self.assertIsInstance(node.l3_qprotocol, ClassicalRouter)

    def test_encoded_strategy_does_not_fall_back_to_raw_swapping(self):
        protocol = operations.L3_ER({2: 2})
        with self.assertRaisesRegex(NotImplementedError, 'encoded-resource'):
            protocol._forward_quantum_request(Packet(0, 1, l3_dst=2, l3_needed=1))


if __name__ == '__main__':
    unittest.main()
