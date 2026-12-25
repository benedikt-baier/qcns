"""Independent headers, custom protocols, and hop-address regressions."""
import unittest
from copy import deepcopy

from test_protocols import Simulation, Node, Packet, QProtocolStack, L1_EGP, L2_FIP, L3_QFP
from qcns.python.components.packet.protocol import (
    L1_Protocol, L2_Protocol, L4_Protocol, L2_EPP, L2_QECP, L4_EPP, L4_QECP, L7_RGP,
)


class CustomHeader(L1_Protocol):
    def __init__(self, requested, needed):
        super().__init__(requested, needed, 99)
        self.metadata = ['custom']


class PacketExtensionTests(unittest.TestCase):
    def test_custom_instance_and_scoped_factory(self):
        direct = Packet(1, 2, layer1=CustomHeader(1, 1))
        factories = {1: {99: CustomHeader}}
        numeric = Packet(1, 2, l1_needed=1, l1_protocol=99,
                         header_factories=factories)
        factories[1].clear()
        self.assertIsInstance(numeric.layer1, CustomHeader)
        self.assertEqual(direct.l1_protocol, 99)
        copied = numeric.copy()
        copied.layer1.metadata.append('changed')
        self.assertEqual(numeric.layer1.metadata, ['custom'])
        self.assertEqual(copied.request_id, numeric.request_id)
        with self.assertRaisesRegex(ValueError, 'Unknown L1 protocol 99'):
            Packet(1, 2, l1_needed=1, l1_protocol=99)

    def test_zero_counts_and_protocol_specific_outcomes(self):
        for cls in (L2_EPP, L4_EPP):
            self.assertEqual(len(cls(1, 2, 0, 0).success), 0)
            with self.assertRaises(ValueError):
                cls(1, 2, 2, 3)
            repr(cls(1, 2, 1, 2))
        for cls in (L2_QECP, L4_QECP):
            self.assertEqual(len(cls(1, 2, 0, 0, 'five_qubit').success), 0)
            header = cls(1, 2, 7, 35, 'five_qubit')
            header.code = 'steane'
            self.assertEqual(header.code, 'steane')
            self.assertEqual(len(header.success), 7)
            with self.assertRaises(ValueError):
                header.code = 'unknown'
            self.assertEqual(header.code, 'steane')
            repr(header)
        header = L7_RGP(1, [])
        header.requested = 3
        repr(header)

    def test_count_ratio_drives_both_layers_and_survives_copy(self):
        constructors = [
            lambda: L2_Protocol(1, 2, 2, 10, 99),
            lambda: L4_Protocol(1, 2, 2, 10, 99),
            lambda: L2_EPP(1, 2, 2, 10),
            lambda: L4_EPP(1, 2, 2, 10),
            lambda: L2_QECP(1, 2, 2, 10, 'five_qubit'),
            lambda: L4_QECP(1, 2, 2, 10, 'five_qubit'),
        ]
        for construct in constructors:
            header = construct()
            header.success = [True, False]
            header.needed = 15
            self.assertEqual(header.success.tolist(), [True, False, False])
            header.needed = 14  # Only complete input blocks produce outcomes.
            self.assertEqual(header.success.tolist(), [True, False])
            header.requested = 1  # Output target changes do not redefine the ratio.
            header.needed = 5
            self.assertEqual(header.success.tolist(), [True])
            copied = deepcopy(header)
            copied.needed = 20
            self.assertEqual(len(copied.success), 4)
            self.assertEqual(len(header.success), 1)
            with self.assertRaises(ValueError):
                header.needed = 0
            self.assertEqual(header.needed, 5)
            with self.assertRaises(ValueError):
                header.requested = 6
            self.assertEqual(header.requested, 1)

    def test_empty_header_configuration_and_atomic_validation(self):
        for cls in (L2_EPP, L4_EPP):
            header = cls(1, 2, 0, 0)
            with self.assertRaisesRegex(ValueError, 'set_counts'):
                header.needed = 10
            header.set_counts(2, 10)
            header.success = [True, False]
            with self.assertRaises(ValueError):
                header.set_counts(3, 10)
            self.assertEqual(header.success.tolist(), [True, False])
            header.set_counts(3, 6)
            self.assertEqual(header.success.tolist(), [False, False, False])
            header.needed = 8
            self.assertEqual(len(header.success), 4)
            with self.assertRaises(ValueError):
                cls(1, 2, 3, 2)

    def test_forward_and_reply_without_link_header(self):
        sim = Simulation()
        left, right = Node(1, sim), Node(3, sim)
        router = Node(2, sim, qprotocols=QProtocolStack(
            l1_qprotocol=L1_EGP(), l2_qprotocol=L2_FIP(),
            l3_qprotocol=L3_QFP({1: 1, 3: 3})))
        left.set_packet_connection(router)
        router.set_packet_connection(right)
        packet = Packet(1, 2, l3_src=1, l3_dst=3, payload=['data'])
        packet.l3_set_cf()
        left.send_packet(packet)
        incoming = router._channels['pc'][1][1].get()
        router.handle_packet(incoming)
        arrived = right._channels['pc'][2][1].get()
        self.assertEqual((arrived.src, arrived.dst), (2, 3))
        self.assertEqual((arrived.l3_src, arrived.l3_dst), (1, 3))
        self.assertFalse(arrived.has_l2)
        self.assertEqual(arrived.request_id, packet.request_id)
        self.assertEqual((packet.src, packet.dst), (1, 2))
        reply = arrived.copy()
        reply.reverse_hop()
        self.assertEqual((reply.src, reply.dst), (3, 2))
        reply.src, reply.dst = 3, 2
        right.send_packet(reply)
        self.assertEqual(router._channels['pc'][3][1].get().src, 3)

    def test_send_uses_envelope_not_link_header_addresses(self):
        sim = Simulation()
        left, right = Node(1, sim), Node(2, sim)
        left.set_packet_connection(right)
        packet = Packet(99, 2, layer2=L2_EPP(88, 77, 0, 0))
        left.send_packet(packet)
        arrived = right._channels['pc'][1][1].get()
        self.assertEqual((arrived.src, arrived.dst), (1, 2))
        self.assertEqual((arrived.l2_src, arrived.l2_dst), (88, 77))
        self.assertEqual(packet.src, 99)


if __name__ == '__main__':
    unittest.main()
