"""Behavioral regressions for request headers, quantum protocols and events."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qcns.python.components.packet.protocol import *
from qcns.python.components.packet.packet import Packet
from qcns.python.components.network.node import Node
from qcns.python.components.network.router import Router
from qcns.python.components.network.qprotocol import *
from qcns.python.components.simulation.simulation import Simulation
from qcns.python.components.hardware.memory import PQM_Model, LQM_Model
from qcns.python.components.hardware.connection import (PChannel_Model, SQC_Model,
    L3C_Model, SRC_Model, TPSC_Model, BSMC_Model, FSC_Model)

BELL = np.array([[.5, 0, 0, .5], [0, 0, 0, 0],
                 [0, 0, 0, 0], [.5, 0, 0, .5]], dtype=complex)


def connect(a, b):
    a.set_eqs_connection(b, sender_memory_config=PQM_Model(extraction_mode='fifo'),
                         receiver_memory_config=PQM_Model(extraction_mode='fifo'))


def bell_pair(a, b, layer=3):
    first, second = Simulation.create_qsystem(2).qubits
    a.apply_gate('H', first)
    a.apply_gate('CNOT', first, second)
    a._memory[b.id][0].store_qubit(layer, first, -1, a._time)
    b._memory[a.id][1].store_qubit(layer, second, -1, b._time)
    return first, second


class HeaderTests(unittest.TestCase):
    def test_constructor_is_independent_of_keyword_order(self):
        packet = Packet(1, 2, layer2=L2_EPP(1, 2, 0, 0), layer1=L1_SRP(0, 0))
        self.assertTrue(packet.has_l1)
        self.assertTrue(packet.is_l2)

    def test_header_changes_update_dispatch_without_other_headers(self):
        packet = Packet(1, 2)
        packet.layer3 = L3_CRP(1, 2, 1, 2, 1, 1)
        self.assertTrue(packet.is_l3)
        self.assertFalse(packet.has_l2)
        packet.layer3 = None
        self.assertEqual(packet.layer, 0)

    def test_missing_lower_headers_are_allowed(self):
        packet = Packet(1, 2, payload=['data'])
        self.assertTrue(packet.is_l7)
        self.assertFalse(packet.has_l1)
        self.assertFalse(packet.has_l2)

    def test_correction_resize_preserves_parity(self):
        packet = Packet(1, 2, l3_needed=3)
        packet.l3_update_es(3, 0)
        packet.l3_update_es(2, 1)
        packet.l3_needed = 2
        np.testing.assert_array_equal(packet.l3_x_count, [True, False])
        np.testing.assert_array_equal(packet.l3_z_count, [True, True])
        packet.l3_x_count = [False, True]
        packet.l3_update_x_count(1, 0)
        self.assertTrue(packet.l3_x_count[0])
        packet.l3_es_result = ([False, False], [True, False])
        self.assertTrue(packet.l3_z_count[0])

    def test_counts_and_shapes_are_validated(self):
        for cls, args in [(L1_SRP, (-1, 0)), (L3_CRP, (1, 2, 1, 2, 1.5, 1))]:
            with self.assertRaises(ValueError):
                cls(*args)
        for cls in [L2_EPP, L4_EPP]:
            header = cls(1, 2, 2, 4)
            header.success = [True, False]
            self.assertEqual(header.needed, 4)
            with self.assertRaises(ValueError):
                header.success = [True]

    def test_application_counts_and_payload_bits(self):
        header = L7_Protocol(1, 0, None)
        self.assertEqual(header.payload, [])
        header.requested = 3
        self.assertEqual(header.requested, 3)
        small = len(L7_Protocol(1, 0, ['x']))
        self.assertEqual(len(L7_Protocol(1, 0, ['xx'])) - small, 8)
        self.assertEqual(len(L7_Protocol(1, 0, ['é'])) - small, 8)
        packet = Packet(1, 2, l7_requested=1)
        self.assertEqual(packet.l7_requested, 1)

    def test_copy_retains_identity_but_not_mutable_headers(self):
        packet = Packet(1, 2, l3_needed=1, payload=[1])
        copied = packet.copy()
        self.assertEqual(copied.request_id, packet.request_id)
        copied.payload.append(2)
        copied.l3_update_es(3)
        self.assertEqual(packet.payload, [1])
        self.assertFalse(packet.l3_x_count[0])

    def test_classical_channel_snapshots_packet_contents(self):
        sim = Simulation()
        a, b = Node(1, sim), Node(2, sim)
        a.set_packet_connection(b)
        packet = Packet(1, 2, l3_needed=1, payload=['original'])
        a.send_packet(packet)
        packet.payload[0] = 'changed'
        packet.l3_update_es(3)
        arrived = b._channels['pc'][1][1].get()
        self.assertEqual(arrived.payload, ['original'])
        self.assertFalse(arrived.l3_x_count[0])


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation()
        self.a, self.b = Node(1, self.sim), Node(2, self.sim)
        connect(self.a, self.b)

    def test_retrieval_consumes_the_selected_qubit(self):
        first, _ = bell_pair(self.a, self.b)
        self.assertIs(self.a.l3_retrieve_qubit(2, 0), first)
        self.assertEqual(self.a.l3_num_qubits(2, 0), 0)

    def test_reservations_are_stable_and_exclusive(self):
        pairs = [bell_pair(self.a, self.b)[0] for _ in range(4)]
        r1 = self.a.l3_add_offset(2, 0, 1)
        r2 = self.a.l3_add_offset(2, 0, 2)
        self.assertEqual(self.a.l3_num_qubits(2, 0), 1)
        self.assertIs(self.a.l3_retrieve_qubit(2, 0), pairs[3])
        self.assertIs(self.a.l3_retrieve_qubit(2, 0, offset_index=r1), pairs[0])
        self.a.l3_remove_offset(2, 0, r1)
        self.assertIs(self.a.l3_retrieve_qubit(2, 0, offset_index=r2), pairs[1])
        self.assertIs(self.a.l3_retrieve_qubit(2, 0, offset_index=r2), pairs[2])
        self.a.l3_remove_offset(2, 0, r2)
        self.assertEqual(len(self.a._memory[2][0]), 0)

    def test_reset_handles_classical_only_neighbors_and_reservations(self):
        c = Node(3, self.sim)
        self.a.set_packet_connection(c)
        bell_pair(self.a, self.b)
        self.a.l3_add_offset(2, 0, 1)
        self.a.reset()
        self.assertEqual(self.a.l3_num_qubits(2, 0), 0)
        self.assertEqual(self.a._memory[2][0]._offsets, {})

    def test_mixed_memory_types_match_their_configs(self):
        self.a.set_eqs_connection(self.b, sender_memory_config=PQM_Model(),
                                 receiver_memory_config=LQM_Model())
        self.assertEqual(type(self.a._memory[2][0]).__name__, 'PhysicalQuantumMemory')
        self.assertEqual(type(self.b._memory[1][1]).__name__, 'PhysicalQuantumMemory')
        self.assertEqual(type(self.a._memory[2][1]).__name__, 'LogicalQuantumMemory')

    def test_l2_queue_and_purification_use_the_right_store(self):
        marker = Packet(1, 2, l2_requested=1, l2_needed=2)
        self.a.l2_store_packet(2, 0, marker)
        self.assertIs(self.a.l2_retrieve_packet(2, 0), marker)
        bell_pair(self.a, self.b, 1)
        bell_pair(self.a, self.b, 1)
        result = self.a.l2_purification(2, 0)
        self.assertEqual(len(result), 1)
        self.assertEqual(self.a.l1_num_qubits(2, 0), 0)
        self.assertEqual(self.a.l2_num_qubits(2, 0), 1)

    def test_l2_result_comparison_uses_the_local_direction(self):
        packet = Packet(2, 1, l2_requested=1, l2_needed=2)
        packet.l2_set_ack()  # Peer's SEND measurement -> our RECEIVE store.
        packet.l2_success = [True]
        self.a._layer_results[2][1][2].append(np.array([True]))
        np.testing.assert_array_equal(self.a.l2_compare_results(packet), [True])


class ProtocolTests(unittest.TestCase):
    def test_stacks_are_independent_and_missing_layers_fail(self):
        configuration = QProtocolStack(l1_qprotocol=L1_EGP())
        a, b = Node(1, Simulation(), qprotocols=configuration), Node(2, Simulation(), qprotocols=configuration)
        self.assertIs(a.l1_qprotocol.host, a)
        self.assertIs(b.l1_qprotocol.host, b)
        self.assertIsNot(a.l1_qprotocol, b.l1_qprotocol)
        with self.assertRaises(ValueError):
            QProtocolStack(l1_qprotocol=L1_EGP(), l3_qprotocol=L3_QFP({}))
        with self.assertRaisesRegex(ValueError, 'specify their code'):
            L2_FIP('qecp').input_block_size()

    def test_srp_reply_does_not_change_retry_neighbor(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP('srp'), l2_qprotocol=L2_FIP())
        a, b = Node(1, sim, qprotocols=config), Node(2, sim, qprotocols=config)
        connect(a, b)
        bell_pair(a, b, 0)
        packet = Packet(1, 2, l1_requested=1, l1_needed=1)
        packet.l1_success = [True]
        b.handle_packet(packet)
        self.assertEqual(packet.src, 1)
        reply = a._channels['pc'][2][1].get()
        a.handle_packet(reply)
        self.assertEqual(a.l3_num_qubits(2, 0), 1)
        self.assertEqual(b.l3_num_qubits(1, 1), 1)

    def test_l3cp_retries_only_missing_pairs_at_initiator(self):
        sim = Simulation()
        a = Node(1, sim, qprotocols=QProtocolStack(l1_qprotocol=L1_EGP()))
        b = Node(2, sim, qprotocols=QProtocolStack(l1_qprotocol=L1_EGP()))
        connect(a, b)
        bell_pair(a, b, 0)
        a.l0_store_qubit(Simulation.create_qsystem(1).qubits, 2, 0)
        extra = Simulation.create_qsystem(1).qubits
        b.l0_store_qubit(extra, 1, 1)
        packet = Packet(1, 2, l1_requested=2, l1_needed=2)
        packet.l1_success = [True, False]
        b.handle_packet(packet)
        self.assertEqual(b.l3_num_qubits(1, 1), 1)
        a.attempt_bell_pairs = Mock()
        a.handle_packet(a._channels['pc'][2][1].get())
        a.attempt_bell_pairs.assert_called_once_with(2, 1, True)

    def test_epp_matches_out_of_order_batches(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP('srp', reattempt=False),
                               l2_qprotocol=L2_FIP('epp', reattempt=False))
        a, b = Node(1, sim, qprotocols=config), Node(2, sim, qprotocols=config)
        connect(a, b)
        for identifier in [101, 102]:
            bell_pair(a, b, 1)
            bell_pair(a, b, 1)
            a.l2_qprotocol.on_qubits_ready(2, 0, 2, identifier)
            b.l2_qprotocol.on_qubits_ready(1, 1, 2, identifier)
        to_a = [a._channels['pc'][2][1].get() for _ in range(2)]
        to_b = [b._channels['pc'][1][1].get() for _ in range(2)]
        for packet in to_a[::-1]:
            a.handle_packet(packet)
        for packet in to_b:
            b.handle_packet(packet)
        self.assertEqual(a.l3_num_qubits(2, 0), 2)
        self.assertEqual(b.l3_num_qubits(1, 1), 2)
        self.assertEqual(a.l2_num_qubits(2, 0), 0)
        for _ in range(2):
            left, right = a.l3_retrieve_qubit(2, 0), b.l3_retrieve_qubit(1, 1)
            self.assertIs(left.qsystem, right.qsystem)
            np.testing.assert_allclose(left.state, BELL, atol=1e-10)

    def test_epp_can_receive_peer_result_before_local_generation(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP('srp', reattempt=False),
                               l2_qprotocol=L2_FIP('epp', reattempt=False))
        a, b = Node(1, sim, qprotocols=config), Node(2, sim, qprotocols=config)
        connect(a, b)
        bell_pair(a, b, 1)
        bell_pair(a, b, 1)
        a.l2_qprotocol.on_qubits_ready(2, 0, 2, 99)
        b.handle_packet(b._channels['pc'][1][1].get())
        self.assertEqual(b.l3_num_qubits(1, 1), 0)
        b.l2_qprotocol.on_qubits_ready(1, 1, 2, 99)
        a.handle_packet(a._channels['pc'][2][1].get())
        self.assertEqual(b.l3_num_qubits(1, 1), 1)

    def test_teleportation_preserves_state_for_all_outcomes(self):
        seen = set()
        for seed in range(32):
            np.random.seed(seed)
            sim = Simulation()
            config = QProtocolStack(l7_qprotocol=L7_TPP())
            a, b = Node(1, sim, qprotocols=config), Node(2, sim, qprotocols=config)
            connect(a, b)
            bell_pair(a, b)
            data = sim.create_qsystem(1).qubits
            a.apply_gate('H', data)
            a.apply_gate('T', data)
            expected = data.state.copy()
            packet = a.l7_qprotocol.send(data, 2, 2)
            seen.add(packet.payload[0])
            received = b.l7_qprotocol.handle_packet(packet)[0]
            np.testing.assert_allclose(received.state, expected, atol=1e-10)
            self.assertEqual(a.l3_num_qubits(2, 0), 0)
            self.assertEqual(b.l3_num_qubits(1, 1), 0)
        self.assertEqual(seen, {0, 1, 2, 3})

    def test_two_repeater_swapping_preserves_entanglement(self):
        for mode in ['crp', 'frp']:
            for seed in range(8):
                np.random.seed(seed)
                sim = Simulation()
                nodes = [Node(i, sim) for i in range(4)]
                for a, b in zip(nodes, nodes[1:]):
                    connect(a, b)
                    bell_pair(a, b)
                packet = Packet(0, 1, l3_src=0, l3_dst=3, l3_needed=1)
                for index in [1, 2]:
                    protocol = L3_QFP({3: index + 1, 0: index - 1}, mode)
                    protocol.host = nodes[index]
                    protocol.handle_packet(packet)
                remote = nodes[3].l3_retrieve_qubit(2, 1)
                if packet.l3_x_count[0]:
                    nodes[3].apply_gate('X', remote)
                if packet.l3_z_count[0]:
                    nodes[3].apply_gate('Z', remote)
                np.testing.assert_allclose(remote.state, BELL, atol=1e-10)

    def test_waiting_request_keeps_reservation_until_ready(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP(reattempt=False),
                               l2_qprotocol=L2_FIP(), l3_qprotocol=L3_QFP({0: 0, 2: 2}))
        a, router, b = Node(0, sim), Node(1, sim, qprotocols=config), Node(2, sim)
        connect(a, router)
        connect(router, b)
        bell_pair(a, router)
        router.l1_qprotocol.request_entanglement = Mock()
        packet = Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=1)
        router.handle_packet(packet)
        router.l1_qprotocol.request_entanglement.assert_called_once_with(2, 1, estimate=True)
        router.l3_qprotocol.handle_stored_packets(2)
        self.assertEqual(router.l3_num_packets(2, 0), 1)
        self.assertEqual(len(router._memory[0][1]._offsets), 1)
        bell_pair(router, b)
        router.l3_qprotocol.on_qubits_ready(2, 0, 1)
        self.assertEqual(router.l3_num_packets(2, 0), 0)
        self.assertEqual(router._memory[0][1]._offsets, {})

    def test_partial_forwarding_preserves_previous_parity(self):
        sim = Simulation()
        a, router, b = [Node(i, sim) for i in range(3)]
        connect(a, router)
        connect(router, b)
        for _ in range(2):
            bell_pair(a, router)
        bell_pair(router, b)
        packet = Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=2)
        packet.l3_update_es(3, 0)
        packet.l3_set_pr()
        protocol = L3_QFP({2: 2, 0: 0})
        protocol.host = router
        protocol.handle_packet(packet)
        self.assertEqual(packet.l3_needed, 1)
        # Quantum correctness with an existing frame is covered by CRP/FRP tests.
        self.assertEqual(len(packet.l3_x_count), 1)
        self.assertEqual(router.l3_num_qubits(0, 1), 1)

    def test_teleportation_over_swapped_pairs_combines_corrections(self):
        for seed in range(8):
            np.random.seed(seed)
            sim = Simulation()
            config = QProtocolStack(l7_qprotocol=L7_TPP())
            nodes = [Node(index, sim, qprotocols=config) for index in range(4)]
            for left, right in zip(nodes, nodes[1:]):
                connect(left, right)
                bell_pair(left, right)
            request = Packet(0, 1, l3_src=0, l3_dst=3, l3_needed=1)
            for index in [1, 2]:
                forwarding = L3_QFP({3: index + 1, 0: index - 1})
                forwarding.host = nodes[index]
                forwarding.handle_packet(request)
            data = sim.create_qsystem(1).qubits
            nodes[0].apply_gate('H', data)
            nodes[0].apply_gate('T', data)
            expected = data.state.copy()
            packet = nodes[0].l7_qprotocol.send(data, 3, 1, corrections=request.l3_es_result)
            for index in [1, 2]:
                forwarding = L3_QFP({3: index + 1})
                forwarding.host = nodes[index]
                forwarding.handle_packet(packet)
            received = nodes[3].l7_qprotocol.handle_packet(packet)[0]
            np.testing.assert_allclose(received.state, expected, atol=1e-10)


class L3SwappingTests(unittest.TestCase):
    def network(self, mode='frp'):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP(reattempt=False),
                                l2_qprotocol=L2_FIP(), l3_qprotocol=L3_QFP({0: 0, 2: 2}, mode))
        a, router, b = Node(0, sim), Node(1, sim, qprotocols=config), Node(2, sim)
        connect(a, router)
        connect(router, b)
        return a, router, b

    def test_node_crp_and_frp_preserve_all_incoming_frames(self):
        for mode in ('crp', 'frp'):
            for frame in range(4):
                for seed in range(4):
                    np.random.seed(seed)
                    a, router, b = self.network(mode)
                    _, incoming = bell_pair(a, router)
                    bell_pair(router, b)
                    if frame & 1:
                        router.apply_gate('X', incoming)
                    if frame & 2:
                        router.apply_gate('Z', incoming)
                    packet = Packet(0, 2, l3_src=0, l3_dst=2, l3_needed=1)
                    packet.l3_update_es(frame, 0)
                    operation = getattr(router, 'apply_entanglement_swapping_' + mode)
                    operation(packet)
                    remote = b.l3_retrieve_qubit(1, 1)
                    if packet.l3_x_count[0]:
                        b.apply_gate('X', remote)
                    if packet.l3_z_count[0]:
                        b.apply_gate('Z', remote)
                    np.testing.assert_allclose(remote.state, BELL, atol=1e-10)
                    self.assertEqual(router.l3_num_qubits(0, 1), 0)
                    self.assertEqual(router.l3_num_qubits(2, 0), 0)

    def test_insufficient_resources_do_not_consume_incoming_pair(self):
        a, router, b = self.network()
        bell_pair(a, router)
        packet = Packet(0, 2, l3_src=0, l3_dst=2, l3_needed=1)
        packet.l3_update_es(3, 0)
        with self.assertRaisesRegex(ValueError, 'Not enough'):
            router.apply_entanglement_swapping_crp(packet)
        self.assertEqual(router.l3_num_qubits(0, 1), 1)
        self.assertEqual(packet.l3_es_result, ([True], [True]))

    def test_queued_request_survives_operation_failure(self):
        a, router, b = self.network()
        bell_pair(a, router)
        router.l1_qprotocol.request_entanglement = Mock()
        packet = Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=1)
        router.handle_packet(packet)
        bell_pair(router, b)
        router.apply_entanglement_swapping_frp = Mock(side_effect=RuntimeError('operation unavailable'))
        with self.assertRaisesRegex(RuntimeError, 'operation unavailable'):
            router.l3_qprotocol.handle_stored_packets(2)
        self.assertEqual(router.l3_num_packets(2, 0), 1)
        self.assertEqual(len(router._memory[0][1]._offsets), 1)
        self.assertEqual(router.l3_num_qubits(2, 0), 1)

    def test_fifo_queue_drains_all_ready_reserved_requests(self):
        a, router, b = self.network()
        router.l1_qprotocol.request_entanglement = Mock()
        for identifier in (201, 202):
            bell_pair(a, router)
            router.handle_packet(Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=1,
                                        request_id=identifier))
        self.assertEqual(router.l3_num_packets(2, 0), 2)
        bell_pair(router, b)
        router.l3_qprotocol.on_qubits_ready(2, 0, 1)
        self.assertEqual(router.l3_num_packets(2, 0), 1)
        self.assertEqual(b._channels['pc'][1][1].get().request_id, 201)
        bell_pair(router, b)
        router.l3_qprotocol.on_qubits_ready(2, 0, 1)
        self.assertEqual(router.l3_num_packets(2, 0), 0)
        self.assertEqual(b._channels['pc'][1][1].get().request_id, 202)
        self.assertEqual(router._memory[0][1]._offsets, {})


class EventTests(unittest.TestCase):
    def test_receive_waits_for_arrival_and_drains_multiple_packets(self):
        sim = Simulation()
        class Sender(Node):
            async def run(self):
                self.send_packet(Packet(1, 2, payload=['first']))
                await self.wait(0.002)
                self.send_packet(Packet(1, 2, payload=['second']))
        class Receiver(Node):
            async def run(self):
                self.received = []
                for _ in range(2):
                    packet = await self.receive_packet()
                    self.received.append((packet.payload[0], self._time))
        a, b = Sender(1, sim), Receiver(2, sim)
        a.set_packet_connection(b, PChannel_Model(length=100), PChannel_Model(length=100))
        sim.run()
        self.assertEqual(b.received, [('first', 0.0005), ('second', 0.0025)])

    def test_sender_specific_timeout_ignores_other_neighbors(self):
        sim = Simulation()
        class Waiting(Node):
            async def run(self):
                self.first = await self.receive_packet(2, time_out=0.003)
                self.finished_at = self._time
                self.other = await self.receive_packet(3)
        class Other(Node):
            async def run(self):
                self.send_packet(Packet(3, 1, payload=['other']))
        a, b, c = Waiting(1, sim), Node(2, sim), Other(3, sim)
        a.set_packet_connection(b)
        a.set_packet_connection(c)
        sim.run()
        self.assertIsNone(a.first)
        self.assertEqual(a.finished_at, 0.003)
        self.assertEqual(a.other.payload, ['other'])

    def test_filtered_receive_keeps_other_application_messages(self):
        sim = Simulation()
        class Sender(Node):
            async def run(self):
                self.send_packet(Packet(1, 2, l3_src=1, l3_dst=2, l3_needed=1))
                self.send_packet(Packet(1, 2, l3_src=1, l3_dst=2, payload=['app']))
        class Receiver(Node):
            async def run(self):
                self.app = await self.receive_packet(layer=5)
                self.control = await self.receive_packet()
        a, b = Sender(1, sim), Receiver(2, sim)
        a.set_packet_connection(b)
        sim.run()
        self.assertEqual(b.app.payload, ['app'])
        self.assertTrue(b.control.is_l3)

    def test_buffered_receives_preserve_order_without_consuming_protocol_queues(self) -> None:
        sim = Simulation()

        class FirstSender(Node):
            async def run(self) -> None:
                self.send_packet(Packet(2, 1, l3_src=20, l3_dst=1, l3_needed=1, request_id=10))
                await self.wait(.002)
                self.send_packet(Packet(2, 1, l3_src=20, l3_dst=1, payload=['third'], request_id=12))

        class SecondSender(Node):
            async def run(self) -> None:
                await self.wait(.001)
                self.send_packet(Packet(3, 1, l3_src=30, l3_dst=1, payload=['second'], request_id=11))
                await self.wait(.002)
                self.send_packet(Packet(3, 1, l3_src=99, l3_dst=1, payload=['selected'], request_id=13))

        class Receiver(Node):
            async def run(self) -> None:
                self.selected = await self.receive_packet(layer=5, end_sender=99)
                self.buffered = [await self.receive_packet(time_out=0.) for _ in range(3)]
                self.exhausted = await self.receive_packet(time_out=0.)

        receiver, first, second = Receiver(1, sim), FirstSender(2, sim), SecondSender(3, sim)
        receiver.set_packet_connection(first)
        receiver.set_packet_connection(second)
        pending = Packet(2, 1, l3_src=20, l3_dst=1, l3_needed=1, request_id=99)
        receiver.l3_store_packet(2, 1, pending, offset_index=7)
        receiver.l1_store_packet(2, 1, Packet(2, 1, l1_requested=1, request_id=98))
        sim.run()
        self.assertEqual(receiver.selected.request_id, 13)
        self.assertEqual([packet.request_id for packet in receiver.buffered], [10, 11, 12])
        self.assertIsNone(receiver.exhausted)
        self.assertEqual(receiver.l3_retrieve_packet(2, 1), (pending, 7))
        self.assertEqual(receiver.l1_retrieve_packet(2, 1).request_id, 98)

    def test_buffered_sender_filter_and_reset_after_timeout(self) -> None:
        sim = Simulation()
        receiver, first, second = Node(1, sim), Node(2, sim), Node(3, sim)
        receiver.set_packet_connection(first)
        receiver.set_packet_connection(second)
        first.send_packet(Packet(2, 1, l3_src=20, l3_dst=1, l3_needed=1, request_id=10))
        second.send_packet(Packet(3, 1, l3_src=30, l3_dst=1, l3_needed=1, request_id=11))
        receiver._time = 1.
        self.assertIsNone(asyncio.run(receiver.receive_packet(layer=5, time_out=0.)))
        selected = asyncio.run(receiver.receive_packet(sender=3, layer=3, end_sender=30, time_out=0.))
        self.assertEqual(selected.request_id, 11)
        sim.reset()
        self.assertIsNone(asyncio.run(receiver.receive_packet(time_out=0.)))

    def test_classical_forwarding_uses_router_stack(self):
        sim = Simulation()
        class Sender(Node):
            async def run(self):
                packet = Packet(0, 1, l3_src=0, l3_dst=2, payload=['app'])
                packet.l3_set_cf()
                self.send_packet(packet)
        class Receiver(Node):
            async def run(self):
                self.packet = await self.receive_packet()
        a, r, b = Sender(0, sim), Router(1, sim, routing_table={0: 0, 2: 2}), Receiver(2, sim)
        a.set_packet_connection(r)
        r.set_packet_connection(b)
        sim.run()
        self.assertEqual(b.packet.payload, ['app'])
        self.assertEqual(b.packet.src, 1)
        self.assertEqual(b.packet.l3_hop_count, 1)

    def test_simulation_reset_can_run_again(self):
        sim = Simulation()
        class Sender(Node):
            async def run(self):
                self.send_packet(Packet(1, 2))
        class Receiver(Node):
            async def run(self):
                self.packet = await self.receive_packet(time_out=0.1)
        a, b = Sender(1, sim), Receiver(2, sim)
        a.set_packet_connection(b)
        sim.run()
        first = b.packet.request_id
        sim.reset()
        sim.run()
        self.assertNotEqual(first, b.packet.request_id)
        self.assertEqual(b._time, 0)

    def test_single_qubit_source_and_quantum_channel(self):
        sim = Simulation()
        class Sender(Node):
            async def run(self):
                self.create_qubit(2, 2)
        class Receiver(Node):
            async def run(self):
                self.received = [await self.receive_qubit() for _ in range(2)]
        a, b = Sender(1, sim), Receiver(2, sim)
        a.set_sqs_connection(b, SQC_Model(), SQC_Model())
        sim.run()
        self.assertEqual(len(b.received), 2)
        self.assertTrue(all(qubit is not None for qubit in b.received))

    def test_deadlock_is_reported(self):
        sim = Simulation()
        class Waiting(Node):
            async def run(self):
                await self.receive_packet()
        Waiting(1, sim)
        with self.assertRaisesRegex(RuntimeError, 'deadlock'):
            sim.run()

    def test_all_generation_modes_with_real_connections(self):
        for mode, model_type in [('l3cp', L3C_Model), ('srp', SRC_Model),
                                 ('tpsp', TPSC_Model), ('bsmp', BSMC_Model),
                                 ('fsp', FSC_Model)]:
            for allocation in ['attempt', 'create']:
                with self.subTest(mode=mode, allocation=allocation):
                    np.random.seed(123)
                    sim = Simulation()
                    config = QProtocolStack(l1_qprotocol=L1_EGP(mode, allocation, False),
                                            l2_qprotocol=L2_FIP(reattempt=False))
                    class Sender(Node):
                        async def run(self):
                            self.l1_qprotocol.request_entanglement(2, 2)
                            for _ in range(2 if mode == 'tpsp' else 1):
                                self.handle_packet(await self.receive_packet(time_out=1))
                    class Receiver(Node):
                        async def run(self):
                            for _ in range(2 if mode == 'tpsp' else 1):
                                self.handle_packet(await self.receive_packet(time_out=1))
                    a, b = Sender(1, sim, qprotocols=config), Receiver(2, sim, qprotocols=config)
                    model = model_type(num_sources=2)
                    a.set_eqs_connection(b, model, model, PQM_Model(), PQM_Model())
                    sim.run()
                    self.assertEqual(a.l3_num_qubits(2, 0), b.l3_num_qubits(1, 1))
                    if allocation == 'create':
                        self.assertEqual(a.l3_num_qubits(2, 0), 2)

    def test_srp_and_epp_complete_a_real_handshake(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP('srp', 'create', False),
                                l2_qprotocol=L2_FIP('epp', False))
        class Sender(Node):
            async def run(self):
                self.l1_qprotocol.request_entanglement(2, 4)
                for _ in range(2):
                    self.handle_packet(await self.receive_packet(time_out=1))
        class Receiver(Node):
            async def run(self):
                for _ in range(2):
                    self.handle_packet(await self.receive_packet(time_out=1))
        a, b = Sender(1, sim, qprotocols=config), Receiver(2, sim, qprotocols=config)
        model = SRC_Model(num_sources=2)
        a.set_eqs_connection(b, model, model, PQM_Model(), PQM_Model())
        sim.run()
        self.assertEqual(a.l3_num_qubits(2, 0), 2)
        self.assertEqual(b.l3_num_qubits(1, 1), 2)
        for _ in range(2):
            left, right = a.l3_retrieve_qubit(2, 0), b.l3_retrieve_qubit(1, 1)
            self.assertIs(left.qsystem, right.qsystem)
            np.testing.assert_allclose(left.state, BELL, atol=1e-10)

    def test_teleportation_receive_dispatches_generation_control(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP(reattempt=False),
                                l2_qprotocol=L2_FIP(), l7_qprotocol=L7_TPP())
        class Sender(Node):
            async def run(self):
                self.l1_qprotocol.request_entanglement(2, 1)
                while not self.l3_num_qubits(2, 0):
                    self.handle_packet(await self.receive_packet())
                data = self._sim.create_qsystem(1).qubits
                self.apply_gate('H', data)
                self.apply_gate('T', data)
                self.expected = data.state.copy()
                self.l7_qprotocol.send(data, 2, 2)
        class Receiver(Node):
            async def run(self):
                self.received = await self.l7_qprotocol.receive(time_out=1)
        a, b = Sender(1, sim, qprotocols=config), Receiver(2, sim, qprotocols=config)
        connect(a, b)
        sim.run()
        np.testing.assert_allclose(b.received[0].state, a.expected, atol=1e-10)


class L1BufferTests(unittest.TestCase):
    def setUp(self):
        sim = Simulation()
        config = QProtocolStack(l1_qprotocol=L1_EGP('tpsp', reattempt=False),
                                l2_qprotocol=L2_FIP())
        self.node = Node(1, sim, qprotocols=config)
        self.peer = Node(2, sim)
        self.node.set_packet_connection(self.peer)
        self.node.l0_move_qubits_l1 = Mock()
        self.node.l2_qprotocol.on_qubits_ready = Mock()

    def packet(self, identifier, success, *, source=False):
        packet = Packet(2, 1, l1_requested=len(success),
                        l1_needed=len(success), l1_protocol=1, request_id=identifier)
        packet.l1_success = success
        if source:
            packet.l1_set_ps()
        else:
            packet.l1_set_ack()
        return packet

    def test_source_results_live_in_node_buffers_until_peer_arrives(self):
        source = self.packet(101, [True, False], source=True)
        self.node.handle_packet(source)
        self.assertTrue(self.node.l1_check_results(2, 0, request_id=101))
        self.assertEqual(self.node.l1_num_results(2, 0), 1)
        source.l1_success[:] = False
        self.node.handle_packet(self.packet(101, [True, True]))
        np.testing.assert_array_equal(self.node.l0_move_qubits_l1.call_args.args[2], [True, False])
        self.assertEqual(self.node.l1_num_results(2, 0), 0)
        self.node.l2_qprotocol.on_qubits_ready.assert_called_once_with(2, 0, 1, 101)

    def test_peer_packet_waits_in_node_queue_for_matching_source(self):
        peer = self.packet(101, [True, False])
        self.node.handle_packet(peer)
        self.assertTrue(self.node.l1_check_packets(2, 0, request_id=101))
        self.node.l0_move_qubits_l1.assert_not_called()
        peer.l1_success[:] = False
        self.node.handle_packet(self.packet(101, [True, True], source=True))
        np.testing.assert_array_equal(self.node.l0_move_qubits_l1.call_args.args[2], [True, False])
        self.assertEqual(self.node.l1_num_packets(2, 0), 0)
        self.assertEqual(self.node.l1_num_results(2, 0), 0)

    def test_reordered_requests_match_by_id_instead_of_fifo(self):
        self.node.handle_packet(self.packet(101, [True, False], source=True))
        self.node.handle_packet(self.packet(102, [False, True], source=True))
        self.node.handle_packet(self.packet(102, [True, True]))
        self.node.handle_packet(self.packet(101, [True, True]))
        results = [call.args[2] for call in self.node.l0_move_qubits_l1.call_args_list]
        np.testing.assert_array_equal(results[0], [False, True])
        np.testing.assert_array_equal(results[1], [True, False])
        self.assertEqual(self.node.l1_num_results(2, 0), 0)

    def test_reset_clears_waiting_l1_messages_and_results(self):
        self.node.handle_packet(self.packet(101, [True], source=True))
        self.node.handle_packet(self.packet(102, [True]))
        self.node.reset()
        self.assertFalse(self.node.l1_check_results(2, 0))
        self.assertFalse(self.node.l1_check_packets(2, 0))

    def test_result_shape_error_keeps_local_result_available(self):
        self.node.handle_packet(self.packet(101, [True, False], source=True))
        with self.assertRaisesRegex(ValueError, 'L1 result counts'):
            self.node.handle_packet(self.packet(101, [True]))
        np.testing.assert_array_equal(self.node.l1_retrieve_result(2, 0), [True, False])


if __name__ == '__main__':
    unittest.main()
