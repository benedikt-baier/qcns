"""End-to-end fidelity improvement through classical-only intermediate nodes."""
import unittest
from unittest.mock import patch
import numpy as np
from test_protocols import Simulation, Node, Packet, L1_EGP, L2_FIP, L3_QFP, L7_TPP, QProtocolStack, connect, bell_pair, BELL
from qcns.python.components.network.qprotocol import L4_FIP
from qcns.python.components.qubit.qec import get_qec_code


class L4Tests(unittest.TestCase):
    def network(self, mode='epp'):
        sim = Simulation()
        config = QProtocolStack(l4_qprotocol=L4_FIP(mode), l7_qprotocol=L7_TPP())
        left, right = Node(0, sim, qprotocols=config), Node(2, sim, qprotocols=config)
        router_config = QProtocolStack(l1_qprotocol=L1_EGP(reattempt=False),
                                       l2_qprotocol=L2_FIP(), l3_qprotocol=L3_QFP({0: 0, 2: 2}))
        router = Node(1, sim, qprotocols=router_config)
        connect(left, router)
        connect(router, right)
        return left, router, right

    def establish(self, nodes, inputs, identifier=101, code=None):
        left, router, right = nodes
        size = 1 if left.l4_qprotocol.fip_mode == 'necp' else (2 if code is None else get_qec_code(code).length)
        for _ in range(inputs):
            bell_pair(left, router)
            bell_pair(router, right)
        request = Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=inputs,
                         l4_src=0, l4_dst=0, l4_requested=inputs//size, l4_needed=inputs,
                         l4_code=code, request_id=identifier)
        router.handle_packet(request.copy())
        return request

    def drain(self, nodes):
        for _ in range(20):
            active = False
            for node in nodes:
                for _, stores in node._channels['pc'].items():
                    while not stores[1].empty():
                        node.handle_packet(stores[1].get())
                        active = True
            if not active:
                return
        self.fail('Control exchange did not settle')

    def test_epp_across_router_corrects_swapping_and_preserves_pairs(self):
        for seed in range(8):
            np.random.seed(seed)
            nodes = self.network()
            left, router, right = nodes
            request = self.establish(nodes, 4)
            left.l4_qprotocol.request_fidelity_improvement(request)
            with patch.object(router, 'apply_gate', side_effect=AssertionError('Intermediate cannot purify')), \
                 patch.object(router.l3_qprotocol, 'swap_entanglement', side_effect=AssertionError('Classical flag required')):
                self.drain(nodes)
            self.assertEqual(left.l4_num_qubits(2, 0), 2)
            self.assertEqual(right.l4_num_qubits(0, 1), 2)
            for _ in range(2):
                a, b = left.l4_retrieve_qubit(2, 0), right.l4_retrieve_qubit(0, 1)
                self.assertIs(a.qsystem, b.qsystem)
                np.testing.assert_allclose(a.state, BELL, atol=1e-10)
            self.assertEqual(left.l3_num_qubits(1, 0), 0)
            self.assertEqual(right.l3_num_qubits(1, 1), 0)

    def test_qec_across_router_and_teleportation_use_improved_outputs(self):
        for code in ('five_qubit', 'steane'):
            nodes = self.network('qecp')
            left, router, right = nodes
            request = self.establish(nodes, get_qec_code(code).length, code=code)
            left.l4_qprotocol.request_fidelity_improvement(request)
            with patch.object(router, 'apply_gate', side_effect=AssertionError('No intermediate quantum operations')):
                self.drain(nodes)
                self.assertEqual(left.l4_num_qubits(2, 0), 1)
                self.assertEqual(right.l4_num_qubits(0, 1), 1)
                data = Simulation.create_qsystem(1).qubits
                left.apply_gate('H', data)
                left.apply_gate('T', data)
                expected = data.state.copy()
                left.l7_qprotocol.send(data, 2, 1)
                router.handle_packet(router._channels['pc'][0][1].get())
                received = right.handle_packet(right._channels['pc'][1][1].get())[0]
            np.testing.assert_allclose(received.state, expected, atol=1e-10)
            self.assertEqual(left.l4_num_qubits(2, 0), 0)
            self.assertEqual(right.l4_num_qubits(0, 1), 0)

    def test_necp_promotes_existing_pairs_without_l4_exchange(self):
        nodes = self.network('necp')
        left, router, right = nodes
        request = self.establish(nodes, 1)
        left.l4_qprotocol.request_fidelity_improvement(request)
        self.drain(nodes)
        a, b = left.l4_retrieve_qubit(2, 0), right.l4_retrieve_qubit(0, 1)
        self.assertIs(a.qsystem, b.qsystem)
        np.testing.assert_allclose(a.state, BELL, atol=1e-10)

    def test_remote_control_can_arrive_before_local_batch(self):
        nodes = self.network()
        left, router, right = nodes
        request = self.establish(nodes, 2)
        right.handle_packet(right._channels['pc'][1][1].get())
        router.handle_packet(router._channels['pc'][2][1].get())
        left.handle_packet(left._channels['pc'][1][1].get())
        self.assertIsNotNone(left.l4_peer_packet(2, 0, request.request_id))
        left.l4_qprotocol.request_fidelity_improvement(request)
        self.drain(nodes)
        self.assertEqual(left.l4_num_qubits(2, 0), 1)
        self.assertEqual(right.l4_num_qubits(0, 1), 1)

    def test_reset_discards_pending_and_ready_end_to_end_pairs(self):
        nodes = self.network()
        left, router, right = nodes
        request = self.establish(nodes, 2)
        left.l4_qprotocol.request_fidelity_improvement(request)
        left.reset()
        self.assertIsNone(left.l4_peek_batch(2, 0))
        self.assertIsNone(left.l4_peer_packet(2, 0, request.request_id))
        self.assertEqual(left.l4_num_qubits(2, 0), 0)

    def test_invalid_control_keeps_batch_and_qubits(self):
        nodes = self.network()
        left, router, right = nodes
        request = self.establish(nodes, 2)
        left.l4_qprotocol.request_fidelity_improvement(request)
        peer = Packet(1, 0, l3_src=2, l3_dst=0, l4_src=0, l4_dst=0,
                      l4_requested=2, l4_needed=4, request_id=request.request_id)
        peer.l3_set_cf()
        peer.l4_protocol = 0
        with self.assertRaisesRegex(ValueError, 'counts'):
            left.handle_packet(peer)
        self.assertIsNotNone(left.l4_peek_batch(2, 0))
        self.assertIsNotNone(left.l4_peer_packet(2, 0, request.request_id))

    def test_l4_header_has_independent_code_and_result_size(self):
        packet = Packet(0, 1, l3_src=0, l3_dst=2, l4_src=0, l4_dst=0,
                        l4_requested=2, l4_needed=10, l4_code='five_qubit')
        self.assertIsNone(packet.l2_code)
        self.assertEqual(packet.l4_code, 'five_qubit')
        packet.l4_success = [True, False]
        copy = packet.copy()
        copy.l4_set_complete()
        self.assertFalse(packet.l4_complete)
        packet.l4_needed = 15
        np.testing.assert_array_equal(packet.l4_success, [True, False, False])

    def test_reordered_batches_keep_output_pairing(self):
        nodes = self.network()
        left, router, right = nodes
        for identifier in (301, 302):
            request = self.establish(nodes, 2, identifier)
            left.l4_qprotocol.request_fidelity_improvement(request)
            right.handle_packet(right._channels['pc'][1][1].get())
        # Forward receiver results in reverse order to the initiator.
        peers = [router._channels['pc'][2][1].get() for _ in range(2)]
        for packet in reversed(peers):
            router.handle_packet(packet)
            left.handle_packet(left._channels['pc'][1][1].get())
        self.drain(nodes)
        for _ in range(2):
            self.assertIs(left.l4_retrieve_qubit(2, 0).qsystem,
                          right.l4_retrieve_qubit(0, 1).qsystem)

    def test_failed_epp_batch_discards_both_halves(self):
        nodes = self.network()
        left, router, right = nodes
        request = self.establish(nodes, 2)
        left.l4_qprotocol.request_fidelity_improvement(request)
        right.handle_packet(right._channels['pc'][1][1].get())
        # Force a disagreement consistently in both peers' received records.
        sender = router._channels['pc'][0][1].get()
        receiver = router._channels['pc'][2][1].get()
        sender.l4_success = ~right.l4_peek_batch(0, 1).results
        receiver.l4_success = ~left.l4_peek_batch(2, 0).results
        router.handle_packet(sender)
        router.handle_packet(receiver)
        self.drain(nodes)
        self.assertEqual(left.l4_num_qubits(2, 0), 0)
        self.assertEqual(right.l4_num_qubits(0, 1), 0)
        self.assertIsNone(left.l4_peek_batch(2, 0))
        self.assertIsNone(right.l4_peek_batch(0, 1))

    def test_epp_across_two_routers(self):
        sim = Simulation()
        endpoints = QProtocolStack(l4_qprotocol=L4_FIP())
        left, right = Node(0, sim, qprotocols=endpoints), Node(3, sim, qprotocols=endpoints)
        routers = [Node(index, sim, qprotocols=QProtocolStack(
            l1_qprotocol=L1_EGP(reattempt=False), l2_qprotocol=L2_FIP(),
            l3_qprotocol=L3_QFP({0: index-1, 3: index+1}))) for index in (1, 2)]
        nodes = [left] + routers + [right]
        for a, b in zip(nodes, nodes[1:]):
            connect(a, b)
            for _ in range(2):
                bell_pair(a, b)
        request = Packet(0, 1, l3_src=0, l3_dst=3, l3_needed=2,
                         l4_src=0, l4_dst=0, l4_requested=1, l4_needed=2)
        routers[0].handle_packet(request.copy())
        routers[1].handle_packet(routers[1]._channels['pc'][1][1].get())
        left.l4_qprotocol.request_fidelity_improvement(request)
        with patch.object(routers[0], 'apply_gate', side_effect=AssertionError('Classical forwarding only')), \
             patch.object(routers[1], 'apply_gate', side_effect=AssertionError('Classical forwarding only')):
            self.drain(nodes)
        a, b = left.l4_retrieve_qubit(3, 0), right.l4_retrieve_qubit(0, 1)
        self.assertIs(a.qsystem, b.qsystem)
        np.testing.assert_allclose(a.state, BELL, atol=1e-10)

    def test_filtered_application_receive_processes_l3_and_l4_controls(self):
        sim = Simulation()
        endpoints = QProtocolStack(l4_qprotocol=L4_FIP(), l7_qprotocol=L7_TPP())
        class Sender(Node):
            async def run(self):
                self.l4_qprotocol.request_fidelity_improvement(request)
                self.handle_packet(await self.receive_packet(time_out=1))
                data = Simulation.create_qsystem(1).qubits
                self.apply_gate('H', data)
                self.apply_gate('T', data)
                self.expected = data.state.copy()
                self.l7_qprotocol.send(data, 2, 1)
        class Receiver(Node):
            async def run(self):
                self.received = await self.l7_qprotocol.receive(time_out=1)
        class Relay(Node):
            async def run(self):
                while True:
                    self.handle_packet(await self.receive_packet())
        left, right = Sender(0, sim, qprotocols=endpoints), Receiver(2, sim, qprotocols=endpoints)
        router = Relay(1, sim, stop=False, qprotocols=QProtocolStack(
            l1_qprotocol=L1_EGP(reattempt=False), l2_qprotocol=L2_FIP(),
            l3_qprotocol=L3_QFP({0: 0, 2: 2})))
        connect(left, router)
        connect(router, right)
        request = self.establish((left, router, right), 2)
        sim.run()
        np.testing.assert_allclose(right.received[0].state, left.expected, atol=1e-10)
