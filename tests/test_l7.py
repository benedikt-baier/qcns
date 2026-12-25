"""Teleportation operation ownership, input safety, and endpoint filtering."""
import unittest
import numpy as np
from test_protocols import Simulation, Node, Packet, QProtocolStack, L1_EGP, L2_FIP, L3_QFP, L7_TPP, connect, bell_pair
from qcns.python.components.network.qprotocol import L4_FIP


class TeleportationTests(unittest.TestCase):
    def nodes(self, count=1):
        sim = Simulation()
        config = QProtocolStack(l7_qprotocol=L7_TPP())
        left, right = Node(1, sim, qprotocols=config), Node(2, sim, qprotocols=config)
        connect(left, right)
        for _ in range(count):
            bell_pair(left, right)
        return left, right

    def test_entangled_two_qubit_input_preserves_joint_state(self):
        for seed in range(8):
            np.random.seed(seed)
            left, right = self.nodes(2)
            data = Simulation.create_qsystem(2).qubits
            left.apply_gate('H', data[0])
            left.apply_gate('CNOT', *data)
            left.apply_gate('T', data[0])
            left.apply_gate('H', data[1])
            expected = data[0].state.copy()
            packet = left.l7_qprotocol.send(data, 2, 2)
            received = right.handle_packet(packet)
            self.assertEqual(len(received), 2)
            self.assertIs(received[0].qsystem, received[1].qsystem)
            self.assertEqual([qubit._index for qubit in received], [0, 1])
            np.testing.assert_allclose(received[0].state, expected, atol=1e-10)

    def test_teleported_qubit_keeps_entanglement_with_unteleported_reference(self):
        left, right = self.nodes()
        data, reference = Simulation.create_qsystem(2).qubits
        left.apply_gate('H', data)
        left.apply_gate('CNOT', data, reference)
        expected = data.state.copy()
        packet = left.l7_qprotocol.send(data, 2, 2)
        received = right.handle_packet(packet)[0]
        self.assertIs(received.qsystem, reference.qsystem)
        np.testing.assert_allclose(received.state, expected, atol=1e-10)

    def test_duplicate_inputs_are_rejected_before_consuming_resources(self):
        left, right = self.nodes(2)
        data = Simulation.create_qsystem(1).qubits
        expected = data.state.copy()
        with self.assertRaisesRegex(ValueError, 'distinct'):
            left.l7_qprotocol.send([data, data], 2, 2)
        self.assertEqual(left.l3_num_qubits(2, 0), 2)
        np.testing.assert_array_equal(data.state, expected)

    def test_invalid_route_is_rejected_before_measurement(self):
        left, right = self.nodes()
        data = Simulation.create_qsystem(1).qubits
        expected = data.state.copy()
        with self.assertRaisesRegex(ValueError, 'next hop'):
            left.l7_qprotocol.send(data, 2, 99)
        self.assertEqual(left.l3_num_qubits(2, 0), 1)
        np.testing.assert_array_equal(data.state, expected)

    def test_selected_resource_cannot_also_be_data(self):
        left, right = self.nodes(0)
        shared, _ = bell_pair(left, right)
        with self.assertRaisesRegex(ValueError, 'resources'):
            left.l7_qprotocol.send(shared, 2, 2)
        self.assertEqual(left.l3_num_qubits(2, 0), 1)

    def test_consumed_data_cannot_be_teleported_again(self):
        left, right = self.nodes(2)
        data = Simulation.create_qsystem(1).qubits
        left.l7_qprotocol.send(data, 2, 2)
        with self.assertRaisesRegex(ValueError, 'consumed'):
            left.l7_qprotocol.send(data, 2, 2)
        self.assertEqual(left.l3_num_qubits(2, 0), 1)

    def test_invalid_outcomes_leave_receiving_pairs_available(self):
        for value in (True, 4, -1, 1.5, '1'):
            left, right = self.nodes()
            packet = Packet(1, 2, l3_src=1, l3_dst=2, l3_needed=1,
                            l7_requested=1, payload=[value])
            packet.l3_set_cf()
            with self.assertRaisesRegex(ValueError, 'BSM outcome'):
                right.handle_packet(packet)
            self.assertEqual(right.l3_num_qubits(1, 1), 1)

    def test_endpoint_filter_across_router_retains_other_application(self):
        sim = Simulation()
        endpoints = QProtocolStack(l4_qprotocol=L4_FIP('necp'), l7_qprotocol=L7_TPP())
        class Sender(Node):
            async def run(self):
                await self.wait(.002)
                data = Simulation.create_qsystem(1).qubits
                self.apply_gate('H', data)
                self.apply_gate('T', data)
                self.expected = data.state.copy()
                self.l7_qprotocol.send(data, 2, 1)
        class Other(Node):
            async def run(self):
                packet = Packet(3, 1, l3_src=3, l3_dst=2, l3_needed=1,
                                l7_requested=1, payload=[0])
                packet.l3_set_cf()
                self.send_packet(packet)
        class Receiver(Node):
            async def run(self):
                self.received = await self.l7_qprotocol.receive(sender=0, time_out=1)
                self.other = await self.receive_packet(layer=5, end_sender=3)
        class Relay(Node):
            async def run(self):
                while True:
                    self.handle_packet(await self.receive_packet())
        left, right = Sender(0, sim, qprotocols=endpoints), Receiver(2, sim, qprotocols=endpoints)
        router = Relay(1, sim, stop=False, qprotocols=QProtocolStack(
            l1_qprotocol=L1_EGP(reattempt=False), l2_qprotocol=L2_FIP(),
            l3_qprotocol=L3_QFP({0: 0, 2: 2, 3: 3})))
        other = Other(3, sim)
        left.set_packet_connection(router)
        right.set_packet_connection(router)
        other.set_packet_connection(router)
        first, second = Simulation.create_qsystem(2).qubits
        left.apply_gate('H', first)
        left.apply_gate('CNOT', first, second)
        left.l4_store_ready(2, 0, [first])
        right.l4_store_ready(0, 1, [second])
        sim.run()
        np.testing.assert_allclose(right.received[0].state, left.expected, atol=1e-10)
        self.assertEqual(right.other.l3_src, 3)
