"""Router integration and routing configuration ownership."""
import unittest

import networkx as nx
import numpy as np

from test_protocols import Simulation, Node, Packet, Router, connect, bell_pair, BELL
from qcns.python.components.network.qprotocol import L3_FR, QProtocolStack


class RouterTests(unittest.TestCase):
    def test_raw_router_swaps_and_forwards_the_result(self):
        sim = Simulation()
        left, right = Node(0, sim), Node(2, sim)
        router = Router(1, sim, routing_table={0: 0, 2: 2})
        connect(left, router)
        connect(router, right)
        first, _ = bell_pair(left, router)
        _, last = bell_pair(router, right)
        request = Packet(0, 1, l3_src=0, l3_dst=2, l3_needed=1)
        router.handle_packet(request)
        result = right._channels['pc'][1][1].get()
        if result.l3_x_count[0]:
            right.apply_gate('X', last)
        if result.l3_z_count[0]:
            right.apply_gate('Z', last)
        self.assertIs(first.qsystem, last.qsystem)
        np.testing.assert_allclose(first.state, BELL, atol=1e-10)
        self.assertEqual(router.l3_num_qubits(0, 1), 0)
        self.assertEqual(router.l3_num_qubits(2, 0), 0)
        self.assertEqual((result.src, result.dst), (1, 2))

    def test_custom_stack_and_routes_are_owned_by_each_router(self):
        class PreparedPairForwarding(L3_FR):
            required_layers = ()

        config = QProtocolStack(l3_qprotocol=PreparedPairForwarding({9: 9}))
        routes = {2: 2}
        left = Router(1, Simulation(), routing_table=routes, qprotocols=config)
        right = Router(1, Simulation(), routing_table=routes, qprotocols=config)
        left.routing_table[2] = 3
        self.assertEqual(left.l3_qprotocol.routing_table[2], 3)
        self.assertEqual(right.routing_table[2], 2)
        self.assertEqual(routes[2], 2)
        self.assertEqual(config.get_protocol(3).routing_table, {9: 9})

    def test_graph_routes_and_invalid_configuration(self):
        graph = nx.path_graph(4)
        router = Router(1, Simulation(), graph=graph, clients=[0, 1, 3])
        self.assertEqual(router.routing_table, {0: 0, 3: 2})
        with self.assertRaisesRegex(ValueError, 'Supply routing_table'):
            Router(1, Simulation())
        graph.add_node(5)
        with self.assertRaisesRegex(ValueError, 'No route'):
            Router(1, Simulation(), graph=graph, clients=[5])
        with self.assertRaisesRegex(ValueError, 'No protocol installed'):
            Router(1, Simulation(), routing_table={}, qprotocols=QProtocolStack())
