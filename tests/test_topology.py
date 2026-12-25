"""Topology roles, reproducible construction, routing and hardware integration."""
import unittest
import random

import networkx as nx
import numpy as np

from test_protocols import Node, Simulation, Packet
from qcns.python.components.network.utils import (
    NodeContext, LinkConfig, create_core, create_topology, create_graph, build_network,
    validate_topology, summarize_topology, calculate_routing_table, generate_requests,
    create_single_traffic_matrix, create_multi_traffic_matrix, calculate_single_packet_count,
    calculate_multi_packet_count,
)
from qcns.python.components.hardware.connection import L3C_Model, PChannel_Model
from qcns.python.components.hardware.memory import PQM_Model
from qcns.python.components.simulation.timing import EventTimings
from qcns.python.examples.core_periphery import build_example


def plain_node(context: NodeContext) -> Node:
    return Node(context.node_id, context.simulation)


class TopologyTests(unittest.TestCase):
    def test_end_to_end_builder_generates_and_purifies_with_waiting_noise(self) -> None:
        network = build_example()
        self.assertTrue(all(node.memory_stage_count(peer, 0, 3) == 0
                            for node in network.nodes.values() for peer in node.neighbors))
        network.simulation.run()
        source, destination = network.clients[4], network.clients[5]
        result = source.result
        self.assertEqual(result.status, 'complete', result.reason)
        first = source.pr_retrieve_output(result.outputs[0])
        second = destination.pr_retrieve_output(result.outputs[0])
        self.assertIs(first.qsystem, second.qsystem)
        phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
        self.assertGreaterEqual(float((phi @ first.state @ phi).real), .97)
        self.assertGreater(result.finished_at, 0)
        self.assertGreater(sum(node.pr_requests[result.key].raw_pairs for node in network.nodes.values()), 0)
        for node in network.nodes.values():
            node.pr_archive(result.key)

    def test_core_counts_labels_and_input_ownership(self) -> None:
        self.assertEqual(len(create_core('star_graph', 5)), 5)
        grid = create_core('grid_2d_graph', 6, shape=(2, 3))
        grid.nodes[0, 0]['values'] = [1]
        topology = create_topology(core=grid, num_clients=2, seed=7)
        self.assertEqual(len(topology.routers), 6)
        self.assertEqual(topology.clients, (6, 7))
        self.assertEqual(topology.original_to_id[(0, 0)], 0)
        topology.graph.nodes[0]['values'].append(2)
        self.assertEqual(grid.nodes[0, 0]['values'], [1])
        self.assertEqual(len(grid), 6)
        self.assertEqual(len(create_graph('star_graph', 4, num_clients=2, seed=7)), 7)
        with self.assertRaisesRegex(ValueError, 'exactly'):
            create_core('grid_2d_graph', 5, shape=(2, 3))

    def test_seeded_topology_ignores_global_rng_and_traffic(self) -> None:
        def make() -> object:
            return create_topology(core='barabasi_albert_graph', num_routers=20,
                                   core_parameters={'m': 2}, num_clients=80, seed=7)
        first = make()
        np.random.seed(3)
        before = np.random.get_state()
        generate_requests(first.clients, first.clients, seed=99)
        second = make()
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertEqual(set(first.graph.edges), set(second.graph.edges))
        self.assertEqual(first.access_routers, second.access_routers)
        python_state = random.getstate()
        create_core('barabasi_albert_graph', 8, m=2)
        create_graph('barabasi_albert_graph', 8, m=2, num_clients=3)
        self.assertEqual(python_state, random.getstate())

    def test_attachment_policies_and_summary(self) -> None:
        topology = create_topology(core=nx.path_graph(['a', 'b', 'c']), num_clients=8,
                                   attachment='balanced', seed=9)
        loads = summarize_topology(topology).clients_per_router.values()
        self.assertLessEqual(max(loads)-min(loads), 1)
        explicit = create_topology(core=nx.path_graph(['a', 'b', 'c']), num_clients=2,
                                  attachment='explicit', client_attachments={3: 'a', 4: 'c'})
        summary = summarize_topology(explicit, include_paths=True)
        self.assertEqual(summary.mean_client_hops, 4.)
        self.assertEqual(explicit.access_routers, {3: 0, 4: 2})
        with self.assertRaises(ValueError):
            create_topology(core=nx.path_graph(2), num_clients=2, attachment='explicit', client_attachments={2: 0})

    def test_custom_factory_and_invalid_topologies(self) -> None:
        def factory(*, seed: int, n: int) -> nx.Graph:
            return nx.barabasi_albert_graph(n, 1, seed=seed)
        topology = create_topology(core=factory, core_parameters={'n': 4}, seed=7)
        self.assertEqual(len(topology.routers), 4)
        for graph in (nx.DiGraph([(0, 1)]), nx.MultiGraph([(0, 1)]), nx.empty_graph(2), nx.Graph([(0, 0)])):
            with self.assertRaises(ValueError):
                create_topology(core=graph)
        topology = create_topology(core=nx.path_graph(2), num_clients=1)
        topology.graph.add_edge(2, 1-topology.access_routers[2])
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            validate_topology(topology)

    def test_routes_cover_every_endpoint_and_have_no_zero_cost_loops(self) -> None:
        graph = nx.cycle_graph(5)
        nx.set_edge_attributes(graph, 0., 'cost')
        routes = calculate_routing_table(graph, tuple(graph), tuple(graph), weight='cost')
        for source in graph:
            for destination in graph:
                current, visited = source, set()
                while current != destination:
                    self.assertNotIn(current, visited)
                    visited.add(current)
                    following = routes[current][destination]
                    self.assertTrue(graph.has_edge(current, following))
                    current = following
        graph.edges[0, 1]['cost'] = -1
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            calculate_routing_table(graph, [0], [1], 'cost')
        with self.assertRaisesRegex(ValueError, 'No route'):
            calculate_routing_table(nx.empty_graph(2), [0], [1])

    def test_builder_models_overrides_timing_and_packet_delivery(self) -> None:
        sim = Simulation(seed=1)
        topology = create_topology(core=nx.path_graph(2))
        arrived = []

        class Sender(Node):
            async def run(self) -> None:
                self.send_packet(Packet(0, 1))

        class Receiver(Node):
            async def run(self) -> None:
                packet = await self.receive_packet(time_out=1.)
                arrived.append((packet.src, self._time))

        def factory(context: NodeContext) -> Node:
            cls = Sender if context.node_id == 0 else Receiver
            return cls(context.node_id, context.simulation)

        link = LinkConfig(L3C_Model(fidelity=.99, pchannel=PChannel_Model(length=2)),
                          L3C_Model(fidelity=.98), PQM_Model(size=8), PQM_Model(size=16))
        network = build_network(simulation=sim, topology=topology, router_factory=factory,
                                client_factory=plain_node, link_overrides={(1, 0): link},
                                node_timings={0: EventTimings(durations={'send_packet': .01})})
        self.assertAlmostEqual(network.nodes[0].estimate_link_fidelity(1, 0), .99)
        self.assertAlmostEqual(network.nodes[1].estimate_link_fidelity(0, 0), .98)
        link.forward._fidelity = .6
        self.assertAlmostEqual(network.nodes[0].estimate_link_fidelity(1, 0), .99)
        sim.run()
        self.assertEqual(arrived[0][0], 0)
        self.assertAlmostEqual(arrived[0][1], .01+2*5e-6)
        with self.assertRaises(TypeError):
            sim.hosts[7] = network.nodes[0]
        with self.assertRaisesRegex(ValueError, 'collide'):
            build_network(simulation=sim, topology=topology, router_factory=factory, client_factory=plain_node)

    def test_invalid_builder_configuration_is_rejected_before_hosts_created(self) -> None:
        topology = create_topology(core=nx.path_graph(2))
        sim = Simulation()
        with self.assertRaises(ValueError):
            build_network(simulation=sim, topology=topology, router_factory=plain_node,
                          client_factory=plain_node, link_overrides={(0, 8): LinkConfig()})
        self.assertFalse(sim.hosts)
        with self.assertRaises(TypeError):
            build_network(simulation=sim, topology=topology, router_factory=plain_node,
                          client_factory=plain_node, core_links=LinkConfig(forward=None))
        self.assertFalse(sim.hosts)

    def test_requests_replay_and_legacy_noncontiguous_ids(self) -> None:
        requests = generate_requests([10, 30], [30, 10, 50], requests_per_source=3,
                                     qubits=2, fidelity=.99, arrival_interval=.5, seed=7)
        self.assertEqual(requests, generate_requests([10, 30], [30, 10, 50], requests_per_source=3,
                                                     qubits=2, fidelity=.99, arrival_interval=.5, seed=7))
        self.assertEqual([request.arrival_time for request in requests], [0., 0., .5, .5, 1., 1.])
        self.assertTrue(all(request.source != request.destination for request in requests))
        traffic = create_single_traffic_matrix([10, 30], [30, 10], 2, seed=7)
        np.testing.assert_array_equal(traffic, [[30, 1], [10, 1]])
        np.testing.assert_array_equal(calculate_single_packet_count(traffic, [10, 30, 50]), [1, 1, 0])
        multi = create_multi_traffic_matrix([30, 10], [10, 30, 50], [5, 7], seed=7)
        self.assertEqual(multi[0, 1], 0)
        self.assertEqual(multi[1, 0], 0)
        np.testing.assert_array_equal(calculate_multi_packet_count(multi), np.sum(multi > 0, axis=0))
        with self.assertRaisesRegex(ValueError, 'eligible'):
            generate_requests([1], [1])
        with self.assertRaisesRegex(ValueError, 'eligible'):
            create_single_traffic_matrix([1], [1], 2)


if __name__ == '__main__':
    unittest.main()
