"""Six-node physical-state comparison of raw and hierarchical PR forwarding."""
import unittest
import numpy as np
from unittest.mock import patch

from test_protocols import Simulation, Node, Packet, Router, connect, bell_pair, BELL
from qcns.python.components.network.router import PurificationRouter
from qcns.python.components.network.client import PurificationClient
from qcns.python.components.hardware.connection import PChannel_Model, L3C_Model, SRC_Model, TPSC_Model, BSMC_Model, FSC_Model
from qcns.python.components.network.node import SEND, RECEIVE
from qcns.python.components.hardware.memory import PQM_Model
from qcns.python.components.qubit.error import DephasingError
from qcns.python.components.qubit.qec import werner_purification, purification_rounds


class PurificationRouterTests(unittest.TestCase):
    def test_link_estimates_distinguish_direction_and_replace_configuration(self) -> None:
        sim = Simulation(seed=7)
        left, right = Node(0, sim), Node(1, sim)
        left.set_eqs_connection(right, L3C_Model(fidelity=.93), L3C_Model(fidelity=.82))
        self.assertAlmostEqual(left.estimate_link_fidelity(1, SEND), .93)
        self.assertAlmostEqual(left.estimate_link_fidelity(1, RECEIVE), .82)
        self.assertAlmostEqual(right.estimate_link_fidelity(0, SEND), .82)
        self.assertAlmostEqual(right.estimate_link_fidelity(0, RECEIVE), .93)
        # No generated quantum state is needed for either direction.
        left.set_eqs_connection(right, L3C_Model(fidelity=.75), L3C_Model(fidelity=.85))
        self.assertAlmostEqual(left.estimate_link_fidelity(1, SEND), .75)
        self.assertAlmostEqual(right.estimate_link_fidelity(0, SEND), .85)
        with self.assertRaisesRegex(ValueError, 'SEND'):
            left.estimate_link_fidelity(1, 2)
        with self.assertRaisesRegex(ValueError, 'neighbor'):
            left.estimate_link_fidelity(99, SEND)

    def test_link_estimates_use_all_existing_connection_models(self) -> None:
        for model_type in (SRC_Model, TPSC_Model, BSMC_Model, FSC_Model, L3C_Model):
            with self.subTest(model=model_type.__name__):
                sim = Simulation(seed=7)
                left, right = Node(0, sim), Node(1, sim)
                left.set_eqs_connection(right, model_type(), model_type())
                estimate = left.estimate_link_fidelity(1, SEND)
                self.assertGreaterEqual(estimate, 0.)
                self.assertLessEqual(estimate, 1.)
                self.assertEqual(estimate, right.estimate_link_fidelity(0, RECEIVE))

    def test_pr_uses_node_link_estimator(self) -> None:
        sim, nodes = self.make_network()
        source = nodes[0]
        with patch.object(source, 'estimate_link_fidelity', wraps=source.estimate_link_fidelity) as estimator:
            sim.run()
        self.assertEqual(source.result.status, 'complete', source.result.reason)
        estimator.assert_called_with(1, SEND)

    def setUp(self):
        self.random_state = np.random.get_state()
        np.random.seed(7)

    def tearDown(self):
        np.random.set_state(self.random_state)

    @staticmethod
    def seed_pairs(nodes, count=32, fidelity=.99):
        state = fidelity * BELL + (1 - fidelity) * (np.eye(4) - BELL) / 3
        for left, right in zip(nodes, nodes[1:]):
            connection = L3C_Model(fidelity=fidelity)
            memory = PQM_Model(extraction_mode='fifo')
            left.set_eqs_connection(right, connection, connection, memory, memory)
            for _ in range(count):
                qubit, _ = bell_pair(left, right)
                qubit.state = state.copy()

    def test_two_clients_four_prs_meet_target_that_raw_routers_miss(self):
        sim = Simulation(seed=7)
        source = PurificationClient(0, sim, {5: 1}, destination=5, fidelity=.97, generate=False)
        routers = [PurificationRouter(i, sim, {j: i-1 if j < i else i+1
                                              for j in range(6) if j != i}, generate=False) for i in range(1, 5)]
        destination = PurificationClient(5, sim, {j: 4 for j in range(5)}, generate=False)
        nodes = [source, *routers, destination]
        # Source sends remote-session messages to intermediate endpoints, too.
        source.l3_qprotocol.routing_table.update({j: 1 for j in range(1, 6)})
        self.seed_pairs(nodes)
        sim.run()
        self.assertIsNotNone(source.result)
        self.assertEqual(source.result.status, 'complete', source.result.reason)
        token = source.result.outputs[0]
        first = source.pr_retrieve_output(token)
        last = destination.pr_retrieve_output(token)
        self.assertIs(first.qsystem, last.qsystem)
        fidelity = float(np.trace(BELL @ first.state).real)
        self.assertGreaterEqual(fidelity, .97)
        key = source.result.key
        for index, router in enumerate(routers, 1):
            self.assertEqual(router.request_table[key].hop_index, index)
            self.assertEqual(router.request_table[key].status, 'complete')
            self.assertTrue(router.session_table)
        self.assertGreater(sum(node.pr_requests[key].purification_attempts for node in nodes), 0)

        raw_sim = Simulation(seed=7)
        class RawSource(Node):
            async def run(self):
                self.send_packet(Packet(0, 1, l3_src=0, l3_dst=5, l3_needed=1, l3_fidelity=.97))

        class RawDestination(Node):
            async def run(self):
                self.received = await self.receive_packet(time_out=1)

        left, right = RawSource(0, raw_sim), RawDestination(5, raw_sim)
        raw_routers = [Router(i, raw_sim, {0: i-1, 5: i+1}) for i in range(1, 5)]
        raw_nodes = [left, *raw_routers, right]
        self.seed_pairs(raw_nodes)
        raw_sim.run()
        request = right.received
        raw_first, raw_last = left.l3_retrieve_qubit(1, 0), right.l3_retrieve_qubit(4, 1)
        if request.l3_x_count[0]:
            right.apply_gate('X', raw_last)
        if request.l3_z_count[0]:
            right.apply_gate('Z', raw_last)
        self.assertIs(raw_first.qsystem, raw_last.qsystem)
        self.assertLess(float(np.trace(BELL @ raw_first.state).real), .97)

    def make_network(self, *, pairs=32, **options):
        options.setdefault('generate', False)
        sim = Simulation(seed=7)
        routes = lambda i: {j: i-1 if j < i else i+1 for j in range(6) if j != i}
        source = PurificationClient(0, sim, routes(0), destination=5, fidelity=.97, **options)
        routers = [PurificationRouter(i, sim, routes(i), **options) for i in range(1, 5)]
        target = PurificationClient(5, sim, routes(5), **options)
        nodes = [source, *routers, target]
        self.seed_pairs(nodes, count=pairs)
        return sim, nodes

    def test_failed_purification_rebuilds_original_interval(self):
        sim, nodes = self.make_network()
        target = nodes[-1]
        original = target.execute_pr_purification
        calls = 0

        async def fail_first(control, sacrificed):
            nonlocal calls
            bit = await original(control, sacrificed)
            calls += 1
            return 1 - bit if calls == 1 else bit

        with patch.object(target, 'execute_pr_purification', side_effect=fail_first):
            sim.run()
        source = nodes[0]
        self.assertEqual(source.result.status, 'complete', source.result.reason)
        key = source.result.key
        self.assertGreater(source.pr_requests[key].failed_attempts, 0)
        self.assertTrue(all(router.request_table[key].resets > 0 for router in nodes[1:-1]))
        self.assertTrue(all(not router._pr_halves for router in nodes[1:-1]))
        first = source.pr_retrieve_output(source.result.outputs[0])
        target.pr_retrieve_output(source.result.outputs[0])
        self.assertGreaterEqual(float(np.trace(BELL @ first.state).real), .97)

    def test_exhaustion_cleans_reservations_at_every_node(self):
        sim, nodes = self.make_network(pairs=1)
        sim.run()
        self.assertEqual(nodes[0].result.status, 'failed')
        self.assertIn('exhausted', nodes[0].result.reason)
        for node in nodes:
            self.assertFalse(node._pr_halves)
            self.assertEqual(node.pr_requests[nodes[0].result.key].status, 'failed')
            self.assertTrue(all(not session.requests for session in node.pr_sessions.values()))

    def test_memory_capacity_counts_session_reservations(self):
        sim, nodes = self.make_network(pairs=1)
        source = nodes[0]
        before = source.memory_size(1, 0)
        source.pr_capture(1, 0, (0, 999), (0, 1))
        memory = source._memory[1][0]
        self.assertEqual(len(memory), 1)
        self.assertEqual(source.l3_num_qubits(1, 0), 0)
        self.assertEqual(source.memory_size(1, 0), before)
        source.pr_discard((0, 999))
        self.assertEqual(len(memory), 0)

    def test_finite_deadline_and_cleanup_messages(self):
        sim, nodes = self.make_network(timeout=.0003)
        # Nonzero classical delays consume simulation time in the handshake.
        for left, right in zip(nodes, nodes[1:]):
            left.set_packet_connection(right, PChannel_Model(length=1), PChannel_Model(length=1))
        sim.run()
        self.assertEqual(nodes[0].result.status, 'failed')
        self.assertTrue('expired' in nodes[0].result.reason or 'timeout' in nodes[0].result.reason)
        self.assertTrue(all(not node._pr_halves for node in nodes))

    def test_werner_planner_ideal_and_threshold_limits(self):
        self.assertEqual(werner_purification(1, 1), (1., 1.))
        self.assertAlmostEqual(werner_purification(.5, .5)[0], .5)
        self.assertGreater(werner_purification(.9, .9)[0], .9)
        self.assertGreater(purification_rounds(.9, .97), 0)
        with self.assertRaises(ValueError):
            purification_rounds(.5, .9)

    def test_both_accepted_measurement_branches_match_werner_model(self):
        for draw in (0., .999999):
            sim = Simulation(seed=7)
            left, right = Node(0, sim), Node(1, sim)
            self.seed_pairs([left, right], count=2, fidelity=.9)
            for token in ((0, 10), (0, 11)):
                left.pr_capture(1, 0, token, (0, 1))
                right.pr_capture(0, 1, token, (0, 1))
            with patch.object(left, '_rng') as left_rng, patch.object(right, '_rng') as right_rng:
                left_rng.random.return_value = draw
                right_rng.random.return_value = draw
                a = left.pr_purify((0, 10), (0, 11))
                b = right.pr_purify((0, 10), (0, 11))
            self.assertEqual((a, b), (int(draw > .5), int(draw > .5)))
            right.pr_twirl((0, 10))
            first = left.pr_retrieve_output((0, 10))
            right.pr_retrieve_output((0, 10))
            expected, _ = werner_purification(.9, .9)
            self.assertAlmostEqual(float(np.trace(BELL @ first.state).real), expected)
            self.assertAlmostEqual(float(np.trace(first.state).real), 1.)
            self.assertGreaterEqual(np.linalg.eigvalsh(first.state).min(), -1e-12)
            self.assertFalse(left._pr_halves)
            self.assertFalse(right._pr_halves)

    def test_reserved_halves_accumulate_waiting_noise_once(self):
        sim = Simulation(seed=7)
        class WaitingNode(Node):
            async def run(self) -> None:
                await self.wait(.2)

        left, right = WaitingNode(0, sim), WaitingNode(1, sim)
        memory = PQM_Model(extraction_mode='fifo', memory_errors=[DephasingError(1.)])
        left.set_eqs_connection(right, sender_memory_config=memory, receiver_memory_config=memory)
        bell_pair(left, right)
        token = (0, 10)
        left.pr_capture(1, 0, token, (0, 1))
        right.pr_capture(0, 1, token, (0, 1))
        sim.run()
        first = left.pr_retrieve_output(token)
        right.pr_retrieve_output(token)
        self.assertAlmostEqual(float(np.trace(BELL @ first.state).real), (1 + np.exp(-.4)) / 2)

    def test_generation_waits_for_heralds_without_preloaded_pairs(self):
        sim, nodes = self.make_network(pairs=0, generate=True)
        sim.run()
        self.assertEqual(nodes[0].result.status, 'complete', nodes[0].result.reason)
        self.assertTrue(all(node.pr_requests[nodes[0].result.key].raw_pairs > 0 for node in nodes[:-1]))

    def test_session_reuse_and_request_fifo(self):
        sim, nodes = self.make_network(pairs=32)
        source = nodes[0]
        results = []

        async def twice():
            results.append(await source.l3_qprotocol.establish(5, fidelity=.97))
            session = source.pr_sessions[(0, 5, source.pr_requests[results[0].key].fidelity_ir)]
            results.append(await source.l3_qprotocol.establish(5, fidelity=.97))
            self.assertIs(source.pr_sessions[(0, 5, source.pr_requests[results[1].key].fidelity_ir)], session)
            self.assertEqual(list(session.requests), [])

        # Keep Node's exception propagation and stop-event wrapper.
        source.run = lambda: source.log_exceptions(twice)
        sim.run()
        self.assertEqual([r.status for r in results], ['complete', 'complete'])
        self.assertNotEqual(results[0].outputs[0], results[1].outputs[0])
        for result in results:
            source.pr_retrieve_output(result.outputs[0])
            nodes[-1].pr_retrieve_output(result.outputs[0])
            for node in nodes:
                node.pr_archive(result.key)
        self.assertTrue(all(not node.pr_requests for node in nodes))
