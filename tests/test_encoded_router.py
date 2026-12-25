"""Encoded router resource lifecycle and effective-channel integration."""
import unittest
from unittest.mock import patch

import numpy as np

from test_protocols import Simulation, BELL
from qcns.python.components.hardware.connection import L3C_Model, PChannel_Model
from qcns.python.components.hardware.memory import PQM_Model
from qcns.python.components.network.client import EncodedClient
from qcns.python.components.network.router import EncodedRouter
from qcns.python.components.qubit.graph_state import MeasurementBasedRepeaterModel, compose_pauli_channels
from qcns.python.components.qubit.qec import get_qec_code
from qcns.python.components.qubit.error import DephasingError


class EncodedRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.random_state = np.random.get_state()
        np.random.seed(7)

    def tearDown(self) -> None:
        np.random.set_state(self.random_state)

    def network(self, *, memory_errors: list | None = None, **options: object) -> tuple[Simulation, list]:
        sim = Simulation(seed=7)
        routes = [{j: i-1 if j < i else i+1 for j in range(6) if j != i} for i in range(6)]
        nodes = [EncodedClient(0, sim, routes[0], destination=5, **options)]
        nodes += [EncodedRouter(i, sim, routes[i], **options) for i in range(1, 5)]
        nodes.append(EncodedClient(5, sim, routes[5], **options))
        for left, right in zip(nodes, nodes[1:]):
            model = L3C_Model(fidelity=.99, duration=1e-4, pchannel=PChannel_Model(length=1))
            memory = PQM_Model(size=16, extraction_mode='fifo', memory_errors=memory_errors)
            left.set_eqs_connection(right, model, model, memory, memory)
        return sim, nodes

    def test_two_clients_four_encoded_routers(self) -> None:
        sim, nodes = self.network()
        sim.run()
        result = nodes[0].result
        self.assertEqual(result.status, 'complete', result.reason)
        first = nodes[0].pr_retrieve_output(result.outputs[0])
        last = nodes[-1].pr_retrieve_output(result.outputs[0])
        self.assertIs(first.qsystem, last.qsystem)
        self.assertGreater(float(np.trace(BELL @ first.state).real), .97)
        model = MeasurementBasedRepeaterModel(get_qec_code('five_qubit'))
        segment = model.exact_segment_channel(np.array([.99, .01/3, .01/3, .01/3]))
        expected = segment
        for _ in range(4):
            expected = compose_pauli_channels(expected, segment)
        self.assertAlmostEqual(float(np.trace(BELL @ first.state).real), expected[0])
        self.assertLess(.25 + .75 * ((4*.99-1)/3)**5, .97)
        self.assertEqual(sum(n.pr_requests[result.key].raw_pairs for n in nodes), 25)
        self.assertEqual(sum(n.pr_requests[result.key].swaps for n in nodes), 4)
        self.assertTrue(all(not n._pr_halves for n in nodes))

    def test_preparation_failure_retries_without_consuming_incoming(self) -> None:
        sim, nodes = self.network(max_retries=1)
        router = nodes[2]
        original = router.encoded_decode
        attempts = []

        def fail_once(tokens: tuple, code: str) -> bool:
            attempts.append(set(router._pr_halves) - set(tokens))
            return False if len(attempts) == 1 else original(tokens, code)

        with patch.object(router, 'encoded_decode', side_effect=fail_once):
            sim.run()
        self.assertEqual(nodes[0].result.status, 'complete', nodes[0].result.reason)
        self.assertTrue(attempts[0])
        self.assertTrue(attempts[0].issubset(attempts[1]))
        self.assertEqual(router.pr_requests[nodes[0].result.key].encoded_retries, 1)

    def test_consuming_failure_sends_failure_without_retry(self) -> None:
        sim, nodes = self.network()
        router = nodes[3]
        original = router.execute_encoded_fusion
        packets = []
        send = router.send_packet

        async def fail(incoming: tuple, outgoing: tuple) -> None:
            await original(incoming, outgoing)
            return None

        def record(packet: object) -> None:
            packets.append(packet)
            send(packet)

        with patch.object(router, 'execute_encoded_fusion', side_effect=fail) as fusion, patch.object(router, 'send_packet', side_effect=record):
            sim.run()
        self.assertEqual(nodes[0].result.status, 'failed')
        self.assertIn('cannot retry', nodes[0].result.reason)
        self.assertEqual(fusion.call_count, 1)
        self.assertTrue(any(getattr(p.layer3, 'kind', None) == 'FAILURE' for p in packets))
        self.assertTrue(all(not n._pr_halves for n in nodes))

    def test_retry_exhaustion_cleans_all_nodes(self) -> None:
        sim, nodes = self.network(max_retries=1)
        with patch.object(nodes[2], 'encoded_decode', return_value=False) as decoder:
            sim.run()
        self.assertEqual(decoder.call_count, 2)
        self.assertEqual(nodes[0].result.status, 'failed')
        self.assertTrue(all(not n._pr_halves for n in nodes))

    def test_request_header_selects_steane_at_every_router(self) -> None:
        sim, nodes = self.network()
        nodes[0].l3_qprotocol.code = 'steane'
        sim.run()
        result = nodes[0].result
        self.assertEqual(result.status, 'complete', result.reason)
        self.assertTrue(all(n.pr_requests[result.key].code == 'steane' for n in nodes))
        self.assertEqual(sum(n.pr_requests[result.key].raw_pairs for n in nodes), 35)

    def test_optional_purification_precedes_encoded_interfaces(self) -> None:
        sim, nodes = self.network(purification_rounds=1)
        sim.run()
        result = nodes[0].result
        self.assertEqual(result.status, 'complete', result.reason)
        self.assertGreaterEqual(sum(n.pr_requests[result.key].raw_pairs for n in nodes), 50)
        self.assertGreaterEqual(sum(n.pr_requests[result.key].purification_attempts for n in nodes), 25)

    def test_graph_resource_limit_rejects_with_cleanup(self) -> None:
        sim, nodes = self.network(max_graph_qubits=5)
        sim.run()
        self.assertEqual(nodes[0].result.status, 'failed')
        self.assertIn('max_graph_qubits', nodes[0].result.reason)
        self.assertTrue(all(not n._pr_halves for n in nodes))

    def test_exact_interface_corrects_single_errors_and_retains_logical_errors(self) -> None:
        model = MeasurementBasedRepeaterModel(get_qec_code('five_qubit'))
        for position in range(5):
            for pauli in range(1, 4):
                probabilities = np.tile([1., 0., 0., 0.], (5, 1))
                probabilities[position] = np.eye(4)[pauli]
                np.testing.assert_allclose(model.exact_segment_channel(probabilities), [1, 0, 0, 0])
        probabilities[0] = [0., 1., 0., 0.]
        probabilities[1] = [0., 1., 0., 0.]
        probabilities[4] = [1., 0., 0., 0.]
        output = model.exact_segment_channel(probabilities)
        self.assertAlmostEqual(output.sum(), 1.)
        self.assertEqual(output[0], 0.)

    def test_generation_failure_obeys_retry_limit(self) -> None:
        sim, nodes = self.network(max_retries=1)
        source = nodes[0]
        with patch.object(source._connections['eqs'][1], '_success_prob', 0.), patch.object(
                source, 'attempt_bell_pairs', wraps=source.attempt_bell_pairs) as attempts:
            sim.run()
        self.assertEqual(source.result.status, 'failed')
        self.assertIn('generation retry limit', source.result.reason)
        self.assertEqual(attempts.call_count, 2)
        self.assertTrue(all(not n._pr_halves for n in nodes))

    def test_waiting_noise_changes_delivered_logical_state(self) -> None:
        sim, nodes = self.network(memory_errors=[DephasingError(.1)])
        sim.run()
        result = nodes[0].result
        self.assertEqual(result.status, 'complete', result.reason)
        first = nodes[0].encoded_retrieve_output(result.outputs[0])
        nodes[-1].encoded_retrieve_output(result.outputs[0])
        fidelity = float(np.trace(BELL @ first.state).real)
        self.assertLess(fidelity, .995)
        self.assertGreater(fidelity, .5)
        self.assertAlmostEqual(float(np.trace(first.state).real), 1.)
        self.assertGreaterEqual(np.linalg.eigvalsh(first.state).min(), -1e-12)

    def test_zero_variance_generation_skips_sampling_and_preserves_rng(self) -> None:
        _, nodes = self.network()
        source = nodes[0]
        connection = source._connections['eqs'][1]
        before = np.random.get_state()
        with patch('scipy.stats.truncnorm.rvs') as sampler:
            connection.success_creation(0.)
        sampler.assert_not_called()
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        first = source.l3_retrieve_qubit(1, 0)
        self.assertAlmostEqual(float(np.trace(BELL @ first.state).real), .99)

    def test_nonzero_variance_generation_still_samples(self) -> None:
        _, nodes = self.network()
        source = nodes[0]
        connection = source._connections['eqs'][1]
        with patch.object(connection, '_fidelity_variance', .005), patch(
                'scipy.stats.truncnorm.rvs', return_value=.002) as sampler:
            connection.success_creation(0.)
        sampler.assert_called_once_with(-1, 1, loc=0, scale=.005,
                                        random_state=source._sim.rng('connection', source.id, 1))
        first = source.l3_retrieve_qubit(1, 0)
        self.assertAlmostEqual(float(np.trace(BELL @ first.state).real), .992)


if __name__ == '__main__':
    unittest.main()
