"""Unified experiment configuration, execution and explicit public API contracts."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

from test_protocols import BELL, Node
from qcns import api
from qcns.api import (
    ExperimentConfig, TopologyConfig, HardwareConfig, ProtocolConfig, TimingConfig,
    Experiment, TrafficRequest, run_experiment, generate_requests,
)


class ExperimentTests(unittest.TestCase):
    def test_all_modes_deliver_ideal_pairs_using_same_configuration(self) -> None:
        base = ExperimentConfig(hardware=HardwareConfig(fidelity=1.))
        for mode in ('raw', 'purification', 'encoded'):
            with self.subTest(mode=mode), Experiment(replace(base, protocol=ProtocolConfig(mode=mode))) as experiment:
                network = experiment.build()
                self.assertEqual(len(network.nodes), 6)
                result = experiment.run()
                request = result.requests[0]
                self.assertEqual(request.status, 'complete', request.reason)
                self.assertEqual(result.delivered_pairs, 1)
                self.assertGreater(result.finished_at, 0.)
                token = request.protocol_result.outputs[0]
                first = network.clients[4].pr_retrieve_output(token)
                second = network.clients[5].pr_retrieve_output(token)
                self.assertIs(first.qsystem, second.qsystem)
                np.testing.assert_allclose(first.state, BELL, atol=1e-12)
                if mode == 'raw':
                    self.assertIsNone(request.estimated_fidelity)
            self.assertTrue(all(not node.pr_has(token) for node in network.nodes.values()))

    def test_round_trip_config_preserves_graph_types_and_integer_override_keys(self) -> None:
        graph = nx.path_graph(['left', 'right'])
        config = ExperimentConfig(
            topology=TopologyConfig(core=graph, num_routers=2, num_clients=2, attachment='explicit',
                                    client_attachments={2: 'left', 3: 'right'}),
            hardware=HardwareConfig(depolarization_time=1., dephasing_time=2.),
            access_hardware=HardwareConfig(fidelity=.98),
            timings=TimingConfig(durations={'gate:bsm': 1e-5}),
            node_timings={0: TimingConfig(durations={'gate:bsm': 2e-5})},
            requests=(TrafficRequest(2, 3),))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'experiment.json'
            config.save(path)
            loaded = ExperimentConfig.load(path)
        self.assertEqual(loaded.requests, config.requests)
        self.assertEqual(loaded.node_timings, config.node_timings)
        self.assertTrue(nx.utils.graphs_equal(loaded.topology.core, graph))
        self.assertEqual(loaded.hardware, config.hardware)
        with Experiment(loaded) as experiment:
            self.assertEqual(experiment.run().requests[0].status, 'complete')
            self.assertEqual(experiment.network.nodes[0].event_timings.duration_for('gate:bsm'), 2e-5)

    def test_independent_replay_and_input_snapshot(self) -> None:
        config = ExperimentConfig(hardware=HardwareConfig(depolarization_time=1., dephasing_time=1.), seed=None)
        first = run_experiment(config)
        effective = ExperimentConfig.from_dict(first.configuration)
        second = run_experiment(effective)
        self.assertEqual(first.finished_at, second.finished_at)
        self.assertEqual(first.requests[0].status, second.requests[0].status)
        self.assertIsNotNone(first.metadata['seed'])
        experiment = Experiment(effective)
        effective.topology.client_attachments[4] = 3
        self.assertEqual(experiment.config.topology.client_attachments[4], 0)

    def test_bidirectional_traffic_arrivals_and_sequential_requests(self) -> None:
        requests = (TrafficRequest(4, 5), TrafficRequest(5, 4), TrafficRequest(4, 5, arrival_time=.05))
        for mode in ('raw', 'purification'):
            result = run_experiment(ExperimentConfig(protocol=ProtocolConfig(mode=mode), requests=requests))
            self.assertEqual([row.status for row in result.requests], ['complete'] * 3)
            self.assertGreaterEqual(result.requests[2].finished_at, .05)
            self.assertEqual(result.delivered_pairs, 3)

    def test_encoded_repeated_requests_with_noise(self) -> None:
        result = run_experiment(ExperimentConfig(protocol=ProtocolConfig(mode='encoded'),
            requests=(TrafficRequest(4, 5), TrafficRequest(4, 5, arrival_time=.05)),
            hardware=HardwareConfig(dephasing_time=1., depolarization_time=1.)))
        self.assertEqual([item.status for item in result.requests], ['complete', 'complete'])
        self.assertIn('ideal graph', result.metadata['backend'])

    def test_finite_deadline_reports_incomplete_and_close_releases_resources(self) -> None:
        experiment = Experiment(ExperimentConfig(end_time=.0002))
        result = experiment.run()
        self.assertEqual(result.finished_at, .0002)
        self.assertEqual(result.requests[0].status, 'incomplete')
        self.assertEqual(result.delivered_pairs, 0)
        experiment.close()
        for node in experiment.network.nodes.values():
            self.assertFalse(node.pr_requests)
            for neighbor in node.neighbors:
                for store in (api.SEND, api.RECEIVE):
                    self.assertEqual(node.ready_pair_count(neighbor, store), 0)
        with self.assertRaisesRegex(RuntimeError, 'single-use'):
            experiment.run()

    def test_empty_background_run_has_finite_stop(self) -> None:
        result = run_experiment(ExperimentConfig(requests=(), end_time=.1))
        self.assertEqual(result.requests, ())
        self.assertEqual(result.finished_at, .1)
        with self.assertRaises(ValueError):
            ExperimentConfig(requests=())

    def test_raw_failure_is_bounded_and_explicit(self) -> None:
        config = ExperimentConfig(protocol=ProtocolConfig(timeout=.01, max_attempts=2))
        with Experiment(config) as experiment:
            network = experiment.build()
            source = network.clients[4]
            with patch.object(source._connections['eqs'][0], '_success_prob', 0.):
                result = experiment.run()
            self.assertEqual(result.requests[0].status, 'failed')
            self.assertIn('attempt limit', result.requests[0].reason)
            self.assertEqual(result.delivered_pairs, 0)

    def test_configuration_rejects_invalid_and_unsupported_inputs(self) -> None:
        for kwargs in ({'fidelity': 1.1}, {'generation_duration': -1.}, {'memory_slots': True},
                       {'dephasing_time': 0.}, {'classical_data_rate': float('inf')}):
            with self.assertRaises(ValueError):
                HardwareConfig(**kwargs)
        with self.assertRaisesRegex(ValueError, 'one initiating source'):
            ExperimentConfig(protocol=ProtocolConfig(mode='encoded'),
                             requests=(TrafficRequest(4, 5), TrafficRequest(5, 4)))
        with self.assertRaisesRegex(ValueError, 'client IDs'):
            Experiment(ExperimentConfig(requests=(TrafficRequest(0, 5),))).build()
        with self.assertRaisesRegex(ValueError, 'version'):
            ExperimentConfig.from_dict({'experiment_version': 2})
        with self.assertRaises(TypeError):
            ExperimentConfig.from_dict({'unsupported_setting': 1})

    def test_100_node_raw_workload_with_memory_noise(self) -> None:
        result = run_experiment(ExperimentConfig(
            topology=TopologyConfig(core='barabasi_albert_graph', num_routers=20,
                                    num_clients=80, core_parameters={'m': 2}),
            requests=generate_requests(range(20, 100), range(20, 100), seed=7),
            hardware=HardwareConfig(depolarization_time=1., dephasing_time=1.)))
        self.assertEqual(result.delivered_pairs, 80)
        self.assertTrue(all(row.status == 'complete' for row in result.requests))

    def test_completion_honors_node_overhead(self) -> None:
        result = run_experiment(ExperimentConfig(timings=TimingConfig(default_duration=1e-5)))
        self.assertEqual(result.requests[0].status, 'complete')
        self.assertGreaterEqual(result.finished_at, result.requests[0].finished_at)

    def test_public_exports_are_explicit_and_resolve_to_original_classes(self) -> None:
        self.assertIs(api.Node, Node)
        self.assertNotIn('np', api.__all__)
        self.assertEqual(len(api.__all__), len(set(api.__all__)))
        self.assertTrue(all(hasattr(api, name) for name in api.__all__))


if __name__ == '__main__':
    unittest.main()
