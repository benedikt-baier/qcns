"""Scaling evidence and explicit known limitations; no wall-clock pass/fail limits."""
import cProfile
import gc
import unittest
import weakref
from unittest.mock import patch

import networkx as nx
import numpy as np

from test_protocols import Simulation, Node
from qcns.python.examples.scaling_workload import LoadConfig, build_workload
from qcns.python.examples.benchmark_scalability import profile_summary
from qcns.python.components.hardware.connection import L3C_Model
from qcns.python.components.hardware.memory import PQM_Model
from qcns.python.components.network.client import PurificationClient
from qcns.python.components.network.router import PurificationRouter
from qcns.python.components.qubit.qec import StabilizerPauliCode
from qcns.python.components.qubit.qubit import cache
from qcns.python.components.qubit.error import DepolarizationError


class ScalabilityEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng_state = np.random.get_state()

    def tearDown(self) -> None:
        np.random.set_state(self.rng_state)

    def test_100_nodes_80_requests_generate_swap_and_deliver_with_noise(self) -> None:
        scenario = build_workload(LoadConfig())
        scenario.simulation.run()
        result = scenario.validate()
        self.assertEqual(result['delivered'], 80)
        self.assertEqual(result['remaining_memory_halves'], 0)
        self.assertGreater(result['required_raw_pairs'], 80)
        self.assertLess(result['minimum_fidelity'], 1.)
        self.assertGreater(result['minimum_fidelity'], .5)
        scenario.release_outputs()

    def test_prepared_and_eager_variants_deliver_correct_ideal_states(self) -> None:
        for supply in ('prepared', 'eager'):
            scenario = build_workload(LoadConfig(nodes=20, supply=supply, noise_time=None))
            scenario.simulation.run()
            self.assertEqual(scenario.validate()['delivered'], 16)
            scenario.release_outputs()

    def test_task_inspections_are_linear_in_hosts(self) -> None:
        counts = []
        for size in (20, 100):
            scenario = build_workload(LoadConfig(nodes=size))
            profiler = cProfile.Profile()
            profiler.runcall(scenario.simulation.run)
            done = profile_summary(profiler)['task_done_calls']
            events = sum(scenario.simulation.scheduled.values())
            self.assertLessEqual(done, 3 * size + 10)
            self.assertGreater(events, size)
            counts.append(done)
            scenario.validate()
            scenario.release_outputs()
        self.assertLess(counts[1], 6 * counts[0])

    def test_exact_qec_state_count_quadruples_for_two_more_checks(self) -> None:
        previous = None
        for length in (3, 5, 7, 9):
            checks = ['I'*i + 'ZZ' + 'I'*(length-i-2) for i in range(length-1)]
            code = StabilizerPauliCode(f'repetition_{length}', checks, 'X'*length, 'Z'+'I'*(length-1))
            self.assertEqual(len(code._indices), 4 * 2**(length-1))
            if previous is not None:
                self.assertEqual(len(code._indices), 4 * previous)
            previous = len(code._indices)
            output = code.logical_channel(np.tile([.99, .01/3, .01/3, .01/3], (length, 1)))
            self.assertAlmostEqual(output.sum(), 1.)

    def test_sampled_qec_advances_and_explicit_streams_reproduce(self) -> None:
        code = StabilizerPauliCode('five_qubit', method='sample', shots=200, seed=17)
        noise = np.tile([.9, .1/3, .1/3, .1/3], (5, 1))
        first, second = code.logical_channel(noise), code.logical_channel(noise)
        self.assertFalse(np.array_equal(first, second))
        replay = StabilizerPauliCode("five_qubit", method="sample", shots=200, seed=17)
        np.testing.assert_array_equal(first, replay.logical_channel(noise))
        np.testing.assert_array_equal(second, replay.logical_channel(noise))

    def test_existing_depolarization_model_is_amplitude_damping(self) -> None:
        """Characterize the actual benchmark noise; this channel is not unital."""
        qubit = Simulation.create_qsystem(1).qubits
        qubit.state = np.eye(2, dtype=complex) / 2
        DepolarizationError(1.).apply(qubit, 1.)
        np.testing.assert_allclose(qubit.state, np.diag([1 - np.exp(-1)/2, np.exp(-1)/2]))
        self.assertFalse(np.allclose(qubit.state, np.eye(2) / 2))

    def test_operator_cache_retains_every_distinct_entry(self) -> None:
        @cache
        def operator(size: int) -> np.ndarray:
            return np.eye(size, dtype=complex)

        references = [weakref.ref(operator(f'key_{i}', 16)) for i in range(64)]
        gc.collect()
        self.assertTrue(all(reference() is not None for reference in references))
        self.assertEqual(sum(reference().nbytes for reference in references), 64 * 16 * 16 * 16)
        del operator
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    def test_completed_scenarios_are_collectable(self) -> None:
        references = []
        for _ in range(3):
            scenario = build_workload(LoadConfig(nodes=20))
            references.append(weakref.ref(scenario.simulation))
            scenario.simulation.run()
            scenario.validate()
            scenario.release_outputs()
            del scenario
            gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

    def test_independent_simulations_should_not_change_each_others_random_stream(self) -> None:
        def outcomes(interfere: bool) -> list[int]:
            np.random.seed(19)
            first, second = Node(0, Simulation(seed=19)), Node(0, Simulation(seed=19))
            results = []
            for _ in range(20):
                if interfere:
                    second.apply_gate('X', Simulation.create_qsystem(1).qubits)
                qubit = Simulation.create_qsystem(1).qubits
                first.apply_gate('H', qubit)
                results.append(first.apply_gate('measure', qubit, 'z'))
            return results

        self.assertEqual(outcomes(False), outcomes(True))

    def test_legacy_synchronous_gate_is_an_immediate_offline_operation(self) -> None:
        """Compatibility API is immediate; runtime code uses execute_gate."""
        sim = Simulation()
        qubit = Simulation.create_qsystem(1).qubits
        observations = []

        class Actor(Node):
            async def run(self) -> None:
                self.apply_gate('X', qubit)
                await self.receive_packet(time_out=1.)

        class Observer(Node):
            async def run(self) -> None:
                await self.receive_packet(time_out=1.)
                observations.append((self._time, qubit.state.copy()))

        Actor(0, sim, gate_duration={'X': 10.})
        Observer(1, sim)
        sim.run()
        self.assertEqual(observations[0][0], 1.)
        self.assertAlmostEqual(observations[0][1][1, 1].real, 1.)

    def test_overlapping_pr_requests_should_both_complete(self) -> None:
        sim = Simulation()
        graph = nx.Graph([(0, 2), (1, 2), (2, 3), (3, 4), (3, 5)])
        routes = {i: {j: nx.shortest_path(graph, i, j)[1] for j in graph if i != j} for i in graph}
        nodes = {i: PurificationRouter(i, sim, routes[i], generate=False, timeout=.1) for i in (2, 3)}
        nodes.update({i: PurificationClient(i, sim, routes[i], destination=i+4 if i < 2 else None,
                                          generate=False, timeout=.1) for i in (0, 1, 4, 5)})
        for left, right in graph.edges:
            memory = PQM_Model(size=16, extraction_mode='fifo')
            model = L3C_Model()
            nodes[left].set_eqs_connection(nodes[right], model, model, memory, memory)
            for _ in range(8):
                nodes[left]._connections['eqs'][right].success_creation(0.)
                nodes[right]._connections['eqs'][left].success_creation(0.)
        sim.run()
        self.assertEqual([nodes[i].result.status for i in (0, 1)], ['complete', 'complete'],
                         [nodes[i].result.reason for i in (0, 1)])

    def test_on_demand_raw_generation_should_deliver_under_contention(self) -> None:
        """Current failure: a late L1 herald tries to move reserved L3 qubits."""
        scenario = build_workload(LoadConfig(supply='ondemand'))
        with patch('logging.error'):
            scenario.simulation.run()
        self.assertEqual(scenario.validate()['delivered'], 80)
        scenario.release_outputs()


if __name__ == '__main__':
    unittest.main()
