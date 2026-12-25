"""Lifecycle, causality and bounded-resource regressions."""
import gc
import unittest
import weakref

import numpy as np

from test_protocols import Simulation, Node, connect
from qcns.python.components.hardware.memory import PhysicalQuantumMemory, PQM_Model
from qcns.python.components.qubit.error import DepolarizingError, DephasingError
from qcns.python.components.qubit.qubit import cache, combine_state
from qcns.python.components.network.qprotocol import QProtocolStack, L1_L3C


class RuntimeFixTests(unittest.TestCase):
    def test_generation_is_unavailable_until_its_own_herald(self) -> None:
        sim = Simulation(seed=3)
        stack = QProtocolStack(l1_qprotocol=L1_L3C(reattempt=False))
        first, second = Node(1, sim, qprotocols=stack), Node(2, sim, qprotocols=stack)
        connect(first, second)
        first.attempt_bell_pairs(2, 1)
        first.attempt_bell_pairs(2, 1)
        memory = second._memory[1][1]
        self.assertEqual(len(memory._memory), 4)
        self.assertEqual(memory.num_qubits(0), 2)
        self.assertEqual(memory.ready_count(), 0)
        channel = second._channels['pc'][1][1]
        earlier, later = channel.get(), channel.get()
        later_qubit = memory.peek_qubit(0, 1)
        second.handle_packet(later)
        self.assertIs(memory.peek_qubit(1, 0), later_qubit)
        second.handle_packet(later.copy())  # Duplicate cannot consume the older input.
        self.assertEqual(memory.num_qubits(0), 1)
        second.handle_packet(earlier)
        self.assertEqual(memory.num_qubits(1), 2)
        self.assertEqual(memory.num_qubits(3), 0)

    def test_session_ownership_preserves_stages_and_lifo_identity(self) -> None:
        memory = PhysicalQuantumMemory(PQM_Model(size=3, extraction_mode='lifo'))
        first = Simulation.create_qsystem().qubits
        second = Simulation.create_qsystem().qubits
        memory.store_qubit(1, first, -1, 0.)
        memory.store_qubit(1, second, -1, 0.)
        memory.reserve_session(first, 1)
        memory.reserve_session(second, 1)
        self.assertEqual(memory.ready_count(), 0)
        self.assertEqual(memory.num_qubits(1), 2)
        self.assertIs(memory.retrieve_session(first, 0.), first)
        memory.store_qubit(2, first, -1, 0.)
        memory.reserve_session(first, 2)
        self.assertEqual(memory.num_qubits(2), 1)
        memory.confirm_session(first)
        self.assertEqual(memory.num_qubits(2), 0)
        self.assertEqual(memory.num_qubits(3), 1)
        self.assertEqual(memory.ready_count(), 0)
        self.assertIs(memory.retrieve_session(second, 0.), second)
        self.assertIs(memory.retrieve_session(first, 0.), first)
        self.assertEqual(len(memory), 0)

    def test_operator_cache_evicts_and_does_not_retain_oversized_arrays(self) -> None:
        @cache
        def operator(size: int) -> np.ndarray:
            return np.eye(size, dtype=complex)

        operator.cache_configure(2 * 16 * 16 * 16)
        first = weakref.ref(operator('a', 16))
        retained = operator('b', 16)
        operator('c', 16)
        gc.collect()
        self.assertIsNone(first())
        self.assertIs(operator('b', 16), retained)
        oversized = weakref.ref(operator('large', 64))
        gc.collect()
        self.assertIsNone(oversized())
        self.assertLessEqual(operator.cache_info()['bytes'], 8192)

    def test_dense_budget_rejects_before_mutating_inputs(self) -> None:
        with self.assertRaisesRegex(MemoryError, 'bytes'):
            Simulation.create_qsystem(20)
        first = Simulation.create_qsystem(2, max_bytes=4096).qubits[0]
        second = Simulation.create_qsystem(2, max_bytes=4096).qubits[0]
        with self.assertRaises(MemoryError):
            combine_state([first, second])
        self.assertEqual(first.num_qubits, 2)
        self.assertEqual(second.num_qubits, 2)
        self.assertIsNot(first.qsystem, second.qsystem)

    def test_true_depolarizing_channel_is_unital_and_composes(self) -> None:
        channel = DepolarizingError(1.)
        mixed = Simulation.create_qsystem().qubits
        mixed.state = np.eye(2) / 2
        channel.apply(mixed, .8)
        np.testing.assert_allclose(mixed.state, np.eye(2) / 2)
        first, second = Simulation.create_qsystem().qubits, Simulation.create_qsystem().qubits
        channel.apply(first, .3)
        channel.apply(first, .5)
        channel.apply(second, .8)
        np.testing.assert_allclose(first.state, second.state)
        np.testing.assert_allclose(first.state, np.diag([(1 + np.exp(-.8))/2, (1 - np.exp(-.8))/2]))

    def test_awaited_gate_is_visible_only_after_completion(self) -> None:
        sim = Simulation(seed=9)
        qubit = Simulation.create_qsystem().qubits
        observations: list[np.ndarray] = []

        class Actor(Node):
            async def run(self) -> None:
                await self.execute_gate('X', qubit)

        class Observer(Node):
            async def run(self) -> None:
                await self.receive_packet(time_out=1.)
                observations.append(qubit.state.copy())
                await self.receive_packet(time_out=10.)
                observations.append(qubit.state.copy())

        Actor(0, sim, gate_duration={'X': 10.})
        Observer(1, sim)
        sim.run()
        np.testing.assert_allclose(observations[0], np.diag([1., 0.]))
        np.testing.assert_allclose(observations[1], np.diag([0., 1.]))

    def test_component_streams_do_not_depend_on_construction_order(self) -> None:
        first, second = Simulation(seed=7), Simulation(seed=7)
        expected = first.rng('node', 1).random(20)
        second.rng('node', 99).random(100)
        np.testing.assert_array_equal(expected, second.rng('node', 1).random(20))

    def test_purification_holds_slots_in_l2_until_classical_confirmation(self) -> None:
        sim = Simulation(seed=7)
        observations: list[tuple[int, int, int]] = []

        class Actor(Node):
            async def run(self) -> None:
                await self.execute_pr_purification((1, 1), (1, 2))

        class Observer(Node):
            async def run(self) -> None:
                await self.wait(1.)
                memory = actor._memory[2][0]
                observations.append((len(memory), memory.num_qubits(2), memory.num_qubits(3)))

        actor = Actor(1, sim, gate_duration={'CNOT': 10., 'measure': 1.})
        observer = Observer(2, sim)
        connect(actor, observer)
        connection = actor._connections['eqs'][2]
        for index in (1, 2):
            connection.success_creation(0.)
            actor.pr_capture(2, 0, (1, index), (1, 0))
        sim.run()
        self.assertEqual(observations, [(2, 2, 0)])
        memory = actor._memory[2][0]
        self.assertEqual((memory.num_qubits(2), memory.num_qubits(3)), (1, 0))
        actor.pr_confirm((1, 1))
        self.assertEqual((memory.num_qubits(2), memory.num_qubits(3)), (0, 1))


if __name__ == '__main__':
    unittest.main()
