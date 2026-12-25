"""Reusable circuits remain independent of qubit resources and node scheduling."""
import unittest

import numpy as np

from test_protocols import BELL, Node, Simulation
from qcns.python.components.qubit.circuit import Circuit, execute_circuit
from qcns.python.components.simulation.timing import EventTimings
from qcns.api import execute_circuit as public_execute_circuit


class CircuitTests(unittest.TestCase):
    def test_reuse_snapshots_rows_and_compiles_without_mutation(self) -> None:
        rows = [['H', 0], ['CNOT', 0, 1]]
        circuit = Circuit(rows)
        rows[0][0] = 'X'
        first = dict(enumerate(Simulation.create_qsystem(2).qubits))
        second = dict(enumerate(Simulation.create_qsystem(2).qubits))
        initial = first[0].state.copy()
        unitary = circuit.compile(first)
        np.testing.assert_array_equal(first[0].state, initial)
        circuit.apply(first)
        np.testing.assert_array_equal(second[0].state, initial)
        circuit.apply(second)
        np.testing.assert_allclose(first[0].state, BELL, atol=1e-14)
        np.testing.assert_allclose(second[0].state, unitary @ initial @ unitary.conj().T, atol=1e-14)

    def test_parameters_and_offline_node_execution(self) -> None:
        original = Circuit([['Rx', 0, 0.], ['measure', 0, 'bit']])
        changed = original.with_parameters([np.pi])
        self.assertEqual(original.operations[0][2], 0.)
        qubits = {0: Simulation.create_qsystem(1).qubits}
        node = Node(0, Simulation(), event_timings=EventTimings(durations={'gate:Rx': .2, 'gate:measure': .1}))
        self.assertEqual(changed.apply_on_node(node, qubits), {'bit': 1})
        self.assertAlmostEqual(node._time, .3)
        with self.assertRaises(ValueError):
            original.compile(qubits)

    def test_class_execution_yields_to_other_nodes(self) -> None:
        simulation = Simulation()
        qubits = {0: Simulation.create_qsystem(1).qubits}
        circuit = Circuit([['X', 0], ['measure', 0, 'bit']])
        observed = []

        class Actor(Node):
            async def run(self) -> None:
                observed.append(await circuit.execute(self, qubits))

        class Observer(Node):
            async def run(self) -> None:
                await self.wait(.1)
                observed.append(float(qubits[0].state[1, 1].real))

        Actor(0, simulation, event_timings=EventTimings(durations={'gate:X': .2, 'gate:measure': .1}))
        Observer(1, simulation)
        simulation.run()
        self.assertEqual(observed, [0., {'bit': 1}])
        self.assertAlmostEqual(simulation.time, .3)
        self.assertIs(public_execute_circuit, execute_circuit)


if __name__ == '__main__':
    unittest.main()
