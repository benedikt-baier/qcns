"""Persistence, circuit execution and experiment utility public contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import networkx as nx
import numpy as np

from test_protocols import Node, Simulation, BELL
from qcns.python.components.simulation.timing import EventTimings
from qcns.python.components.utils import (
    save_config, load_config, parameter_sweep, experiment_metadata, get_measure_dict,
)
from qcns.python.components.qubit.circuit import (
    load_qasm_2_0_file, load_qasm_3_0_file, apply_circuit, dqc_apply_circuit,
    execute_circuit, update_circuit,
)


class UtilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'config.json'

    def test_general_configuration_round_trip(self) -> None:
        config = {'seed': np.int64(7), 'durations': {1: .1}, 'pair': (1, '1'),
                  'array': np.array([[1 + 2j]], dtype=np.complex64),
                  'empty': np.empty((0, 3), dtype=np.float32), 'scalar': np.array(3),
                  'path': Path('results'), 'type': 'mapping', 'none': None}
        save_config(self.path, config)
        loaded = load_config(self.path)
        for key in ('seed', 'durations', 'pair', 'path', 'type', 'none'):
            self.assertEqual(loaded[key], config[key])
        for key in ('array', 'empty', 'scalar'):
            np.testing.assert_array_equal(loaded[key], config[key])
            self.assertEqual(loaded[key].dtype, config[key].dtype)
            self.assertEqual(loaded[key].shape, config[key].shape)

    def test_network_graph_types_labels_routes_and_metadata(self) -> None:
        for graph_type in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
            graph = graph_type(description='test')
            graph.add_node(7, role='router')
            graph.add_node('7', role='client')
            graph.add_node(('tuple', 1))
            graph.add_edge(7, '7', length=np.float64(3))
            if graph.is_multigraph():
                graph.add_edge(7, '7', key='parallel', length=4)
            routes = {7: {'7': '7'}, '7': {7: 7}}
            save_config(self.path, graph, 1, 2, routes)
            restored, routers, clients, restored_routes, _, traffic, _ = load_config(self.path)
            self.assertIs(type(restored), graph_type)
            self.assertTrue(nx.utils.graphs_equal(graph, restored))
            self.assertEqual((routers, clients, restored_routes), (1, 2, routes))
            self.assertIsNone(traffic)

    def test_atomic_write_preserves_old_file_on_invalid_data(self) -> None:
        nested = self.path.parent / 'nested' / 'config.json'
        save_config(nested, {'old': True})
        for value in (object(), float('nan'), np.array([object()])):
            with self.assertRaises((TypeError, ValueError)):
                save_config(nested, {'invalid': value})
            self.assertEqual(load_config(nested), {'old': True})
        self.assertEqual(list(nested.parent.iterdir()), [nested])

    def test_legacy_and_plain_json(self) -> None:
        legacy = {'graph': {'nodes': {'0': {}, '1': {}}, 'edges': {'(0, 1)': {}}},
                  'num_routers': 1, 'num_clients': 1, 'routing_table': {'0': {'1': 1}},
                  'traffic_type': None, 'traffic_matrix': None, 'connection_type': 'l3'}
        self.path.write_text(json.dumps(legacy), encoding='utf-8')
        result = load_config(self.path)
        self.assertEqual(result[3], {0: {1: 1}})
        self.assertIsNone(result[5])
        self.path.write_text('{"seed": 7}', encoding='utf-8')
        self.assertEqual(load_config(self.path), {'seed': 7})
        legacy['graph']['edges'] = {'__import__("os").getcwd()': {}}
        self.path.write_text(json.dumps(legacy), encoding='utf-8')
        with self.assertRaises(ValueError):
            load_config(self.path)

    def test_unknown_schema_and_invalid_configs(self) -> None:
        for text in ('[]', '{"qcns_config_version": 999}',
                     '{"qcns_config_version": 1, "kind": "config", "data": {"type": "executable"}}'):
            self.path.write_text(text, encoding='utf-8')
            with self.assertRaises(ValueError):
                load_config(self.path)
        with self.assertRaises(ValueError):
            save_config(self.path, {'seed': 1}, num_routers=1)

    def test_legacy_attributes_traffic_and_optional_routes(self) -> None:
        legacy = {'graph': {'nodes': {'0': {'role': 'router'}, 'client': {'role': 'client'}},
                            'edges': {"(0, 'client')": {'length': 2.5}}},
                  'num_routers': 1, 'num_clients': 1, 'routing_table': None,
                  'traffic_type': 'single', 'traffic_matrix': [[0, 1], [0, 0]],
                  'connection_type': 'l3'}
        self.path.write_text(json.dumps(legacy), encoding='utf-8')
        graph, routers, clients, routes, traffic_type, traffic, connection = load_config(self.path)
        self.assertEqual(dict(graph.nodes(data=True)), {0: {'role': 'router'}, 'client': {'role': 'client'}})
        self.assertEqual(graph.edges[0, 'client']['length'], 2.5)
        self.assertEqual((routers, clients, routes, traffic_type, connection), (1, 1, None, 'single', 'l3'))
        np.testing.assert_array_equal(traffic, [[0, 1], [0, 0]])
        legacy['routing_table'] = {'0': {'client': 'client'}, 'client': {'0': '0'}}
        self.path.write_text(json.dumps(legacy), encoding='utf-8')
        self.assertEqual(load_config(self.path)[3], {0: {'client': 'client'}, 'client': {0: 0}})

    def test_sweep_and_metadata(self) -> None:
        self.assertEqual(list(parameter_sweep({'a': [1, 2], 'b': ['x', 'y']})),
                         [{'a': 1, 'b': 'x'}, {'a': 1, 'b': 'y'}, {'a': 2, 'b': 'x'}, {'a': 2, 'b': 'y'}])
        self.assertEqual(list(parameter_sweep({})), [{}])
        self.assertEqual(list(parameter_sweep({'a': []})), [])
        self.assertEqual(experiment_metadata(seed=7, revision='test')['seed'], 7)

    def test_measurement_counts_and_allocation_limit(self) -> None:
        self.assertEqual(get_measure_dict(0), {'': 0})
        self.assertEqual(get_measure_dict(2), {'00': 0, '01': 0, '10': 0, '11': 0})
        for count in (-1, True, 1.5, 1000000):
            with self.assertRaises(ValueError):
                get_measure_dict(count)
        with self.assertRaises(ValueError):
            get_measure_dict(2, max_states=3)

    def test_qasm2_registers_angles_comments_and_measurements(self) -> None:
        self.path.write_text('''OPENQASM 2.0;
include "qelib1.inc";
qreg a[1]; qreg b[1]; creg c[2];
// comment
h a[0]; // Encoding remains a comment
cx a[0],b[0];
u3(pi/2, -(pi/4), 0) b[0]; // Variational
measure a[0] -> c[0];
''', encoding='utf-8')
        circuit, count = load_qasm_2_0_file(self.path, parse_comments=True)
        self.assertEqual(count, 2)
        self.assertEqual(circuit[0], ['H', 0, 'Encoding remains a comment'])
        self.assertEqual(circuit[1], ['CNOT', 0, 1, None])
        self.assertAlmostEqual(circuit[2][2], np.pi / 2)
        self.assertAlmostEqual(circuit[2][3], -np.pi / 4)
        self.assertEqual(circuit[3], ['measure', 0, 'c[0]', None])

    def test_qasm3_rotations_and_classical_destinations(self) -> None:
        self.path.write_text('''OPENQASM 3; include "stdgates.inc";
qubit[2] q; bit[2] c; bit result;
rx(pi) q[0]; ry(0) q[1]; rz(0) q[0];
cx q[0], q[1]; c[0] = measure q[0]; result = measure q[1];
''', encoding='utf-8')
        circuit, count, bits = load_qasm_3_0_file(self.path)
        self.assertEqual((count, bits), (2, {'c[0]': None, 'c[1]': None, 'result': None}))
        qubits = dict(enumerate(Simulation.create_qsystem(2).qubits))
        self.assertEqual(apply_circuit(circuit, qubits, rng=np.random.default_rng(1)), {'c[0]': 1, 'result': 1})

    def test_qasm_rejects_unsupported_and_unsafe_input(self) -> None:
        for statement in ('reset q[0];', 'rx(__import__("os").getcwd()) q[0];',
                          'h q[2];', 'if (1) x q[0];', 'h q;', 'x q[0]'):
            self.path.write_text('OPENQASM 2.0; qreg q[2]; ' + statement, encoding='utf-8')
            with self.assertRaises((ValueError, SyntaxError)):
                load_qasm_2_0_file(self.path)

    def test_circuit_compilation_and_execution_agree(self) -> None:
        qubits = dict(enumerate(Simulation.create_qsystem(2).qubits))
        initial = qubits[0].state.copy()
        circuit = [['h', 0], ['cx', 0, 1]]
        unitary = apply_circuit(circuit, qubits, apply=False)
        np.testing.assert_array_equal(qubits[0].state, initial)
        apply_circuit(circuit, qubits)
        np.testing.assert_allclose(qubits[0].state, BELL, atol=1e-14)
        np.testing.assert_allclose(qubits[0].state, unitary @ initial @ unitary.conj().T, atol=1e-14)
        with self.assertRaises(ValueError):
            apply_circuit(circuit, qubits, apply=False, max_matrix_qubits=1)
        with self.assertRaises(ValueError):
            apply_circuit([['measure', 0]], qubits, apply=False)

    def test_separate_states_and_validation_before_mutation(self) -> None:
        qubits = {i: Simulation.create_qsystem(1).qubits for i in (0, 1)}
        with self.assertRaises(ValueError):
            apply_circuit([['cx', 0, 1]], qubits, apply=False)
        apply_circuit([['h', 0], ['cx', 0, 1]], qubits)
        np.testing.assert_allclose(qubits[0].state, BELL, atol=1e-14)
        initial = qubits[0].state.copy()
        with self.assertRaises(ValueError):
            apply_circuit([['x', 0], ['unknown', 0]], qubits)
        np.testing.assert_array_equal(qubits[0].state, initial)

    def test_scheduled_circuit_observer_and_durations(self) -> None:
        simulation = Simulation()
        qubits = {0: Simulation.create_qsystem(1).qubits}
        observations = []
        class Actor(Node):
            async def run(self) -> None:
                await execute_circuit(self, [['x', 0]], qubits)
                observations.append(float(qubits[0].state[1, 1].real))
        class Observer(Node):
            async def run(self) -> None:
                await self.wait(.1)
                observations.append(float(qubits[0].state[1, 1].real))
        Actor(0, simulation, event_timings=EventTimings(durations={'gate:X': .2}))
        Observer(1, simulation)
        simulation.run()
        self.assertEqual(observations, [0., 1.])
        self.assertAlmostEqual(simulation.time, .2)
        node = Node(0, Simulation(), event_timings=EventTimings(durations={'gate:X': .3}))
        dqc_apply_circuit(node, [['x', 0]], qubits)
        self.assertAlmostEqual(node._time, .3)

    def test_parameter_updates_preserve_operands_comments_and_input(self) -> None:
        circuit = [('h', 0), ('Rx', 0, None, 'Variational'), ('U', 1, 0, 0, 0)]
        updated = update_circuit(circuit, [1, 2, 3, 4])
        self.assertEqual(updated, [['h', 0], ['Rx', 0, 1., 'Variational'], ['U', 1, 2., 3., 4.]])
        self.assertIsNone(circuit[1][2])
        with self.assertRaises(ValueError):
            update_circuit(circuit, [1])


if __name__ == '__main__':
    unittest.main()
