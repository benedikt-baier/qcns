"""Array bridge correctness and backend selection; no performance assertions."""
from dataclasses import replace
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qcns.api import (
    CppBackend, PythonBackend, Simulation, Circuit, Experiment, ExperimentConfig,
    HardwareConfig, ProtocolConfig,
)
from qcns.python.components.qubit.qubit import QSystem, combine_state, full_gates, remove_qubits
from qcns.python.components.qubit.error import (
    AmplitudeDampingError, DephasingError, DepolarizingError, DepolarizationDephasingError,
)


def density(qubits: int, rng: np.random.Generator) -> np.ndarray:
    dim = 2**qubits
    array = rng.normal(size=(dim, dim)) + 1j*rng.normal(size=(dim, dim))
    state = array @ array.conj().T
    return state / np.trace(state)


def embed(local: np.ndarray, target: int, qubits: int) -> np.ndarray:
    result = np.ones((1, 1))
    for index in range(qubits):
        result = np.kron(result, local if index == target else np.eye(2))
    return result


def transform(state: np.ndarray, gate: np.ndarray) -> np.ndarray:
    return gate @ state @ gate.conj().T


class BackendConfigurationTests(unittest.TestCase):
    def test_python_default_and_instance_factory(self) -> None:
        backend = PythonBackend()
        simulation = Simulation(seed=7, backend=backend)
        self.assertIs(simulation.create_qsystem().backend, backend)
        self.assertEqual(Simulation.create_qsystem().backend.name, 'python')
        with self.assertRaisesRegex(ValueError, 'backend'):
            Simulation(backend='unknown')

    def test_missing_library_and_invalid_config_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'build_qmath_backend'):
                CppBackend(Path(folder) / 'absent.dll')
        for values in ({'backend': 'unknown'}, {'backend_threads': 0}, {'backend_threads': True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ExperimentConfig(**values)

    def test_cpp_selection_round_trips_without_loading_library(self) -> None:
        config = ExperimentConfig(backend='cpp', backend_threads=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'experiment.json'
            config.save(path)
            self.assertEqual(ExperimentConfig.load(path), config)

    def test_noisy_measurement_uses_kraus_born_probability(self) -> None:
        self.check_measurement(PythonBackend())

    def check_measurement(self, backend: PythonBackend) -> None:
        for draw, outcome in ((.4, 0), (.65, 1)):
            system = QSystem(backend=backend)
            qubit = system.qubits
            qubit.H()
            original = system.state.copy()
            # P(0)=.8/2 + (1-.6)/2=.6; .65 must select outcome 1.
            rng = Mock()
            rng.random.return_value = draw
            self.assertEqual(qubit.measure(fid_0=.8, fid_1=.6, rng=rng), outcome)
            kraus = np.diag(np.sqrt([.8, .4] if outcome == 0 else [.2, .6]))
            expected = transform(original, kraus)
            expected /= np.trace(expected)
            np.testing.assert_allclose(system.state, expected, atol=1e-13)
            self.assertAlmostEqual(np.trace(system.state).real, 1.)
            rng.random.assert_called_once()


class NativeBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        suffix = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'
        default = Path(__file__).resolve().parents[1] / 'native/qmath/build' / ('qcns_qmath' + suffix)
        path = Path(os.environ.get('QCNS_QMATH_LIBRARY') or default)
        if not path.is_file():
            raise unittest.SkipTest('Native bridge not built; run python scripts/build_qmath_backend.py')
        # A present but broken library must fail, never masquerade as a skip.
        cls.backend = CppBackend(path)

    def test_local_and_controlled_gates_for_every_subsystem_order(self) -> None:
        rng = np.random.default_rng(41)
        unitary, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))
        for n in range(1, 5):
            state = density(n, rng)
            original = state.copy()
            for target in range(n):
                for local in (full_gates['Y'], full_gates['iSZ'], unitary):
                    gate = embed(local, target, n)
                    np.testing.assert_allclose(self.backend.single(state, local, target),
                                               transform(state, gate), atol=1e-13)
                    for control in range(n):
                        if control == target:
                            continue
                        controlled = (embed(full_gates['P0'], control, n) +
                                      embed(full_gates['P1'], control, n) @ gate)
                        np.testing.assert_allclose(self.backend.controlled(state, local, control, target),
                                                   transform(state, controlled), atol=1e-13)
                        cnot = (embed(full_gates['P0'], control, n) +
                                embed(full_gates['P1'], control, n) @ embed(full_gates['X'], target, n))
                        np.testing.assert_allclose(self.backend.cnot(state, control, target),
                                                   transform(state, cnot), atol=1e-13)
            np.testing.assert_array_equal(state, original)

    def test_noise_matches_independent_kraus_reference(self) -> None:
        state = density(3, np.random.default_rng(42))
        for p in (0., .23, 1.):
            channels = {
                'dephasing': [np.sqrt(1-p)*np.eye(2), np.sqrt(p)*full_gates['Z']],
                'amplitude_damping': [np.diag([1., np.sqrt(1-p)]), np.array([[0., np.sqrt(p)], [0., 0.]])],
                'depolarizing': [np.sqrt(1-p)*np.eye(2)] + [np.sqrt(p/3)*full_gates[g] for g in ('X', 'Y', 'Z')],
            }
            for name, kraus in channels.items():
                for target in range(3):
                    expected = sum(transform(state, embed(local, target, 3)) for local in kraus)
                    result = getattr(self.backend, name)(state, target, p)
                    np.testing.assert_allclose(result, expected, atol=1e-13)
                    np.testing.assert_allclose(result, result.conj().T, atol=1e-13)
                    self.assertAlmostEqual(np.trace(result).real, 1.)
                    self.assertGreaterEqual(np.linalg.eigvalsh(result).min(), -1e-13)

    def test_partial_trace_preserves_remaining_order_and_last_scalar(self) -> None:
        rng = np.random.default_rng(43)
        for n in range(1, 5):
            state = density(n, rng)
            for target in range(n):
                expected = np.zeros((2**(n-1), 2**(n-1)), dtype=complex)
                for outcome in (0, 1):
                    indices = [i for i in range(2**n) if (i >> (n-1-target)) & 1 == outcome]
                    expected += state[np.ix_(indices, indices)]
                np.testing.assert_allclose(self.backend.partial_trace(state, target), expected, atol=1e-13)
        system = QSystem(3, backend=self.backend)
        remove_qubits(list(system.qubits))
        self.assertEqual(system.num_qubits, 0)
        np.testing.assert_allclose(system.state, [[1.]])

    def test_array_layout_conversion_and_buffer_ownership(self) -> None:
        state = density(2, np.random.default_rng(44))
        views = (state, np.asfortranarray(state), state[::-1, ::-1], state.real,
                 state.astype(np.dtype('>c16')))
        for value in views:
            before = value.copy()
            result = self.backend.single(value, full_gates['H'], 0)
            np.testing.assert_allclose(result, transform(value, embed(full_gates['H'], 0, 2)), atol=1e-13)
            np.testing.assert_array_equal(value, before)
            self.assertFalse(np.shares_memory(result, value))
            self.assertEqual(result.dtype, np.complex128)

    def test_invalid_inputs_and_resource_limits(self) -> None:
        for state in (np.ones((3, 3)), np.ones((2, 3)), np.ones(4), np.array([['a']])):
            with self.assertRaises(ValueError):
                self.backend.single(state, full_gates['X'], 0)
        for index in (-1, 2, True):
            with self.assertRaises(ValueError):
                self.backend.single(np.eye(4)/4, full_gates['X'], index)
        with self.assertRaises(ValueError):
            self.backend.controlled(np.eye(4)/4, full_gates['X'], 0, 0)
        for probability in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                self.backend.dephasing(np.eye(2)/2, 0, probability)
        with self.assertRaisesRegex(ValueError, 'at most 15'):
            QSystem(16, backend=self.backend)
        with self.assertRaises(MemoryError):
            QSystem(12, backend=self.backend)

    def test_qubit_gates_circuit_and_noise_use_selected_backend(self) -> None:
        circuit = Circuit([('H', 2), ('Ry', 0, .29), ('CNOT', 2, 0)])
        python = QSystem(3)
        native = QSystem(3, backend=self.backend)
        for system in (python, native):
            circuit.apply(dict(enumerate(system.qubits)))
            system.qubits[1].iSZ()
            system.qubits[0].CZ(system.qubits[1])
            system.qubits[1].CPHASE(system.qubits[2], .3)
            system.qubits[1].QAND(system.qubits[2], system.qubits[0])
            for noise in (AmplitudeDampingError(1.), DephasingError(1.), DepolarizingError(1.),
                          DepolarizationDephasingError(1., 1.)):
                noise.apply(system.qubits[1], .2)
            system.qubits[0].X(fidelity=.91)
        np.testing.assert_allclose(native.state, python.state, atol=1e-13)
        before = native.state.copy()
        compiled = circuit.compile(dict(enumerate(native.qubits)))
        self.assertEqual(compiled.shape, (8, 8))
        np.testing.assert_array_equal(native.state, before)

    def test_bell_measurements_all_outcomes_y_basis_and_noisy_readout(self) -> None:
        for bell in range(4):
            system = QSystem(2, backend=self.backend)
            a, b = system.qubits
            a.bell_state(b, bell_state=bell)
            self.assertEqual(a.bsm(b, rng=np.random.default_rng(7)), bell)
        qubit = QSystem(backend=self.backend).qubits
        qubit.H()
        qubit.SZ()
        self.assertEqual(qubit.measure('y', rng=np.random.default_rng(7)), 0)
        BackendConfigurationTests.check_measurement(self, self.backend)

    def test_backend_selection_is_local_and_mixed_states_fail_before_mutation(self) -> None:
        native = Simulation(backend=self.backend)
        python = Simulation()
        a, b = native.create_qsystem(), python.create_qsystem()
        self.assertIs(a.backend, self.backend)
        self.assertEqual(b.backend.name, 'python')
        before = a.state.copy()
        with self.assertRaisesRegex(ValueError, 'different backends'):
            combine_state([a, b])
        self.assertEqual((a.num_qubits, b.num_qubits), (1, 1))
        np.testing.assert_array_equal(a.state, before)
        c = native.create_qsystem()
        self.assertIs(combine_state([a, c]).backend, self.backend)

    def test_all_router_modes_match_seeded_python_outputs_with_memory_noise(self) -> None:
        base = ExperimentConfig(hardware=HardwareConfig(fidelity=1., depolarization_time=1., dephasing_time=1.))
        for mode in ('raw', 'purification', 'encoded'):
            snapshots = []
            for backend in ('python', 'cpp'):
                config = replace(base, protocol=ProtocolConfig(mode=mode), backend=backend,
                                 backend_library=str(self.backend.library_path) if backend == 'cpp' else None)
                with self.subTest(mode=mode, backend=backend), Experiment(config) as experiment:
                    result = experiment.run()
                    row = result.requests[0]
                    self.assertEqual(row.status, 'complete', row.reason)
                    qubit = experiment.network.clients[4].pr_retrieve_output(row.protocol_result.outputs[0])
                    self.assertEqual(qubit.qsystem.backend.name, backend)
                    self.assertEqual(result.metadata['quantum_backend'], backend)
                    snapshots.append((result.finished_at, result.delivered_pairs, qubit.state.copy()))
            self.assertEqual(snapshots[0][:2], snapshots[1][:2])
            np.testing.assert_allclose(snapshots[0][2], snapshots[1][2], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
