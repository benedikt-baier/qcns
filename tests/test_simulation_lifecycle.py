"""Completion-driven and deadline-driven scheduling use the same loop."""
import asyncio
import unittest

from test_protocols import Node, Simulation


class SimulationLifecycleTests(unittest.TestCase):
    def test_background_only_requires_deadline(self) -> None:
        sim = Simulation()
        Node(0, sim, stop=False)
        with self.assertRaisesRegex(ValueError, 'completing host'):
            sim.run()

    def test_background_runs_until_deadline_and_is_cancelled(self) -> None:
        sim = Simulation(end_time=2.)
        seen = []

        class Background(Node):
            async def run(self) -> None:
                try:
                    while True:
                        await self.wait(1.)
                        seen.append(self._time)
                finally:
                    seen.append('cleanup')

        Background(0, sim, stop=False)
        sim.run()
        self.assertEqual(seen, [1., 2., 'cleanup'])
        self.assertEqual(sim.time, 2.)

    def test_last_completing_host_ends_run_before_background_event(self) -> None:
        for deadline in (None, 50.):
            sim = Simulation(deadline)
            completed = []

            class Client(Node):
                async def run(self) -> None:
                    await self.wait(self.id + 1.)
                    completed.append(self.id)

            class Background(Node):
                async def run(self) -> None:
                    await self.wait(100.)
                    completed.append(self.id)

            Client(0, sim)
            Client(1, sim)
            Background(2, sim, stop=False)
            sim.run()
            self.assertEqual(completed, [0, 1])
            self.assertEqual(sim.time, 2.)

    def test_immediate_completion_does_not_jump_to_future_event(self) -> None:
        sim = Simulation(10.)
        Node(0, sim)

        class Background(Node):
            async def run(self) -> None:
                await self.wait(100.)

        Background(1, sim, stop=False)
        sim.run()
        self.assertEqual(sim.time, 0.)

    def test_deadline_cancels_unfinished_completing_host(self) -> None:
        sim = Simulation(1.)
        seen = []

        class Client(Node):
            async def run(self) -> None:
                await self.wait(2.)
                seen.append('late')

        Client(0, sim)
        sim.run()
        self.assertEqual(seen, [])
        self.assertEqual(sim.time, 1.)
        self.assertTrue(all(not getattr(event, 'active', True) for event in sim._event_queue))

    def test_idle_background_reaches_deadline_but_unbounded_client_deadlocks(self) -> None:
        class Blocked(Node):
            async def run(self) -> None:
                await asyncio.Event().wait()

        sim = Simulation(3.)
        Blocked(0, sim, stop=False)
        sim.run()
        self.assertEqual(sim.time, 3.)
        unbounded = Simulation()
        Blocked(0, unbounded)
        with self.assertRaisesRegex(RuntimeError, 'deadlock'):
            unbounded.run()

    def test_configuration_validation_overrides_and_reset(self) -> None:
        for invalid in (-1, float('nan'), float('inf'), True, '1'):
            with self.assertRaises(ValueError):
                Simulation(invalid)
        sim = Simulation(10.)
        Node(0, sim)
        sim.run(None)
        self.assertIsNone(sim._sim_end_time)
        sim.reset()
        sim.run(0.)
        self.assertEqual(sim.time, 0.)
        sim.reset()
        sim.set_end_time(4.)
        sim.run()
        self.assertEqual(sim._sim_end_time, 4.)
        self.assertEqual(sim.time, 0.)
        Simulation().run()  # Empty simulations are already complete.

    def test_task_failure_is_propagated_and_peers_cancelled(self) -> None:
        sim = Simulation(10.)
        cleaned = []

        class Background(Node):
            async def run(self) -> None:
                try:
                    await self.wait(100.)
                finally:
                    cleaned.append(True)

        class Failing(Node):
            async def run(self) -> None:
                raise ValueError('deliberate failure')

        Background(0, sim, stop=False)
        Failing(1, sim)
        with self.assertLogs(level='ERROR'):
            with self.assertRaisesRegex(ValueError, 'deliberate failure'):
                sim.run()
        self.assertEqual(cleaned, [True])
