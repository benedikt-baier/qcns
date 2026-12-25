"""Per-node overhead and simulation-event timing contracts."""
import asyncio
import unittest
from unittest.mock import Mock

from test_protocols import Node, Simulation, Packet
from qcns.python.components.network.node import EventTimings, node_event


class TimedNode(Node):
    @node_event
    def record(self, output: list[float]) -> None:
        output.append(self._time)

    @node_event
    def nested(self, output: list[float]) -> None:
        self.record(output)

    @node_event
    async def record_async(self, output: list[tuple[int, float]]) -> None:
        output.append((self.id, self._time))


class NodeTimingTests(unittest.TestCase):
    def test_wait_suspends_without_advancing_clock_early(self) -> None:
        observations = []
        sim = Simulation()

        class Slow(Node):
            async def run(self) -> None:
                await self.wait(2.)
                observations.append(('finished', self._time))

        slow = Slow(0, sim, event_timings=EventTimings(.1))

        class Observer(Node):
            async def run(self) -> None:
                await self.wait(1.)
                observations.append(('observed', slow._time))

        Observer(1, sim)
        sim.run()
        self.assertEqual(observations, [('observed', 0.), ('finished', 2.)])
        self.assertFalse(hasattr(slow, 'delay'))

    def test_wait_rejects_invalid_duration_and_zero_yields(self) -> None:
        node = Node(0, Simulation())

        async def invalid() -> None:
            for duration in (-1, float('nan'), float('inf'), True, '1'):
                with self.assertRaises(ValueError):
                    await node.wait(duration)

        asyncio.run(invalid())
        self.assertFalse(node._sim._event_queue)

        async def zero() -> None:
            task = asyncio.create_task(node.wait(0))
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            node._sim._event_queue[0].callback()
            await task

        asyncio.run(zero())
        self.assertEqual(node._time, 0.)

    def test_independent_configuration_and_runtime_replacement(self) -> None:
        overrides = {'record': .3}
        first = TimedNode(0, Simulation(), event_timings=EventTimings(.1, overrides))
        second = TimedNode(0, Simulation(), event_timings=EventTimings(.2))
        overrides['record'] = 99
        first.nested(result := [])
        second.record(other := [])
        self.assertAlmostEqual(result[0], .4)
        self.assertEqual(other, [.2])
        first.event_timings = EventTimings(durations={'record': .5})
        first.record(result)
        self.assertAlmostEqual(result[-1], .9)
        self.assertEqual(second.event_timings.default_duration, .2)
        self.assertEqual(first.record.__name__, 'record')

    def test_validation_and_zero_cost(self) -> None:
        for value in (-1, float('nan'), float('inf'), True, '1'):
            with self.assertRaises(ValueError):
                EventTimings(default_duration=value)
            with self.assertRaises(ValueError):
                EventTimings(durations={'record': value})
        node = TimedNode(0, Simulation())
        node.record([])
        self.assertEqual(node._time, 0)
        self.assertEqual(len(node._sim._event_queue), 0)
        with self.assertRaises(TypeError):
            node.event_timings = {}

    def test_async_events_yield_and_observers_run_first(self) -> None:
        observed = []
        sim = Simulation()

        class Actor(TimedNode):
            async def run(self) -> None:
                await self.record_async(observed)

        Actor(0, sim, event_timings=EventTimings(.3))
        Actor(1, sim, event_timings=EventTimings(.1))
        sim.run()
        self.assertEqual(observed, [(1, .1), (0, .3)])

    def test_cancelled_event_does_not_execute(self) -> None:
        observed = []
        sim = Simulation()

        node = TimedNode(0, sim, event_timings=EventTimings(10))

        async def cancel() -> None:
            task = asyncio.create_task(node.record_async(observed))
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        asyncio.run(cancel())
        self.assertEqual(observed, [])
        self.assertTrue(all(not event.active for event in sim._event_queue))

    def test_send_overhead_shifts_delivery(self) -> None:
        sim = Simulation()
        observed = []

        class Sender(Node):
            async def run(self) -> None:
                self.send_packet(Packet(self.id, 1))

        class Receiver(Node):
            async def run(self) -> None:
                packet = await self.receive_packet(time_out=3)
                observed.append((packet.src, self._time))

        sender = Sender(0, sim, event_timings=EventTimings(durations={'send_packet': .2}))
        receiver = Receiver(1, sim)
        sender.set_packet_connection(receiver)
        channel = sender._channels['pc'][1][0]
        expected = .2 + channel._sending_time(len(Packet(0, 1))) + channel._propagation_time
        sim.run()
        self.assertEqual(observed[0][0], 0)
        self.assertAlmostEqual(observed[0][1], expected)

    def test_hardware_gate_duration_is_not_double_counted(self) -> None:
        node = Node(0, Simulation(), gate_duration={'X': .4}, event_timings=EventTimings(.1))
        node.apply_gate('X', Simulation.create_qsystem(1).qubits)
        self.assertEqual(node._time, .4)

    def test_gate_override_applies_once_to_both_interfaces(self) -> None:
        sim = Simulation()
        observations = []

        class Actor(Node):
            async def run(self) -> None:
                qubit = Simulation.create_qsystem(1).qubits
                await self.execute_gate('X', qubit)
                observations.append(self._time)
                self.apply_gate('X', qubit)
                observations.append(self._time)

        Actor(0, sim, gate_duration={'X': .4},
              event_timings=EventTimings(durations={'gate:X': .2, 'apply_gate': .8}))
        sim.run()
        self.assertEqual(observations, [.2, .4])

    def test_extraction_and_classical_read_each_advance_time(self) -> None:
        node = Node(0, Simulation(), event_timings=EventTimings(durations={
            'l1_retrieve_qubit': .2, 'l1_retrieve_result': .3}))
        memory = Mock()
        node._memory[1] = {0: memory}
        node.l1_retrieve_qubit(1, 0)
        self.assertEqual(memory.retrieve_qubit.call_args.args[2], .2)
        node._layer_results[1] = {0: {1: [(7, [True])]}}
        self.assertEqual(node.l1_retrieve_result(1, 0, request_id=7), [True])
        self.assertEqual(node._time, .5)

    def test_reset_suppresses_nested_processing_cost(self) -> None:
        class Actor(Node):
            @node_event
            def pr_discard(self, token: tuple[int, int]) -> None:
                pass

        node = Actor(0, Simulation(), event_timings=EventTimings(.1))
        node._pr_halves[(0, 0)] = None
        node.reset()
        self.assertEqual(node._time, 0)
        self.assertEqual(len(node._sim._event_queue), 0)
        self.assertFalse(node._event_timing_suspended)
