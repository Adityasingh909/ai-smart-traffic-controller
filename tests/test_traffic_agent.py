"""Automated tests for the AI-Based Smart Traffic Controller Agent."""

from __future__ import annotations

import unittest

from traffic_agent import (
    AgentMode,
    ComparisonRunner,
    Direction,
    IntersectionSimulator,
    QLearningTrafficAgent,
    SignalColor,
    SmartTrafficAgent,
    TrafficVisionDetector,
)
from traffic_agent.simulator import TwoIntersectionCorridor


class TestSmartTrafficAgent(unittest.TestCase):
    def test_slide6_prioritizes_east_highest_demand(self) -> None:
        sim = IntersectionSimulator(
            controller=SmartTrafficAgent(),
            initial_counts={
                Direction.NORTH: 18,
                Direction.SOUTH: 7,
                Direction.EAST: 25,
                Direction.WEST: 4,
            },
            enable_scheduled_arrivals=False,
        )
        state = sim.step(external_arrivals=[])
        self.assertEqual(state.current_green, Direction.EAST)
        self.assertEqual(state.signal_colors[Direction.EAST], SignalColor.GREEN)
        self.assertIsNotNone(sim.last_decision)
        self.assertGreaterEqual(sim.last_decision.recommended_green_duration, 15)

    def test_safety_never_two_greens_and_uses_yellow_all_red(self) -> None:
        sim = IntersectionSimulator(
            controller=SmartTrafficAgent(),
            initial_counts={
                Direction.NORTH: 2,
                Direction.SOUTH: 0,
                Direction.EAST: 12,
                Direction.WEST: 0,
            },
            enable_scheduled_arrivals=False,
        )
        observed_yellow = False
        observed_all_red = False
        for _ in range(40):
            state = sim.step(external_arrivals=[])
            greens = [d for d, c in state.signal_colors.items() if c == SignalColor.GREEN]
            self.assertLessEqual(len(greens), 1)
            if state.in_yellow:
                observed_yellow = True
            if state.in_all_red:
                observed_all_red = True
        self.assertTrue(observed_yellow)
        self.assertTrue(observed_all_red)

    def test_emergency_preemption_clears_safely(self) -> None:
        sim = IntersectionSimulator(
            controller=SmartTrafficAgent(),
            initial_counts={
                Direction.NORTH: 20,
                Direction.SOUTH: 2,
                Direction.EAST: 1,
                Direction.WEST: 1,
            },
            enable_scheduled_arrivals=False,
        )
        sim.step(external_arrivals=[])
        self.assertEqual(sim.current_green, Direction.NORTH)

        sim.spawn_emergency(Direction.WEST)
        reached_west_green = False
        for _ in range(6):
            st = sim.step(external_arrivals=[])
            if st.current_green == Direction.WEST:
                reached_west_green = True
                break
        self.assertTrue(reached_west_green)

    def test_pedestrian_phase_triggers_all_red(self) -> None:
        sim = IntersectionSimulator(
            controller=SmartTrafficAgent(),
            initial_counts={
                Direction.NORTH: 2,
                Direction.SOUTH: 0,
                Direction.EAST: 0,
                Direction.WEST: 0,
            },
            enable_scheduled_arrivals=False,
        )
        sim.step(external_arrivals=[])
        sim.request_pedestrian_crossing()
        ped_active_seen = False
        for _ in range(12):
            st = sim.step(external_arrivals=[])
            if st.pedestrian_active:
                ped_active_seen = True
                for color in st.signal_colors.values():
                    self.assertEqual(color, SignalColor.RED)
                break
        self.assertTrue(ped_active_seen)

    def test_vision_detector_counts_slide6_frame(self) -> None:
        detector = TrafficVisionDetector()
        counts = {
            Direction.NORTH: 18,
            Direction.SOUTH: 7,
            Direction.EAST: 25,
            Direction.WEST: 4,
        }
        frame_bytes = detector.render_synthetic_camera_frame(counts, emergency_directions=[Direction.WEST])
        res = detector.analyze_image_bytes(frame_bytes, mode="four_way")
        self.assertEqual(res.lane_states[Direction.NORTH].vehicle_count, 18)
        self.assertEqual(res.lane_states[Direction.SOUTH].vehicle_count, 7)
        self.assertEqual(res.lane_states[Direction.EAST].vehicle_count, 25)
        self.assertEqual(res.lane_states[Direction.WEST].vehicle_count, 4)
        self.assertTrue(res.lane_states[Direction.WEST].has_emergency)

    def test_q_learning_agent_updates_and_improves_over_fixed(self) -> None:
        res_adaptive = ComparisonRunner.run_benchmark("asymmetric_rush", ticks=180, ai_mode=AgentMode.ADAPTIVE)
        res_rl = ComparisonRunner.run_benchmark("asymmetric_rush", ticks=180, ai_mode=AgentMode.Q_LEARNING)

        self.assertGreater(res_adaptive["improvements"]["wait_time_reduction_pct"], 15.0)
        self.assertGreater(res_rl["improvements"]["wait_time_reduction_pct"], 10.0)
        self.assertLess(res_adaptive["ai"]["avg_emergency_wait_sec"], res_adaptive["fixed"]["avg_emergency_wait_sec"])

    def test_two_intersection_corridor_steps_cleanly(self) -> None:
        corridor = TwoIntersectionCorridor()
        for _ in range(15):
            snap = corridor.step()
        self.assertIn("west_junction", snap)
        self.assertIn("east_junction", snap)


if __name__ == "__main__":
    unittest.main()
