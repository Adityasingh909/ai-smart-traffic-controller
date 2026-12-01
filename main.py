"""CLI & Web Dashboard Entrypoint for the AI-Based Smart Traffic Controller Agent."""

from __future__ import annotations

import argparse
import os
from typing import Dict

from traffic_agent import (
    AgentMode,
    ComparisonRunner,
    Direction,
    IntersectionSimulator,
    SmartTrafficAgent,
    TrafficVisionDetector,
)


def run_cli_demo() -> None:
    print("=" * 72)
    print("  AI-BASED SMART TRAFFIC CONTROLLER AGENT — CLI EXHIBITION DEMO")
    print("  Team: Aditya Saxena | Aditya Singh | Aayush Chaudhary")
    print("=" * 72)

    # 1. Vision Detection on Slide 6 Scenario (N:18, S:7, E:25, W:4)
    detector = TrafficVisionDetector()
    slide6_counts: Dict[Direction, int] = {
        Direction.NORTH: 18,
        Direction.SOUTH: 7,
        Direction.EAST: 25,
        Direction.WEST: 4,
    }
    frame_bytes = detector.render_synthetic_camera_frame(slide6_counts)
    vision_result = detector.analyze_image_bytes(frame_bytes, mode="four_way")

    print(f"\n[1] Vision Pipeline Backend: {vision_result.backend}")
    for d in Direction.ordered():
        ls = vision_result.lane_states[d]
        print(f"    - {d.value:<5}: detected={ls.vehicle_count:2d} vehicles | PCU density={ls.weighted_density:5.1f}")

    # 2. AI Agent Priority Decision on Detected State
    sim = IntersectionSimulator(
        controller=SmartTrafficAgent(),
        initial_counts={d: vision_result.lane_states[d].vehicle_count for d in Direction},
        enable_scheduled_arrivals=False,
    )
    state = sim.step(external_arrivals=[])
    dec = sim.last_decision
    print("\n[2] AI Agent Decision on Slide 6 Traffic Snapshot:")
    print(f"    Action   : {dec.action} -> {dec.target_direction.value if dec.target_direction else 'NONE'}")
    print(f"    Green    : {dec.recommended_green_duration}s (bounded by min/max safety rules)")
    print(f"    Reasoning: {dec.reason}")

    # 3. Emergency Vehicle Preemption Demo
    sim.spawn_emergency(Direction.WEST)
    for _ in range(5):
        state = sim.step(external_arrivals=[])
        if sim.current_green == Direction.WEST:
            break
    print("\n[3] Emergency Vehicle Preemption Test (Ambulance on WEST):")
    print(f"    Active Green after safe clearance: {state.current_green.value if state.current_green else 'TRANSITION'}")
    print(f"    Last Agent Log: {sim.logs[0].reason if sim.logs else 'N/A'}")

    # 4. Fixed-Timer vs AI Agent Measured Simulation Comparison
    print("\n[4] Measured 180s A/B Simulation (Asymmetric Rush Hour, Identical Arrivals):")
    run_benchmark_cli("asymmetric_rush", 180)


def run_benchmark_cli(scenario: str = "asymmetric_rush", ticks: int = 180) -> None:
    for mode in (AgentMode.ADAPTIVE, AgentMode.Q_LEARNING):
        res = ComparisonRunner.run_benchmark(scenario_key=scenario, ticks=ticks, ai_mode=mode)
        f, a, imp = res["fixed"], res["ai"], res["improvements"]
        print(f"\n--- {res['scenario_label']} | {res['ai_controller']} vs Fixed Timer ({ticks}s) ---")
        print(f"  Avg Wait Time     : Fixed={f['avg_wait_sec']:>5.2f}s | AI={a['avg_wait_sec']:>5.2f}s | Reduction={imp['wait_time_reduction_pct']}%")
        print(f"  Max Queue Length  : Fixed={f['max_queue_observed']:>5d}  | AI={a['max_queue_observed']:>5d}  | Reduction={imp['max_queue_reduction_pct']}%")
        print(f"  Idle Fuel Wasted  : Fixed={f['idle_fuel_liters']:>5.3f}L | AI={a['idle_fuel_liters']:>5.3f}L | Saved={imp['fuel_saved_pct']}%")
        print(f"  CO2 Saved         : {imp['co2_saved_kg']} kg")
        print(f"  Emergency Wait    : Fixed={f['avg_emergency_wait_sec']:>5.2f}s | AI={a['avg_emergency_wait_sec']:>5.2f}s | Reduction={imp['emergency_wait_reduction_pct']}%")
        print(f"  Vehicles Passed   : Fixed={f['total_passed']:>5d}  | AI={a['total_passed']:>5d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Based Smart Traffic Controller Agent")
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal demo")
    parser.add_argument("--benchmark", action="store_true", help="Run Fixed vs AI simulation benchmarks")
    parser.add_argument("--scenario", default="asymmetric_rush", help="Benchmark scenario key")
    parser.add_argument("--ticks", type=int, default=180, help="Simulation duration in seconds")
    default_port = int(os.environ.get("PORT", "8765"))
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    parser.add_argument("--host", default=default_host, help="Web dashboard host")
    parser.add_argument("--port", type=int, default=default_port, help="Web dashboard port")
    args = parser.parse_args()

    if args.cli:
        run_cli_demo()
    elif args.benchmark:
        run_benchmark_cli(scenario=args.scenario, ticks=args.ticks)
    else:
        from traffic_agent.server import run_server

        run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
