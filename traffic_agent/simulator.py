"""Real-time 4-Way Intersection Simulator & Fixed-vs-AI A/B Comparison Runner."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from traffic_agent.agent import (
    AgentConfig,
    BaseTrafficController,
    FixedTimerController,
    QLearningTrafficAgent,
    SmartTrafficAgent,
)
from traffic_agent.models import (
    AgentMode,
    AgentStepLog,
    Direction,
    IntersectionState,
    LaneState,
    SignalColor,
    SignalDecision,
    SimulationMetrics,
    Vehicle,
    VehicleType,
)


PRESET_SCENARIOS: Dict[str, Dict[str, object]] = {
    "asymmetric_rush": {
        "label": "Asymmetric Rush Hour (East & North Heavy)",
        "arrival_probs": {
            Direction.NORTH: 0.34,
            Direction.SOUTH: 0.08,
            Direction.EAST: 0.45,
            Direction.WEST: 0.06,
        },
        "initial_counts": {Direction.NORTH: 10, Direction.SOUTH: 2, Direction.EAST: 16, Direction.WEST: 2},
    },
    "slide6_snapshot": {
        "label": "Slide 6 Scenario (N:18, S:7, E:25, W:4)",
        "arrival_probs": {
            Direction.NORTH: 0.24,
            Direction.SOUTH: 0.10,
            Direction.EAST: 0.32,
            Direction.WEST: 0.06,
        },
        "initial_counts": {Direction.NORTH: 18, Direction.SOUTH: 7, Direction.EAST: 25, Direction.WEST: 4},
    },
    "empty_vs_overloaded": {
        "label": "Poster Problem (Empty Road vs Overloaded Road)",
        "arrival_probs": {
            Direction.NORTH: 0.02,
            Direction.SOUTH: 0.02,
            Direction.EAST: 0.48,
            Direction.WEST: 0.02,
        },
        "initial_counts": {Direction.NORTH: 0, Direction.SOUTH: 0, Direction.EAST: 22, Direction.WEST: 1},
    },
    "balanced": {
        "label": "Balanced Urban Intersection",
        "arrival_probs": {
            Direction.NORTH: 0.22,
            Direction.SOUTH: 0.20,
            Direction.EAST: 0.24,
            Direction.WEST: 0.19,
        },
        "initial_counts": {Direction.NORTH: 5, Direction.SOUTH: 4, Direction.EAST: 6, Direction.WEST: 4},
    },
}


@dataclass
class ScheduledArrival:
    tick: int
    direction: Direction
    vehicle_type: VehicleType


def build_controller(mode: AgentMode, config: Optional[AgentConfig] = None) -> BaseTrafficController:
    if mode == AgentMode.FIXED_TIMER:
        return FixedTimerController(config=config)
    if mode == AgentMode.Q_LEARNING:
        return QLearningTrafficAgent(config=config)
    return SmartTrafficAgent(config=config)


class IntersectionSimulator:
    """Tick-by-tick (1 tick = 1 second) 4-way signalized intersection simulator."""

    def __init__(
        self,
        controller: Optional[BaseTrafficController] = None,
        arrival_probs: Optional[Dict[Direction, float]] = None,
        initial_counts: Optional[Dict[Direction, int]] = None,
        discharge_per_sec: int = 2,
        seed: int = 42,
        enable_scheduled_arrivals: bool = True,
    ) -> None:
        self.controller = controller or SmartTrafficAgent()
        self.cfg = self.controller.config
        self.rng = random.Random(seed)
        self.discharge_per_sec = discharge_per_sec
        self.enable_scheduled_arrivals = enable_scheduled_arrivals

        self.arrival_probs: Dict[Direction, float] = arrival_probs or {
            Direction.NORTH: 0.28,
            Direction.SOUTH: 0.10,
            Direction.EAST: 0.40,
            Direction.WEST: 0.08,
        }

        self.tick: int = 0
        self._next_vehicle_id: int = 1
        self.queues: Dict[Direction, Deque[Vehicle]] = {d: deque() for d in Direction}
        self.metrics = SimulationMetrics()

        # Signal state machine
        self.current_green: Optional[Direction] = None
        self.signal_colors: Dict[Direction, SignalColor] = {d: SignalColor.RED for d in Direction}
        self.phase_elapsed: int = 0
        self.assigned_green_duration: int = self.cfg.min_green_sec

        self.in_yellow: bool = False
        self.yellow_remaining: int = 0
        self.in_all_red: bool = False
        self.all_red_remaining: int = 0
        self.pending_next_green: Optional[Direction] = None
        self.pending_green_duration: int = self.cfg.min_green_sec
        self.pending_pedestrian_after_clearance: bool = False

        self.pedestrian_waiting: bool = False
        self.pedestrian_active: bool = False
        self.pedestrian_remaining: int = 0

        self.green_wave_bonus: Dict[Direction, float] = {d: 0.0 for d in Direction}
        self.last_decision: Optional[SignalDecision] = None
        self.logs: Deque[AgentStepLog] = deque(maxlen=60)
        self.history: Deque[Dict[str, object]] = deque(maxlen=120)

        if initial_counts:
            self.inject_counts(initial_counts)

    def inject_counts(
        self,
        counts: Dict[Direction, int],
        emergency_directions: Optional[List[Direction]] = None,
    ) -> None:
        """Seed specific vehicle counts into each lane (e.g., from vision detection or Slide 6)."""
        emg_set = set(emergency_directions or [])
        for d in Direction:
            count = max(0, int(counts.get(d, 0)))
            for i in range(count):
                if i == 0 and d in emg_set:
                    vtype = VehicleType.EMERGENCY
                else:
                    vtype = self._sample_regular_type()
                self._enqueue_vehicle(d, vtype)
        self._update_queue_stats()

    def set_exact_counts(
        self,
        counts: Dict[Direction, int],
        emergency_directions: Optional[List[Direction]] = None,
    ) -> None:
        """Reset lane queues to exact specified counts while preserving signal hardware state."""
        for d in Direction:
            self.queues[d].clear()
        self.inject_counts(counts, emergency_directions=emergency_directions)

    def spawn_emergency(self, direction: Direction) -> Vehicle:
        """Inject an emergency vehicle (ambulance/fire truck) into the specified lane."""
        v = self._enqueue_vehicle(direction, VehicleType.EMERGENCY)
        self._log(
            "PERCEPTION",
            "EMERGENCY_DETECTED",
            direction.value,
            {d.value: float(len(self.queues[d])) for d in Direction},
            f"Emergency vehicle #{v.id} entered {direction.value} approach!",
        )
        return v

    def request_pedestrian_crossing(self) -> None:
        """Simulate a pedestrian pressing the crosswalk button."""
        if not self.pedestrian_active:
            self.pedestrian_waiting = True
            self._log(
                "PERCEPTION",
                "PEDESTRIAN_REQUEST",
                self.current_green.value if self.current_green else None,
                {},
                "Pedestrian crosswalk request registered.",
            )

    def _sample_regular_type(self) -> VehicleType:
        r = self.rng.random()
        if r < 0.14:
            return VehicleType.MOTORCYCLE
        if r < 0.84:
            return VehicleType.CAR
        if r < 0.93:
            return VehicleType.BUS
        return VehicleType.TRUCK

    def _enqueue_vehicle(self, direction: Direction, vtype: VehicleType) -> Vehicle:
        v = Vehicle(
            id=self._next_vehicle_id,
            direction=direction,
            vehicle_type=vtype,
            arrival_tick=self.tick,
        )
        self._next_vehicle_id += 1
        self.queues[direction].append(v)
        self.metrics.total_arrived += 1
        if vtype == VehicleType.EMERGENCY:
            self.metrics.emergency_arrived += 1
        return v

    def _update_queue_stats(self) -> None:
        total_q = sum(len(q) for q in self.queues.values())
        self.metrics.current_total_queue = total_q
        if total_q > self.metrics.max_queue_observed:
            self.metrics.max_queue_observed = total_q

    def _log(
        self,
        stage: str,
        action: str,
        active_direction: Optional[str],
        scores: Dict[str, float],
        reason: str,
    ) -> None:
        self.logs.appendleft(
            AgentStepLog(
                tick=self.tick,
                stage=stage,
                action=action,
                active_direction=active_direction,
                scores=scores,
                reason=reason,
            )
        )

    def build_state(self) -> IntersectionState:
        lanes: Dict[Direction, LaneState] = {}
        for d in Direction:
            q = self.queues[d]
            if not q:
                lanes[d] = LaneState(direction=d)
                continue
            weighted = 0.0
            max_wait = 0
            sum_wait = 0
            emg_count = 0
            breakdown: Dict[str, int] = {}
            for v in q:
                weighted += v.vehicle_type.pcu_weight
                if v.wait_ticks > max_wait:
                    max_wait = v.wait_ticks
                sum_wait += v.wait_ticks
                if v.vehicle_type == VehicleType.EMERGENCY:
                    emg_count += 1
                k = v.vehicle_type.value
                breakdown[k] = breakdown.get(k, 0) + 1

            lanes[d] = LaneState(
                direction=d,
                vehicle_count=len(q),
                weighted_density=round(weighted, 2),
                max_wait_ticks=max_wait,
                avg_wait_ticks=round(sum_wait / len(q), 2),
                has_emergency=emg_count > 0,
                emergency_count=emg_count,
                type_breakdown=breakdown,
            )

        return IntersectionState(
            tick=self.tick,
            lanes=lanes,
            current_green=self.current_green,
            signal_colors=dict(self.signal_colors),
            phase_elapsed=self.phase_elapsed,
            assigned_green_duration=self.assigned_green_duration,
            in_yellow=self.in_yellow,
            in_all_red=self.in_all_red,
            pending_next_green=self.pending_next_green,
            pedestrian_waiting=self.pedestrian_waiting,
            pedestrian_active=self.pedestrian_active,
            pedestrian_remaining=self.pedestrian_remaining,
            green_wave_bonus=dict(self.green_wave_bonus),
        )

    def _start_transition(
        self,
        next_green: Optional[Direction],
        next_duration: int,
        pedestrian_after: bool = False,
    ) -> None:
        if self.current_green is not None and self.signal_colors[self.current_green] == SignalColor.GREEN:
            self.signal_colors[self.current_green] = SignalColor.YELLOW
            self.in_yellow = True
            self.yellow_remaining = self.cfg.yellow_sec
            self.pending_next_green = next_green
            self.pending_green_duration = next_duration
            self.pending_pedestrian_after_clearance = pedestrian_after
            self.metrics.phase_switches += 1
        else:
            # Intersection was already all-red
            self._activate_target(next_green, next_duration, pedestrian_after)

    def _activate_target(
        self,
        next_green: Optional[Direction],
        next_duration: int,
        pedestrian_after: bool,
    ) -> None:
        for d in Direction:
            self.signal_colors[d] = SignalColor.RED
        self.current_green = None
        self.phase_elapsed = 0

        if pedestrian_after:
            self.pedestrian_active = True
            self.pedestrian_waiting = False
            self.pedestrian_remaining = self.cfg.pedestrian_sec
            return

        if next_green is not None:
            self.current_green = next_green
            self.signal_colors[next_green] = SignalColor.GREEN
            self.assigned_green_duration = next_duration
            self.phase_elapsed = 0

    def _advance_signal_transitions(self) -> None:
        if self.in_yellow:
            self.yellow_remaining -= 1
            if self.yellow_remaining <= 0:
                self.in_yellow = False
                for d in Direction:
                    self.signal_colors[d] = SignalColor.RED
                self.current_green = None
                self.in_all_red = True
                self.all_red_remaining = self.cfg.all_red_sec
            return

        if self.in_all_red:
            self.all_red_remaining -= 1
            if self.all_red_remaining <= 0:
                self.in_all_red = False
                nxt = self.pending_next_green
                dur = self.pending_green_duration
                ped = self.pending_pedestrian_after_clearance
                self.pending_next_green = None
                self.pending_pedestrian_after_clearance = False
                self._activate_target(nxt, dur, ped)
            return

        if self.pedestrian_active:
            self.pedestrian_remaining -= 1
            if self.pedestrian_remaining <= 0:
                self.pedestrian_active = False

    def _assert_safety_invariant(self) -> None:
        greens = [d for d, c in self.signal_colors.items() if c == SignalColor.GREEN]
        yellows = [d for d, c in self.signal_colors.items() if c == SignalColor.YELLOW]
        if len(greens) > 1 or len(yellows) > 1 or (greens and yellows):
            raise RuntimeError(f"Signal safety violation: {self.signal_colors}")
        if self.pedestrian_active and (greens or yellows):
            raise RuntimeError("Safety violation: pedestrian phase active alongside non-RED vehicle signal")

    def step(self, external_arrivals: Optional[List[Tuple[Direction, VehicleType]]] = None) -> IntersectionState:
        """Advance the simulation by 1 tick (1 second)."""
        self.tick += 1

        # 1. Generate or inject vehicle arrivals
        if external_arrivals is not None:
            for d, vtype in external_arrivals:
                self._enqueue_vehicle(d, vtype)
        elif self.enable_scheduled_arrivals:
            for d in Direction:
                if self.rng.random() < self.arrival_probs.get(d, 0.15):
                    self._enqueue_vehicle(d, self._sample_regular_type())

        # 2. Advance hardware transition timers (yellow / all-red / pedestrian)
        self._advance_signal_transitions()

        # 3. Ask AI Agent (or Fixed Baseline) for signal decision
        state = self.build_state()
        decision = self.controller.decide(state)
        self.last_decision = decision

        if not (self.in_yellow or self.in_all_red or self.pedestrian_active):
            if decision.action == "PEDESTRIAN_PHASE":
                self._log(
                    "DECISION",
                    decision.action,
                    self.current_green.value if self.current_green else None,
                    {d.value: v for d, v in decision.priority_scores.items()},
                    decision.reason,
                )
                self._start_transition(None, self.cfg.min_green_sec, pedestrian_after=True)
            elif decision.action in ("SWITCH", "EMERGENCY_PREEMPT"):
                if decision.target_direction != self.current_green:
                    self._log(
                        "DECISION",
                        decision.action,
                        decision.target_direction.value if decision.target_direction else None,
                        {d.value: v for d, v in decision.priority_scores.items()},
                        decision.reason,
                    )
                    self._start_transition(
                        decision.target_direction,
                        decision.recommended_green_duration,
                        pedestrian_after=False,
                    )
            elif decision.action == "HOLD" and self.tick % 5 == 0:
                self._log(
                    "MONITOR",
                    "HOLD",
                    self.current_green.value if self.current_green else None,
                    {d.value: v for d, v in decision.priority_scores.items()},
                    decision.reason,
                )

        self._assert_safety_invariant()

        # 4. Discharge vehicles on active GREEN lane (vehicles in queue wait 1s if not discharged)
        if self.current_green is not None and self.signal_colors[self.current_green] == SignalColor.GREEN:
            self.phase_elapsed += 1
            active_q = self.queues[self.current_green]
            passed_now = 0
            while active_q and passed_now < self.discharge_per_sec:
                v = active_q.popleft()
                v.crossed = True
                self.metrics.total_passed += 1
                if v.vehicle_type == VehicleType.EMERGENCY:
                    self.metrics.emergency_passed += 1
                passed_now += 1

        # 5. Accumulate wait time and idling fuel for all remaining queued vehicles
        for d in Direction:
            for v in self.queues[d]:
                v.wait_ticks += 1
                self.metrics.total_wait_ticks += 1
                self.metrics.idle_fuel_ml += v.vehicle_type.idle_fuel_ml_per_sec
                if v.vehicle_type == VehicleType.EMERGENCY:
                    self.metrics.emergency_wait_ticks += 1

        # Decay green-wave bonuses slightly each tick
        for d in Direction:
            if self.green_wave_bonus[d] > 0:
                self.green_wave_bonus[d] = max(0.0, self.green_wave_bonus[d] - 0.5)

        self._update_queue_stats()
        final_state = self.build_state()

        self.history.append(
            {
                "tick": self.tick,
                "total_queue": self.metrics.current_total_queue,
                "avg_wait_sec": round(self.metrics.avg_wait_ticks, 2),
                "total_passed": self.metrics.total_passed,
                "idle_fuel_l": round(self.metrics.idle_fuel_ml / 1000.0, 3),
                "active_green": self.current_green.value if self.current_green else "ALL_RED",
            }
        )
        return final_state

    def snapshot(self) -> Dict[str, object]:
        state = self.build_state()
        extra: Dict[str, object] = {}
        if isinstance(self.controller, QLearningTrafficAgent):
            extra["rl_stats"] = self.controller.stats()
        return {
            "controller_name": self.controller.name,
            "state": state.to_dict(),
            "metrics": self.metrics.to_dict(),
            "last_decision": self.last_decision.to_dict() if self.last_decision else None,
            "logs": [entry.to_dict() for entry in list(self.logs)[:20]],
            "history": list(self.history)[-60:],
            **extra,
        }


class ComparisonRunner:
    """Runs Fixed-Timer vs AI Agent on identical deterministic traffic streams."""

    @staticmethod
    def generate_stream(
        ticks: int,
        arrival_probs: Dict[Direction, float],
        seed: int = 123,
        emergency_ticks: Optional[List[Tuple[int, Direction]]] = None,
    ) -> Dict[int, List[Tuple[Direction, VehicleType]]]:
        rng = random.Random(seed)
        stream: Dict[int, List[Tuple[Direction, VehicleType]]] = {t: [] for t in range(1, ticks + 1)}

        def sample_type() -> VehicleType:
            r = rng.random()
            if r < 0.14:
                return VehicleType.MOTORCYCLE
            if r < 0.84:
                return VehicleType.CAR
            if r < 0.93:
                return VehicleType.BUS
            return VehicleType.TRUCK

        for t in range(1, ticks + 1):
            for d in Direction:
                if rng.random() < arrival_probs.get(d, 0.15):
                    stream[t].append((d, sample_type()))

        for etick, edir in emergency_ticks or []:
            if 1 <= etick <= ticks:
                stream[etick].append((edir, VehicleType.EMERGENCY))
        return stream

    @classmethod
    def run_benchmark(
        cls,
        scenario_key: str = "asymmetric_rush",
        ticks: int = 180,
        ai_mode: AgentMode = AgentMode.ADAPTIVE,
        seed: int = 123,
        include_emergency: bool = True,
    ) -> Dict[str, object]:
        preset = PRESET_SCENARIOS.get(scenario_key, PRESET_SCENARIOS["asymmetric_rush"])
        arrival_probs = preset["arrival_probs"]  # type: ignore[assignment]
        initial_counts = preset["initial_counts"]  # type: ignore[assignment]

        emergencies = [(35, Direction.NORTH), (105, Direction.WEST)] if include_emergency else []
        stream = cls.generate_stream(ticks, arrival_probs, seed=seed, emergency_ticks=emergencies)

        fixed_sim = IntersectionSimulator(
            controller=FixedTimerController(),
            initial_counts=initial_counts,
            seed=seed,
            enable_scheduled_arrivals=False,
        )
        ai_sim = IntersectionSimulator(
            controller=build_controller(ai_mode),
            initial_counts=initial_counts,
            seed=seed,
            enable_scheduled_arrivals=False,
        )

        # Ensure identical initial vehicle types by copying initial queues from fixed_sim to ai_sim
        ai_sim.queues = {d: deque(Vehicle(v.id, v.direction, v.vehicle_type, v.arrival_tick) for v in fixed_sim.queues[d]) for d in Direction}
        ai_sim.metrics.total_arrived = fixed_sim.metrics.total_arrived
        ai_sim.metrics.emergency_arrived = fixed_sim.metrics.emergency_arrived
        ai_sim._next_vehicle_id = fixed_sim._next_vehicle_id
        ai_sim._update_queue_stats()

        timeline = []
        for t in range(1, ticks + 1):
            arrivals = stream[t]
            fixed_sim.step(external_arrivals=arrivals)
            ai_sim.step(external_arrivals=arrivals)
            if t % 5 == 0 or t == ticks:
                timeline.append(
                    {
                        "tick": t,
                        "fixed_queue": fixed_sim.metrics.current_total_queue,
                        "ai_queue": ai_sim.metrics.current_total_queue,
                        "fixed_avg_wait": round(fixed_sim.metrics.avg_wait_ticks, 2),
                        "ai_avg_wait": round(ai_sim.metrics.avg_wait_ticks, 2),
                    }
                )

        f_m = fixed_sim.metrics.to_dict()
        a_m = ai_sim.metrics.to_dict()

        def pct_reduction(base_val: float, new_val: float) -> float:
            if base_val <= 0:
                return 0.0
            return round(((base_val - new_val) / base_val) * 100.0, 1)

        return {
            "scenario": scenario_key,
            "scenario_label": preset["label"],
            "ticks": ticks,
            "ai_controller": ai_sim.controller.name,
            "fixed": f_m,
            "ai": a_m,
            "improvements": {
                "wait_time_reduction_pct": pct_reduction(f_m["avg_wait_sec"], a_m["avg_wait_sec"]),  # type: ignore[arg-type]
                "max_queue_reduction_pct": pct_reduction(f_m["max_queue_observed"], a_m["max_queue_observed"]),  # type: ignore[arg-type]
                "fuel_saved_pct": pct_reduction(f_m["idle_fuel_liters"], a_m["idle_fuel_liters"]),  # type: ignore[arg-type]
                "co2_saved_kg": round(float(f_m["co2_kg"]) - float(a_m["co2_kg"]), 3),  # type: ignore[arg-type]
                "emergency_wait_reduction_pct": pct_reduction(
                    f_m["avg_emergency_wait_sec"], a_m["avg_emergency_wait_sec"]  # type: ignore[arg-type]
                ),
            },
            "timeline": timeline,
        }


class TwoIntersectionCorridor:
    """Demonstrates multi-intersection Green Wave coordination (Intersection A -> B)."""

    def __init__(self, seed: int = 99) -> None:
        self.west_junction = IntersectionSimulator(
            controller=SmartTrafficAgent(),
            arrival_probs={
                Direction.NORTH: 0.14,
                Direction.SOUTH: 0.12,
                Direction.EAST: 0.42,
                Direction.WEST: 0.10,
            },
            initial_counts={Direction.NORTH: 4, Direction.SOUTH: 3, Direction.EAST: 14, Direction.WEST: 2},
            seed=seed,
        )
        self.east_junction = IntersectionSimulator(
            controller=SmartTrafficAgent(),
            arrival_probs={
                Direction.NORTH: 0.18,
                Direction.SOUTH: 0.16,
                Direction.EAST: 0.14,
                Direction.WEST: 0.12,
            },
            initial_counts={Direction.NORTH: 6, Direction.SOUTH: 5, Direction.EAST: 4, Direction.WEST: 3},
            seed=seed + 1,
        )
        self.platoon_in_transit: Deque[int] = deque()

    def step(self) -> Dict[str, object]:
        prev_east_passed = self.west_junction.metrics.total_passed
        self.west_junction.step()
        # If west junction released Eastbound vehicles, schedule platoon arrival at east junction in 4s
        if self.west_junction.current_green == Direction.EAST:
            released = self.west_junction.metrics.total_passed - prev_east_passed
            if released > 0:
                self.platoon_in_transit.append(self.west_junction.tick + 4)
                self.east_junction.green_wave_bonus[Direction.WEST] = min(
                    12.0, self.east_junction.green_wave_bonus[Direction.WEST] + 3.5
                )

        # Deliver arriving platoon to east_junction's WEST approach
        arrivals: List[Tuple[Direction, VehicleType]] = []
        while self.platoon_in_transit and self.platoon_in_transit[0] <= self.east_junction.tick + 1:
            self.platoon_in_transit.popleft()
            arrivals.append((Direction.WEST, VehicleType.CAR))

        if arrivals:
            for d, vt in arrivals:
                self.east_junction._enqueue_vehicle(d, vt)
        self.east_junction.step()

        return {
            "west_junction": self.west_junction.snapshot(),
            "east_junction": self.east_junction.snapshot(),
            "platoon_in_transit": len(self.platoon_in_transit),
        }
