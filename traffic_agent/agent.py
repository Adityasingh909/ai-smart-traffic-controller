"""Intelligent Traffic Signal Control Agents and Fixed-Timer Baseline.

Implements:
1. SmartTrafficAgent: Multi-factor adaptive utility agent with starvation
   prevention, early green cutoff on empty lanes, dynamic green duration,
   emergency preemption, pedestrian safety phases, and green-wave bonuses.
2. QLearningTrafficAgent: Online tabular Q-Learning reinforcement learning
   agent that learns phase hold/switch policies while enforcing hard safety
   interlocks.
3. FixedTimerController: Traditional round-robin fixed-schedule baseline.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from traffic_agent.models import (
    Direction,
    IntersectionState,
    LaneState,
    SignalDecision,
)


@dataclass
class AgentConfig:
    min_green_sec: int = 5
    max_green_sec: int = 24
    fixed_green_sec: int = 15
    yellow_sec: int = 2
    all_red_sec: int = 1
    pedestrian_sec: int = 5
    w_density: float = 2.0
    w_wait: float = 0.55
    w_green_wave: float = 1.5
    switch_hysteresis: float = 4.0
    starvation_threshold_sec: int = 35
    learning_rate: float = 0.18
    discount_factor: float = 0.90
    epsilon: float = 0.08


class BaseTrafficController:
    """Common interface and safety helpers for traffic signal controllers."""

    name: str = "BaseController"

    def __init__(self, config: Optional[AgentConfig] = None) -> None:
        self.config = config or AgentConfig()

    def decide(self, state: IntersectionState) -> SignalDecision:
        raise NotImplementedError

    def compute_dynamic_green(self, lane: LaneState) -> int:
        """Compute demand-responsive green duration clamped to [min_green, max_green]."""
        if lane.vehicle_count <= 0:
            return self.config.min_green_sec
        estimated = self.config.min_green_sec + math.ceil(lane.weighted_density * 0.72)
        return max(self.config.min_green_sec, min(self.config.max_green_sec, estimated))

    def _zero_scores(self) -> Dict[Direction, float]:
        return {d: 0.0 for d in Direction}


class FixedTimerController(BaseTrafficController):
    """Traditional fixed-time round-robin signal controller (baseline)."""

    name = "Fixed-Timer Baseline"

    def decide(self, state: IntersectionState) -> SignalDecision:
        order = Direction.ordered()
        scores = {d: float(state.lanes[d].vehicle_count) for d in Direction}

        if state.in_yellow or state.in_all_red:
            return SignalDecision(
                action="TRANSITION",
                target_direction=state.pending_next_green,
                recommended_green_duration=self.config.fixed_green_sec,
                priority_scores=scores,
                reason="Completing fixed yellow/all-red safety transition interval.",
            )

        if state.pedestrian_active:
            return SignalDecision(
                action="PEDESTRIAN_PHASE",
                target_direction=None,
                recommended_green_duration=self.config.pedestrian_sec,
                priority_scores=scores,
                reason="Pedestrian crossing phase active.",
            )

        if state.current_green is None:
            first = order[0]
            return SignalDecision(
                action="SWITCH",
                target_direction=first,
                recommended_green_duration=self.config.fixed_green_sec,
                priority_scores=scores,
                reason=f"Initial fixed-cycle start on {first.value} for {self.config.fixed_green_sec}s.",
            )

        if state.phase_elapsed >= self.config.fixed_green_sec:
            if state.pedestrian_waiting:
                return SignalDecision(
                    action="PEDESTRIAN_PHASE",
                    target_direction=None,
                    recommended_green_duration=self.config.pedestrian_sec,
                    priority_scores=scores,
                    reason="Fixed phase complete; serving waiting pedestrian crossing.",
                )
            idx = order.index(state.current_green)
            nxt = order[(idx + 1) % len(order)]
            return SignalDecision(
                action="SWITCH",
                target_direction=nxt,
                recommended_green_duration=self.config.fixed_green_sec,
                priority_scores=scores,
                reason=(
                    f"Fixed {self.config.fixed_green_sec}s timer expired on {state.current_green.value}; "
                    f"rotating blindly to {nxt.value}."
                ),
            )

        remaining = self.config.fixed_green_sec - state.phase_elapsed
        return SignalDecision(
            action="HOLD",
            target_direction=state.current_green,
            recommended_green_duration=self.config.fixed_green_sec,
            priority_scores=scores,
            reason=(
                f"Holding fixed schedule on {state.current_green.value} "
                f"({remaining}s remaining regardless of lane density)."
            ),
        )


class SmartTrafficAgent(BaseTrafficController):
    """Adaptive AI Traffic Controller Agent.

    Combines real-time PCU density analysis, wait-time aging (anti-starvation),
    early empty-lane cutoff, emergency vehicle preemption, pedestrian safety,
    and arterial green-wave coordination.
    """

    name = "Adaptive AI Agent"

    def compute_priority_scores(self, state: IntersectionState) -> Dict[Direction, float]:
        scores: Dict[Direction, float] = {}
        for d, lane in state.lanes.items():
            score = (
                lane.weighted_density * self.config.w_density
                + lane.max_wait_ticks * self.config.w_wait
                + lane.avg_wait_ticks * 0.25
                + state.green_wave_bonus.get(d, 0.0) * self.config.w_green_wave
            )
            # Anti-starvation escalation if a lane has waited past threshold
            if lane.vehicle_count > 0 and lane.max_wait_ticks >= self.config.starvation_threshold_sec:
                score += (lane.max_wait_ticks - self.config.starvation_threshold_sec) * 1.6
            if lane.has_emergency:
                score += 1000.0 * max(1, lane.emergency_count)
            scores[d] = round(score, 2)
        return scores

    def _best_direction(
        self,
        scores: Dict[Direction, float],
        exclude: Optional[Direction] = None,
    ) -> Direction:
        candidates = [d for d in Direction.ordered() if d != exclude]
        return max(candidates, key=lambda d: scores[d])

    def decide(self, state: IntersectionState) -> SignalDecision:
        scores = self.compute_priority_scores(state)

        # 1. Safety interlock: finish active yellow / all-red transition
        if state.in_yellow or state.in_all_red:
            return SignalDecision(
                action="TRANSITION",
                target_direction=state.pending_next_green,
                recommended_green_duration=(
                    self.compute_dynamic_green(state.lanes[state.pending_next_green])
                    if state.pending_next_green
                    else self.config.min_green_sec
                ),
                priority_scores=scores,
                reason="Safety transition (yellow/all-red clearance) in progress.",
            )

        # 2. Pedestrian crossing phase active
        if state.pedestrian_active:
            return SignalDecision(
                action="PEDESTRIAN_PHASE",
                target_direction=None,
                recommended_green_duration=self.config.pedestrian_sec,
                priority_scores=scores,
                reason=f"All-red pedestrian crossing active ({state.pedestrian_remaining}s left).",
            )

        # 3. Initial decision when intersection starts
        if state.current_green is None:
            best = self._best_direction(scores)
            green_dur = self.compute_dynamic_green(state.lanes[best])
            return SignalDecision(
                action="SWITCH",
                target_direction=best,
                recommended_green_duration=green_dur,
                priority_scores=scores,
                reason=(
                    f"Initial AI selection: {best.value} leads with {state.lanes[best].vehicle_count} "
                    f"vehicles (score {scores[best]:.1f}); allocated {green_dur}s green."
                ),
            )

        cur = state.current_green
        cur_lane = state.lanes[cur]
        best_other = self._best_direction(scores, exclude=cur)
        best_other_lane = state.lanes[best_other]

        # 4. Emergency vehicle preemption (highest safety-compliant priority)
        emergency_lanes = [d for d in Direction.ordered() if state.lanes[d].has_emergency]
        if emergency_lanes:
            # Prefer keeping current if it also has an emergency vehicle
            if cur in emergency_lanes:
                return SignalDecision(
                    action="HOLD",
                    target_direction=cur,
                    recommended_green_duration=self.config.max_green_sec,
                    priority_scores=scores,
                    reason=(
                        f"Emergency corridor active on {cur.value} "
                        f"({cur_lane.emergency_count} emergency vehicle(s) clearing)."
                    ),
                )
            emg_target = max(emergency_lanes, key=lambda d: scores[d])
            return SignalDecision(
                action="EMERGENCY_PREEMPT",
                target_direction=emg_target,
                recommended_green_duration=max(
                    self.config.min_green_sec + 4,
                    self.compute_dynamic_green(state.lanes[emg_target]),
                ),
                priority_scores=scores,
                reason=(
                    f"EMERGENCY PREEMPTION: Ambulance/emergency vehicle detected on {emg_target.value}! "
                    f"Safely clearing {cur.value} via yellow/all-red to open green corridor."
                ),
            )

        # 5. Respect minimum green duration for driver safety & reaction time
        if state.phase_elapsed < self.config.min_green_sec:
            return SignalDecision(
                action="HOLD",
                target_direction=cur,
                recommended_green_duration=state.assigned_green_duration,
                priority_scores=scores,
                reason=(
                    f"Maintaining {cur.value} green ({state.phase_elapsed}/{self.config.min_green_sec}s "
                    f"minimum safety window)."
                ),
            )

        # 6. Early empty-lane cutoff: don't make crowded roads wait for an empty approach!
        total_waiting_other = sum(
            ls.vehicle_count for d, ls in state.lanes.items() if d != cur
        )
        if cur_lane.vehicle_count == 0 and (total_waiting_other > 0 or state.pedestrian_waiting):
            if state.pedestrian_waiting:
                return SignalDecision(
                    action="PEDESTRIAN_PHASE",
                    target_direction=None,
                    recommended_green_duration=self.config.pedestrian_sec,
                    priority_scores=scores,
                    reason=(
                        f"{cur.value} lane is empty; cutting phase early to serve waiting pedestrians."
                    ),
                )
            dur = self.compute_dynamic_green(best_other_lane)
            return SignalDecision(
                action="SWITCH",
                target_direction=best_other,
                recommended_green_duration=dur,
                priority_scores=scores,
                reason=(
                    f"Early cutoff: {cur.value} cleared (0 vehicles); switching to highest-demand "
                    f"{best_other.value} ({best_other_lane.vehicle_count} vehicles, score {scores[best_other]:.1f}) "
                    f"for {dur}s."
                ),
            )

        # 7. Check if pedestrian waiting and current assigned phase completed or max green reached
        if state.pedestrian_waiting and state.phase_elapsed >= min(
            state.assigned_green_duration, self.config.min_green_sec + 5
        ):
            return SignalDecision(
                action="PEDESTRIAN_PHASE",
                target_direction=None,
                recommended_green_duration=self.config.pedestrian_sec,
                priority_scores=scores,
                reason=(
                    f"Serving pedestrian crosswalk request safely after {cur.value} "
                    f"ran {state.phase_elapsed}s."
                ),
            )

        # 8. Max green cap or assigned dynamic green exhausted
        if state.phase_elapsed >= self.config.max_green_sec or (
            state.phase_elapsed >= state.assigned_green_duration and total_waiting_other > 0
        ):
            if best_other_lane.vehicle_count > 0:
                dur = self.compute_dynamic_green(best_other_lane)
                return SignalDecision(
                    action="SWITCH",
                    target_direction=best_other,
                    recommended_green_duration=dur,
                    priority_scores=scores,
                    reason=(
                        f"{cur.value} reached {state.phase_elapsed}s green allocation; "
                        f"prioritizing {best_other.value} ({best_other_lane.vehicle_count} vehicles, "
                        f"max wait {best_other_lane.max_wait_ticks}s) for {dur}s."
                    ),
                )

        # 9. Dynamic overtake: another approach is significantly more congested/starved
        if (
            best_other_lane.vehicle_count > 0
            and scores[best_other] > scores[cur] + self.config.switch_hysteresis
            and (
                best_other_lane.max_wait_ticks >= self.config.starvation_threshold_sec
                or scores[best_other] > scores[cur] * 1.65
            )
        ):
            dur = self.compute_dynamic_green(best_other_lane)
            return SignalDecision(
                action="SWITCH",
                target_direction=best_other,
                recommended_green_duration=dur,
                priority_scores=scores,
                reason=(
                    f"Demand shift: {best_other.value} priority ({scores[best_other]:.1f}) strongly "
                    f"exceeds {cur.value} ({scores[cur]:.1f}); switching for {dur}s."
                ),
            )

        # 10. Otherwise keep serving active lane
        return SignalDecision(
            action="HOLD",
            target_direction=cur,
            recommended_green_duration=state.assigned_green_duration,
            priority_scores=scores,
            reason=(
                f"Holding {cur.value} green ({cur_lane.vehicle_count} vehicles, "
                f"score {scores[cur]:.1f} vs next {best_other.value} {scores[best_other]:.1f})."
            ),
        )


class QLearningTrafficAgent(SmartTrafficAgent):
    """Online Tabular Q-Learning Traffic Control Agent.

    State space: (cur_density_bucket, max_other_density_bucket, max_other_wait_bucket, elapsed_bucket)
    Actions: 0 = HOLD current phase, 1 = SWITCH to highest-priority other lane
    Hard safety constraints (min/max green, emergency preemption, yellow/all-red,
    and pedestrian phase) remain strictly enforced.
    """

    name = "Q-Learning RL Agent"

    def __init__(self, config: Optional[AgentConfig] = None, seed: int = 7) -> None:
        super().__init__(config=config)
        self.rng = random.Random(seed)
        self.q_table: Dict[Tuple[int, int, int, int], List[float]] = {}
        self.last_state_key: Optional[Tuple[int, int, int, int]] = None
        self.last_action: Optional[int] = None
        self.updates_count: int = 0
        self.cumulative_reward: float = 0.0

    @staticmethod
    def _bucket_density(count: int) -> int:
        if count == 0:
            return 0
        if count <= 4:
            return 1
        if count <= 10:
            return 2
        if count <= 18:
            return 3
        return 4

    @staticmethod
    def _bucket_wait(wait_sec: int) -> int:
        if wait_sec < 8:
            return 0
        if wait_sec < 20:
            return 1
        if wait_sec < 35:
            return 2
        return 3

    def _encode_state(self, state: IntersectionState) -> Tuple[int, int, int, int]:
        cur = state.current_green or Direction.NORTH
        cur_count = state.lanes[cur].vehicle_count
        others = [ls for d, ls in state.lanes.items() if d != cur]
        max_other_count = max(ls.vehicle_count for ls in others)
        max_other_wait = max(ls.max_wait_ticks for ls in others)
        elapsed_bucket = min(3, state.phase_elapsed // 6)
        return (
            self._bucket_density(cur_count),
            self._bucket_density(max_other_count),
            self._bucket_wait(max_other_wait),
            elapsed_bucket,
        )

    def _get_q(self, key: Tuple[int, int, int, int]) -> List[float]:
        if key not in self.q_table:
            # Mild prior encouraging HOLD when current lane has cars, SWITCH when empty
            cur_b, other_b, wait_b, _ = key
            hold_prior = 1.5 * cur_b - 0.5 * other_b
            switch_prior = 1.2 * other_b + 0.8 * wait_b - 1.0 * cur_b
            self.q_table[key] = [hold_prior, switch_prior]
        return self.q_table[key]

    def _compute_reward(self, state: IntersectionState, switched: bool) -> float:
        total_queue = sum(ls.weighted_density for ls in state.lanes.values())
        total_wait = sum(ls.max_wait_ticks for ls in state.lanes.values())
        switch_cost = 2.0 if switched else 0.0
        return -0.6 * total_queue - 0.12 * total_wait - switch_cost

    def learn_step(self, state: IntersectionState) -> None:
        if self.last_state_key is None or self.last_action is None:
            return
        cur_key = self._encode_state(state)
        reward = self._compute_reward(state, switched=(self.last_action == 1))
        self.cumulative_reward += reward

        q_prev = self._get_q(self.last_state_key)
        q_next = self._get_q(cur_key)
        alpha = self.config.learning_rate
        gamma = self.config.discount_factor
        td_target = reward + gamma * max(q_next)
        q_prev[self.last_action] += alpha * (td_target - q_prev[self.last_action])
        self.updates_count += 1

    def decide(self, state: IntersectionState) -> SignalDecision:
        # Update Q-table from previous transition when in an active green state
        if state.current_green is not None and not (state.in_yellow or state.in_all_red or state.pedestrian_active):
            self.learn_step(state)

        # Enforce hard safety, emergency, pedestrian, min/max green, and empty-lane rules first
        base_decision = super().decide(state)
        if base_decision.action in ("TRANSITION", "PEDESTRIAN_PHASE", "EMERGENCY_PREEMPT"):
            self.last_state_key = None
            self.last_action = None
            return base_decision

        if state.current_green is None or state.phase_elapsed < self.config.min_green_sec:
            return base_decision

        cur = state.current_green
        if state.lanes[cur].vehicle_count == 0 or state.phase_elapsed >= self.config.max_green_sec:
            return base_decision

        # RL policy chooses between HOLD (0) and SWITCH (1)
        scores = self.compute_priority_scores(state)
        best_other = self._best_direction(scores, exclude=cur)
        if state.lanes[best_other].vehicle_count == 0:
            self.last_state_key = self._encode_state(state)
            self.last_action = 0
            return base_decision

        s_key = self._encode_state(state)
        q_vals = self._get_q(s_key)

        if self.rng.random() < self.config.epsilon:
            action = self.rng.choice([0, 1])
            policy_tag = "explore"
        else:
            action = 0 if q_vals[0] >= q_vals[1] else 1
            policy_tag = "exploit"

        self.last_state_key = s_key
        self.last_action = action

        if action == 1:
            dur = self.compute_dynamic_green(state.lanes[best_other])
            return SignalDecision(
                action="SWITCH",
                target_direction=best_other,
                recommended_green_duration=dur,
                priority_scores=scores,
                reason=(
                    f"Q-Learning ({policy_tag}) chose SWITCH to {best_other.value} "
                    f"[Q(HOLD)={q_vals[0]:.2f}, Q(SWITCH)={q_vals[1]:.2f}, updates={self.updates_count}]."
                ),
            )

        return SignalDecision(
            action="HOLD",
            target_direction=cur,
            recommended_green_duration=state.assigned_green_duration,
            priority_scores=scores,
            reason=(
                f"Q-Learning ({policy_tag}) chose HOLD on {cur.value} "
                f"[Q(HOLD)={q_vals[0]:.2f}, Q(SWITCH)={q_vals[1]:.2f}, updates={self.updates_count}]."
            ),
        )

    def stats(self) -> Dict[str, object]:
        return {
            "states_visited": len(self.q_table),
            "updates_count": self.updates_count,
            "cumulative_reward": round(self.cumulative_reward, 2),
        }
