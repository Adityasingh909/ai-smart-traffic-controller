"""Core data models for the AI-Based Smart Traffic Controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Direction(str, Enum):
    NORTH = "NORTH"
    SOUTH = "SOUTH"
    EAST = "EAST"
    WEST = "WEST"

    @classmethod
    def ordered(cls) -> List["Direction"]:
        return [cls.NORTH, cls.EAST, cls.SOUTH, cls.WEST]


class SignalColor(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


class VehicleType(str, Enum):
    MOTORCYCLE = "motorcycle"
    CAR = "car"
    BUS = "bus"
    TRUCK = "truck"
    EMERGENCY = "emergency"

    @property
    def pcu_weight(self) -> float:
        """Passenger Car Unit (PCU) equivalent road space weight."""
        weights = {
            VehicleType.MOTORCYCLE: 0.6,
            VehicleType.CAR: 1.0,
            VehicleType.BUS: 2.2,
            VehicleType.TRUCK: 2.5,
            VehicleType.EMERGENCY: 3.0,
        }
        return weights[self]

    @property
    def idle_fuel_ml_per_sec(self) -> float:
        """Approximate idling fuel consumption rate in milliliters per second."""
        rates = {
            VehicleType.MOTORCYCLE: 0.12,
            VehicleType.CAR: 0.35,
            VehicleType.BUS: 0.90,
            VehicleType.TRUCK: 1.05,
            VehicleType.EMERGENCY: 0.50,
        }
        return rates[self]


class AgentMode(str, Enum):
    ADAPTIVE = "adaptive"
    Q_LEARNING = "q_learning"
    FIXED_TIMER = "fixed_timer"


@dataclass
class Vehicle:
    """Represents a single simulated or detected vehicle in an approach lane."""

    id: int
    direction: Direction
    vehicle_type: VehicleType
    arrival_tick: int
    wait_ticks: int = 0
    crossed: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "direction": self.direction.value,
            "vehicle_type": self.vehicle_type.value,
            "arrival_tick": self.arrival_tick,
            "wait_ticks": self.wait_ticks,
            "crossed": self.crossed,
        }


@dataclass
class LaneState:
    """Aggregated traffic density and waiting state for one intersection approach."""

    direction: Direction
    vehicle_count: int = 0
    weighted_density: float = 0.0
    max_wait_ticks: int = 0
    avg_wait_ticks: float = 0.0
    has_emergency: bool = False
    emergency_count: int = 0
    type_breakdown: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "direction": self.direction.value,
            "vehicle_count": self.vehicle_count,
            "weighted_density": round(self.weighted_density, 2),
            "max_wait_ticks": self.max_wait_ticks,
            "avg_wait_ticks": round(self.avg_wait_ticks, 2),
            "has_emergency": self.has_emergency,
            "emergency_count": self.emergency_count,
            "type_breakdown": dict(self.type_breakdown),
        }


@dataclass
class IntersectionState:
    """Complete observable state of a 4-way signalized intersection."""

    tick: int
    lanes: Dict[Direction, LaneState]
    current_green: Optional[Direction]
    signal_colors: Dict[Direction, SignalColor]
    phase_elapsed: int
    assigned_green_duration: int
    in_yellow: bool = False
    in_all_red: bool = False
    pending_next_green: Optional[Direction] = None
    pedestrian_waiting: bool = False
    pedestrian_active: bool = False
    pedestrian_remaining: int = 0
    green_wave_bonus: Dict[Direction, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "tick": self.tick,
            "lanes": {d.value: ls.to_dict() for d, ls in self.lanes.items()},
            "current_green": self.current_green.value if self.current_green else None,
            "signal_colors": {d.value: c.value for d, c in self.signal_colors.items()},
            "phase_elapsed": self.phase_elapsed,
            "assigned_green_duration": self.assigned_green_duration,
            "in_yellow": self.in_yellow,
            "in_all_red": self.in_all_red,
            "pending_next_green": self.pending_next_green.value if self.pending_next_green else None,
            "pedestrian_waiting": self.pedestrian_waiting,
            "pedestrian_active": self.pedestrian_active,
            "pedestrian_remaining": self.pedestrian_remaining,
            "green_wave_bonus": {d.value: round(v, 2) for d, v in self.green_wave_bonus.items()},
        }


@dataclass
class SignalDecision:
    """Decision output produced by a traffic control agent."""

    action: str  # "HOLD", "SWITCH", "EMERGENCY_PREEMPT", "PEDESTRIAN_PHASE", "TRANSITION"
    target_direction: Optional[Direction]
    recommended_green_duration: int
    priority_scores: Dict[Direction, float]
    reason: str
    safety_verified: bool = True
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "action": self.action,
            "target_direction": self.target_direction.value if self.target_direction else None,
            "recommended_green_duration": self.recommended_green_duration,
            "priority_scores": {d.value: round(v, 2) for d, v in self.priority_scores.items()},
            "reason": self.reason,
            "safety_verified": self.safety_verified,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class AgentStepLog:
    """Structured reasoning entry logged whenever the agent makes or evaluates a decision."""

    tick: int
    stage: str
    action: str
    active_direction: Optional[str]
    scores: Dict[str, float]
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "tick": self.tick,
            "stage": self.stage,
            "action": self.action,
            "active_direction": self.active_direction,
            "scores": self.scores,
            "reason": self.reason,
        }


@dataclass
class SimulationMetrics:
    """Measured performance metrics accumulated during a simulation run."""

    total_arrived: int = 0
    total_passed: int = 0
    total_wait_ticks: int = 0
    max_queue_observed: int = 0
    current_total_queue: int = 0
    idle_fuel_ml: float = 0.0
    emergency_arrived: int = 0
    emergency_passed: int = 0
    emergency_wait_ticks: int = 0
    phase_switches: int = 0

    @property
    def avg_wait_ticks(self) -> float:
        denom = max(1, self.total_arrived)
        return self.total_wait_ticks / denom

    @property
    def avg_emergency_wait_ticks(self) -> float:
        if self.emergency_arrived == 0:
            return 0.0
        return self.emergency_wait_ticks / self.emergency_arrived

    @property
    def co2_kg(self) -> float:
        # ~2.31 kg CO2 per liter of gasoline burned while idling
        return (self.idle_fuel_ml / 1000.0) * 2.31

    @property
    def throughput_ratio(self) -> float:
        if self.total_arrived == 0:
            return 1.0
        return self.total_passed / self.total_arrived

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_arrived": self.total_arrived,
            "total_passed": self.total_passed,
            "avg_wait_sec": round(self.avg_wait_ticks, 2),
            "max_queue_observed": self.max_queue_observed,
            "current_total_queue": self.current_total_queue,
            "idle_fuel_liters": round(self.idle_fuel_ml / 1000.0, 3),
            "co2_kg": round(self.co2_kg, 3),
            "emergency_arrived": self.emergency_arrived,
            "emergency_passed": self.emergency_passed,
            "avg_emergency_wait_sec": round(self.avg_emergency_wait_ticks, 2),
            "phase_switches": self.phase_switches,
            "throughput_pct": round(self.throughput_ratio * 100.0, 1),
        }
