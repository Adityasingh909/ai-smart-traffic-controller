"""Built-in multithreaded HTTP server and JSON API for the Smart Traffic Controller Dashboard."""

from __future__ import annotations

import base64
import json
import socket
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from traffic_agent.agent import FixedTimerController
from traffic_agent.models import AgentMode, Direction, Vehicle, VehicleType
from traffic_agent.simulator import (
    PRESET_SCENARIOS,
    ComparisonRunner,
    IntersectionSimulator,
    TwoIntersectionCorridor,
    build_controller,
)
from traffic_agent.vision import TrafficVisionDetector


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class TrafficEngineState:
    """Thread-safe container holding live AI + Fixed-Timer lockstep simulations."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.vision = TrafficVisionDetector()
        self.scenario_key = "asymmetric_rush"
        self.ai_mode = AgentMode.ADAPTIVE
        self.corridor = TwoIntersectionCorridor()
        self._init_sims(self.scenario_key, self.ai_mode)

    def _init_sims(
        self,
        scenario_key: str,
        ai_mode: AgentMode,
        custom_probs: Optional[Dict[Direction, float]] = None,
    ) -> None:
        preset = PRESET_SCENARIOS.get(scenario_key, PRESET_SCENARIOS["asymmetric_rush"])
        probs: Dict[Direction, float] = custom_probs or dict(preset["arrival_probs"])  # type: ignore[arg-type]
        init_counts: Dict[Direction, int] = dict(preset["initial_counts"])  # type: ignore[arg-type]

        self.scenario_key = scenario_key
        self.ai_mode = ai_mode
        self.arrival_probs = probs

        self.fixed_sim = IntersectionSimulator(
            controller=FixedTimerController(),
            arrival_probs=probs,
            initial_counts=init_counts,
            seed=42,
            enable_scheduled_arrivals=False,
        )
        self.ai_sim = IntersectionSimulator(
            controller=build_controller(ai_mode),
            arrival_probs=probs,
            initial_counts=init_counts,
            seed=42,
            enable_scheduled_arrivals=False,
        )
        self._sync_initial_queues()

    def _sync_initial_queues(self) -> None:
        from collections import deque

        self.ai_sim.queues = {
            d: deque(Vehicle(v.id, v.direction, v.vehicle_type, v.arrival_tick) for v in self.fixed_sim.queues[d])
            for d in Direction
        }
        self.ai_sim.metrics.total_arrived = self.fixed_sim.metrics.total_arrived
        self.ai_sim.metrics.emergency_arrived = self.fixed_sim.metrics.emergency_arrived
        self.ai_sim._next_vehicle_id = self.fixed_sim._next_vehicle_id
        self.ai_sim._update_queue_stats()

    def step_both(self, steps: int = 1) -> Dict[str, Any]:
        with self.lock:
            for _ in range(max(1, min(steps, 60))):
                arrivals = []
                for d in Direction:
                    if self.fixed_sim.rng.random() < self.arrival_probs.get(d, 0.15):
                        arrivals.append((d, self.fixed_sim._sample_regular_type()))
                self.fixed_sim.step(external_arrivals=arrivals)
                self.ai_sim.step(external_arrivals=arrivals)
            return self.get_state_locked()

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            return self.get_state_locked()

    def get_state_locked(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario_key,
            "ai_mode": self.ai_mode.value,
            "vision_backend": self.vision.active_backend,
            "arrival_probs": {d.value: round(v, 3) for d, v in self.arrival_probs.items()},
            "presets": {
                k: {
                    "label": v["label"],
                    "initial_counts": {d.value: c for d, c in v["initial_counts"].items()},  # type: ignore[union-attr]
                }
                for k, v in PRESET_SCENARIOS.items()
            },
            "ai": self.ai_sim.snapshot(),
            "fixed": self.fixed_sim.snapshot(),
        }

    def reset(self, scenario_key: str, ai_mode_str: str) -> Dict[str, Any]:
        with self.lock:
            mode = AgentMode(ai_mode_str) if ai_mode_str in ("adaptive", "q_learning") else AgentMode.ADAPTIVE
            self._init_sims(scenario_key, mode)
            # Perform 1 initial decision tick? Leave at tick 0 until started, or step once if needed.
            return self.get_state_locked()

    def set_exact_counts(
        self,
        counts: Dict[Direction, int],
        emergency_directions: Optional[List[Direction]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            self.fixed_sim.set_exact_counts(counts, emergency_directions=emergency_directions)
            self._sync_initial_queues()
            return self.get_state_locked()

    def spawn_emergency(self, direction: Direction) -> Dict[str, Any]:
        with self.lock:
            self.fixed_sim.spawn_emergency(direction)
            self.ai_sim.spawn_emergency(direction)
            return self.get_state_locked()

    def request_pedestrian(self) -> Dict[str, Any]:
        with self.lock:
            self.fixed_sim.request_pedestrian_crossing()
            self.ai_sim.request_pedestrian_crossing()
            return self.get_state_locked()

    def update_rates(self, rates: Dict[str, float]) -> Dict[str, Any]:
        with self.lock:
            for d in Direction:
                if d.value in rates:
                    self.arrival_probs[d] = max(0.0, min(0.85, float(rates[d.value])))
            return self.get_state_locked()

    def analyze_vision(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        image_b64 = payload.get("image_b64")
        mode = str(payload.get("mode", "four_way"))
        single_dir_str = str(payload.get("single_direction", "NORTH"))
        single_dir = Direction(single_dir_str) if single_dir_str in Direction._value2member_map_ else Direction.NORTH

        if image_b64:
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            raw_bytes = base64.b64decode(image_b64)
            result = self.vision.analyze_image_bytes(raw_bytes, mode=mode, single_direction=single_dir)
        else:
            raw_counts = payload.get("counts", {"NORTH": 18, "SOUTH": 7, "EAST": 25, "WEST": 4})
            counts = {d: max(0, int(raw_counts.get(d.value, 0))) for d in Direction}
            emg_dirs = [
                Direction(s)
                for s in payload.get("emergency_directions", [])
                if s in Direction._value2member_map_
            ]
            frame_bytes = self.vision.render_synthetic_camera_frame(counts, emergency_directions=emg_dirs)
            result = self.vision.analyze_image_bytes(frame_bytes, mode="four_way")

        # Ask AI agent what decision it makes on the detected lane states
        with self.lock:
            preview_state = self.ai_sim.build_state()
            preview_state.lanes = result.lane_states
            decision = self.ai_sim.controller.decide(preview_state)

            if payload.get("apply_to_sim"):
                detected_counts = {d: ls.vehicle_count for d, ls in result.lane_states.items()}
                emg_detected = [d for d, ls in result.lane_states.items() if ls.has_emergency]
                self.fixed_sim.set_exact_counts(detected_counts, emergency_directions=emg_detected)
                self._sync_initial_queues()

        return {
            "vision": result.to_dict(),
            "agent_recommendation": decision.to_dict(),
        }


ENGINE = TrafficEngineState()


class TrafficRequestHandler(BaseHTTPRequestHandler):
    """Handles static UI serving and JSON REST API calls."""

    def log_message(self, format: str, *args: object) -> None:
        # Keep terminal clean during demo
        return

    def _send_json(self, data: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            self._send_json({"status": "ok", "service": "ai-smart-traffic-controller"})
            return

        if path == "/" or path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "Dashboard index.html not found")
                return
            content = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/api/state":
            self._send_json(ENGINE.get_state())
            return

        if path == "/api/benchmark":
            qs = parse_qs(parsed.query)
            scenario = qs.get("scenario", ["asymmetric_rush"])[0]
            ticks = max(30, min(600, int(qs.get("ticks", ["180"])[0])))
            ai_mode_str = qs.get("ai_mode", ["adaptive"])[0]
            mode = AgentMode(ai_mode_str) if ai_mode_str in ("adaptive", "q_learning") else AgentMode.ADAPTIVE
            result = ComparisonRunner.run_benchmark(scenario_key=scenario, ticks=ticks, ai_mode=mode)
            self._send_json(result)
            return

        if path == "/api/corridor/step":
            with ENGINE.lock:
                res = ENGINE.corridor.step()
            self._send_json(res)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/step":
            steps = int(payload.get("steps", 1))
            self._send_json(ENGINE.step_both(steps=steps))
            return

        if path == "/api/reset":
            scenario = str(payload.get("scenario", "asymmetric_rush"))
            ai_mode = str(payload.get("ai_mode", "adaptive"))
            self._send_json(ENGINE.reset(scenario, ai_mode))
            return

        if path == "/api/inject":
            raw_counts = payload.get("counts", {})
            counts = {d: max(0, int(raw_counts.get(d.value, 0))) for d in Direction}
            emg = [Direction(s) for s in payload.get("emergency_directions", []) if s in Direction._value2member_map_]
            self._send_json(ENGINE.set_exact_counts(counts, emergency_directions=emg))
            return

        if path == "/api/emergency":
            dir_str = str(payload.get("direction", "NORTH"))
            direction = Direction(dir_str) if dir_str in Direction._value2member_map_ else Direction.NORTH
            self._send_json(ENGINE.spawn_emergency(direction))
            return

        if path == "/api/pedestrian":
            self._send_json(ENGINE.request_pedestrian())
            return

        if path == "/api/rates":
            self._send_json(ENGINE.update_rates(payload.get("arrival_probs", {})))
            return

        if path == "/api/vision/analyze":
            try:
                res = ENGINE.analyze_vision(payload)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": f"Vision processing failed: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/corridor/reset":
            with ENGINE.lock:
                ENGINE.corridor = TwoIntersectionCorridor()
                res = ENGINE.corridor.step()
            self._send_json(res)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


class DualStackHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that listens on both IPv4 and IPv6 when binding all interfaces."""

    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    if host in ("0.0.0.0", "::"):
        try:
            server: ThreadingHTTPServer = DualStackHTTPServer(("::", port), TrafficRequestHandler)
        except OSError:
            server = ThreadingHTTPServer(("0.0.0.0", port), TrafficRequestHandler)
    else:
        server = ThreadingHTTPServer((host, port), TrafficRequestHandler)
    print(f"AI-Based Smart Traffic Controller Dashboard running at http://{host}:{port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.shutdown()
