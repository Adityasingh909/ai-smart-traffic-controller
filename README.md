# AI-Based Smart Traffic Controller Agent

**Intelligent Traffic Management for a Smarter Tomorrow**  
Team: Aditya Saxena | Aditya Singh | Aayush Chaudhary

---

## Architecture (6-Stage Agent Loop)

1. **Capture Traffic**: Real-time camera frame input, uploaded road images, or synthetic intersection snapshots (`traffic_agent/vision.py`).
2. **Process Images**: Road ROI extraction, Gaussian smoothing, and asphalt background segmentation (NumPy + PIL out-of-the-box, with automatic OpenCV / YOLOv8 support when installed).
3. **Detect Vehicles**: Connected-component bounding-box extraction and vehicle classification (`motorcycle`, `car`, `bus`, `truck`, `emergency`).
4. **Analyze Density**: Lane-by-lane vehicle counts, Passenger Car Unit (PCU) weighted density, and queue waiting times.
5. **Decide Priority (`traffic_agent/agent.py`)**:
   - **Adaptive AI Agent (`SmartTrafficAgent`)**: Multi-factor utility scoring (PCU density + wait-time anti-starvation aging + early empty-lane cutoff + emergency green-corridor preemption + pedestrian crossing safety + arterial green-wave bonus).
   - **Q-Learning RL Agent (`QLearningTrafficAgent`)**: Online tabular reinforcement learning agent optimizing phase hold/switch decisions with hard safety interlocks.
   - **Fixed-Timer Baseline (`FixedTimerController`)**: Traditional blind round-robin timer for A/B comparison.
6. **Adjust Signals (`traffic_agent/simulator.py`)**: Enforces safe `min_green`, `max_green`, `yellow`, `all_red`, and pedestrian intervals—never allowing conflicting green signals.

---

## Quick Start

### 1. Launch the Live Interactive Web Dashboard
```bash
python3 main.py
```
Then open `http://127.0.0.1:8765` in your browser.

Features in the dashboard:
- **Live Twin Simulation**: Watch the Traditional Fixed-Timer vs. AI Smart Agent side-by-side on identical traffic arrivals.
- **Slide 6 Preset**: One-click test of `North=18, South=7, East=25, West=4`.
- **Emergency & Pedestrian Overrides**: Trigger ambulances on any approach or pedestrian crosswalk requests.
- **Computer Vision Detector Tab**: Detect vehicles with bounding boxes on generated intersection snapshots or uploaded road photos.
- **A/B Benchmark & Multi-Intersection Green Wave**: Run deterministic comparisons and step a 2-intersection Green Wave corridor.

### 2. Run the CLI Demo
```bash
python3 main.py --cli
```

### 3. Run Benchmarks
```bash
python3 main.py --benchmark --scenario asymmetric_rush --ticks 180
```

### 4. Run Automated Tests
```bash
python3 -m unittest discover -s tests -v
```
