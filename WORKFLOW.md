# Complete System & Exhibition Workflow — AI-Based Smart Traffic Controller

**Team:** Aditya Saxena | Aditya Singh | Aayush Chaudhary

---

## 1. End-to-End Runtime Agent Workflow (Sense → Think → Act → Learn)

```
+-------------------+     +-------------------+     +-------------------+
| 1. Capture Traffic| --> | 2. Process Images | --> | 3. Detect Vehicles|
| (Camera / Upload /|     | (ROI Crop, Blur,  |     | (Blob / Contour / |
|  4-Way Frame)     |     |  Asphalt Filter)  |     |  Optional YOLOv8) |
+-------------------+     +-------------------+     +-------------------+
                                                              |
                                                              v
+-------------------+     +-------------------+     +-------------------+
| 6. Adjust Signals | <-- | 5. Decide Priority| <-- | 4. Analyze Density|
| (Green -> Yellow  |     | (Adaptive Utility |     | (Count, PCU Weight|
|  2s -> All-Red 1s)|     |  or Q-Learning RL)|     |  Wait Aging, Emg) |
+-------------------+     +-------------------+     +-------------------+
         |                                                    ^
         +---- Closed-Loop Feedback: Queue / Wait / Reward ---+
```

### Stage-by-Stage Breakdown

1. **Capture Traffic (`traffic_agent/vision.py`, `traffic_agent/simulator.py`)**
   - Accepts either an uploaded road photo (`/api/vision/analyze`), a rendered 4-way intersection frame (`render_synthetic_camera_frame`), or live tick-by-tick simulated vehicle queues (`IntersectionSimulator`).
2. **Process Images (`TrafficVisionDetector.analyze_image`)**
   - Normalizes input to `640x640`, extracts the 4 directional approach Regions of Interest (`NORTH`, `SOUTH`, `EAST`, `WEST`) or a single road ROI, estimates road asphalt luminance/color median, and runs morphological opening (`3x3` erosion + dilation) to suppress thin lane markings and noise.
3. **Detect Vehicles (`_detect_with_pil_numpy` / `_detect_with_opencv` / `_detect_with_yolo`)**
   - Runs connected-component bounding-box extraction (or OpenCV contours / YOLOv8 when installed) and classifies each vehicle into `motorcycle`, `car`, `bus`, `truck`, or `emergency` (detecting ambulance roof red/white/blue signatures).
4. **Analyze Density (`IntersectionSimulator.build_state` & `LaneState`)**
   - Aggregates `vehicle_count`, Passenger Car Unit (`weighted_density`: motorcycle `0.6`, car `1.0`, bus `2.2`, truck `2.5`, emergency `3.0`), `max_wait_ticks`, `avg_wait_ticks`, `has_emergency`, and downstream `green_wave_bonus`.
5. **Decide Priority (`SmartTrafficAgent.decide` / `QLearningTrafficAgent.decide`)**
   - **Hard Safety Check**: If `in_yellow`, `in_all_red`, or `pedestrian_active`, completes the safety transition first.
   - **Emergency Preemption**: Any approach with `has_emergency` receives `+1000` priority and triggers immediate safe clearance of the current phase.
   - **Minimum Green Guard**: Holds active green for at least `min_green_sec = 5s` before allowing a non-emergency switch.
   - **Early Empty-Lane Cutoff**: If the active green lane hits `0` vehicles after `5s` while another lane or pedestrian is waiting, cuts green early.
   - **Adaptive Utility Scoring**:
     `Score = (PCU_Density * 2.0) + (Max_Wait * 0.55) + (Avg_Wait * 0.25) + (Green_Wave * 1.5) + Starvation_Boost`
   - **Q-Learning Option**: Discretizes state into `(cur_density, other_density, wait, elapsed)`, chooses `HOLD (0)` vs `SWITCH (1)`, and updates Q-values online via TD learning with negative queue/wait reward.
   - **Dynamic Green Allocation**: `clamp(5 + ceil(PCU_Density * 0.72), 5s, 24s)`.
6. **Adjust Signals (`IntersectionSimulator._start_transition` & `_advance_signal_transitions`)**
   - Transitions safely through `GREEN -> YELLOW (2s) -> ALL-RED (1s) -> NEXT GREEN` (or `5s` All-Red `PEDESTRIAN_PHASE`).
   - Asserts at every tick that at most one approach is non-RED and pedestrians never cross alongside active vehicles.

---

## 2. Live Exhibition & Demo Workflow

1. **Verify System Health**:
   ```bash
   python3 -m unittest discover -s tests -v
   ```
2. **Launch Web Dashboard**:
   ```bash
   python3 main.py
   ```
   Open `http://127.0.0.1:8765`.
3. **Demonstrate Tab 1 (Live Twin Simulation)**:
   - Click **Play Live** to compare Fixed Timer vs. AI Agent side by side.
   - Click **Apply Slide 6 (N:18 S:7 E:25 W:4)** to show immediate East prioritization.
   - Click **Ambulance West** and **Pedestrian Crosswalk** to show safe overrides.
   - Switch between **Adaptive AI Agent** and **Q-Learning RL Agent**.
4. **Demonstrate Tab 2 (Computer Vision Detector)**:
   - Click **Detect Vehicles** on the Slide 6 camera frame to show bounding boxes and PCU counts, or upload a real road photo.
5. **Demonstrate Tab 3 (Benchmark & Green Wave)**:
   - Click **Run A/B Benchmark** (`180s`) to show measured reductions (`-29.2%` Avg Wait, `-31.5%` Max Queue, `-78.8%` Emergency Wait) and step the 2-intersection Green Wave corridor.
6. **Regenerate Updated Presentation Anytime**:
   ```bash
   python3 scripts/build_presentation.py
   ```
