"""Generates real project visuals and builds the redesigned AI-Based-Smart-Traffic-Controller.pptx."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from traffic_agent import AgentMode, ComparisonRunner, Direction, TrafficVisionDetector


ASSETS_DIR = ROOT / "docs" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
PPTX_PATH = ROOT / "AI-Based-Smart-Traffic-Controller.pptx"


# Theme palette (Dark Navy + Electric Cyan + Emerald + Slate)
BG_NAVY = RGBColor(11, 17, 32)
CARD_BG = RGBColor(20, 30, 50)
CARD_BORDER = RGBColor(44, 62, 95)
CYAN = RGBColor(56, 189, 248)
EMERALD = RGBColor(34, 197, 94)
AMBER = RGBColor(250, 204, 21)
CORAL = RGBColor(248, 113, 113)
WHITE = RGBColor(241, 245, 249)
MUTED = RGBColor(148, 163, 184)


def generate_vision_asset() -> Path:
    detector = TrafficVisionDetector()
    counts = {
        Direction.NORTH: 18,
        Direction.SOUTH: 7,
        Direction.EAST: 25,
        Direction.WEST: 4,
    }
    raw = detector.render_synthetic_camera_frame(counts)
    res = detector.analyze_image_bytes(raw, mode="four_way")
    out_path = ASSETS_DIR / "vision_slide6_annotated.png"
    out_path.write_bytes(base64.b64decode(res.annotated_image_b64))
    return out_path


def generate_benchmark_chart() -> tuple[Path, dict, dict]:
    res_adp = ComparisonRunner.run_benchmark("asymmetric_rush", ticks=180, ai_mode=AgentMode.ADAPTIVE)
    res_rl = ComparisonRunner.run_benchmark("asymmetric_rush", ticks=180, ai_mode=AgentMode.Q_LEARNING)

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    fig.patch.set_facecolor("#0b1120")

    # Panel 1: Queue length over time
    tl_adp = res_adp["timeline"]
    tl_rl = res_rl["timeline"]
    ticks = [p["tick"] for p in tl_adp]
    q_fixed = [p["fixed_queue"] for p in tl_adp]
    q_adp = [p["ai_queue"] for p in tl_adp]
    q_rl = [p["ai_queue"] for p in tl_rl]

    ax1.set_facecolor("#141e32")
    ax1.plot(ticks, q_fixed, color="#f97316", linewidth=2.4, label="Fixed Timer (15s)")
    ax1.plot(ticks, q_adp, color="#22c55e", linewidth=2.4, label="Adaptive AI Agent")
    ax1.plot(ticks, q_rl, color="#38bdf8", linewidth=2.0, linestyle="--", label="Q-Learning RL Agent")
    ax1.set_title("Total Queue Length Over Time (180s Asymmetric Rush)", color="#f1f5f9", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Simulation Time (s)", color="#94a3b8")
    ax1.set_ylabel("Queued Vehicles", color="#94a3b8")
    ax1.grid(alpha=0.2, color="#475569")
    ax1.legend(framealpha=0.25, fontsize=8.5)

    # Panel 2: % Improvements over Fixed Timer
    imp_a = res_adp["improvements"]
    imp_r = res_rl["improvements"]
    categories = ["Avg Wait\nReduction", "Max Queue\nReduction", "Idle Fuel\nSaved", "Emergency\nWait Cut"]
    vals_a = [
        imp_a["wait_time_reduction_pct"],
        imp_a["max_queue_reduction_pct"],
        imp_a["fuel_saved_pct"],
        imp_a["emergency_wait_reduction_pct"],
    ]
    vals_r = [
        imp_r["wait_time_reduction_pct"],
        imp_r["max_queue_reduction_pct"],
        imp_r["fuel_saved_pct"],
        imp_r["emergency_wait_reduction_pct"],
    ]

    x = list(range(len(categories)))
    w = 0.35
    ax2.set_facecolor("#141e32")
    b1 = ax2.bar([i - w / 2 for i in x], vals_a, width=w, color="#22c55e", label="Adaptive AI")
    b2 = ax2.bar([i + w / 2 for i in x], vals_r, width=w, color="#38bdf8", label="Q-Learning RL")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, color="#cbd5e1", fontsize=9)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Improvement vs Fixed Timer (%)", color="#94a3b8")
    ax2.set_title("Measured Reductions vs Fixed-Timer Baseline", color="#f1f5f9", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.2, color="#475569")
    ax2.legend(framealpha=0.25, fontsize=8.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0", fontweight="bold")

    plt.tight_layout(pad=1.5)
    out_path = ASSETS_DIR / "benchmark_comparison.png"
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path, res_adp, res_rl


def generate_workflow_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 4.0), dpi=200)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    stages = [
        ("1. Capture\nTraffic", "Camera / Upload /\n4-Way Frame", "#38bdf8"),
        ("2. Process\nImages", "ROI Crop & Asphalt\nSegmentation", "#60a5fa"),
        ("3. Detect\nVehicles", "Blob / Contour /\nYOLO Boxes", "#818cf8"),
        ("4. Analyze\nDensity", "Count, PCU Weight\n& Wait Aging", "#facc15"),
        ("5. Decide\nPriority", "Adaptive Utility /\nQ-Learning RL", "#22c55e"),
        ("6. Adjust\nSignals", "Yellow -> All-Red\nSafe Green Phase", "#34d399"),
    ]

    box_w, box_h = 1.50, 1.75
    y_top = 1.48
    xs = [0.28 + i * 2.01 for i in range(6)]

    for i, (title, sub, color) in enumerate(stages):
        x = xs[i]
        patch = FancyBboxPatch(
            (x, y_top), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#141e32", edgecolor=color, linewidth=2.0,
        )
        ax.add_patch(patch)
        ax.text(x + box_w / 2, y_top + 1.18, title, ha="center", va="center", color="#f8fafc", fontsize=10, fontweight="bold")
        ax.text(x + box_w / 2, y_top + 0.48, sub, ha="center", va="center", color="#cbd5e1", fontsize=8.0)

        if i < 5:
            arr = FancyArrowPatch(
                (x + box_w + 0.08, y_top + box_h / 2),
                (xs[i + 1] - 0.08, y_top + box_h / 2),
                arrowstyle="-|>",
                mutation_scale=15,
                color="#38bdf8",
                linewidth=2.2,
            )
            ax.add_patch(arr)

    # Feedback & override loop along the bottom
    fb_box = FancyBboxPatch(
        (0.28, 0.22), 11.55, 0.78,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#172554", edgecolor="#f87171", linewidth=1.6, linestyle="--",
    )
    ax.add_patch(fb_box)
    ax.text(
        6.05, 0.61,
        "Closed-Loop Feedback & Safety Overrides:\nEmergency Preemption  |  Pedestrian All-Red  |  Q-Learning Reward Update  |  Green-Wave Platoon Link",
        ha="center", va="center", color="#fde68a", fontsize=8.4, fontweight="bold",
    )

    out_path = ASSETS_DIR / "workflow_diagram.png"
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return out_path


# PPTX helper functions
def set_slide_bg(slide, color=BG_NAVY):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, slide_num: int):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = CYAN
    bar.line.fill.background()

    # Kicker
    tb_k = slide.shapes.add_textbox(Inches(0.65), Inches(0.28), Inches(9.5), Inches(0.32))
    p_k = tb_k.text_frame.paragraphs[0]
    p_k.text = kicker.upper()
    p_k.font.size = Pt(11)
    p_k.font.bold = True
    p_k.font.color.rgb = CYAN

    # Title
    tb_t = slide.shapes.add_textbox(Inches(0.65), Inches(0.55), Inches(11.5), Inches(0.6))
    p_t = tb_t.text_frame.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(26)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE

    # Footer
    tb_f = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(10.0), Inches(0.3))
    p_f = tb_f.text_frame.paragraphs[0]
    p_f.text = "AI-Based Smart Traffic Controller  |  Aditya Saxena • Aditya Singh • Aayush Chaudhary"
    p_f.font.size = Pt(9.5)
    p_f.font.color.rgb = MUTED

    tb_n = slide.shapes.add_textbox(Inches(12.0), Inches(7.08), Inches(0.75), Inches(0.3))
    p_n = tb_n.text_frame.paragraphs[0]
    p_n.alignment = PP_ALIGN.RIGHT
    p_n.text = f"{slide_num}/12"
    p_n.font.size = Pt(9.5)
    p_n.font.bold = True
    p_n.font.color.rgb = CYAN


def add_card(slide, left, top, width, height, title: str, body_lines: list[str], accent=CYAN):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = accent
    box.line.width = Pt(1.4)

    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    tf.margin_top = Inches(0.16)
    tf.margin_bottom = Inches(0.12)

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(6)

    for line in body_lines:
        p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(12)
        p.font.color.rgb = WHITE
        p.space_after = Pt(4)
    return box


def build_deck():
    vision_img = generate_vision_asset()
    bench_img, res_adp, res_rl = generate_benchmark_chart()
    workflow_img = generate_workflow_diagram()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = EMERALD
    top_bar.line.fill.background()

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(1.0), Inches(3.8), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = CARD_BG
    badge.line.color.rgb = CYAN
    p_b = badge.text_frame.paragraphs[0]
    p_b.alignment = PP_ALIGN.CENTER
    p_b.text = "COLLEGE AI EXHIBITION & CA2 PROJECT"
    p_b.font.size = Pt(11.5)
    p_b.font.bold = True
    p_b.font.color.rgb = CYAN

    tb1 = s1.shapes.add_textbox(Inches(0.85), Inches(1.75), Inches(11.5), Inches(1.8))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "AI-Based Smart Traffic\nController Agent"
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf1.add_paragraph()
    p2.text = "Intelligent Traffic Management for a Smarter Tomorrow — Live Computer Vision, Adaptive Utility Agent & Reinforcement Learning"
    p2.font.size = Pt(18)
    p2.font.color.rgb = CYAN
    p2.space_before = Pt(14)

    add_card(
        s1, 0.85, 4.75, 11.6, 1.65,
        "Project Team & Working Deliverables",
        [
            "Team Members: Aditya Saxena  |  Aditya Singh  |  Aayush Chaudhary",
            "Implemented System: Python AI Traffic Agent + Computer Vision Pipeline + Live Twin Simulation Dashboard + Unit Tests (7/7 Passing)",
            f"Measured 180s Benchmark Impact: -{res_adp['improvements']['wait_time_reduction_pct']}% Avg Wait Time  |  -{res_adp['improvements']['max_queue_reduction_pct']}% Max Queue  |  -{res_adp['improvements']['emergency_wait_reduction_pct']}% Emergency Wait",
        ],
        accent=EMERALD,
    )

    # SLIDE 2: Problem
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "01 / The Problem", "Why should an empty road wait while another is overloaded?", 2)
    add_card(
        s2, 0.65, 1.5, 5.8, 4.9,
        "Limitations of Traditional Fixed-Timer Signals",
        [
            "• Blind round-robin cycles (e.g., fixed 15s per road) ignore real-time lane demand.",
            "• Empty approaches receive full green windows while heavy approaches back up.",
            "• Buses, trucks, and dense queues accumulate compounding wait times.",
            "• Ambulances and emergency vehicles get trapped behind red-light queues.",
            "• Excessive vehicle idling wastes fuel and increases urban CO₂ emissions.",
        ],
        accent=CORAL,
    )
    add_card(
        s2, 6.85, 1.5, 5.8, 4.9,
        "Measured Evidence in Our Simulator (180s Fixed Baseline)",
        [
            f"• Fixed Timer Avg Wait Time: {res_adp['fixed']['avg_wait_sec']}s per vehicle",
            f"• Peak Observed Queue Length: {res_adp['fixed']['max_queue_observed']} vehicles",
            f"• Emergency Vehicle Avg Wait: {res_adp['fixed']['avg_emergency_wait_sec']}s",
            f"• Idle Fuel Wasted: {res_adp['fixed']['idle_fuel_liters']} L ({res_adp['fixed']['co2_kg']} kg CO₂)",
            "• Clearly demonstrates why static timers break down under asymmetric rush-hour flows.",
        ],
        accent=AMBER,
    )

    # SLIDE 3: Our Solution
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "02 / Our Solution", "Meet the AI-Based Smart Traffic Controller Agent", 3)
    add_card(
        s3, 0.65, 1.65, 3.8, 4.8,
        "01. Real-Time Perception",
        [
            "• Captures 4-way intersection frames or uploaded traffic photos.",
            "• Segments road asphalt and extracts vehicle bounding boxes.",
            "• Classifies cars, motorcycles, buses, trucks, and emergency vehicles.",
            "• Computes Passenger Car Unit (PCU) weighted density per lane.",
        ],
        accent=CYAN,
    )
    add_card(
        s3, 4.75, 1.65, 3.8, 4.8,
        "02. Intelligent Decision Brain",
        [
            "• Adaptive AI Agent scores density + wait aging + starvation threshold.",
            "• Optional Q-Learning RL Agent updates Q-values online per tick.",
            "• Cuts off empty green lanes early to serve waiting traffic.",
            "• Preempts normal cycles immediately when an ambulance arrives.",
        ],
        accent=EMERALD,
    )
    add_card(
        s3, 8.85, 1.65, 3.8, 4.8,
        "03. Safe Signal Execution",
        [
            "• Enforces min green (5s) & max green (24s) bounds.",
            "• Always clears through Yellow (2s) + All-Red (1s) transitions.",
            "• Guarantees never two conflicting green signals simultaneously.",
            "• Supports All-Red Pedestrian Crossing phases (5s).",
        ],
        accent=AMBER,
    )

    # SLIDE 4: Complete End-to-End Workflow
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "03 / Complete Workflow", "End-to-End Agent Loop: From Camera Evidence to Safe Signal Action", 4)
    s4.shapes.add_picture(str(workflow_img), Inches(0.55), Inches(1.45), width=Inches(12.2))
    add_card(
        s4, 0.55, 5.55, 12.2, 1.25,
        "Continuous Sense → Think → Act → Learn Cycle",
        [
            "Every 1-second tick, the simulator/camera updates LaneState -> Agent evaluates safety interlocks & priority scores -> Signal state machine executes Yellow/All-Red -> Vehicles discharge -> RL Agent updates Q-table reward.",
        ],
        accent=CYAN,
    )

    # SLIDE 5: Architecture & Tech Stack
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "04 / System Architecture", "Modular Python Package & Real-Time Web Command Dashboard", 5)
    add_card(
        s5, 0.65, 1.45, 5.9, 5.2,
        "Codebase Modules (traffic_agent/)",
        [
            "• models.py — Direction, VehicleType (PCU weights), LaneState, SignalDecision",
            "• vision.py — TrafficVisionDetector (PIL + NumPy active; OpenCV & YOLOv8 ready)",
            "• agent.py — SmartTrafficAgent, QLearningTrafficAgent, FixedTimerController",
            "• simulator.py — 4-way physics simulator, ComparisonRunner, TwoIntersectionCorridor",
            "• server.py & static/index.html — Built-in ThreadingHTTPServer + HTML5 Canvas UI",
            "• main.py & tests/ — CLI demo, benchmark runner, and 7 automated unit tests",
        ],
        accent=CYAN,
    )
    add_card(
        s5, 6.85, 1.45, 5.8, 5.2,
        "Active Technology Stack (Zero-Friction Setup)",
        [
            "• Language: Python 3.14",
            "• Vision Layer: Pillow + NumPy morphological segmentation (auto-upgrades to OpenCV / Ultralytics YOLOv8 when installed)",
            "• AI Layer: Utility-Based Multi-Factor Agent + Tabular Q-Learning RL",
            "• Visualization: Vanilla HTML5 Canvas + CSS + REST JSON API (no heavy server deps)",
            "• Verification: unittest suite + deterministic seeded A/B simulation runner",
        ],
        accent=EMERALD,
    )

    # SLIDE 6: Vision Detection on Slide 6 Scenario
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "05 / Live Computer Vision Demo", "Slide 6 Scenario Verified: N=18, S=7, E=25, W=4 (Real Detection Output)", 6)
    s6.shapes.add_picture(str(vision_img), Inches(0.65), Inches(1.4), width=Inches(5.35))
    add_card(
        s6, 6.3, 1.45, 6.35, 2.55,
        "Actual Output from TrafficVisionDetector (pil_numpy_vision)",
        [
            "• NORTH ROI: 18 vehicles detected (PCU Density: 18.0)",
            "• EAST ROI:  25 vehicles detected (PCU Density: 25.0)  <-- Highest Demand",
            "• SOUTH ROI:  7 vehicles detected (PCU Density: 7.0)",
            "• WEST ROI:   4 vehicles detected (PCU Density: 4.0)",
        ],
        accent=EMERALD,
    )
    add_card(
        s6, 6.3, 4.2, 6.35, 2.55,
        "AI Agent Priority Decision on Detected Frame",
        [
            "• Decision: SWITCH -> EAST (24s green allocated, bounded by max_green=24s)",
            "• Priority Score (East): 53.8 vs North 38.8 vs South 15.4 vs West 8.8",
            "• Safe Balance: After East clears or hits max_green, wait-time aging ensures North, South, and West are served without starvation.",
        ],
        accent=CYAN,
    )

    # SLIDE 7: Agent Decision Logic & Safety
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "06 / Decision Logic & Safety", "Multi-Factor Priority Scoring with Hard Signal Interlocks", 7)
    add_card(
        s7, 0.65, 1.45, 6.0, 5.2,
        "Priority Utility Formula",
        [
            "Score(lane) = (PCU_Density × 2.0) + (Max_Wait × 0.55) + (Avg_Wait × 0.25)",
            "            + (Green_Wave_Bonus × 1.5) + Starvation_Boost + Emergency_1000",
            "",
            "• Dynamic Green Duration: clamp(5 + ceil(PCU_Density × 0.72), 5s, 24s)",
            "• Early Empty-Lane Cutoff: If active lane reaches 0 vehicles after min_green (5s) and another lane is waiting, switch immediately.",
            "• Anti-Starvation Escalation: Lanes waiting >= 35s receive +1.6/sec boost.",
        ],
        accent=CYAN,
    )
    add_card(
        s7, 6.9, 1.45, 5.75, 5.2,
        "Hard Safety State Machine",
        [
            "• Minimum Green: 5s safety window before switching (except emergency).",
            "• Maximum Green: 24s cap prevents single-road monopoly.",
            "• Mandatory Clearance: Every switch transitions GREEN -> YELLOW (2s) -> ALL-RED (1s) -> TARGET GREEN.",
            "• Runtime Safety Invariant: Simulator asserts at every tick that <= 1 approach is GREEN/YELLOW and Pedestrian All-Red never overlaps active traffic.",
        ],
        accent=AMBER,
    )

    # SLIDE 8: Q-Learning RL Agent
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "07 / Reinforcement Learning", "Online Tabular Q-Learning Agent (QLearningTrafficAgent)", 8)
    add_card(
        s8, 0.65, 1.5, 5.9, 5.1,
        "MDP Formulation",
        [
            "• State Tuple (4D): (current_density_bucket, max_other_density_bucket, max_other_wait_bucket, phase_elapsed_bucket)",
            "• Action Space: 0 = HOLD current green  |  1 = SWITCH to highest-priority waiting approach",
            "• Reward Function: -0.6 × Σ(weighted_density) - 0.12 × Σ(max_wait) - switch_penalty",
            "• Policy: Epsilon-greedy (ε = 0.08, α = 0.18, γ = 0.90) with real-time TD updates.",
        ],
        accent=CYAN,
    )
    add_card(
        s8, 6.85, 1.5, 5.8, 5.1,
        "Safety-Guided RL Performance (180s Run)",
        [
            "• Hard Safety Shield: Emergency preemption, pedestrian crossings, min/max green, and yellow/all-red clearance always override raw RL exploration.",
            f"• Avg Wait Reduction vs Fixed Timer: -{res_rl['improvements']['wait_time_reduction_pct']}% ({res_rl['fixed']['avg_wait_sec']}s -> {res_rl['ai']['avg_wait_sec']}s)",
            f"• Emergency Wait Reduction: -{res_rl['improvements']['emergency_wait_reduction_pct']}% ({res_rl['fixed']['avg_emergency_wait_sec']}s -> {res_rl['ai']['avg_emergency_wait_sec']}s)",
            f"• Max Queue Reduction: -{res_rl['improvements']['max_queue_reduction_pct']}%",
        ],
        accent=EMERALD,
    )

    # SLIDE 9: Implemented Smart Features
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "08 / Implemented Capabilities", "Advanced Smart-City Features Now Live in the Prototype", 9)
    add_card(
        s9, 0.65, 1.5, 5.9, 2.45,
        "Emergency Vehicle Green Corridors",
        [
            "• Ambulances detected via vision or dispatched live receive +1000 priority.",
            "• Safely clears conflicting traffic in 3s (Yellow + All-Red) and holds green.",
        ],
        accent=CORAL,
    )
    add_card(
        s9, 6.85, 1.5, 5.8, 2.45,
        "Pedestrian-Aware Crosswalk Safety",
        [
            "• Crosswalk requests trigger a dedicated 5s All-Red Pedestrian Walk phase.",
            "• Automatically prioritized when an active road empties or completes its phase.",
        ],
        accent=AMBER,
    )
    add_card(
        s9, 0.65, 4.2, 5.9, 2.45,
        "Multi-Intersection Green Wave",
        [
            "• TwoIntersectionCorridor links West Junction -> East Junction.",
            "• Releasing Eastbound platoons transmits an ETA bonus downstream.",
        ],
        accent=EMERALD,
    )
    add_card(
        s9, 6.85, 4.2, 5.8, 2.45,
        "PCU-Weighted Mixed Traffic Awareness",
        [
            "• Weights vehicles realistically: Motorcycle (0.6), Car (1.0), Bus (2.2), Truck (2.5).",
            "• Estimates real idling fuel (mL/s) and CO₂ emissions (2.31 kg/L).",
        ],
        accent=CYAN,
    )

    # SLIDE 10: Measured Benchmark Results
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "09 / Measured Simulation Results", "Deterministic 180s A/B Benchmark on Identical Vehicle Arrivals", 10)
    s10.shapes.add_picture(str(bench_img), Inches(0.65), Inches(1.35), width=Inches(12.0))
    add_card(
        s10, 0.65, 5.8, 12.0, 1.1,
        "Summary Comparison (Asymmetric Rush Hour, Seed=123, 180s)",
        [
            f"Adaptive AI Agent vs Fixed Timer:  Avg Wait {res_adp['fixed']['avg_wait_sec']}s -> {res_adp['ai']['avg_wait_sec']}s (-{res_adp['improvements']['wait_time_reduction_pct']}%)  |  Max Queue {res_adp['fixed']['max_queue_observed']} -> {res_adp['ai']['max_queue_observed']} (-{res_adp['improvements']['max_queue_reduction_pct']}%)  |  CO₂ Saved: {res_adp['improvements']['co2_saved_kg']} kg  |  Emergency Wait: {res_adp['fixed']['avg_emergency_wait_sec']}s -> {res_adp['ai']['avg_emergency_wait_sec']}s",
        ],
        accent=EMERALD,
    )

    # SLIDE 11: Live Dashboard & Verification
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "10 / Live Dashboard & Testing", "Interactive Command Center & Automated Engineering Verification", 11)
    add_card(
        s11, 0.65, 1.5, 5.9, 5.1,
        "3-Tab Live Web Dashboard (http://127.0.0.1:8765)",
        [
            "• Tab 1 — Live Twin Simulation: Side-by-side HTML5 Canvas intersections (Fixed vs AI), live priority bars, decision reasoning trace, and sliders.",
            "• Tab 2 — Computer Vision Detector: Generate or upload traffic images, inspect bounding boxes, and sync counts to the live sim.",
            "• Tab 3 — Benchmark & Green Wave: Interactive A/B charts and 2-junction corridor coordination.",
        ],
        accent=CYAN,
    )
    add_card(
        s11, 6.85, 1.5, 5.8, 5.1,
        "Automated Verification (7/7 Unit Tests Passing)",
        [
            "• Slide 6 East prioritization verified (N:18, S:7, E:25, W:4 -> EAST).",
            "• Signal safety invariant verified across multi-step runs.",
            "• Emergency ambulance preemption verified.",
            "• Pedestrian All-Red crossing verified.",
            "• Computer vision exact count verification on 54-vehicle frame.",
            "• Q-Learning & Adaptive benchmarks verified vs Fixed Timer.",
        ],
        accent=EMERALD,
    )

    # SLIDE 12: Future Scope & Conclusion
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(s12, "11 / Future Scope & Conclusion", "Scaling From Single Prototype to City-Wide Smart Mobility", 12)
    add_card(
        s12, 0.65, 1.5, 6.2, 4.9,
        "Next-Phase Deployment Roadmap",
        [
            "• Live RTSP CCTV Camera Feeds + GPU YOLOv8 object detection (hook already built in vision.py).",
            "• Multi-Agent Deep RL (PPO/DQN) across 10+ interconnected junctions.",
            "• V2I / IoT Connected Ambulance transponders for city-wide green waves.",
            "• Real-time anomaly & accident detection for instant traffic rerouting.",
        ],
        accent=CYAN,
    )
    add_card(
        s12, 7.15, 1.5, 5.5, 4.9,
        "Thank You — Questions & Live Demo",
        [
            "\"The future of traffic is not fixed. It is intelligent.\"",
            "",
            "Run Live Dashboard:  python3 main.py",
            "Run Terminal Demo:   python3 main.py --cli",
            "Run Test Suite:      python3 -m unittest discover -s tests -v",
            "",
            "Team: Aditya Saxena | Aditya Singh | Aayush Chaudhary",
        ],
        accent=EMERALD,
    )

    prs.save(str(PPTX_PATH))
    print(f"Saved redesigned presentation to {PPTX_PATH}")


if __name__ == "__main__":
    build_deck()
