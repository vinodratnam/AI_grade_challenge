"""
Generate a 6-slide Honeywell Hackathon PPT presentation.
Run from project root: python scratch/make_presentation.py
Output: outputs/Honeywell_Hackathon_PS05_RATNAM_VINODKUMAR.pptx
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import pptx.oxml.ns as nsmap
from lxml import etree
import copy, os
from pathlib import Path

# ── Colors ──────────────────────────────────────────────────────────────────
RED       = RGBColor(0xCC, 0x00, 0x00)   # Honeywell red
DARK      = RGBColor(0x1A, 0x1A, 0x2E)   # near-black navy
MIDGRAY   = RGBColor(0x55, 0x55, 0x55)   # body text
LIGHTGRAY = RGBColor(0xF2, 0xF2, 0xF2)   # subtle bg boxes
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT    = RGBColor(0xE0, 0x00, 0x00)   # bold red accent

W = Inches(13.33)
H = Inches(7.5)

# ── Helpers ──────────────────────────────────────────────────────────────────
def new_prs():
    prs = Presentation()
    prs.slide_width  = W
    prs.slide_height = H
    return prs

def blank_slide(prs):
    blank_layout = prs.slide_layouts[6]          # truly blank
    return prs.slides.add_slide(blank_layout)

def add_rect(slide, l, t, w, h, fill=None, line_color=None, line_width=Pt(0)):
    shape = slide.shapes.add_shape(1, l, t, w, h)   # MSO_SHAPE_TYPE.RECTANGLE=1
    shape.line.width = line_width
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line_color:
        shape.line.color.rgb = line_color
    else:
        shape.line.fill.background()
    return shape

def add_text_box(slide, text, l, t, w, h,
                 font_size=Pt(11), bold=False, color=DARK,
                 align=PP_ALIGN.LEFT, wrap=True, italic=False):
    txBox = slide.shapes.add_textbox(l, t, w, h)
    tf = txBox.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = font_size
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txBox

def add_red_accent_line(slide, t, w=None):
    """Full-width horizontal red rule at y=t."""
    if w is None:
        w = W
    line = slide.shapes.add_shape(1, Inches(0), t, w, Pt(3))
    line.fill.solid()
    line.fill.fore_color.rgb = RED
    line.line.fill.background()

def add_slide_title(slide, title, subtitle=None):
    """Top-of-slide styled title block."""
    add_rect(slide, Inches(0), Inches(0), W, Inches(0.85), fill=DARK)
    add_red_accent_line(slide, Inches(0.85), W)
    add_text_box(slide, title,
                 Inches(0.35), Inches(0.08), W - Inches(0.7), Inches(0.65),
                 font_size=Pt(28), bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        add_text_box(slide, subtitle,
                     Inches(0.35), Inches(0.82), W - Inches(0.7), Inches(0.35),
                     font_size=Pt(10), color=LIGHTGRAY)

def add_section_box(slide, title, bullets, l, t, w, h,
                    title_size=Pt(13), bullet_size=Pt(11)):
    """A titled, light-gray-background text box with bullet points."""
    add_rect(slide, l, t, w, Inches(0.32), fill=RED)
    add_text_box(slide, title,
                 l + Inches(0.08), t + Inches(0.02), w - Inches(0.15), Inches(0.28),
                 font_size=title_size, bold=True, color=WHITE)
    add_rect(slide, l, t + Inches(0.32), w, h - Inches(0.32), fill=LIGHTGRAY)
    bullet_text = "\n".join(f"  • {b}" for b in bullets)
    add_text_box(slide, bullet_text,
                 l + Inches(0.1), t + Inches(0.36), w - Inches(0.2), h - Inches(0.44),
                 font_size=bullet_size, color=MIDGRAY)

def screenshot_placeholder(slide, label, l, t, w, h):
    """A dashed-border screenshot placeholder box."""
    add_rect(slide, l, t, w, h, fill=RGBColor(0xF8,0xF8,0xF8),
             line_color=RGBColor(0xBB,0xBB,0xBB), line_width=Pt(1))
    add_text_box(slide, f"[ SCREENSHOT PLACEHOLDER ]\n{label}",
                 l + Inches(0.1), t + h//2 - Pt(24), w - Inches(0.2), Inches(0.8),
                 font_size=Pt(10), color=RGBColor(0x99,0x99,0x99),
                 align=PP_ALIGN.CENTER, italic=True)

# ============================================================================
# SLIDE 1 — TITLE
# ============================================================================
def slide1(prs):
    slide = blank_slide(prs)

    # Full dark top band
    add_rect(slide, Inches(0), Inches(0), W, Inches(2.8), fill=DARK)

    # Red accent bar
    add_rect(slide, Inches(0), Inches(2.8), W, Pt(5), fill=RED)

    # HONEYWELL badge top-left
    hw = slide.shapes.add_textbox(Inches(0.4), Inches(0.18), Inches(5), Inches(0.5))
    tf = hw.text_frame
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "HONEYWELL"
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = RED

    # PS badge top-right
    add_text_box(slide, "Problem Statement #05  |  Software",
                 Inches(7.5), Inches(0.2), Inches(5.5), Inches(0.4),
                 font_size=Pt(11), color=LIGHTGRAY, align=PP_ALIGN.RIGHT)

    # Main title
    t1 = slide.shapes.add_textbox(Inches(0.5), Inches(0.7), Inches(12.3), Inches(1.05))
    tf1 = t1.text_frame
    tf1.word_wrap = True
    p1 = tf1.paragraphs[0]
    p1.alignment = PP_ALIGN.LEFT
    r1 = p1.add_run()
    r1.text = "AI-Powered Grade Change Intelligence"
    r1.font.size = Pt(38)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    t2 = slide.shapes.add_textbox(Inches(0.5), Inches(1.7), Inches(12.3), Inches(0.6))
    tf2 = t2.text_frame
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.LEFT
    r2 = p2.add_run()
    r2.text = "for Paper Manufacturing"
    r2.font.size = Pt(30)
    r2.font.bold = True
    r2.font.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)

    # Tagline
    add_text_box(slide, "Predict  ·  Explain  ·  Recommend  ·  Prevent",
                 Inches(0.5), Inches(2.28), Inches(12), Inches(0.42),
                 font_size=Pt(14), color=RGBColor(0xFF,0xAA,0xAA), italic=True)

    # --- Content band (light bg) ---
    # Theme / Category strip
    add_rect(slide, Inches(0), Inches(2.88), W, Inches(0.55), fill=LIGHTGRAY)
    add_text_box(slide,
                 "Theme: AI & ML for Smart Manufacturing and Industrial Process Optimization   |   PS Category: Software",
                 Inches(0.4), Inches(2.9), W - Inches(0.8), Inches(0.45),
                 font_size=Pt(11), color=MIDGRAY)

    # Student info box
    add_rect(slide, Inches(0.4), Inches(3.6), Inches(6.5), Inches(1.3), fill=WHITE,
             line_color=RGBColor(0xDD,0xDD,0xDD), line_width=Pt(1))
    add_text_box(slide, "PRESENTED BY",
                 Inches(0.55), Inches(3.68), Inches(6), Inches(0.3),
                 font_size=Pt(10), color=RED, bold=True)
    add_text_box(slide, "A RATNAM VINODKUMAR",
                 Inches(0.55), Inches(3.95), Inches(6), Inches(0.4),
                 font_size=Pt(20), bold=True, color=DARK)
    add_text_box(slide, "Student ID: 23011A6651",
                 Inches(0.55), Inches(4.32), Inches(6), Inches(0.3),
                 font_size=Pt(12), color=MIDGRAY)

    # Story flow at bottom
    add_rect(slide, Inches(0), Inches(5.2), W, Inches(0.55), fill=DARK)
    add_text_box(slide,
                 "Grade Change  →  Process Data  →  Hybrid ML  →  3-Min Forecast  →  SHAP  →  Safe Recommendation  →  Operator Decision",
                 Inches(0.4), Inches(5.22), W - Inches(0.8), Inches(0.48),
                 font_size=Pt(11), color=RGBColor(0xCC,0xCC,0xCC), align=PP_ALIGN.CENTER)

    # Honeywell hackathon footer
    add_rect(slide, Inches(0), Inches(5.82), W, Inches(0.38), fill=RED)
    add_text_box(slide, "Honeywell Hackathon  |  2024",
                 Inches(0.4), Inches(5.84), W - Inches(0.8), Inches(0.32),
                 font_size=Pt(11), bold=True, color=WHITE, align=PP_ALIGN.CENTER)

# ============================================================================
# SLIDE 2 — PROPOSED SOLUTION
# ============================================================================
def slide2(prs):
    slide = blank_slide(prs)
    add_slide_title(slide, "PROPOSED SOLUTION", "AI-Powered Grade Change Intelligence for Paper Manufacturing")

    add_section_box(slide, "SOLUTION",
        [
            "AI-powered grade-transition decision-support system",
            "Predicts Basis Weight approximately 3 minutes ahead",
            "Detects future off-spec deviation risk",
            "Provides safe corrective setpoint recommendations",
        ],
        Inches(0.25), Inches(1.1), Inches(4.2), Inches(1.8))

    add_section_box(slide, "HOW IT ADDRESSES THE PROBLEM",
        [
            "Hybrid ML forecasts future Basis Weight and risk",
            "Correlation analysis discovers process relationships",
            "SHAP explains important prediction drivers",
            "Historical retrieval finds similar successful transitions",
            "What-if analysis validates corrective actions",
        ],
        Inches(4.6), Inches(1.1), Inches(4.2), Inches(1.8))

    add_section_box(slide, "INNOVATION",
        [
            "Prediction + Explainability + Recommendation",
            "Future-state comparison: No Action vs AI Action",
            "Historical evidence-backed recommendations",
            "Operator Accept / Reject feedback loop",
        ],
        Inches(9.0), Inches(1.1), Inches(4.1), Inches(1.8))

    # Pipeline flow diagram
    add_rect(slide, Inches(0.25), Inches(3.1), W - Inches(0.5), Inches(0.32), fill=DARK)
    add_text_box(slide, "SOLUTION PIPELINE",
                 Inches(0.4), Inches(3.12), Inches(4), Inches(0.28),
                 font_size=Pt(11), bold=True, color=WHITE)

    stages = ["MONITOR", "PREDICT", "EXPLAIN", "RECOMMEND", "VALIDATE", "OPERATOR DECISION"]
    colors_stage = [
        RGBColor(0x1A,0x1A,0x2E),
        RGBColor(0xCC,0x00,0x00),
        RGBColor(0x33,0x55,0x88),
        RGBColor(0x00,0x77,0x44),
        RGBColor(0x88,0x44,0x00),
        RGBColor(0x1A,0x1A,0x2E),
    ]
    box_w = Inches(1.85)
    for i, (stage, col) in enumerate(zip(stages, colors_stage)):
        xl = Inches(0.25) + i * (box_w + Inches(0.12))
        add_rect(slide, xl, Inches(3.55), box_w, Inches(0.65), fill=col)
        add_text_box(slide, stage, xl, Inches(3.6), box_w, Inches(0.52),
                     font_size=Pt(12), bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(stages) - 1:
            arrow_x = xl + box_w + Inches(0.01)
            add_text_box(slide, "→", arrow_x, Inches(3.6), Inches(0.1), Inches(0.5),
                         font_size=Pt(16), bold=True, color=RED, align=PP_ALIGN.CENTER)

    add_section_box(slide, "PROCESS VARIABLES MONITORED",
        ["Basis Weight (GSM)   •   Setpoint (Ramping)   •   Stock Flow   •   Machine Speed",
         "Filler Flow   •   Steam Pressure   •   Moisture   •   Ash   •   Caliper"],
        Inches(0.25), Inches(4.42), W - Inches(0.5), Inches(1.25),
        title_size=Pt(12), bullet_size=Pt(12))

    _footer(slide, 2)

# ============================================================================
# SLIDE 3 — TECHNICAL APPROACH
# ============================================================================
def slide3(prs):
    slide = blank_slide(prs)
    add_slide_title(slide, "TECHNICAL APPROACH", "System Architecture & Technology Stack")

    # Left column — stack & pipeline
    LW = Inches(4.0)
    add_section_box(slide, "TECHNOLOGY STACK",
        ["Python 3.x + Pandas / NumPy",
         "Scikit-learn  (RF, ExtraTrees, HGB)",
         "XGBoost  (gradient-boosted trees)",
         "SHAP  (explainable AI)",
         "FastAPI  (REST API)",
         "Streamlit  (interactive dashboard)",
         "Plotly  (interactive charting)"],
        Inches(0.25), Inches(1.1), LW, Inches(2.5))

    add_section_box(slide, "KEY PROCESS VARIABLES",
        ["Basis Weight / Ramping Setpoint",
         "Stock Flow & Filler Flow",
         "Machine Speed  •  Steam Pressure",
         "Moisture  •  Ash  •  Caliper"],
        Inches(0.25), Inches(3.75), LW, Inches(1.85))

    # Centre — pipeline
    PL = Inches(4.45)
    stages = [
        ("Process-Informed Historical Data",    DARK),
        ("Preprocessing & Feature Engineering", RGBColor(0x33,0x44,0x66)),
        ("Correlation Discovery",               RGBColor(0x33,0x44,0x66)),
        ("Hybrid ML Prediction",                RED),
        ("3-Min Future Forecast + Risk Score",  RED),
        ("SHAP Explanation",                    RGBColor(0x00,0x66,0x44)),
        ("Historical Retrieval",                RGBColor(0x00,0x66,0x44)),
        ("Safe Setpoint Recommendation",        RGBColor(0x88,0x44,0x00)),
        ("What-If Validation",                  RGBColor(0x88,0x44,0x00)),
        ("Operator Decision",                   DARK),
    ]
    BH = Inches(0.38)
    BW = Inches(4.3)
    for i, (label, col) in enumerate(stages):
        yt = Inches(1.1) + i * (BH + Inches(0.05))
        add_rect(slide, PL, yt, BW, BH, fill=col)
        add_text_box(slide, label, PL, yt, BW, BH,
                     font_size=Pt(11), bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(stages) - 1:
            add_text_box(slide, "↓", PL + BW/2 - Inches(0.15), yt + BH, Inches(0.3), Inches(0.06),
                         font_size=Pt(9), color=RED, align=PP_ALIGN.CENTER)

    # Right screenshot placeholder
    screenshot_placeholder(slide, "Live Basis Weight / Setpoint Trajectory\nfrom Working Dashboard",
                           Inches(8.95), Inches(1.1), Inches(4.1), Inches(4.5))
    add_text_box(slide, "Working Prototype — Live Grade Transition Intelligence",
                 Inches(8.95), Inches(5.68), Inches(4.1), Inches(0.3),
                 font_size=Pt(8), color=MIDGRAY, italic=True, align=PP_ALIGN.CENTER)

    _footer(slide, 3)

# ============================================================================
# SLIDE 4 — FEASIBILITY & VIABILITY
# ============================================================================
def slide4(prs):
    slide = blank_slide(prs)
    add_slide_title(slide, "FEASIBILITY & VIABILITY", "Technical Readiness, Challenges & Risk Mitigation")

    add_section_box(slide, "FEASIBILITY",
        ["Software-based, scalable architecture",
         "Uses established ML / XAI libraries",
         "Can integrate with paper-machine process data via API",
         "Supports real-time inference (< 100 ms per prediction)",
         "Export to PDF for submission"],
        Inches(0.25), Inches(1.1), Inches(4.2), Inches(2.5))

    add_section_box(slide, "CHALLENGES",
        ["Limited real industrial training data",
         "Different machines may behave differently",
         "False alarms / model generalization risk",
         "Operator trust in AI recommendations",
         "Real-time data feed integration"],
        Inches(4.6), Inches(1.1), Inches(4.2), Inches(2.5))

    add_section_box(slide, "MITIGATION STRATEGIES",
        ["Retrain using real plant historical data",
         "Transition-level GroupKFold validation",
         "SHAP explanations for transparency",
         "Safety & recipe constraints enforced",
         "What-if validation before recommendation",
         "Human-in-the-loop operator approval"],
        Inches(9.05), Inches(1.1), Inches(4.05), Inches(2.5))

    # Prototype data disclaimer
    add_rect(slide, Inches(0.25), Inches(3.85), W - Inches(0.5), Inches(0.6),
             fill=RGBColor(0xFF,0xF4,0xF4), line_color=RED, line_width=Pt(1.5))
    add_text_box(slide,
                 "  ⚠  Prototype currently validated on \"process-informed synthetic historical grade-transition data.\"  "
                 "Results do not represent a specific Honeywell plant installation.",
                 Inches(0.35), Inches(3.87), W - Inches(0.7), Inches(0.55),
                 font_size=Pt(11), color=RGBColor(0xAA,0x00,0x00), italic=True)

    # Deployment path
    add_rect(slide, Inches(0.25), Inches(4.65), W - Inches(0.5), Inches(0.3), fill=DARK)
    add_text_box(slide, "DEPLOYMENT PATH",
                 Inches(0.4), Inches(4.67), Inches(4), Inches(0.26),
                 font_size=Pt(11), bold=True, color=WHITE)

    stages4 = ["Synthetic\nData Training", "Real Plant\nData Retrain", "API Integration\nwith DCS",
               "Operator\nDashboard", "Monitoring\n& Feedback"]
    bw4 = Inches(2.35)
    for i, s in enumerate(stages4):
        xl = Inches(0.25) + i * (bw4 + Inches(0.08))
        add_rect(slide, xl, Inches(5.08), bw4, Inches(0.7),
                 fill=[LIGHTGRAY, RGBColor(0xDD,0xEE,0xFF), RGBColor(0xCC,0xFF,0xEE),
                       RGBColor(0xFF,0xEE,0xCC), RGBColor(0xFF,0xCC,0xCC)][i])
        add_text_box(slide, s, xl, Inches(5.1), bw4, Inches(0.66),
                     font_size=Pt(10), bold=True, color=DARK, align=PP_ALIGN.CENTER)
        if i < 4:
            add_text_box(slide, "→", xl + bw4 - Inches(0.04), Inches(5.26), Inches(0.12), Inches(0.35),
                         font_size=Pt(14), color=RED, align=PP_ALIGN.CENTER)

    _footer(slide, 4)

# ============================================================================
# SLIDE 5 — WORKING PROTOTYPE & ARTIFACTS
# ============================================================================
def slide5(prs):
    slide = blank_slide(prs)
    add_slide_title(slide, "WORKING PROTOTYPE & ARTIFACTS", "End-to-End Software System — Screenshot Placeholders")

    titles5 = [
        ("Main Dashboard\n(Current BW, Setpoint, 3-min Prediction, Risk Level)",         Inches(0.25), Inches(1.1)),
        ("Process Intelligence\n(Correlation Heatmap, Feature Relationships)",            Inches(6.75), Inches(1.1)),
        ("SHAP Explainability\n(Top Prediction Contributors, Why Deviation is Predicted)", Inches(0.25), Inches(4.0)),
        ("AI Recommendation / What-If\n(No Action vs AI Action, Suggested Setpoints)",    Inches(6.75), Inches(4.0)),
    ]
    SW = Inches(6.2)
    SH = Inches(2.7)
    for label, xl, yt in titles5:
        screenshot_placeholder(slide, label, xl, yt, SW, SH)

    # Code snippet placeholder bottom strip
    add_rect(slide, Inches(0.25), Inches(6.88), W - Inches(0.5), Inches(0.25), fill=DARK)
    add_text_box(slide,
                 "[ Optional: Insert a clean code snippet — Hybrid Ensemble Prediction / SHAP / Recommendation Logic ]",
                 Inches(0.35), Inches(6.88), W - Inches(0.7), Inches(0.25),
                 font_size=Pt(9), color=RGBColor(0xAA,0xAA,0xAA), italic=True, align=PP_ALIGN.CENTER)

    add_text_box(slide, "End-to-End Working Software Prototype",
                 Inches(0.25), Inches(7.17), W - Inches(0.5), Inches(0.2),
                 font_size=Pt(9), color=MIDGRAY, italic=True, align=PP_ALIGN.CENTER)

    _footer(slide, 5)

# ============================================================================
# SLIDE 6 — RESEARCH & REFERENCES
# ============================================================================
def slide6(prs):
    slide = blank_slide(prs)
    add_slide_title(slide, "RESEARCH & REFERENCES", "Academic Foundation for AI-Powered Grade Change Intelligence")

    refs = [
        {
            "num": "01",
            "title": "Machine Learning for Paper Grammage Prediction Based on Sensor Measurements in Paper Mills",
            "author": "Hosny Abbas",
            "relevance": "ML-based paper grammage / Basis Weight prediction using paper-mill sensor measurements",
            "url": "https://arxiv.org/abs/1910.06908",
        },
        {
            "num": "02",
            "title": "XGBoost: A Scalable Tree Boosting System",
            "author": "Chen & Guestrin",
            "relevance": "Foundation for gradient-boosted tree prediction used in the hybrid ML architecture",
            "url": "https://arxiv.org/abs/1603.02754",
        },
        {
            "num": "03",
            "title": "A Unified Approach to Interpreting Model Predictions",
            "author": "Lundberg & Lee",
            "relevance": "Foundation of SHAP explainability used to identify important contributors to predicted deviations",
            "url": "https://arxiv.org/abs/1705.07874",
        },
    ]

    col_colors = [
        RGBColor(0x1A,0x1A,0x2E),
        RGBColor(0x88,0x00,0x00),
        RGBColor(0x00,0x55,0x44),
    ]
    BW = Inches(3.95)
    for i, ref in enumerate(refs):
        xl = Inches(0.25) + i * (BW + Inches(0.18))

        # header badge
        add_rect(slide, xl, Inches(1.1), BW, Inches(0.38), fill=col_colors[i])
        add_text_box(slide, f"[{ref['num']}]  {ref['author']}",
                     xl + Inches(0.08), Inches(1.12), BW - Inches(0.15), Inches(0.33),
                     font_size=Pt(12), bold=True, color=WHITE)

        add_rect(slide, xl, Inches(1.48), BW, Inches(2.8), fill=LIGHTGRAY)
        add_text_box(slide, ref["title"],
                     xl + Inches(0.1), Inches(1.52), BW - Inches(0.2), Inches(0.8),
                     font_size=Pt(11), bold=True, color=DARK)
        add_text_box(slide, f"Relevance:  {ref['relevance']}",
                     xl + Inches(0.1), Inches(2.36), BW - Inches(0.2), Inches(0.9),
                     font_size=Pt(10), color=MIDGRAY)
        add_text_box(slide, ref["url"],
                     xl + Inches(0.1), Inches(3.3), BW - Inches(0.2), Inches(0.3),
                     font_size=Pt(9), color=RGBColor(0x00,0x55,0xAA), italic=True)

    # Our Research Extension box
    add_rect(slide, Inches(0.25), Inches(4.45), W - Inches(0.5), Inches(0.3), fill=DARK)
    add_text_box(slide, "OUR RESEARCH EXTENSION",
                 Inches(0.4), Inches(4.47), Inches(4), Inches(0.26),
                 font_size=Pt(11), bold=True, color=WHITE)

    ext_stages = [
        "Existing\nResearch",
        "Paper Process\nUnderstanding",
        "ML Prediction\n+ XAI",
        "OUR SOLUTION",
        "3-Min Warning\n+ Correlation",
        "SHAP +\nHistorical Intel.",
        "Safe Recommend.\n+ What-If",
    ]
    ext_cols = [DARK, RGBColor(0x33,0x44,0x66), RGBColor(0x33,0x44,0x66),
                RED,  RGBColor(0x00,0x66,0x44), RGBColor(0x00,0x66,0x44),
                RGBColor(0x88,0x44,0x00)]
    bw6 = Inches(1.76)
    for i, (s, col) in enumerate(zip(ext_stages, ext_cols)):
        xl = Inches(0.25) + i * (bw6 + Inches(0.06))
        add_rect(slide, xl, Inches(4.85), bw6, Inches(0.85), fill=col)
        add_text_box(slide, s, xl, Inches(4.87), bw6, Inches(0.82),
                     font_size=Pt(10), bold=(s=="OUR SOLUTION"), color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(ext_stages) - 1:
            add_text_box(slide, "→", xl + bw6 - Inches(0.02), Inches(5.08), Inches(0.1), Inches(0.4),
                         font_size=Pt(12), color=RED, align=PP_ALIGN.CENTER)

    add_text_box(slide,
                 "Note: URLs above are clickable in the PPTX version. QR codes may be added manually if desired.",
                 Inches(0.25), Inches(5.88), W - Inches(0.5), Inches(0.25),
                 font_size=Pt(9), color=MIDGRAY, italic=True, align=PP_ALIGN.CENTER)

    _footer(slide, 6)

# ============================================================================
# Footer
# ============================================================================
def _footer(slide, slide_num):
    add_rect(slide, Inches(0), Inches(7.22), W, Inches(0.28), fill=DARK)
    add_text_box(slide, f"Honeywell Hackathon  |  PS #05  |  A RATNAM VINODKUMAR  |  23011A6651",
                 Inches(0.25), Inches(7.23), Inches(11), Inches(0.24),
                 font_size=Pt(8.5), color=LIGHTGRAY)
    add_text_box(slide, f"{slide_num} / 6",
                 W - Inches(1.0), Inches(7.23), Inches(0.8), Inches(0.24),
                 font_size=Pt(8.5), color=LIGHTGRAY, align=PP_ALIGN.RIGHT)

# ============================================================================
# BUILD & SAVE
# ============================================================================
def main():
    prs = new_prs()
    slide1(prs)
    slide2(prs)
    slide3(prs)
    slide4(prs)
    slide5(prs)
    slide6(prs)

    out_dir = Path("c:/Users/praka/Downloads/vinod/AI_grade_challenge/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "Honeywell_Hackathon_PS05_RATNAM_VINODKUMAR.pptx"
    prs.save(str(out_path))
    print(f"Presentation saved:\n  {out_path}")
    print(f"  {len(prs.slides)} slides")

if __name__ == "__main__":
    main()
