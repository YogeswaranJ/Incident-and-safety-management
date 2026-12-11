"""Generate clean Flowchart and System Architecture diagrams for Section 9 of the Project Report."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import CHARTS_DIR


def _draw_box(ax, x, y, w, h, text, fc="#eef2ff", ec="#4f46e5", tc="#0f172a", fontsize=9.5, bold=True):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=tc,
        wrap=True,
    )


def _arrow(ax, x1, y1, x2, y2, color="#334155"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=2, shrinkB=2),
    )


def build_flowchart():
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "SafetyGuard AI — End-to-End Safety Incident & Investigation Flowchart", ha="center", va="center", fontsize=13, fontweight="bold", color="#1e293b")

    _draw_box(ax, 0.34, 0.85, 0.32, 0.075, "1. Incident / Near-Miss Intake\n(Worker / Supervisor / QR Kiosk)", fc="#e0f2fe", ec="#0284c7")
    _draw_box(ax, 0.34, 0.72, 0.32, 0.08, "2. Validation & Duplicate Gate\n(Desc >= 15 chars, Body Part, 24h Dup)", fc="#fef3c7", ec="#d97706")
    _draw_box(ax, 0.05, 0.56, 0.27, 0.09, "3A. XGBoost Severity\nClassifier + SHAP Top-5", fc="#eef2ff", ec="#4f46e5")
    _draw_box(ax, 0.365, 0.56, 0.27, 0.09, "3B. Hybrid Root Cause\n(XGBoost + GenAI Fallback)", fc="#eef2ff", ec="#4f46e5")
    _draw_box(ax, 0.68, 0.56, 0.27, 0.09, "3C. Near-Miss Risk Scorer\n& KMeans Pattern Detector", fc="#eef2ff", ec="#4f46e5")

    _draw_box(ax, 0.08, 0.39, 0.38, 0.095, "4. 7-State Investigation Workflow\nREPORTED -> TRIAGED -> INVESTIGATING ->\nROOT_CAUSE -> CAPA_ASSIGNED -> VERIFIED -> CLOSED", fc="#f1f5f9", ec="#475569", fontsize=8.5)
    _draw_box(ax, 0.54, 0.39, 0.38, 0.095, "5. GenAI Co-Pilot & ChromaDB RAG\n5-Why | 6M Fishbone | CAPA Plan |\nSafety Bulletin | OSHA/ISO Citations", fc="#ecfdf5", ec="#059669", fontsize=8.8)

    _draw_box(ax, 0.14, 0.21, 0.30, 0.085, "6. Compliance & Alerting\nTraining (30/14/7d), PPE, Audits", fc="#fff1f2", ec="#e11d48")
    _draw_box(ax, 0.56, 0.21, 0.30, 0.085, "7. Analytics, What-If & ROI\nArea Risk Rank & Monthly PDF", fc="#eff6ff", ec="#2563eb")

    _draw_box(ax, 0.26, 0.05, 0.48, 0.08, "8. Immutable Audit & GenAI Governance Logs\n(SQLite DB + audit_log.csv + genai_log.csv)", fc="#f8fafc", ec="#334155")

    _arrow(ax, 0.50, 0.85, 0.50, 0.80)
    _arrow(ax, 0.42, 0.72, 0.185, 0.65)
    _arrow(ax, 0.50, 0.72, 0.50, 0.65)
    _arrow(ax, 0.58, 0.72, 0.815, 0.65)

    _arrow(ax, 0.185, 0.56, 0.27, 0.485)
    _arrow(ax, 0.50, 0.56, 0.35, 0.485)
    _arrow(ax, 0.50, 0.56, 0.68, 0.485)
    _arrow(ax, 0.815, 0.56, 0.73, 0.485)

    _arrow(ax, 0.27, 0.39, 0.29, 0.295)
    _arrow(ax, 0.73, 0.39, 0.71, 0.295)
    _arrow(ax, 0.29, 0.21, 0.40, 0.13)
    _arrow(ax, 0.71, 0.21, 0.60, 0.13)

    p = CHARTS_DIR / "flowchart_diagram.png"
    fig.tight_layout()
    fig.savefig(p, dpi=240)
    plt.close(fig)
    return str(p)


def build_architecture():
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "SafetyGuard AI — Layered System Architecture", ha="center", va="center", fontsize=13, fontweight="bold", color="#1e293b")

    # Layer 1: Presentation
    _draw_box(ax, 0.04, 0.79, 0.92, 0.12, "PRESENTATION & RBAC LAYER (Streamlit Clean Web UI)\n13 Role-Scoped Tabs: Dashboard | Incidents (+Live Sim) | Near-Misses | Investigations | CAPA | Hazards\nSafety Q&A | Training | PPE | Audits | Analytics (+What-If & ROI) | Reports | Admin", fc="#eef2ff", ec="#4f46e5", fontsize=9.2)

    # Layer 2: Workflow & Governance
    _draw_box(ax, 0.04, 0.60, 0.44, 0.13, "WORKFLOW & RBAC ENGINE (src/workflows.py)\n- 6-Role Access Control (Worker..Admin)\n- 7-State Machine + Closed Lock\n- Duplicate 24h & Severity Validation", fc="#e0f2fe", ec="#0284c7", fontsize=8.8)
    _draw_box(ax, 0.52, 0.60, 0.44, 0.13, "HIERARCHY & COMPLIANCE (src/hierarchy.py)\n- NetworkX Graph (Site->Bldg->Area->Zone->WS)\n- Area Composite Risk Score & Ranking\n- Training/PPE Alerts, What-If & Safety ROI", fc="#e0f2fe", ec="#0284c7", fontsize=8.8)

    # Layer 3: AI/ML & RAG
    _draw_box(ax, 0.04, 0.37, 0.30, 0.17, "PREDICTIVE ML + SHAP\n(src/ml_models.py)\n- XGBoost Severity (Multi-class)\n- XGBoost 30d Risk (Binary)\n- Hybrid Root Cause Classifier\n- KMeans Near-Miss Patterns\n- SHAP TreeExplainer", fc="#fef3c7", ec="#d97706", fontsize=8.4)
    _draw_box(ax, 0.36, 0.37, 0.28, 0.17, "REGULATORY RAG ENGINE\n(src/rag_engine.py)\n- pdfplumber Ingestion (22 PDFs)\n- ChromaDB Persistent Store\n- RBAC Metadata Filtering\n- MMR Re-ranking + Citations", fc="#ecfdf5", ec="#059669", fontsize=8.4)
    _draw_box(ax, 0.66, 0.37, 0.30, 0.17, "GENAI CO-PILOT\n(src/genai_service.py)\n- 5-Why & 6M Fishbone JSON\n- CAPA + Safety Bulletins\n- Toolbox Talks & Audit Summary\n- Monthly PDF Narrative (No PII)", fc="#fae8ff", ec="#a21caf", fontsize=8.4)

    # Layer 4: Data & Persistence
    _draw_box(ax, 0.04, 0.15, 0.92, 0.16, "DATA, VECTOR & PERSISTENCE LAYER\nSQLite + SQLAlchemy (safety_system.db)  |  ChromaDB (/chroma_db/)  |  Joblib Models (/models/)\n14 CSV Datasets (/data/: 10k Incidents, 20k Near-Misses, 15k Hazards, 25k CAPAs, 50k Training, 10k PPE, 2k Audits)\nSafety Standard PDFs (/safety_standards/)  |  Markdown/PDF Outputs (/output/, /reports/)  |  Audit & GenAI Logs (/logs/)", fc="#f1f5f9", ec="#475569", fontsize=8.6)

    # Arrows
    _arrow(ax, 0.26, 0.79, 0.26, 0.73)
    _arrow(ax, 0.74, 0.79, 0.74, 0.73)
    _arrow(ax, 0.20, 0.60, 0.19, 0.54)
    _arrow(ax, 0.50, 0.60, 0.50, 0.54)
    _arrow(ax, 0.80, 0.60, 0.81, 0.54)
    _arrow(ax, 0.19, 0.37, 0.19, 0.31)
    _arrow(ax, 0.50, 0.37, 0.50, 0.31)
    _arrow(ax, 0.81, 0.37, 0.81, 0.31)

    p = CHARTS_DIR / "system_architecture_diagram.png"
    fig.tight_layout()
    fig.savefig(p, dpi=240)
    plt.close(fig)
    return str(p)


if __name__ == "__main__":
    print(build_flowchart())
    print(build_architecture())

