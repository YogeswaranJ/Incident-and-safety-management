"""Central configuration, constants, RBAC matrix, and safety taxonomy."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STANDARDS_DIR = BASE_DIR / "safety_standards"
CHROMA_DIR = BASE_DIR / "chroma_db"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = MODELS_DIR / "charts"
OUTPUT_DIR = BASE_DIR / "output"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

for _d in [
    DATA_DIR,
    STANDARDS_DIR,
    CHROMA_DIR,
    MODELS_DIR,
    CHARTS_DIR,
    OUTPUT_DIR,
    OUTPUT_DIR / "5why",
    OUTPUT_DIR / "fishbone",
    OUTPUT_DIR / "capa",
    OUTPUT_DIR / "safety_bulletins",
    OUTPUT_DIR / "toolbox_talks",
    OUTPUT_DIR / "audit_summaries",
    OUTPUT_DIR / "feedback_summaries",
    REPORTS_DIR,
    LOGS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

ENV_PATH = BASE_DIR / ".env"
ENV_LOADED = load_dotenv(ENV_PATH) if ENV_PATH.exists() else False

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'safety_system.db').as_posix()}")

def has_valid_openai_key() -> bool:
    """Return True only when a non-placeholder OpenAI API key is configured."""
    return bool(
        OPENAI_API_KEY
        and OPENAI_API_KEY != "your_openai_api_key_here"
        and OPENAI_API_KEY.startswith("sk-")
    )

# Incident & Safety Taxonomy
INCIDENT_TYPES = ["Injury", "NearMiss", "PropertyDamage", "Environmental", "Vehicle"]
SEVERITY_LEVELS = ["FirstAid", "Recordable", "LostTime", "Fatality"]
ROOT_CAUSE_CATEGORIES = ["Human", "Equipment", "Process", "Environment", "Management"]
HAZARD_CATEGORIES = ["Physical", "Chemical", "Ergonomic", "Biological", "Psychosocial"]
AREA_TYPES = ["Production", "Storage", "Office", "Loading", "Maintenance"]
RISK_TIERS = ["Low", "Med", "High", "Critical"]
BODY_PARTS = [
    "Hand/Fingers",
    "Back/Spine",
    "Eye/Face",
    "Foot/Ankle",
    "Knee/Leg",
    "Shoulder/Arm",
    "Head",
    "Respiratory",
    "Multiple",
]

# 7-State Investigation Workflow State Machine
INVESTIGATION_STATES = [
    "REPORTED",
    "TRIAGED",
    "INVESTIGATING",
    "ROOT_CAUSE",
    "CAPA_ASSIGNED",
    "VERIFIED",
    "CLOSED",
]

VALID_STATE_TRANSITIONS = {
    "REPORTED": ["TRIAGED"],
    "TRIAGED": ["INVESTIGATING"],
    "INVESTIGATING": ["ROOT_CAUSE"],
    "ROOT_CAUSE": ["CAPA_ASSIGNED"],
    "CAPA_ASSIGNED": ["VERIFIED"],
    "VERIFIED": ["CLOSED"],
    "CLOSED": [],
}

# Severity classification guidance rules
SEVERITY_KEYWORDS = {
    "Fatality": ["fatal", "fatality", "death", "deceased", "cardiac arrest", "crushed fatal"],
    "LostTime": ["lost time", "fracture", "amputation", "hospitalized", "days away", "concussion", "severe burn"],
    "Recordable": ["recordable", "stitches", "sutures", "prescription", "restricted duty", "sprain", "laceration", "osha recordable"],
    "FirstAid": ["first aid", "bandage", "ice pack", "minor scrape", "bruise", "antiseptic", "minor cut"],
}

# Role-Based Access Control (RBAC)
ROLES = ["Worker", "Supervisor", "Safety Officer", "EHS Head", "Auditor", "Admin"]

ALL_TABS = [
    "Dashboard",
    "Incidents",
    "Near-Misses",
    "Investigations",
    "CAPA",
    "Hazards",
    "Safety Q&A",
    "Training",
    "PPE",
    "Audits",
    "Analytics",
    "Reports",
    "Admin",
]

ROLE_PERMISSIONS = {
    "Worker": {
        "tabs": ["Dashboard", "Incidents", "Near-Misses", "Hazards", "Safety Q&A", "Training", "PPE"],
        "scope": "own_records",
        "can_report_incident": True,
        "can_report_nearmiss": True,
        "can_advance_investigation": False,
        "can_edit_capa": False,
        "can_edit_config": False,
        "rag_access": ["public", "area_sop"],
    },
    "Supervisor": {
        "tabs": ["Dashboard", "Incidents", "Near-Misses", "Investigations", "CAPA", "Hazards", "Safety Q&A", "Training", "PPE"],
        "scope": "own_team",
        "can_report_incident": True,
        "can_report_nearmiss": True,
        "can_advance_investigation": True,
        "can_edit_capa": True,
        "can_edit_config": False,
        "rag_access": ["public", "area_sop", "team_sop"],
    },
    "Safety Officer": {
        "tabs": ["Dashboard", "Incidents", "Near-Misses", "Investigations", "CAPA", "Hazards", "Safety Q&A", "Training", "PPE", "Audits", "Analytics", "Reports"],
        "scope": "all_incidents",
        "can_report_incident": True,
        "can_report_nearmiss": True,
        "can_advance_investigation": True,
        "can_edit_capa": True,
        "can_edit_config": False,
        "rag_access": ["public", "area_sop", "team_sop", "officer_sop"],
    },
    "EHS Head": {
        "tabs": ALL_TABS,
        "scope": "all_plus_confidential",
        "can_report_incident": True,
        "can_report_nearmiss": True,
        "can_advance_investigation": True,
        "can_edit_capa": True,
        "can_edit_config": True,
        "rag_access": ["public", "area_sop", "team_sop", "officer_sop", "confidential_audit"],
    },
    "Auditor": {
        "tabs": ["Dashboard", "Incidents", "Investigations", "CAPA", "Hazards", "Safety Q&A", "Training", "PPE", "Audits", "Analytics", "Reports"],
        "scope": "read_only",
        "can_report_incident": False,
        "can_report_nearmiss": False,
        "can_advance_investigation": False,
        "can_edit_capa": False,
        "can_edit_config": False,
        "rag_access": ["public", "area_sop", "team_sop", "officer_sop", "confidential_audit"],
    },
    "Admin": {
        "tabs": ALL_TABS,
        "scope": "all_admin",
        "can_report_incident": True,
        "can_report_nearmiss": True,
        "can_advance_investigation": True,
        "can_edit_capa": True,
        "can_edit_config": True,
        "rag_access": ["public", "area_sop", "team_sop", "officer_sop", "confidential_audit"],
    },
}

