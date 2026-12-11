"""Incident/Near-Miss intake, duplicate detection, 7-state investigation machine, hazards, and RBAC."""

from __future__ import annotations

from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from src.config import (
    BODY_PARTS,
    DATA_DIR,
    INCIDENT_TYPES,
    INVESTIGATION_STATES,
    ROLE_PERMISSIONS,
    SEVERITY_KEYWORDS,
    SEVERITY_LEVELS,
    VALID_STATE_TRANSITIONS,
)
from src.database import log_audit_event


class SafetyWorkflowError(Exception):
    """Domain validation or RBAC error raised for invalid operations."""


def check_rbac(role: str, action: str, target_tab: str | None = None) -> tuple[bool, str]:
    """Verify whether the current role is allowed to perform an action or open a tab."""
    perms = ROLE_PERMISSIONS.get(role)
    if not perms:
        return False, f"Unknown role '{role}'."
    if target_tab and target_tab not in perms["tabs"]:
        log_audit_event(role, role, "RBAC_BLOCKED", "Tab", target_tab, status="DENIED", details=f"Role {role} attempted to access {target_tab}")
        return False, f"Access denied: role '{role}' cannot access '{target_tab}'."
    if action and action in perms and not perms[action]:
        log_audit_event(role, role, "RBAC_BLOCKED", "Action", action, status="DENIED", details=f"Role {role} attempted forbidden action {action}")
        return False, f"Access denied: role '{role}' does not have permission for '{action}'."
    return True, "OK"


def scope_dataframe_by_role(df: pd.DataFrame, role: str, user_id: str = "EMP-0001", team_area_id: str = "AREA-001") -> pd.DataFrame:
    """Scope incidents or records according to role permissions."""
    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Worker"])
    scope = perms["scope"]
    if df.empty:
        return df
    if scope == "own_records":
        if "reported_by" in df.columns and "employee_id" in df.columns:
            return df[(df["reported_by"] == user_id) | (df["employee_id"] == user_id)].copy()
        if "emp_id" in df.columns:
            return df[df["emp_id"] == user_id].copy()
        if "reported_by" in df.columns:
            return df[df["reported_by"] == user_id].copy()
    elif scope == "own_team":
        if "area_id" in df.columns:
            return df[df["area_id"] == team_area_id].copy()
    return df.copy()


def validate_severity_rules(severity: str, description: str, inc_type: str, body_part: str = "") -> tuple[bool, str]:
    """Validate severity enum, description minimum length, and injury body_part requirement."""
    if len(description.strip()) < 15:
        return False, "Description must be at least 15 characters long."
    if inc_type not in INCIDENT_TYPES:
        return False, f"Invalid incident type '{inc_type}'. Allowed: {', '.join(INCIDENT_TYPES)}."
    if severity not in SEVERITY_LEVELS:
        return False, f"Invalid severity '{severity}'. Allowed: {', '.join(SEVERITY_LEVELS)}."
    if inc_type == "Injury" and (not body_part or body_part not in BODY_PARTS):
        return False, "Injury incidents require a valid affected body_part."

    desc_l = description.lower()
    # Rule consistency check: prevent severe mismatch (e.g., fatality keywords marked FirstAid)
    if any(k in desc_l for k in SEVERITY_KEYWORDS["Fatality"]) and severity == "FirstAid":
        return False, "Severity classification rule violation: fatal keywords cannot be classified as FirstAid."
    if any(k in desc_l for k in SEVERITY_KEYWORDS["LostTime"]) and severity == "FirstAid":
        return False, "Severity classification rule violation: lost-time/hospitalization keywords require Recordable or LostTime."
    return True, "OK"


def detect_duplicate_incident(
    area_id: str,
    inc_type: str,
    description: str,
    reported_at: datetime | None = None,
    similarity_threshold: float = 0.72,
) -> tuple[bool, str | None]:
    """Flag potential duplicate incident in same area + type within 24h with similar description."""
    inc_path = DATA_DIR / "incidents.csv"
    if not inc_path.exists():
        return False, None
    df = pd.read_csv(inc_path)
    ref_time = reported_at or datetime.now()
    cutoff = ref_time - timedelta(hours=24)

    subset = df[(df["area_id"] == area_id) & (df["type"] == inc_type)].copy()
    if subset.empty:
        return False, None
    subset["dt"] = pd.to_datetime(subset["reported_at"], errors="coerce")
    recent = subset[subset["dt"] >= cutoff]
    desc_norm = description.strip().lower()
    for _, row in recent.iterrows():
        ratio = SequenceMatcher(None, desc_norm, str(row["description"]).strip().lower()).ratio()
        if ratio >= similarity_threshold:
            return True, str(row["incident_id"])
    return False, None


def create_incident(
    payload: dict[str, Any],
    actor_role: str = "Worker",
    actor_id: str = "EMP-0001",
    allow_duplicate_override: bool = False,
) -> dict[str, Any]:
    """Validate and persist a new incident report, handling missing witness gracefully."""
    ok, msg = check_rbac(actor_role, "can_report_incident")
    if not ok:
        raise SafetyWorkflowError(msg)

    inc_type = payload.get("type", "Injury")
    severity = payload.get("severity", "FirstAid")
    description = str(payload.get("description", "")).strip()
    body_part = str(payload.get("body_part", "")).strip()
    area_id = str(payload.get("area_id", "AREA-001")).strip()
    shift_id = str(payload.get("shift_id", "SHF-1")).strip()
    emp_id = str(payload.get("employee_id", "")).strip()
    immediate_actions = str(payload.get("immediate_actions", "")).strip() or "Area secured; supervisor notified."
    witnesses = str(payload.get("witnesses", "")).strip()
    photos_stub = str(payload.get("photos_stub", "")).strip()

    valid, vmsg = validate_severity_rules(severity, description, inc_type, body_part)
    if not valid:
        log_audit_event(actor_role, actor_id, "CREATE_INCIDENT_REJECTED", "Incident", "NEW", status="FAILED", details=vmsg)
        raise SafetyWorkflowError(vmsg)

    is_dup, dup_id = detect_duplicate_incident(area_id, inc_type, description)
    if is_dup and not allow_duplicate_override:
        log_audit_event(actor_role, actor_id, "DUPLICATE_INCIDENT_FLAGGED", "Incident", str(dup_id), status="WARNING", details="Potential duplicate within 24h")
        raise SafetyWorkflowError(f"Potential duplicate incident detected ({dup_id}) in {area_id} within 24 hours.")

    warnings: list[str] = []
    if not witnesses:
        witnesses = "NONE_REPORTED (Witness statement pending follow-up)"
        warnings.append("No witness listed; flagged for supervisor follow-up.")

    inc_path = DATA_DIR / "incidents.csv"
    df = pd.read_csv(inc_path)
    new_id = f"INC-{len(df) + 1:05d}"
    now_dt = datetime.now()

    new_row = {
        "incident_id": new_id,
        "type": inc_type,
        "reported_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "reported_by": actor_id,
        "area_id": area_id,
        "employee_id": emp_id,
        "shift_id": shift_id,
        "description": description,
        "severity": severity,
        "body_part": body_part if inc_type == "Injury" else "",
        "immediate_actions": immediate_actions,
        "witnesses": witnesses,
        "photos_stub": photos_stub or f"photo_{new_id.lower()}.jpg",
        "status": "REPORTED",
        "root_cause_category": payload.get("root_cause_category", "Process"),
        "prior_incidents_employee": int(payload.get("prior_incidents_employee", 0)),
        "prior_incidents_area": int(len(df[df["area_id"] == area_id])),
        "employee_tenure_years": float(payload.get("employee_tenure_years", 2.0)),
        "is_first_incident": int(payload.get("prior_incidents_employee", 0) == 0),
        "time_of_day": now_dt.hour,
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(inc_path, index=False)

    log_audit_event(
        actor_role,
        actor_id,
        "CREATE_INCIDENT",
        "Incident",
        new_id,
        status="SUCCESS",
        details=f"Type={inc_type}, Severity={severity}, Area={area_id}",
    )
    return {"incident": new_row, "warnings": warnings}


def transition_investigation_state(
    incident_id: str,
    target_state: str,
    actor_role: str,
    actor_id: str,
    investigation_started: bool = True,
    root_cause_summary: str = "",
    capa_assigned: bool = False,
    verified_notes: str = "",
) -> dict[str, Any]:
    """Advance incident through 7-state machine with prerequisite & closed-edit validation."""
    ok, msg = check_rbac(actor_role, "can_advance_investigation")
    if not ok:
        raise SafetyWorkflowError(msg)

    if target_state not in INVESTIGATION_STATES:
        raise SafetyWorkflowError(f"Invalid target state '{target_state}'.")

    inc_path = DATA_DIR / "incidents.csv"
    df = pd.read_csv(inc_path)
    match = df.index[df["incident_id"] == incident_id].tolist()
    if not match:
        raise SafetyWorkflowError(f"Incident '{incident_id}' not found.")
    idx = match[0]
    current_state = str(df.loc[idx, "status"])

    if current_state == "CLOSED":
        log_audit_event(actor_role, actor_id, "CLOSED_INCIDENT_EDIT_BLOCKED", "Incident", incident_id, status="DENIED", details="Attempted to modify closed incident")
        raise SafetyWorkflowError(f"Incident '{incident_id}' is CLOSED and locked against edits.")

    allowed = VALID_STATE_TRANSITIONS.get(current_state, [])
    if target_state not in allowed:
        raise SafetyWorkflowError(
            f"Invalid state transition: {current_state} -> {target_state}. Allowed next state: {allowed}."
        )

    # Prerequisite checks per Step 4
    inv_path = DATA_DIR / "investigations.csv"
    inv_df = pd.read_csv(inv_path)
    has_inv = not inv_df[inv_df["incident_id"] == incident_id].empty

    if target_state == "ROOT_CAUSE" and not (has_inv or investigation_started):
        raise SafetyWorkflowError("Cannot move to ROOT_CAUSE without an active investigation started.")
    if target_state == "CAPA_ASSIGNED" and not root_cause_summary.strip() and not has_inv:
        raise SafetyWorkflowError("Cannot assign CAPA before root cause summary is documented.")
    if target_state == "VERIFIED" and not capa_assigned:
        # Check CAPA table
        capa_df = pd.read_csv(DATA_DIR / "corrective_actions.csv")
        inv_ids = inv_df[inv_df["incident_id"] == incident_id]["investigation_id"].tolist()
        if not inv_ids or capa_df[capa_df["investigation_id"].isin(inv_ids)].empty:
            raise SafetyWorkflowError("Cannot mark VERIFIED without assigned CAPA actions.")
    if target_state == "CLOSED" and not verified_notes.strip():
        verified_notes = "Verification confirmed by Safety Officer / Supervisor."

    # Create investigation record when moving to INVESTIGATING if absent
    if target_state == "INVESTIGATING" and not has_inv:
        new_inv = {
            "investigation_id": f"INV-{len(inv_df) + 1:05d}",
            "incident_id": incident_id,
            "lead_investigator_id": actor_id,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "completed_at": "",
            "methodology": "5Why",
            "root_cause_summary": root_cause_summary or "Investigation initiated.",
            "root_cause_category": str(df.loc[idx, "root_cause_category"] or "Process"),
        }
        inv_df = pd.concat([inv_df, pd.DataFrame([new_inv])], ignore_index=True)
        inv_df.to_csv(inv_path, index=False)

    df.loc[idx, "status"] = target_state
    df.to_csv(inc_path, index=False)

    log_audit_event(
        actor_role,
        actor_id,
        "STATE_TRANSITION",
        "Incident",
        incident_id,
        status="SUCCESS",
        details=f"{current_state} -> {target_state}",
    )
    return {"incident_id": incident_id, "previous_state": current_state, "new_state": target_state}


def create_near_miss(payload: dict[str, Any], actor_role: str = "Worker", actor_id: str = "EMP-0001") -> dict[str, Any]:
    """Create a near-miss record with optional anonymous reporting."""
    ok, msg = check_rbac(actor_role, "can_report_nearmiss")
    if not ok:
        raise SafetyWorkflowError(msg)

    desc = str(payload.get("description", "")).strip()
    if len(desc) < 10:
        raise SafetyWorkflowError("Near-miss description must be at least 10 characters.")

    is_anon = bool(payload.get("is_anonymous", False))
    area_id = str(payload.get("area_id", "AREA-001"))
    nm_path = DATA_DIR / "near_misses.csv"
    df = pd.read_csv(nm_path)
    new_id = f"NM-{len(df) + 1:05d}"

    new_row = {
        "near_miss_id": new_id,
        "reported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reported_by": "ANONYMOUS" if is_anon else actor_id,
        "area_id": area_id,
        "near_miss_type": payload.get("near_miss_type", "Slip/Trip Spill"),
        "description": desc,
        "potential_severity": payload.get("potential_severity", "Recordable"),
        "is_anonymous": is_anon,
        "reporter_tenure_years": float(payload.get("reporter_tenure_years", 2.0)),
        "days_since_last_incident_area": int(payload.get("days_since_last_incident_area", 14)),
        "near_miss_frequency_area_30d": int(payload.get("near_miss_frequency_area_30d", 10)),
        "hazards_open_area": int(payload.get("hazards_open_area", 5)),
        "led_to_recordable_30d": 0,
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(nm_path, index=False)
    log_audit_event(actor_role, actor_id, "CREATE_NEAR_MISS", "NearMiss", new_id, status="SUCCESS", details=f"Area={area_id}, Anon={is_anon}")
    return new_row


def create_hazard(payload: dict[str, Any], actor_role: str = "Worker", actor_id: str = "EMP-0001") -> dict[str, Any]:
    """Register a hazard with risk_score = likelihood * severity (1-25)."""
    likelihood = int(payload.get("likelihood", 3))
    impact = int(payload.get("impact", 3))
    risk_score = max(1, min(25, likelihood * impact))
    desc = str(payload.get("description", "")).strip()
    if len(desc) < 10:
        raise SafetyWorkflowError("Hazard description must be at least 10 characters.")

    haz_path = DATA_DIR / "hazards.csv"
    df = pd.read_csv(haz_path)
    new_id = f"HAZ-{len(df) + 1:05d}"
    new_row = {
        "hazard_id": new_id,
        "area_id": str(payload.get("area_id", "AREA-001")),
        "category": str(payload.get("category", "Physical")),
        "description": desc,
        "risk_score": risk_score,
        "status": "Open",
        "owner_id": str(payload.get("owner_id", actor_id)),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(haz_path, index=False)
    log_audit_event(actor_role, actor_id, "CREATE_HAZARD", "Hazard", new_id, status="SUCCESS", details=f"RiskScore={risk_score}")
    return new_row

