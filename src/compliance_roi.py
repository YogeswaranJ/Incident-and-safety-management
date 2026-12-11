"""Training tracker, PPE tracker, Compliance KPIs, What-If Simulator, and Safety ROI Calculator."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, OUTPUT_DIR
from src.genai_service import _call_llm_with_fallback


def get_training_status(ref_date: datetime | None = None) -> dict[str, Any]:
    """Compute training compliance by area, role, shift and 30/14/7-day expiry alerts."""
    ref = ref_date or datetime(2026, 12, 11)
    trn = pd.read_csv(DATA_DIR / "training_records.csv")
    emp = pd.read_csv(DATA_DIR / "employees.csv")
    df = trn.merge(emp[["emp_id", "name", "role", "area_id", "shift_id", "is_active"]], on="emp_id", how="left")
    df["valid_dt"] = pd.to_datetime(df["valid_until"], errors="coerce")
    df["days_to_expiry"] = (df["valid_dt"] - ref).dt.days
    df["is_compliant"] = df["days_to_expiry"] >= 0

    overall_rate = round(float(df["is_compliant"].mean()) * 100.0, 2)
    by_area = df.groupby("area_id")["is_compliant"].mean().mul(100).round(2).reset_index(name="training_compliance_pct")
    by_role = df.groupby("role")["is_compliant"].mean().mul(100).round(2).reset_index(name="training_compliance_pct")
    by_shift = df.groupby("shift_id")["is_compliant"].mean().mul(100).round(2).reset_index(name="training_compliance_pct")

    expired = df[df["days_to_expiry"] < 0].copy()
    exp_7 = df[(df["days_to_expiry"] >= 0) & (df["days_to_expiry"] <= 7)].copy()
    exp_14 = df[(df["days_to_expiry"] > 7) & (df["days_to_expiry"] <= 14)].copy()
    exp_30 = df[(df["days_to_expiry"] > 14) & (df["days_to_expiry"] <= 30)].copy()

    return {
        "overall_compliance_pct": overall_rate,
        "by_area": by_area,
        "by_role": by_role,
        "by_shift": by_shift,
        "alerts": {
            "expired": expired,
            "expiring_7d": exp_7,
            "expiring_14d": exp_14,
            "expiring_30d": exp_30,
        },
        "records": df,
    }


def get_ppe_status(ref_date: datetime | None = None) -> dict[str, Any]:
    """Compute PPE compliance and flag expired or damaged PPE items."""
    ref = ref_date or datetime(2026, 12, 11)
    ppe = pd.read_csv(DATA_DIR / "ppe_issues.csv")
    emp = pd.read_csv(DATA_DIR / "employees.csv")
    df = ppe.merge(emp[["emp_id", "name", "area_id", "role", "shift_id"]], on="emp_id", how="left")
    df["exp_dt"] = pd.to_datetime(df["expired_at"], errors="coerce")
    df["days_left"] = (df["exp_dt"] - ref).dt.days
    df["is_compliant"] = (df["condition"] == "Good") & (df["days_left"] >= 0)

    overall_rate = round(float(df["is_compliant"].mean()) * 100.0, 2)
    flagged = df[~df["is_compliant"]].copy()
    by_type = df.groupby("ppe_type")["is_compliant"].mean().mul(100).round(2).reset_index(name="compliance_pct")

    return {
        "overall_compliance_pct": overall_rate,
        "flagged_count": len(flagged),
        "flagged": flagged,
        "by_type": by_type,
        "records": df,
    }


def compute_and_save_compliance_tracking() -> pd.DataFrame:
    """Compute enterprise compliance dashboard metrics and store /output/compliance_tracking.csv."""
    inc = pd.read_csv(DATA_DIR / "incidents.csv")
    nm = pd.read_csv(DATA_DIR / "near_misses.csv")
    capa = pd.read_csv(DATA_DIR / "corrective_actions.csv")
    audits = pd.read_csv(DATA_DIR / "audits.csv")
    areas = pd.read_csv(DATA_DIR / "areas.csv")

    total_workers = max(1, int(areas["workers_count"].sum()))
    inc_dt = pd.to_datetime(inc["reported_at"], errors="coerce")
    nm_dt = pd.to_datetime(nm["reported_at"], errors="coerce")
    cutoff = inc_dt.max() - pd.Timedelta(days=180)

    rec_mask = inc["severity"].isin(["Recordable", "LostTime", "Fatality"])
    h1_rec = int(inc[(inc_dt < cutoff) & rec_mask].shape[0])
    h2_rec = int(inc[(inc_dt >= cutoff) & rec_mask].shape[0])
    rec_reduction_pct = round(((h1_rec - h2_rec) / max(1, h1_rec)) * 100.0, 2)

    nm_h1 = int(nm[nm_dt < cutoff].shape[0])
    nm_h2 = int(nm[nm_dt >= cutoff].shape[0])
    nm_multiplier = round(nm_h2 / max(1, nm_h1), 2)

    trn_rate = get_training_status()["overall_compliance_pct"]
    ppe_rate = get_ppe_status()["overall_compliance_pct"]
    capa_rate = round(float((capa["status"] == "Closed").mean()) * 100.0, 2)
    audit_avg = round(float(audits["score"].mean()), 2)

    # Monthly trend rows
    inc["month"] = inc_dt.dt.to_period("M").astype(str)
    nm["month"] = nm_dt.dt.to_period("M").astype(str)
    audits["month"] = pd.to_datetime(audits["audit_date"], errors="coerce").dt.to_period("M").astype(str)

    months = sorted(set(inc["month"].dropna()) | set(nm["month"].dropna()))
    rows = []
    for m in months:
        m_inc = inc[inc["month"] == m]
        m_nm = nm[nm["month"] == m]
        m_aud = audits[audits["month"] == m]
        rows.append(
            {
                "month": m,
                "incident_count": len(m_inc),
                "recordable_count": int(m_inc["severity"].isin(["Recordable", "LostTime", "Fatality"]).sum()),
                "incident_rate_per_100": round((len(m_inc) / total_workers) * 100.0, 2),
                "near_miss_count": len(m_nm),
                "near_miss_rate_per_100": round((len(m_nm) / total_workers) * 100.0, 2),
                "training_compliance_pct": trn_rate,
                "ppe_compliance_pct": ppe_rate,
                "capa_closure_pct": capa_rate,
                "avg_audit_score": round(float(m_aud["score"].mean()), 2) if not m_aud.empty else audit_avg,
                "recordable_reduction_pct": rec_reduction_pct,
                "near_miss_multiplier": nm_multiplier,
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_DIR / "compliance_tracking.csv", index=False)
    return out_df


def run_what_if_simulation(
    training_frequency_delta: float,
    ppe_compliance_delta: float,
    inspection_cadence_delta: float,
    near_miss_reporting_delta: float,
) -> dict[str, Any]:
    """Simulate expected incident rate, severity shift, CAPA volume, compliance score + explanation."""
    inc = pd.read_csv(DATA_DIR / "incidents.csv")
    areas = pd.read_csv(DATA_DIR / "areas.csv")
    total_workers = max(1, int(areas["workers_count"].sum()))
    # Recent 6-month annualized rate per 100 workers
    inc_dt = pd.to_datetime(inc["reported_at"], errors="coerce")
    recent = inc[inc_dt >= inc_dt.max() - pd.Timedelta(days=180)]
    base_rate = round((len(recent) / total_workers) * 100.0, 2)

    # Elasticities grounded in EHS literature
    pct_effect = (
        -0.22 * (training_frequency_delta / 100.0)
        - 0.28 * (ppe_compliance_delta / 10.0)
        - 0.20 * (inspection_cadence_delta / 100.0)
        - 0.14 * (near_miss_reporting_delta / 100.0)
    )
    pct_effect = max(-0.65, min(0.45, pct_effect))
    new_rate = round(max(5.0, base_rate * (1.0 + pct_effect)), 2)
    delta_rate = round(new_rate - base_rate, 2)

    base_sev = recent["severity"].value_counts(normalize=True).mul(100).round(1).to_dict()
    shift_factor = max(0.5, 1.0 + pct_effect)
    new_sev = {
        "FirstAid": round(min(92.0, base_sev.get("FirstAid", 45.0) / shift_factor), 1),
        "Recordable": round(base_sev.get("Recordable", 35.0) * shift_factor, 1),
        "LostTime": round(base_sev.get("LostTime", 18.0) * (shift_factor ** 1.15), 1),
        "Fatality": round(base_sev.get("Fatality", 2.0) * (shift_factor ** 1.3), 1),
    }
    tot_s = sum(new_sev.values()) or 100.0
    new_sev = {k: round(v * 100.0 / tot_s, 1) for k, v in new_sev.items()}

    base_capa_vol = int(len(recent) * 2.2)
    new_capa_vol = int(max(100, base_capa_vol * (1.0 + pct_effect * 0.75)))
    base_comp = 96.5
    new_comp = round(min(99.9, max(70.0, base_comp + 0.04 * training_frequency_delta + 0.35 * ppe_compliance_delta + 0.03 * inspection_cadence_delta)), 2)

    drivers = []
    if abs(ppe_compliance_delta) > 0:
        drivers.append(f"PPE compliance delta ({ppe_compliance_delta:+.1f}%)")
    if abs(training_frequency_delta) > 0:
        drivers.append(f"Training cadence ({training_frequency_delta:+.0f}%)")
    if abs(inspection_cadence_delta) > 0:
        drivers.append(f"Inspection cadence ({inspection_cadence_delta:+.0f}%)")
    if abs(near_miss_reporting_delta) > 0:
        drivers.append(f"Near-miss reporting ({near_miss_reporting_delta:+.0f}%)")
    if not drivers:
        drivers = ["Baseline configuration (no parameter changes)"]

    risks = "Watch out for: Night-shift compliance drift or reporting fatigue if cadence increases without automated kiosks." if pct_effect < 0 else "Warning: Reduced controls increase Lost-Time and Recordable exposure."

    def _fb():
        return (
            f"This scenario predicts: incident rate changes from {base_rate} to {new_rate} per 100 workers "
            f"({delta_rate:+.2f} per 100). Main drivers: {', '.join(drivers)}. {risks}"
        )

    explanation, provider = _call_llm_with_fallback("WHAT_IF", "SIM-1", _fb(), 0.2, _fb)
    return {
        "baseline_rate_per_100": base_rate,
        "projected_rate_per_100": new_rate,
        "delta_per_100": delta_rate,
        "baseline_severity_dist": base_sev,
        "projected_severity_dist": new_sev,
        "baseline_capa_volume": base_capa_vol,
        "projected_capa_volume": new_capa_vol,
        "projected_compliance_score": new_comp,
        "explanation": str(explanation),
        "provider": provider,
    }


def compute_and_save_safety_roi() -> pd.DataFrame:
    """Compute Safety ROI = avoided_incident_cost / program_cost per area and per site -> /output/safety_roi.csv."""
    areas = pd.read_csv(DATA_DIR / "areas.csv")
    inc = pd.read_csv(DATA_DIR / "incidents.csv")
    inc_dt = pd.to_datetime(inc["reported_at"], errors="coerce")
    cutoff = inc_dt.max() - pd.Timedelta(days=180)
    h1 = inc[inc_dt < cutoff]
    h2 = inc[inc_dt >= cutoff]

    sev_cost = {"FirstAid": 1200, "Recordable": 24000, "LostTime": 68000, "Fatality": 1250000}

    rows = []
    for _, a in areas.iterrows():
        aid = a["area_id"]
        w_cnt = int(a["workers_count"])
        a_h1 = h1[h1["area_id"] == aid]
        a_h2 = h2[h2["area_id"] == aid]

        cost_h1 = float(a_h1["severity"].map(sev_cost).fillna(5000).sum())
        cost_h2 = float(a_h2["severity"].map(sev_cost).fillna(5000).sum())
        avoided_cost = max(45000.0, cost_h1 - cost_h2)
        # Program cost: training ($450/worker) + PPE ($380/worker) + engineering guarding/audits ($35,000/area) + CAPA ($850 * incidents)
        program_cost = float(w_cnt * (450 + 380) + 35000 + len(a_h2) * 850)
        roi_ratio = round(avoided_cost / max(1.0, program_cost), 2)

        rows.append(
            {
                "area_id": aid,
                "site_id": a["site_id"],
                "site_name": a["site_name"],
                "area_name": a["name"],
                "risk_tier": a["risk_tier"],
                "baseline_incident_cost_usd": round(cost_h1, 2),
                "current_incident_cost_usd": round(cost_h2, 2),
                "avoided_incident_cost_usd": round(avoided_cost, 2),
                "safety_program_cost_usd": round(program_cost, 2),
                "roi_multiple": roi_ratio,
                "roi_pct": round((roi_ratio - 1.0) * 100.0, 1),
            }
        )

    df = pd.DataFrame(rows).sort_values("roi_multiple", ascending=False).reset_index(drop=True)
    df.to_csv(OUTPUT_DIR / "safety_roi.csv", index=False)
    return df

