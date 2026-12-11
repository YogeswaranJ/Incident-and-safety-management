"""Safety hierarchy graph (Site -> Building -> Area -> Zone -> Workstation) & area risk KPIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import networkx as nx
import pandas as pd

from src.config import DATA_DIR, OUTPUT_DIR

TIER_CRITICALITY_SCORE = {"Low": 1.0, "Med": 2.0, "High": 3.5, "Critical": 5.0}


def build_safety_hierarchy() -> nx.DiGraph:
    """Build directed NetworkX hierarchy: Site -> Building -> Area -> Zone -> Workstation."""
    areas_df = pd.read_csv(DATA_DIR / "areas.csv")
    G = nx.DiGraph()
    G.add_node("ORG-ROOT", level="Organization", name="Enterprise Safety Operations")

    for _, row in areas_df.iterrows():
        site_node = row["site_id"]
        bldg_node = f"{row['site_id']}::{row['building']}"
        area_node = row["area_id"]
        zone_node = f"{row['area_id']}::{row['zone']}"
        ws_node = f"{row['area_id']}::{row['workstation']}"

        if not G.has_node(site_node):
            G.add_node(site_node, level="Site", name=row["site_name"])
            G.add_edge("ORG-ROOT", site_node)
        if not G.has_node(bldg_node):
            G.add_node(bldg_node, level="Building", name=row["building"])
            G.add_edge(site_node, bldg_node)

        G.add_node(
            area_node,
            level="Area",
            name=row["name"],
            area_type=row["type"],
            risk_tier=row["risk_tier"],
            workers_count=int(row["workers_count"]),
        )
        G.add_edge(bldg_node, area_node)

        if not G.has_node(zone_node):
            G.add_node(zone_node, level="Zone", name=row["zone"], risk_tier=row["risk_tier"])
            G.add_edge(area_node, zone_node)
        if not G.has_node(ws_node):
            G.add_node(ws_node, level="Workstation", name=row["workstation"], risk_tier=row["risk_tier"])
            G.add_edge(zone_node, ws_node)

    return G


def get_incidents_by_area(area_id: str, incidents_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return all incidents recorded in a given area_id."""
    df = incidents_df if incidents_df is not None else pd.read_csv(DATA_DIR / "incidents.csv")
    return df[df["area_id"] == area_id].copy()


def get_workers_in_area(area_id: str, employees_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return all active employees assigned to a given area_id."""
    df = employees_df if employees_df is not None else pd.read_csv(DATA_DIR / "employees.csv")
    return df[(df["area_id"] == area_id) & (df["is_active"] == True)].copy()


def get_hazards_by_area(area_id: str, hazards_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return all hazards recorded in a given area_id."""
    df = hazards_df if hazards_df is not None else pd.read_csv(DATA_DIR / "hazards.csv")
    return df[df["area_id"] == area_id].copy()


def get_risk_score(
    area_id: str,
    areas_df: pd.DataFrame | None = None,
    incidents_df: pd.DataFrame | None = None,
    near_misses_df: pd.DataFrame | None = None,
    hazards_df: pd.DataFrame | None = None,
) -> float:
    """Compute weighted area risk score combining 12m incidents, near-misses, hazard severity, worker count, criticality."""
    areas = areas_df if areas_df is not None else pd.read_csv(DATA_DIR / "areas.csv")
    inc = incidents_df if incidents_df is not None else pd.read_csv(DATA_DIR / "incidents.csv")
    nm = near_misses_df if near_misses_df is not None else pd.read_csv(DATA_DIR / "near_misses.csv")
    haz = hazards_df if hazards_df is not None else pd.read_csv(DATA_DIR / "hazards.csv")

    row = areas[areas["area_id"] == area_id]
    if row.empty:
        return 0.0
    r = row.iloc[0]
    inc_cnt = len(inc[inc["area_id"] == area_id])
    nm_cnt = len(nm[nm["area_id"] == area_id])
    area_haz = haz[(haz["area_id"] == area_id) & (haz["status"] != "Closed")]
    haz_sev = float(area_haz["risk_score"].mean()) if not area_haz.empty else 5.0
    worker_cnt = max(1, int(r["workers_count"]))
    crit = TIER_CRITICALITY_SCORE.get(str(r["risk_tier"]), 2.0)

    # Weighted composite risk index (0-100 scale)
    raw = (
        0.35 * (inc_cnt / worker_cnt) * 10.0
        + 0.15 * (nm_cnt / worker_cnt) * 5.0
        + 0.25 * haz_sev * 2.0
        + 0.25 * crit * 12.0
    )
    return round(min(100.0, max(1.0, raw)), 2)


def compute_and_save_area_risk() -> pd.DataFrame:
    """Compute area-level KPIs, rank areas by risk score, and save /output/area_risk.csv."""
    areas = pd.read_csv(DATA_DIR / "areas.csv")
    inc = pd.read_csv(DATA_DIR / "incidents.csv")
    nm = pd.read_csv(DATA_DIR / "near_misses.csv")
    haz = pd.read_csv(DATA_DIR / "hazards.csv")
    inv = pd.read_csv(DATA_DIR / "investigations.csv")
    capa = pd.read_csv(DATA_DIR / "corrective_actions.csv")
    emp = pd.read_csv(DATA_DIR / "employees.csv")
    trn = pd.read_csv(DATA_DIR / "training_records.csv")
    ppe = pd.read_csv(DATA_DIR / "ppe_issues.csv")

    now_str = datetime(2026, 12, 11).strftime("%Y-%m-%d")

    # Map investigations to incident -> area_id
    inc_area_map = dict(zip(inc["incident_id"], inc["area_id"]))
    inv["area_id"] = inv["incident_id"].map(inc_area_map)
    inv_area_map = dict(zip(inv["investigation_id"], inv["area_id"]))
    capa["area_id"] = capa["investigation_id"].map(inv_area_map)

    emp_area_map = dict(zip(emp["emp_id"], emp["area_id"]))
    trn["area_id"] = trn["emp_id"].map(emp_area_map)
    ppe["area_id"] = ppe["emp_id"].map(emp_area_map)

    rows: list[dict[str, Any]] = []
    for _, a in areas.iterrows():
        aid = a["area_id"]
        w_cnt = max(1, int(a["workers_count"]))
        a_inc = inc[inc["area_id"] == aid]
        a_nm = nm[nm["area_id"] == aid]
        a_haz = haz[(haz["area_id"] == aid) & (haz["status"] != "Closed")]
        a_capa = capa[capa["area_id"] == aid]
        a_trn = trn[trn["area_id"] == aid]
        a_ppe = ppe[ppe["area_id"] == aid]

        inc_rate_100 = round((len(a_inc) / w_cnt) * 100.0, 2)
        nm_rate_100 = round((len(a_nm) / w_cnt) * 100.0, 2)
        capa_closure = round(
            (len(a_capa[a_capa["status"] == "Closed"]) / max(1, len(a_capa))) * 100.0, 2
        )
        trn_comp = round(
            (len(a_trn[a_trn["valid_until"] >= now_str]) / max(1, len(a_trn))) * 100.0, 2
        )
        ppe_comp = round(
            (len(a_ppe[(a_ppe["condition"] == "Good") & (a_ppe["expired_at"] >= now_str)]) / max(1, len(a_ppe))) * 100.0,
            2,
        )
        r_score = get_risk_score(aid, areas, inc, nm, haz)

        rows.append(
            {
                "area_id": aid,
                "site_id": a["site_id"],
                "site_name": a["site_name"],
                "building": a["building"],
                "area_name": a["name"],
                "type": a["type"],
                "risk_tier": a["risk_tier"],
                "workers_count": w_cnt,
                "incident_count_12m": len(a_inc),
                "near_miss_count_12m": len(a_nm),
                "open_hazards_count": len(a_haz),
                "incident_rate_per_100": inc_rate_100,
                "near_miss_reporting_rate": nm_rate_100,
                "capa_closure_rate": capa_closure,
                "training_compliance_rate": trn_comp,
                "ppe_compliance_rate": ppe_comp,
                "risk_score": r_score,
            }
        )

    out_df = pd.DataFrame(rows).sort_values("risk_score", ascending=False).reset_index(drop=True)
    out_df["risk_rank"] = out_df.index + 1
    out_df.to_csv(OUTPUT_DIR / "area_risk.csv", index=False)
    return out_df

