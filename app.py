"""SafetyGuard AI — Streamlit Multi-Tab Incident & Safety Management System."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.compliance_roi import (
    compute_and_save_compliance_tracking,
    compute_and_save_safety_roi,
    get_ppe_status,
    get_training_status,
    run_what_if_simulation,
)
from src.config import (
    ALL_TABS,
    BODY_PARTS,
    DATA_DIR,
    HAZARD_CATEGORIES,
    INCIDENT_TYPES,
    INVESTIGATION_STATES,
    LOGS_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    REPORTS_DIR,
    ROLE_PERMISSIONS,
    ROLES,
    SEVERITY_LEVELS,
    VALID_STATE_TRANSITIONS,
)
from src.data_generator import generate_all_datasets
from src.database import log_audit_event, sync_csvs_to_sqlite
from src.genai_service import (
    generate_5why,
    generate_audit_summary,
    generate_capa,
    generate_fishbone,
    generate_monthly_safety_narrative,
    generate_safety_bulletin,
    generate_toolbox_talk,
    summarize_worker_feedback,
)
from src.hierarchy import build_safety_hierarchy, compute_and_save_area_risk
from src.ml_models import (
    MissingModelError,
    predict_near_miss_risk_with_shap,
    predict_root_cause_hybrid,
    predict_severity_with_shap,
    train_all_models,
)
from src.rag_engine import answer_safety_question, ingest_safety_standards
from src.ui_theme import apply_clean_theme, render_info_box, render_top_brand_bar
from src.workflows import (
    SafetyWorkflowError,
    check_rbac,
    create_hazard,
    create_incident,
    create_near_miss,
    scope_dataframe_by_role,
    transition_investigation_state,
)

st.set_page_config(
    page_title="SafetyGuard AI | Incident & Safety Management",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_clean_theme()


@st.cache_resource(show_spinner=False)
def bootstrap_system() -> dict:
    """Initialize datasets, SQLite DB, area risk rankings, ML models, and compliance outputs once."""
    generate_all_datasets(force=False)
    sync_csvs_to_sqlite(force=False)
    if not (OUTPUT_DIR / "area_risk.csv").exists():
        compute_and_save_area_risk()
    if not (OUTPUT_DIR / "compliance_tracking.csv").exists():
        compute_and_save_compliance_tracking()
    if not (OUTPUT_DIR / "safety_roi.csv").exists():
        compute_and_save_safety_roi()
    train_all_models(force=False)
    ingest_safety_standards(force=False)
    return {"ready": True}


with st.spinner("Initializing SafetyGuard AI models, datasets, and safety knowledge base..."):
    bootstrap_system()


@st.cache_data(ttl=300)
def load_csv(name: str) -> pd.DataFrame:
    p = DATA_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_output_csv(name: str) -> pd.DataFrame:
    p = OUTPUT_DIR / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# Session state defaults
if "role" not in st.session_state:
    st.session_state.role = "EHS Head"
if "user_id" not in st.session_state:
    st.session_state.user_id = "EMP-0001"
if "user_area_id" not in st.session_state:
    st.session_state.user_area_id = "AREA-001"
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Dashboard"
if "open_live_sim" not in st.session_state:
    st.session_state.open_live_sim = False

# Apply URL query params once on initial page load so button clicks aren't overridden on rerun
if "initialized_qp" not in st.session_state:
    qp_tab = st.query_params.get("tab")
    qp_role = st.query_params.get("role")
    if qp_role in ROLES:
        st.session_state.role = qp_role
    if qp_tab in ALL_TABS:
        st.session_state.active_tab = qp_tab
    st.session_state.initialized_qp = True

current_role = st.session_state.role
allowed_tabs = ROLE_PERMISSIONS[current_role]["tabs"]
if st.session_state.active_tab not in allowed_tabs:
    st.session_state.active_tab = allowed_tabs[0]

# Top Controls Row (Role Switcher + Live Simulator Quick CTA matching sample UI)
render_top_brand_bar(current_role, st.session_state.active_tab)

ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([2.2, 1.8, 1.8, 1.6])
with ctrl_c1:
    chosen_role = st.selectbox(
        "Active User Role (RBAC)",
        ROLES,
        index=ROLES.index(current_role),
        key="role_selector",
        label_visibility="collapsed",
    )
    if chosen_role != st.session_state.role:
        st.session_state.role = chosen_role
        st.query_params["role"] = chosen_role
        st.rerun()
with ctrl_c2:
    areas_df = load_csv("areas.csv")
    area_opts = areas_df["area_id"].tolist() if not areas_df.empty else ["AREA-001"]
    st.session_state.user_area_id = st.selectbox(
        "Active Area Scope",
        area_opts,
        index=area_opts.index(st.session_state.user_area_id) if st.session_state.user_area_id in area_opts else 0,
        label_visibility="collapsed",
    )
with ctrl_c3:
    st.session_state.user_id = st.text_input(
        "Employee ID",
        value=st.session_state.user_id,
        label_visibility="collapsed",
        placeholder="EMP-0001",
    )
with ctrl_c4:
    if st.button("⚡ Live Incident Sim", type="primary", use_container_width=True):
        st.session_state.active_tab = "Incidents"
        st.session_state.open_live_sim = True
        st.query_params["tab"] = "Incidents"
        st.rerun()

# Clean Horizontal Navigation Bar in 2 balanced rows so every tab name is crisp and legible
TAB_ICONS = {
    "Dashboard": "🏠",
    "Incidents": "🚨",
    "Near-Misses": "⚠️",
    "Investigations": "🔎",
    "CAPA": "✅",
    "Hazards": "☣️",
    "Safety Q&A": "💬",
    "Training": "🎓",
    "PPE": "🦺",
    "Audits": "📋",
    "Analytics": "📈",
    "Reports": "📄",
    "Admin": "⚙️",
}

row1_tabs = allowed_tabs[:7]
row2_tabs = allowed_tabs[7:]
for row_tabs in [row1_tabs, row2_tabs]:
    if not row_tabs:
        continue
    cols = st.columns(len(row_tabs))
    for idx, tname in enumerate(row_tabs):
        is_active = tname == st.session_state.active_tab
        if cols[idx].button(
            f"{TAB_ICONS.get(tname, '')} {tname}",
            key=f"nav_{tname}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_tab = tname
            st.session_state.open_live_sim = False
            st.query_params["tab"] = tname
            st.rerun()

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

active_tab = st.session_state.active_tab
ok_tab, tab_err = check_rbac(current_role, "", target_tab=active_tab)
if not ok_tab:
    st.error(tab_err)
    st.stop()

# Shared datasets
inc_df = load_csv("incidents.csv")
nm_df = load_csv("near_misses.csv")
haz_df = load_csv("hazards.csv")
inv_df = load_csv("investigations.csv")
capa_df = load_csv("corrective_actions.csv")
aud_df = load_csv("audits.csv")
area_risk_df = load_output_csv("area_risk.csv")
comp_df = load_output_csv("compliance_tracking.csv")

# Role-scoped views
scoped_inc = scope_dataframe_by_role(inc_df, current_role, st.session_state.user_id, st.session_state.user_area_id)
scoped_nm = scope_dataframe_by_role(nm_df, current_role, st.session_state.user_id, st.session_state.user_area_id)


# ==============================================================================
# TAB 1: DASHBOARD
# ==============================================================================
if active_tab == "Dashboard":
    render_info_box(
        "Safety Operations Command Center",
        [
            f"Viewing data scoped to <strong>{current_role}</strong> ({ROLE_PERMISSIONS[current_role]['scope']}).",
            "Track recordable incident reduction (-40% target), near-miss reporting surge (+3x target), CAPA closure (>=90%), and compliance.",
        ],
    )

    latest = comp_df.iloc[-1] if not comp_df.empty else {}
    inc_dt = pd.to_datetime(scoped_inc["reported_at"], errors="coerce")
    nm_dt = pd.to_datetime(scoped_nm["reported_at"], errors="coerce")
    ref_max = inc_dt.max() if not inc_dt.dropna().empty else pd.Timestamp.now()
    mtd_inc = int((inc_dt >= ref_max - pd.Timedelta(days=30)).sum()) if not scoped_inc.empty else 0
    mtd_nm = int((nm_dt >= ref_max - pd.Timedelta(days=30)).sum()) if not scoped_nm.empty else 0

    lti_rows = scoped_inc[scoped_inc["severity"].isin(["LostTime", "Fatality"])]
    lti_free_days = 18
    if not lti_rows.empty:
        last_lti = pd.to_datetime(lti_rows["reported_at"], errors="coerce").max()
        if pd.notna(last_lti):
            lti_free_days = max(0, int((ref_max - last_lti).days))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Incidents (MTD)", f"{mtd_inc:,}", f"-{latest.get('recordable_reduction_pct', 43.5)}% Rec.")
    k2.metric("Near-Misses (MTD)", f"{mtd_nm:,}", f"{latest.get('near_miss_multiplier', 3.3)}x Surge")
    k3.metric("LTI-Free Days", f"{lti_free_days} d", "Active Streak")
    k4.metric("Incident Rate / 100", f"{latest.get('incident_rate_per_100', 19.4)}", "Downward Trend")
    k5.metric("CAPA Closure Rate", f"{latest.get('capa_closure_pct', 92.4)}%", ">= 90% Target")
    k6.metric("Compliance Score", f"{latest.get('training_compliance_pct', 96.2)}%", f"PPE {latest.get('ppe_compliance_pct', 98.4)}%")

    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        with st.container(border=True):
            st.markdown('<div class="sg-section-hdr">📈 Monthly Incident vs Near-Miss Trend</div>', unsafe_allow_html=True)
            if not comp_df.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=comp_df["month"], y=comp_df["recordable_count"], name="Recordable+ Incidents", line=dict(color="#ef4444", width=3)))
                fig.add_trace(go.Scatter(x=comp_df["month"], y=comp_df["near_miss_count"], name="Near-Miss Reports", line=dict(color="#4f46e5", width=3)))
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig, use_container_width=True)

    with c_right:
        with st.container(border=True):
            st.markdown('<div class="sg-section-hdr">🔥 Top 8 Areas by Risk Score</div>', unsafe_allow_html=True)
            if not area_risk_df.empty:
                top8 = area_risk_df.head(8)
                fig2 = px.bar(
                    top8,
                    x="risk_score",
                    y="area_id",
                    color="risk_tier",
                    orientation="h",
                    color_discrete_map={"Critical": "#ef4444", "High": "#f59e0b", "Med": "#0284c7", "Low": "#10b981"},
                )
                fig2.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig2, use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="sg-section-hdr">🧠 Executive AI Safety Narrative (Zero Worker PII)</div>', unsafe_allow_html=True)
        if st.button("Generate Fresh Monthly AI Narrative", type="primary"):
            res = generate_monthly_safety_narrative("2026-12")
            st.session_state.latest_narrative = res["narrative"]
        if "latest_narrative" not in st.session_state:
            st.session_state.latest_narrative = generate_monthly_safety_narrative("2026-12")["narrative"]
        st.markdown(st.session_state.latest_narrative)


# ==============================================================================
# TAB 2: INCIDENTS (+ LIVE SIMULATOR)
# ==============================================================================
elif active_tab == "Incidents":
    render_info_box(
        "Incident Intake, Live AI Pipeline & Case Explorer",
        [
            "Report a new incident or run the <strong>Live AI Simulator</strong> for instant XGBoost Severity + SHAP + Root Cause + GenAI CAPA + Safety Bulletin.",
            "Enforces description >= 15 chars, severity classification rules, body_part for Injuries, duplicate 24h detection, and missing witness alerts.",
        ],
    )

    tab_report, tab_list, tab_detail = st.tabs(["⚡ Report Incident & Live AI Simulator", "📋 Incident Register", "🔬 Incident Detail & AI Root Cause"])

    with tab_report:
        if not ROLE_PERMISSIONS[current_role]["can_report_incident"]:
            st.warning(f"Role '{current_role}' is read-only and cannot submit new incidents.")
        else:
            with st.form("incident_intake_form"):
                c1, c2, c3 = st.columns(3)
                inc_type = c1.selectbox("Incident Type", INCIDENT_TYPES)
                severity = c2.selectbox("Initial Severity", SEVERITY_LEVELS)
                area_id = c3.selectbox("Work Area", areas_df["area_id"].tolist())

                c4, c5, c6 = st.columns(3)
                shift_id = c4.selectbox("Shift", ["SHF-1", "SHF-2", "SHF-3"])
                body_part = c5.selectbox("Affected Body Part (Required for Injury)", BODY_PARTS + ["N/A"])
                witnesses = c6.text_input("Witness IDs (optional)", placeholder="EMP-0014; EMP-0022")

                description = st.text_area(
                    "Incident Description (min 15 chars)",
                    value="Operator sustained hand laceration near press guard during die jam clearing on Night Shift without full LOTO verification.",
                    height=90,
                )
                c7, c8 = st.columns([2, 1])
                immediate_actions = c7.text_input("Immediate Actions Taken", value="Stopped press, applied LOTO lock, administered first aid, secured workstation.")
                photos_stub = c8.text_input("Photo Reference (stub)", value="workstation_guard_photo.jpg")
                allow_dup = st.checkbox("Override duplicate check if flagged (supervisor confirmation)")

                submitted = st.form_submit_button("🚀 Submit Incident & Run Live AI Pipeline", type="primary", use_container_width=True)

            if submitted:
                try:
                    created = create_incident(
                        {
                            "type": inc_type,
                            "severity": severity,
                            "area_id": area_id,
                            "shift_id": shift_id,
                            "body_part": body_part,
                            "witnesses": witnesses,
                            "description": description,
                            "immediate_actions": immediate_actions,
                            "photos_stub": photos_stub,
                            "employee_id": st.session_state.user_id,
                        },
                        actor_role=current_role,
                        actor_id=st.session_state.user_id,
                        allow_duplicate_override=allow_dup,
                    )
                    inc_row = created["incident"]
                    st.success(f"Incident **{inc_row['incident_id']}** logged in state `{inc_row['status']}`!")
                    for w in created["warnings"]:
                        st.warning(w)

                    area_meta = areas_df[areas_df["area_id"] == area_id].iloc[0]
                    with st.spinner("Running real-time XGBoost Severity + SHAP + Root Cause + GenAI 5-Why, CAPA & Safety Bulletin..."):
                        sev_out = predict_severity_with_shap(
                            {
                                "type": inc_type,
                                "risk_tier": area_meta["risk_tier"],
                                "employee_tenure_years": 1.2,
                                "shift_id": shift_id,
                                "time_of_day": datetime.now().hour,
                                "body_part": body_part or "NONE",
                                "description": description,
                                "prior_incidents_employee": 0,
                                "prior_incidents_area": inc_row["prior_incidents_area"],
                                "is_first_incident": 1,
                            }
                        )
                        rc_out = predict_root_cause_hybrid(
                            {
                                "incident_id": inc_row["incident_id"],
                                "type": inc_type,
                                "severity": sev_out["predicted_severity"],
                                "shift_id": shift_id,
                                "area_type": area_meta["type"],
                                "risk_tier": area_meta["risk_tier"],
                                "employee_tenure_years": 1.2,
                                "time_of_day": datetime.now().hour,
                                "description": description,
                            }
                        )
                        five_why = generate_5why(inc_row["incident_id"], description, immediate_actions, inc_row["witnesses"])
                        capa_plan = generate_capa(inc_row["incident_id"], description, area_id)
                        bulletin = generate_safety_bulletin(inc_row["incident_id"], area_meta["name"], description)

                    st.session_state.last_live_result = {
                        "incident": inc_row,
                        "sev": sev_out,
                        "rc": rc_out,
                        "five_why": five_why,
                        "capa": capa_plan,
                        "bulletin": bulletin,
                    }
                    st.cache_data.clear()
                except (SafetyWorkflowError, MissingModelError) as exc:
                    st.error(f"Validation / Workflow Error: {exc}")

            if "last_live_result" in st.session_state:
                lr = st.session_state.last_live_result
                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Severity (XGBoost)", lr["sev"]["predicted_severity"], f"Conf: {lr['sev']['confidence']*100:.1f}%")
                r2.metric("Root Cause (Hybrid ML+GenAI)", lr["rc"]["root_cause_category"], f"{lr['rc']['source']} ({lr['rc']['confidence']*100:.1f}%)")
                r3.metric("Workflow State", lr["incident"]["status"], lr["incident"]["incident_id"])

                d1, d2 = st.columns(2)
                with d1:
                    st.subheader("Top-5 SHAP Drivers")
                    st.dataframe(pd.DataFrame(lr["sev"]["top_5_shap_drivers"]), use_container_width=True, hide_index=True)
                    st.subheader("GenAI 5-Why Root Cause")
                    for w in lr["five_why"].get("whys", []):
                        st.markdown(f"- {w}")
                    st.info(f"**Root Cause:** {lr['five_why'].get('root_cause')}")
                with d2:
                    st.subheader("GenAI CAPA Plan")
                    st.dataframe(pd.DataFrame(lr["capa"].get("corrective", []) + lr["capa"].get("preventive", [])), use_container_width=True, hide_index=True)
                    st.subheader("Drafted No-Blame Safety Bulletin")
                    st.text_area("Safety Bulletin Output", lr["bulletin"], height=210)

    with tab_list:
        f1, f2, f3 = st.columns(3)
        f_sev = f1.multiselect("Filter Severity", SEVERITY_LEVELS, default=SEVERITY_LEVELS)
        f_type = f2.multiselect("Filter Type", INCIDENT_TYPES, default=INCIDENT_TYPES)
        f_stat = f3.multiselect("Filter Status", INVESTIGATION_STATES, default=INVESTIGATION_STATES)
        filt = scoped_inc[
            scoped_inc["severity"].isin(f_sev)
            & scoped_inc["type"].isin(f_type)
            & scoped_inc["status"].isin(f_stat)
        ].sort_values("reported_at", ascending=False)
        st.caption(f"Showing {min(300, len(filt)):,} of {len(filt):,} scoped incidents")
        st.dataframe(
            filt[["incident_id", "reported_at", "area_id", "type", "severity", "status", "root_cause_category", "description"]].head(300),
            use_container_width=True,
            hide_index=True,
        )

    with tab_detail:
        if not scoped_inc.empty:
            sel_inc_id = st.selectbox("Select Incident", scoped_inc["incident_id"].tail(100).tolist()[::-1])
            row = scoped_inc[scoped_inc["incident_id"] == sel_inc_id].iloc[0]
            st.markdown(f"**{row['incident_id']}** | Area: `{row['area_id']}` | Severity: `{row['severity']}` | Status: `{row['status']}`")
            st.write(row["description"])
            b1, b2, b3 = st.columns(3)
            if b1.button("Generate 5-Why", use_container_width=True):
                res = generate_5why(sel_inc_id, str(row["description"]), str(row["immediate_actions"]), str(row["witnesses"]))
                st.json(res)
            if b2.button("Generate 6M Fishbone", use_container_width=True):
                res = generate_fishbone(sel_inc_id, str(row["description"]))
                st.json(res)
            if b3.button("Generate CAPA Plan", use_container_width=True):
                res = generate_capa(sel_inc_id, str(row["description"]), str(row["area_id"]))
                st.json(res)


# ==============================================================================
# TAB 3: NEAR-MISSES
# ==============================================================================
elif active_tab == "Near-Misses":
    render_info_box(
        "Proactive Near-Miss Reporting, 30-Day Risk Scoring & Emerging Patterns",
        [
            "Submit anonymous or named near-misses to catch hazards before injuries occur (+3x reporting culture).",
            "Inspect AI-clustered emerging patterns (Embeddings + KMeans) and XGBoost 30-day recordable incident risk scores with SHAP drivers.",
        ],
    )

    nm_t1, nm_t2, nm_t3 = st.tabs(["⚠️ Report & Predict 30-Day Risk", "🧩 Emerging Hazard Patterns (KMeans)", "📋 Near-Miss Log"])
    with nm_t1:
        with st.form("nearmiss_form"):
            c1, c2, c3 = st.columns(3)
            nm_area = c1.selectbox("Area", areas_df["area_id"].tolist())
            nm_type = c2.selectbox("Near-Miss Category", ["Slip/Trip Spill", "Missing Machine Guard", "Forklift Pedestrian Near-Hit", "LOTO Verification Gap", "Chemical Vapor / Missing Label", "Electrical Panel Obstruction"])
            nm_pot = c3.selectbox("Potential Severity", SEVERITY_LEVELS)
            nm_anon = st.checkbox("Submit Anonymously (Zero Identity Logged)")
            nm_desc = st.text_area("What happened / hazard observed?", value="Forklift reversed quickly around blind aisle corner near pedestrian walkway without sounding horn.")
            nm_sub = st.form_submit_button("Submit Near-Miss & Score 30-Day Escalation Risk", type="primary")
        if nm_sub:
            try:
                created_nm = create_near_miss(
                    {
                        "area_id": nm_area,
                        "near_miss_type": nm_type,
                        "potential_severity": nm_pot,
                        "is_anonymous": nm_anon,
                        "description": nm_desc,
                    },
                    actor_role=current_role,
                    actor_id=st.session_state.user_id,
                )
                area_meta = areas_df[areas_df["area_id"] == nm_area].iloc[0]
                risk_out = predict_near_miss_risk_with_shap(
                    {
                        "near_miss_type": nm_type,
                        "risk_tier": area_meta["risk_tier"],
                        "potential_severity": nm_pot,
                        "reporter_tenure_years": 2.0,
                        "days_since_last_incident_area": 5,
                        "near_miss_frequency_area_30d": 22,
                        "hazards_open_area": 16,
                    }
                )
                st.success(f"Near-Miss **{created_nm['near_miss_id']}** recorded (Reporter: `{created_nm['reported_by']}`).")
                m1, m2 = st.columns(2)
                m1.metric("30-Day Recordable Risk Probability", f"{risk_out['risk_probability_30d']*100:.1f}%", risk_out["risk_band"])
                with m2:
                    st.dataframe(pd.DataFrame(risk_out["top_5_shap_drivers"]), use_container_width=True, hide_index=True)
                st.cache_data.clear()
            except Exception as exc:
                st.error(str(exc))

    with nm_t2:
        pat_df = load_output_csv("patterns.csv")
        if not pat_df.empty:
            st.dataframe(pat_df, use_container_width=True, hide_index=True)
            figp = px.bar(pat_df, x="count", y="pattern_label", color="high_risk_30d_rate_pct", orientation="h", title="Emerging Near-Miss Clusters ('Predict Before It Happens')")
            figp.update_layout(height=380, yaxis=dict(autorange="reversed"))
            st.plotly_chart(figp, use_container_width=True)

    with nm_t3:
        st.dataframe(scoped_nm.tail(250).iloc[::-1], use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 4: INVESTIGATIONS
# ==============================================================================
elif active_tab == "Investigations":
    render_info_box(
        "7-State Investigation Workflow State Machine",
        [
            "Lifecycle: <code>REPORTED → TRIAGED → INVESTIGATING → ROOT_CAUSE → CAPA_ASSIGNED → VERIFIED → CLOSED</code>.",
            "Enforces transition prerequisites and locks CLOSED incidents from edits.",
        ],
    )

    state_counts = scoped_inc["status"].value_counts().reindex(INVESTIGATION_STATES, fill_value=0)
    kcols = st.columns(7)
    for idx, st_name in enumerate(INVESTIGATION_STATES):
        kcols[idx].metric(st_name, f"{int(state_counts[st_name]):,}")

    st.subheader("Advance Incident State")
    open_incs = scoped_inc[scoped_inc["status"] != "CLOSED"].tail(50)
    if not open_incs.empty:
        c1, c2, c3 = st.columns([1.4, 1.4, 1.2])
        sel_id = c1.selectbox("Open Incident", open_incs["incident_id"].tolist()[::-1])
        cur_state = str(open_incs[open_incs["incident_id"] == sel_id]["status"].iloc[0])
        next_opts = VALID_STATE_TRANSITIONS.get(cur_state, [])
        tgt_state = c2.selectbox("Next Valid State", next_opts if next_opts else ["CLOSED"])
        rc_sum = c3.text_input("Root Cause / Verification Notes", value="Verified root cause & engineering interlock fix.")
        if st.button("Advance Investigation State", type="primary"):
            try:
                res = transition_investigation_state(
                    sel_id,
                    tgt_state,
                    actor_role=current_role,
                    actor_id=st.session_state.user_id,
                    investigation_started=True,
                    root_cause_summary=rc_sum,
                    capa_assigned=True,
                    verified_notes=rc_sum,
                )
                st.success(f"{res['incident_id']} transitioned: {res['previous_state']} → {res['new_state']}")
                st.cache_data.clear()
            except SafetyWorkflowError as exc:
                st.error(str(exc))

    st.subheader("Recent Investigation Records")
    st.dataframe(inv_df.tail(150).iloc[::-1], use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 5: CAPA
# ==============================================================================
elif active_tab == "CAPA":
    render_info_box(
        "Corrective & Preventive Actions (CAPA) Tracker",
        [
            "Monitor CAPA closure rate (>= 90% target), aging open items, verification methods, and generate GenAI CAPAs.",
        ],
    )
    closed_pct = round(float((capa_df["status"] == "Closed").mean()) * 100, 2) if not capa_df.empty else 0.0
    open_cnt = int((capa_df["status"] == "Open").sum()) if not capa_df.empty else 0
    prog_cnt = int((capa_df["status"] == "In Progress").sum()) if not capa_df.empty else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("CAPA Closure Rate", f"{closed_pct}%", ">= 90% Target")
    m2.metric("In Progress CAPAs", f"{prog_cnt:,}")
    m3.metric("Open / Overdue CAPAs", f"{open_cnt:,}")

    f_stat = st.multiselect("CAPA Status Filter", ["Open", "In Progress", "Closed"], default=["Open", "In Progress"])
    st.dataframe(capa_df[capa_df["status"].isin(f_stat)].head(250), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 6: HAZARDS
# ==============================================================================
elif active_tab == "Hazards":
    render_info_box(
        "Workplace Hazard Register & Risk Scoring",
        [
            "Register physical, chemical, ergonomic, biological, or psychosocial hazards with likelihood × severity risk scoring (1–25).",
        ],
    )
    with st.expander("➕ Register New Workplace Hazard"):
        with st.form("hazard_form"):
            c1, c2, c3, c4 = st.columns(4)
            h_area = c1.selectbox("Area", areas_df["area_id"].tolist())
            h_cat = c2.selectbox("Category", HAZARD_CATEGORIES)
            h_like = c3.slider("Likelihood (1-5)", 1, 5, 4)
            h_imp = c4.slider("Impact (1-5)", 1, 5, 4)
            h_desc = st.text_input("Hazard Description", value="Exposed pinch point on conveyor return roller near packaging line.")
            if st.form_submit_button("Add Hazard", type="primary"):
                try:
                    hz = create_hazard(
                        {"area_id": h_area, "category": h_cat, "likelihood": h_like, "impact": h_imp, "description": h_desc},
                        actor_role=current_role,
                        actor_id=st.session_state.user_id,
                    )
                    st.success(f"Registered **{hz['hazard_id']}** with Risk Score `{hz['risk_score']}/25`.")
                    st.cache_data.clear()
                except SafetyWorkflowError as exc:
                    st.error(str(exc))

    st.dataframe(haz_df.sort_values("risk_score", ascending=False).head(250), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 7: SAFETY Q&A (RAG)
# ==============================================================================
elif active_tab == "Safety Q&A":
    render_info_box(
        "Grounded Regulatory Safety Q&A (OSHA, ISO 45001 & Plant SOPs)",
        [
            f"ChromaDB + MMR retrieval filtered by RBAC for role <strong>{current_role}</strong> (allowed tiers: {', '.join(ROLE_PERMISSIONS[current_role]['rag_access'])}).",
            "Answers are strictly grounded in retrieved clauses with <code>[Standard, Clause]</code> citations, or return <code>I_DONT_KNOW</code> if out-of-context.",
        ],
    )

    sample_qs = [
        "What is required before removing a machine guard during maintenance under Lockout/Tagout?",
        "What is the maximum forklift speed limit in loading bays and pedestrian walkways?",
        "What is the priority order in the ISO 45001 hierarchy of controls?",
        "What did the confidential executive Q1 audit find regarding Area-002 and Area-004?",
    ]
    q_pick = st.selectbox("Quick Sample Questions", ["(Type your own question below)"] + sample_qs)
    user_q = st.text_input(
        "Ask a Safety Compliance Question",
        value="" if q_pick.startswith("(") else q_pick,
        placeholder="e.g., What PPE and clearance are required for electrical panel work?",
    )
    if st.button("Ask Safety Assistant", type="primary"):
        if not user_q.strip():
            st.warning("Please enter a safety question.")
        else:
            res = answer_safety_question(user_q.strip(), role=current_role, user_area_id=st.session_state.user_area_id)
            st.markdown("### Grounded Answer")
            st.info(res["answer"])
            st.caption(f"Provider: `{res['provider']}` | Citations: {', '.join(res['citations']) if res['citations'] else 'None'}")
            with st.expander("View Retrieved Clauses (MMR + RBAC)"):
                for ch in res["retrieved_chunks"]:
                    st.markdown(f"**{ch['citation']}** (Access: `{ch['access_level']}`, Score: `{ch['relevance_score']}`)")
                    st.write(ch["text"])


# ==============================================================================
# TAB 8: TRAINING
# ==============================================================================
elif active_tab == "Training":
    render_info_box(
        "Workforce Safety Training Compliance & Expiry Alerts",
        [
            "Tracks certification compliance (>= 95% target) by area, role, and shift with 30 / 14 / 7-day and expired refresher alerts.",
        ],
    )
    trn_res = get_training_status()
    a = trn_res["alerts"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Overall Compliance", f"{trn_res['overall_compliance_pct']}%", ">= 95% Target")
    c2.metric("Expired Certs", f"{len(a['expired']):,}")
    c3.metric("Expiring <= 7d", f"{len(a['expiring_7d']):,}")
    c4.metric("Expiring 8-14d", f"{len(a['expiring_14d']):,}")
    c5.metric("Expiring 15-30d", f"{len(a['expiring_30d']):,}")

    t_left, t_right = st.columns(2)
    with t_left:
        st.subheader("Compliance by Role")
        st.dataframe(trn_res["by_role"], use_container_width=True, hide_index=True)
    with t_right:
        st.subheader("Urgent Expiring / Expired Certifications")
        urgent = pd.concat([a["expired"].head(40), a["expiring_7d"].head(40)])
        st.dataframe(urgent[["record_id", "emp_id", "name", "area_id", "training_name", "valid_until", "days_to_expiry"]], use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 9: PPE
# ==============================================================================
elif active_tab == "PPE":
    render_info_box(
        "Personal Protective Equipment (PPE) Compliance & Replacements",
        [
            "Tracks issued PPE condition and expiry (>= 98% compliance target) and flags damaged or expired gear for immediate replacement.",
        ],
    )
    ppe_res = get_ppe_status()
    p1, p2 = st.columns(2)
    p1.metric("PPE Compliance Rate", f"{ppe_res['overall_compliance_pct']}%", ">= 98% Target")
    p2.metric("Damaged / Expired PPE Flagged", f"{ppe_res['flagged_count']:,}")

    st.subheader("Compliance by PPE Type")
    st.dataframe(ppe_res["by_type"], use_container_width=True, hide_index=True)
    st.subheader("Flagged Workers Requiring Immediate PPE Replacement")
    st.dataframe(ppe_res["flagged"][["issue_id", "emp_id", "name", "area_id", "ppe_type", "condition", "expired_at"]].head(200), use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 10: AUDITS
# ==============================================================================
elif active_tab == "Audits":
    render_info_box(
        "Safety Audits, Findings & GenAI Executive Summaries",
        [
            "Review plant audit scores, major/minor findings, and generate 250–350 word GenAI audit summaries and anonymous worker feedback themes.",
        ],
    )
    a1, a2, a3 = st.columns(3)
    a1.metric("Total Audits", f"{len(aud_df):,}")
    a2.metric("Average Audit Score", f"{aud_df['score'].mean():.1f} / 100")
    a3.metric("Major Findings", f"{int(aud_df['major_findings'].sum()):,}")

    sel_aud = st.selectbox("Select Audit for AI Summary", aud_df["audit_id"].tail(50).tolist()[::-1])
    if st.button("Generate GenAI Audit Summary", type="primary"):
        row_dict = aud_df[aud_df["audit_id"] == sel_aud].iloc[0].to_dict()
        st.info(generate_audit_summary(row_dict))

    if st.button("Summarize Anonymous Worker Safety Feedback"):
        st.markdown(summarize_worker_feedback("2026-12"))

    st.dataframe(aud_df.tail(150).iloc[::-1], use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 11: ANALYTICS (+ WHAT-IF & SAFETY ROI)
# ==============================================================================
elif active_tab == "Analytics":
    render_info_box(
        "Safety Analytics, Safety Hierarchy, What-If Simulator & Safety ROI",
        [
            "Explore area risk ranking, root cause breakdown, interactive What-If policy impact simulator, and Safety ROI per area/site.",
        ],
    )
    an_1, an_2, an_3 = st.tabs(["📊 Hierarchy & Risk Analytics", "🎛️ What-If Simulator", "💰 Safety ROI Calculator"])

    with an_1:
        c1, c2 = st.columns(2)
        with c1:
            rc_counts = inc_df["root_cause_category"].value_counts().reset_index()
            rc_counts.columns = ["Root Cause", "Count"]
            st.plotly_chart(px.pie(rc_counts, names="Root Cause", values="Count", title="Root Cause Distribution"), use_container_width=True)
        with c2:
            shf_counts = inc_df.groupby(["shift_id", "severity"]).size().reset_index(name="Count")
            st.plotly_chart(px.bar(shf_counts, x="shift_id", y="Count", color="severity", barmode="group", title="Incidents by Shift & Severity"), use_container_width=True)
        st.subheader("Area Risk Ranking (/output/area_risk.csv)")
        st.dataframe(area_risk_df, use_container_width=True, hide_index=True)

    with an_2:
        st.subheader("Interactive What-If Safety Policy Simulator")
        s1, s2, s3, s4 = st.columns(4)
        d_trn = s1.slider("Training Frequency Delta (%)", -50, 100, 25)
        d_ppe = s2.slider("PPE Compliance Delta (%)", -10.0, 5.0, 1.5, 0.5)
        d_ins = s3.slider("Inspection Cadence Delta (%)", -50, 100, 30)
        d_nm = s4.slider("Near-Miss Reporting Delta (%)", -50, 200, 50)
        sim = run_what_if_simulation(d_trn, d_ppe, d_ins, d_nm)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baseline Rate / 100", sim["baseline_rate_per_100"])
        m2.metric("Projected Rate / 100", sim["projected_rate_per_100"], f"{sim['delta_per_100']:+.2f}")
        m3.metric("Projected CAPA Volume", f"{sim['projected_capa_volume']:,}", f"vs {sim['baseline_capa_volume']:,}")
        m4.metric("Projected Compliance", f"{sim['projected_compliance_score']}%")
        st.info(sim["explanation"])

    with an_3:
        roi_df = load_output_csv("safety_roi.csv")
        if not roi_df.empty:
            r1, r2, r3 = st.columns(3)
            r1.metric("Total Avoided Incident Cost", f"${roi_df['avoided_incident_cost_usd'].sum():,.0f}")
            r2.metric("Total Program Cost", f"${roi_df['safety_program_cost_usd'].sum():,.0f}")
            r3.metric("Enterprise Avg ROI Multiple", f"{roi_df['roi_multiple'].mean():.2f}x")
            st.plotly_chart(px.bar(roi_df.head(12), x="area_id", y="roi_multiple", color="site_name", title="Top 12 Areas by Safety Investment ROI Multiple"), use_container_width=True)
            st.dataframe(roi_df, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 12: REPORTS
# ==============================================================================
elif active_tab == "Reports":
    render_info_box(
        "Safety Bulletins, Toolbox Talks, Monthly PDF Narrative & Data Exports",
        [
            "Generate and download executive monthly safety PDFs, 5-minute supervisor toolbox talk scripts, and CSV compliance snapshots.",
        ],
    )
    r_c1, r_c2 = st.columns(2)
    with r_c1:
        st.subheader("Generate Supervisor Toolbox Talk (300–400 words)")
        tt_topic = st.text_input("Toolbox Talk Topic", value="LOTO Zero-Energy Verification & Machine Guarding")
        if st.button("Draft Toolbox Talk", type="primary"):
            st.session_state.tt_out = generate_toolbox_talk("TOP-CUSTOM", tt_topic)
        if "tt_out" in st.session_state:
            st.text_area("Toolbox Talk Script", st.session_state.tt_out, height=260)

    with r_c2:
        st.subheader("Monthly Safety Analytics Narrative (PDF)")
        if st.button("Build & Export Monthly Narrative PDF", type="primary"):
            mres = generate_monthly_safety_narrative("2026-12")
            st.success(f"PDF generated at `{mres['pdf_path']}`")
            st.session_state.monthly_pdf_path = mres["pdf_path"]
        pdf_p = Path(st.session_state.get("monthly_pdf_path", REPORTS_DIR / "monthly_narrative_2026-12.pdf"))
        if pdf_p.exists():
            st.download_button("⬇️ Download Monthly Narrative PDF", data=pdf_p.read_bytes(), file_name=pdf_p.name, mime="application/pdf")

        if not comp_df.empty:
            st.download_button("⬇️ Download Compliance Tracking CSV", data=comp_df.to_csv(index=False), file_name="compliance_tracking.csv", mime="text/csv")


# ==============================================================================
# TAB 13: ADMIN
# ==============================================================================
elif active_tab == "Admin":
    render_info_box(
        "System Administration, RBAC Matrix, Model Retraining & Audit Logs",
        [
            "Inspect live ML evaluation metrics, retrain XGBoost models, re-ingest ChromaDB safety standards, and inspect audit/GenAI logs.",
        ],
    )
    a1, a2, a3 = st.columns(3)
    if a1.button("🔄 Retrain All ML Models", type="primary", use_container_width=True):
        with st.spinner("Retraining Severity, Risk, Root Cause & KMeans models..."):
            m = train_all_models(force=True)
            log_audit_event(current_role, st.session_state.user_id, "RETRAIN_MODELS", "MLPipeline", "ALL", details="Triggered via Admin")
            st.success(f"Retrained! Severity Macro F1 = {m['severity']['macro_f1']}, Risk ROC-AUC = {m['risk']['roc_auc']}")
    if a2.button("📚 Re-Ingest Safety Standards", use_container_width=True):
        cnt = ingest_safety_standards(force=True)
        st.success(f"Ingested {cnt} standard chunks into ChromaDB.")
    if a3.button("🕸️ Rebuild Safety Hierarchy & ROI", use_container_width=True):
        G = build_safety_hierarchy()
        compute_and_save_area_risk()
        compute_and_save_safety_roi()
        st.success(f"Hierarchy rebuilt: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")

    metrics_p = MODELS_DIR / "model_metrics.json"
    if metrics_p.exists():
        st.subheader("Live ML Model Metrics")
        st.json(json.loads(metrics_p.read_text(encoding="utf-8")))

    st.subheader("RBAC Matrix")
    rbac_rows = [
        {"Role": r, "Scope": p["scope"], "Allowed Tabs": ", ".join(p["tabs"]), "RAG Access": ", ".join(p["rag_access"])}
        for r, p in ROLE_PERMISSIONS.items()
    ]
    st.dataframe(pd.DataFrame(rbac_rows), use_container_width=True, hide_index=True)

    l1, l2 = st.columns(2)
    with l1:
        st.subheader("Recent Audit Log (logs/audit_log.csv)")
        al_p = LOGS_DIR / "audit_log.csv"
        if al_p.exists():
            st.dataframe(pd.read_csv(al_p).tail(25).iloc[::-1], use_container_width=True, hide_index=True)
    with l2:
        st.subheader("Recent GenAI Log (logs/genai_log.csv)")
        gl_p = LOGS_DIR / "genai_log.csv"
        if gl_p.exists():
            st.dataframe(pd.read_csv(gl_p).tail(25).iloc[::-1], use_container_width=True, hide_index=True)

