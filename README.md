# SafetyGuard AI — Incident & Safety Management System

AI-powered Incident & Safety Management System for manufacturing plants, construction sites, and industrial facilities, aligned with **OSHA (29 CFR 1904/1910/1926)** and **ISO 45001:2018**.

---

## 1. Setup & Installation

```powershell
# 1. Create virtual environment (Python 3.12 recommended)
uv venv .venv --python 3.12
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional for live OpenAI; deterministic fallback works offline)
copy .env.example .env

# 4. Generate datasets, train XGBoost models, ingest ChromaDB, and verify evaluation criteria
python -m src.data_generator
python -m src.evaluator

# 5. Launch Streamlit Workspace
streamlit run app.py
```

---

## 2. Incident Taxonomy

| Dimension | Values |
|---|---|
| **Incident Types** | `Injury`, `NearMiss`, `PropertyDamage`, `Environmental`, `Vehicle` |
| **Severity Levels** | `FirstAid`, `Recordable`, `LostTime`, `Fatality` |
| **Root Cause Categories** | `Human`, `Equipment`, `Process`, `Environment`, `Management` |
| **Hazard Categories** | `Physical`, `Chemical`, `Ergonomic`, `Biological`, `Psychosocial` |
| **Area Risk Tiers** | `Low`, `Med`, `High`, `Critical` |
| **Safety Hierarchy** | `Site -> Building -> Area -> Zone -> Workstation` (NetworkX) |

Intake validation rules:
- Description minimum length: **15 characters**
- Injury incidents require an affected `body_part`
- Severity rules prevent classifying fatality/lost-time keywords as `FirstAid`
- Duplicate detection flags matching `area_id + type + similar description (>= 0.72)` within 24 hours
- Missing witnesses trigger a supervisor follow-up warning without losing the report

---

## 3. Investigation Workflow State Machine

```
REPORTED -> TRIAGED -> INVESTIGATING -> ROOT_CAUSE -> CAPA_ASSIGNED -> VERIFIED -> CLOSED
```

Transition gates:
- `ROOT_CAUSE` requires an active investigation record (`INVESTIGATING` initiated)
- `CAPA_ASSIGNED` requires a documented root cause summary
- `VERIFIED` requires at least one linked CAPA action
- `CLOSED` incidents are permanently locked against edits; any edit attempt is logged as `CLOSED_INCIDENT_EDIT_BLOCKED` in `logs/audit_log.csv`

---

## 4. CAPA Policy

- **Corrective Actions**: Immediate containment (<= 3 days) and root-level engineering controls (<= 14 days).
- **Preventive Actions**: Cross-area SOP replication and leading-indicator monitoring (<= 30 days).
- **Verification**: Physical EHS inspection, photo evidence, or audit spot-check before `VERIFIED` / `CLOSED`.
- **KPI Target**: >= 90% overall CAPA closure rate.

---

## 5. Role-Based Access Control (RBAC) Matrix

| Role | Data Scope | Accessible Tabs | RAG Standard Access |
|---|---|---|---|
| **Worker** | Own records only | Dashboard, Incidents, Near-Misses, Hazards, Safety Q&A, Training, PPE | `public`, `area_sop` (own area) |
| **Supervisor** | Own team / area | + Investigations, CAPA | + `team_sop` |
| **Safety Officer** | All plant incidents & investigations | + Audits, Analytics, Reports | + `officer_sop` |
| **EHS Head** | Enterprise-wide + confidential audits | All 13 tabs (incl. Admin) | + `confidential_audit` |
| **Auditor** | Read-only + audit reports | Dashboard, Incidents, Investigations, CAPA, Hazards, Safety Q&A, Training, PPE, Audits, Analytics, Reports | All + `confidential_audit` |
| **Admin** | System configuration & model retraining | All 13 tabs | All tiers |

---

## 6. Data Schema (`/data/` & `safety_system.db`)

- `areas.csv` (50 rows): `area_id, site_id, site_name, building, name, zone, workstation, type, risk_tier, workers_count, hazards_typical`
- `shifts.csv` (3 rows): `shift_id, name, start_time, end_time, days, risk_factor`
- `supervisors.csv` (200 rows): `supervisor_id, emp_id, name, department, area_id, shift_id, team_size`
- `employees.csv` (2,000 rows): `emp_id, name, role, department, area_id, supervisor_id, shift_id, hire_date, certifications, safety_training_completed, is_active`
- `incidents.csv` (10,000 rows): `incident_id, type, reported_at, reported_by, area_id, employee_id, shift_id, description, severity, body_part, immediate_actions, witnesses, photos_stub, status, root_cause_category`
- `near_misses.csv` (20,000 rows): `near_miss_id, reported_at, reported_by, area_id, near_miss_type, description, potential_severity, is_anonymous, led_to_recordable_30d`
- `hazards.csv` (15,000 rows): `hazard_id, area_id, category, description, risk_score, status, owner_id`
- `investigations.csv` (8,000 rows): `investigation_id, incident_id, lead_investigator_id, started_at, completed_at, methodology, root_cause_summary, root_cause_category`
- `corrective_actions.csv` (25,000 rows): `capa_id, investigation_id, action_type, description, owner_id, due_date, completed_at, verification_method, status`
- `safety_standards.csv` + `/safety_standards/*.pdf` (22 PDFs): OSHA, ISO 45001, internal & confidential SOPs
- `training_records.csv` (50,000 rows): `record_id, emp_id, training_id, training_name, completed_at, score, valid_until`
- `ppe_issues.csv` (10,000 rows): `issue_id, emp_id, ppe_type, issued_at, expired_at, condition`
- `audits.csv` (2,000 rows): `audit_id, area_id, auditor_id, audit_date, findings_count, major_findings, minor_findings, score, notes`
- `worker_feedback.csv` (500 rows): `feedback_id, submitted_at, area_id, shift_id, comment, sentiment, trust_level`

