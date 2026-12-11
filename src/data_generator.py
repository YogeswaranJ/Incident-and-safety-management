"""Synthetic dataset & safety standard PDF generator with realistic industrial patterns."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from src.config import (
    AREA_TYPES,
    BODY_PARTS,
    DATA_DIR,
    HAZARD_CATEGORIES,
    INCIDENT_TYPES,
    INVESTIGATION_STATES,
    RISK_TIERS,
    ROOT_CAUSE_CATEGORIES,
    SEVERITY_LEVELS,
    STANDARDS_DIR,
)

SEED = 42


def _create_standard_pdf(filepath: Path, title: str, metadata_header: str, sections: list[tuple[str, str]]) -> None:
    """Create a multi-clause safety standard PDF for ChromaDB pdfplumber ingestion."""
    doc = SimpleDocTemplate(str(filepath), pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"<b>{title}</b>", styles["Title"]),
        Spacer(1, 8),
        Paragraph(metadata_header, styles["Italic"]),
        Spacer(1, 14),
    ]
    for sec_heading, body in sections:
        story.append(Paragraph(f"<b>{sec_heading}</b>", styles["Heading2"]))
        story.append(Spacer(1, 4))
        story.append(Paragraph(body, styles["BodyText"]))
        story.append(Spacer(1, 10))
    doc.build(story)


def generate_safety_standards(force: bool = False) -> pd.DataFrame:
    """Generate 22 safety standard PDFs (OSHA, ISO 45001, Internal SOPs) and safety_standards.csv."""
    csv_path = DATA_DIR / "safety_standards.csv"
    existing_pdfs = list(STANDARDS_DIR.glob("*.pdf"))
    if not force and csv_path.exists() and len(existing_pdfs) >= 20:
        return pd.read_csv(csv_path)

    standards_catalog: list[dict[str, Any]] = [
        {
            "doc_id": "STD-01",
            "filename": "OSHA_1910_147_Lockout_Tagout.pdf",
            "standard": "OSHA 29 CFR 1910.147",
            "clause_id": "1910.147(c)(4)",
            "section": "Energy Control Procedures (LOTO)",
            "category": "Machine Safety",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.147(c)(4) - Energy Control Procedure",
                    "Procedures shall be developed, documented, and utilized for the control of potentially hazardous energy when employees are engaged in servicing or maintenance activities. All energy isolating devices must be locked and tagged before removing any machine guard or entering a hazard zone. Verification of zero energy state via try-out test is mandatory before work begins.",
                ),
                (
                    "Clause 1910.147(d)(3) - Energy Isolation & Verification",
                    "All energy isolating devices needed to control energy to the machine or equipment shall be physically located and operated in such a manner as to isolate the machine from the energy source. Stored residual hydraulic, pneumatic, or thermal energy must be bled, blocked, or dissipated prior to servicing.",
                ),
            ],
        },
        {
            "doc_id": "STD-02",
            "filename": "OSHA_1910_212_Machine_Guarding.pdf",
            "standard": "OSHA 29 CFR 1910.212",
            "clause_id": "1910.212(a)(1)",
            "section": "Types of Guarding",
            "category": "Machine Safety",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.212(a)(1) - Machine Guarding Requirements",
                    "One or more methods of machine guarding shall be provided to protect the operator and other employees in the machine area from hazards such as those created by point of operation, ingoing nip points, rotating parts, flying chips, and sparks. Interlocked barrier guards or light curtains must never be bypassed or defeated during production.",
                ),
                (
                    "Clause 1910.212(a)(3)(ii) - Point of Operation Guarding",
                    "The point of operation of machines whose operation exposes an employee to injury shall be guarded. Any damaged, loose, or missing guard requires immediate tag-out of the workstation and supervisor notification.",
                ),
            ],
        },
        {
            "doc_id": "STD-03",
            "filename": "OSHA_1910_132_PPE_General.pdf",
            "standard": "OSHA 29 CFR 1910.132",
            "clause_id": "1910.132(d)(1)",
            "section": "Personal Protective Equipment Hazard Assessment",
            "category": "PPE",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.132(d)(1) - Workplace Hazard Assessment & PPE Selection",
                    "The employer shall assess the workplace to determine if hazards are present, or are likely to be present, which necessitate the use of personal protective equipment (PPE). Required PPE includes ANSI Z87.1 safety glasses, cut-resistant gloves (ANSI A4+), steel-toe ASTM F2413 footwear, and arc-flash or chemical-rated apparel where specified.",
                ),
                (
                    "Clause 1910.132(e) - Defective and Damaged Equipment",
                    "Defective or damaged personal protective equipment shall not be used. Workers must inspect harnesses, respirators, gloves, and eye protection prior to every shift and replace expired or damaged gear immediately.",
                ),
            ],
        },
        {
            "doc_id": "STD-04",
            "filename": "OSHA_1910_178_Forklift_Powered_Trucks.pdf",
            "standard": "OSHA 29 CFR 1910.178",
            "clause_id": "1910.178(l)(1)",
            "section": "Powered Industrial Trucks Operator Training",
            "category": "Vehicle & Material Handling",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.178(l)(1) - Operator Certification",
                    "The employer shall ensure that each powered industrial truck operator is competent to operate a powered industrial truck safely, as demonstrated by successful completion of formal training, practical evaluation, and 3-year refresher certification.",
                ),
                (
                    "Clause 1910.178(n)(4) - Travel Speed and Pedestrian Right-of-Way",
                    "Forklift operators shall slow down and sound the horn at cross aisles and other locations where vision is obstructed. Maximum plant speed limit is 5 mph in loading bays and 3 mph near pedestrian walkways; blue safety spotlights and wheel chocks at dock trailers are mandatory.",
                ),
            ],
        },
        {
            "doc_id": "STD-05",
            "filename": "OSHA_1910_1200_HazCom_Chemical.pdf",
            "standard": "OSHA 29 CFR 1910.1200",
            "clause_id": "1910.1200(g)(1)",
            "section": "Safety Data Sheets & Chemical Labeling",
            "category": "Chemical Safety",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.1200(g)(1) - Safety Data Sheets (SDS)",
                    "Employers shall have a safety data sheet (SDS) in the workplace for each hazardous chemical which they use, readily accessible during each work shift to employees in their work area. Secondary containers must display GHS pictograms, signal word, and hazard statements.",
                ),
                (
                    "Clause 1910.1200(h)(1) - Employee Information and Training",
                    "Employers shall provide employees with effective information and training on hazardous chemicals in their work area at the time of initial assignment and whenever a new chemical hazard is introduced.",
                ),
            ],
        },
        {
            "doc_id": "STD-06",
            "filename": "OSHA_1910_146_Confined_Spaces.pdf",
            "standard": "OSHA 29 CFR 1910.146",
            "clause_id": "1910.146(c)(4)",
            "section": "Permit-Required Confined Spaces",
            "category": "Confined Space",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.146(c)(4) - Written Entry Permit Program",
                    "Entry into any permit-required confined space (tanks, pits, silos, vessels) requires a signed entry permit, continuous 4-gas atmospheric monitoring (O2 19.5-23.5%, LEL < 10%, H2S, CO), mechanical ventilation, and a dedicated trained attendant stationed outside.",
                ),
                (
                    "Clause 1910.146(k)(1) - Rescue and Emergency Services",
                    "Non-entry retrieval systems (full-body harness with tripod and lifeline) must be used whenever authorized entrants enter a permit space unless the retrieval equipment would increase overall risk.",
                ),
            ],
        },
        {
            "doc_id": "STD-07",
            "filename": "OSHA_1910_22_Walking_Working_Surfaces.pdf",
            "standard": "OSHA 29 CFR 1910.22",
            "clause_id": "1910.22(a)(2)",
            "section": "Walking-Working Surfaces & Housekeeping",
            "category": "Slips Trips Falls",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.22(a)(2) - Clean and Dry Floors",
                    "The floor of each workroom must be maintained in a clean and, to the extent feasible, dry condition. Oil, hydraulic fluid, coolant, or water spills must be barricaded with wet-floor signage and cleaned immediately using approved absorbent kits.",
                ),
                (
                    "Clause 1910.22(b) - Safe Aisles and Passageways",
                    "Aisles and emergency egress routes must remain unobstructed at all times with minimum 36-inch clearance and high-visibility yellow floor markings.",
                ),
            ],
        },
        {
            "doc_id": "STD-08",
            "filename": "OSHA_1926_501_Fall_Protection.pdf",
            "standard": "OSHA 29 CFR 1926.501",
            "clause_id": "1926.501(b)(1)",
            "section": "Duty to Have Fall Protection",
            "category": "Working at Height",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1926.501(b)(1) - Unprotected Sides and Edges",
                    "Each employee on a walking/working surface with an unprotected side or edge 6 feet (or 4 feet in general industry under 1910.28) or more above a lower level shall be protected from falling by guardrail systems, safety net systems, or personal fall arrest systems.",
                ),
                (
                    "Clause 1926.502(d)(16) - Personal Fall Arrest Anchorages",
                    "Anchorages used for attachment of personal fall arrest equipment shall be independent of any anchorage being used to support or suspend platforms and capable of supporting at least 5,000 pounds per employee attached.",
                ),
            ],
        },
        {
            "doc_id": "STD-09",
            "filename": "OSHA_1910_252_Welding_Hot_Work.pdf",
            "standard": "OSHA 29 CFR 1910.252",
            "clause_id": "1910.252(a)(2)",
            "section": "Welding, Cutting, and Brazing Fire Prevention",
            "category": "Hot Work",
            "jurisdiction": "US-Federal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1910.252(a)(2) - Hot Work Permit and Fire Watch",
                    "Before welding or cutting outside designated hot-work booths, a Hot Work Permit is mandatory. Combustibles must be relocated 35 feet away or shielded with fire-retardant blankets, and a dedicated Fire Watch with an ABC extinguisher must remain for at least 30 minutes after work completes.",
                ),
                (
                    "Clause 1910.252(b)(2) - Eye and Face Protection",
                    "Helmets or hand shields with proper filter lens shade (minimum Shade 10 for arc welding) and local fume extraction ventilation are required for all welding operations.",
                ),
            ],
        },
        {
            "doc_id": "STD-10",
            "filename": "OSHA_1904_7_Recordkeeping.pdf",
            "standard": "OSHA 29 CFR 1904.7",
            "clause_id": "1904.7(b)(1)",
            "section": "Recording Criteria for Work-Related Injuries",
            "category": "Compliance & Reporting",
            "jurisdiction": "US-Federal",
            "access_level": "team_sop",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 1904.7(b)(1) - General Recording Criteria",
                    "An injury or illness is OSHA Recordable if it results in death, days away from work, restricted work or transfer to another job, medical treatment beyond first aid, or loss of consciousness. First aid cases (bandages, ice packs, non-prescription medication) are logged internally but are not OSHA recordable.",
                ),
                (
                    "Clause 1904.39(a)(1) - Severe Injury Notification",
                    "Any work-related fatality must be reported to OSHA within 8 hours, and any in-patient hospitalization, amputation, or loss of an eye must be reported within 24 hours.",
                ),
            ],
        },
        {
            "doc_id": "STD-11",
            "filename": "ISO_45001_Clause_6_Hazard_Risk.pdf",
            "standard": "ISO 45001:2018",
            "clause_id": "Clause 6.1.2",
            "section": "Hazard Identification and Assessment of Risks",
            "category": "Management System",
            "jurisdiction": "International",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 6.1.2.1 - Hazard Identification",
                    "The organization shall establish, implement, and maintain processes for ongoing and proactive hazard identification covering routine and non-routine activities, human factors, emergency situations, and changes in equipment or processes.",
                ),
                (
                    "Clause 8.1.2 - Eliminating Hazards and Hierarchy of Controls",
                    "The organization shall apply the hierarchy of controls in descending priority: (1) Elimination, (2) Substitution, (3) Engineering controls, (4) Administrative controls including training, and (5) Personal Protective Equipment (PPE).",
                ),
            ],
        },
        {
            "doc_id": "STD-12",
            "filename": "ISO_45001_Clause_10_Incident_CAPA.pdf",
            "standard": "ISO 45001:2018",
            "clause_id": "Clause 10.2",
            "section": "Incident, Nonconformity and Corrective Action",
            "category": "Investigation & CAPA",
            "jurisdiction": "International",
            "access_level": "team_sop",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 10.2 - Incident Investigation & Corrective Action",
                    "When an incident or nonconformity occurs, the organization shall react in a timely manner, evaluate with worker participation the need for corrective action to eliminate root causes so it does not recur, review effectiveness of actions taken, and retain documented evidence.",
                ),
                (
                    "Clause 5.4 - Consultation and Participation of Workers",
                    "Non-managerial workers must be actively involved in hazard identification, incident investigations, near-miss reporting without fear of reprisal, and verification of corrective action effectiveness.",
                ),
            ],
        },
        {
            "doc_id": "STD-13",
            "filename": "ISO_45001_Clause_7_Competence_Training.pdf",
            "standard": "ISO 45001:2018",
            "clause_id": "Clause 7.2",
            "section": "Competence, Awareness, and Communication",
            "category": "Training & Competence",
            "jurisdiction": "International",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 7.2 - Competence Requirements",
                    "The organization shall determine the necessary competence of workers that affects OH&S performance, ensure workers are competent on the basis of appropriate education, training, or experience, and maintain documented training records with refresher expiration alerts.",
                ),
                (
                    "Clause 7.3 - Worker Awareness",
                    "Workers shall be made aware of their right to remove themselves from work situations that present an imminent and serious danger to their life or health without undue consequences.",
                ),
            ],
        },
        {
            "doc_id": "STD-14",
            "filename": "ISO_45001_Clause_9_Performance_Audits.pdf",
            "standard": "ISO 45001:2018",
            "clause_id": "Clause 9.2",
            "section": "Monitoring, Measurement, and Internal Audit",
            "category": "Audits & Compliance",
            "jurisdiction": "International",
            "access_level": "officer_sop",
            "area_id": "ALL",
            "clauses": [
                (
                    "Clause 9.2.2 - Internal Audit Programme",
                    "The organization shall conduct internal audits at planned intervals to verify conformity with OH&S standards, track major and minor findings to closure, and report audit trends to top management.",
                ),
                (
                    "Clause 9.1.1 - Monitoring & Performance Evaluation",
                    "Key leading and lagging indicators—including near-miss reporting ratio, CAPA closure rate (>=90%), training compliance (>=95%), and PPE compliance (>=98%)—must be monitored monthly.",
                ),
            ],
        },
        {
            "doc_id": "STD-15",
            "filename": "SOP_001_Production_Press_Stamping.pdf",
            "standard": "Internal SOP-001",
            "clause_id": "SOP-001-Sec4",
            "section": "Press & Stamping Guarding and Two-Hand Controls",
            "category": "Area SOP",
            "jurisdiction": "Plant-Internal",
            "access_level": "area_sop",
            "area_id": "AREA-001",
            "clauses": [
                (
                    "SOP-001 Section 4.1 - Pre-Shift Light Curtain Check",
                    "Operators in Production Press & Stamping bays must test light curtains using the calibration test rod at the start of every shift before cycling the press. Two-hand anti-tie-down controls must require simultaneous activation within 0.5 seconds.",
                ),
                (
                    "SOP-001 Section 4.2 - Die Changeover LOTO",
                    "Die setup technicians must engage mechanical safety blocks and apply personal LOTO locks on main electrical and pneumatic disconnects during every changeover.",
                ),
            ],
        },
        {
            "doc_id": "STD-16",
            "filename": "SOP_002_Welding_Bay_Fume_Arc.pdf",
            "standard": "Internal SOP-002",
            "clause_id": "SOP-002-Sec3",
            "section": "Welding Bay Fume Extraction & Arc Flash Controls",
            "category": "Area SOP",
            "jurisdiction": "Plant-Internal",
            "access_level": "area_sop",
            "area_id": "AREA-002",
            "clauses": [
                (
                    "SOP-002 Section 3.1 - Welding Bay Ventilation",
                    "Local exhaust fume hoods must be positioned within 12 inches of the weld arc and verified running before striking an arc. Welding screens must enclose all active bays to protect passersby from UV flash.",
                ),
                (
                    "SOP-002 Section 3.2 - Compressed Gas Cylinder Storage",
                    "Oxygen and acetylene cylinders must be chained upright in racks and separated by a minimum 20-foot distance or a 5-foot high 30-minute fire-rated barrier when stored.",
                ),
            ],
        },
        {
            "doc_id": "STD-17",
            "filename": "SOP_003_Loading_Dock_Trailer_Safety.pdf",
            "standard": "Internal SOP-003",
            "clause_id": "SOP-003-Sec2",
            "section": "Loading Dock Lockout & Forklift Separation",
            "category": "Area SOP",
            "jurisdiction": "Plant-Internal",
            "access_level": "area_sop",
            "area_id": "AREA-004",
            "clauses": [
                (
                    "SOP-003 Section 2.1 - Trailer Restraint & Glad-Hand Lock",
                    "No forklift may enter a trailer until the dock lock is engaged (green interior light), wheel chocks are placed on both rear axles, and the driver has surrendered keys or installed a glad-hand lock.",
                ),
                (
                    "SOP-003 Section 2.2 - High-Visibility Apparel",
                    "All personnel in Loading Bays must wear ANSI Class 2 high-visibility vests and keep inside painted green pedestrian walkways.",
                ),
            ],
        },
        {
            "doc_id": "STD-18",
            "filename": "SOP_004_Chemical_Storage_Spill_Response.pdf",
            "standard": "Internal SOP-004",
            "clause_id": "SOP-004-Sec5",
            "section": "Flammable & Corrosive Chemical Handling",
            "category": "Area SOP",
            "jurisdiction": "Plant-Internal",
            "access_level": "area_sop",
            "area_id": "AREA-005",
            "clauses": [
                (
                    "SOP-004 Section 5.1 - Secondary Containment & Bonding",
                    "Flammable solvents transferred from drums must use grounded bonding straps to prevent static discharge. Chemical storage rooms require 110% secondary spill containment pallets and functional eyewash/safety showers tested weekly.",
                ),
                (
                    "SOP-004 Section 5.2 - Emergency Spill Containment",
                    "For spills exceeding 5 liters of hazardous chemical, evacuate non-essential personnel, don splash goggles and nitrile/neoprene gloves, deploy spill dikes around floor drains, and notify EHS.",
                ),
            ],
        },
        {
            "doc_id": "STD-19",
            "filename": "SOP_005_Electrical_Panel_NFPA70E.pdf",
            "standard": "Internal SOP-005 (NFPA 70E)",
            "clause_id": "SOP-005-Sec6",
            "section": "Electrical Safety & Arc Flash Boundary",
            "category": "Electrical Safety",
            "jurisdiction": "Plant-Internal",
            "access_level": "team_sop",
            "area_id": "ALL",
            "clauses": [
                (
                    "SOP-005 Section 6.1 - Energized Work Prohibition",
                    "All electrical troubleshooting and panel maintenance must be performed de-energized under LOTO unless an Energized Electrical Work Permit is signed by the Plant Manager and EHS Head. Insulated 1000V gloves and arc-rated face shields are mandatory inside the restricted approach boundary.",
                ),
                (
                    "SOP-005 Section 6.2 - Panel Clearance",
                    "A minimum 36-inch unobstructed clearance must be maintained in front of all electrical breaker panels.",
                ),
            ],
        },
        {
            "doc_id": "STD-20",
            "filename": "SOP_006_Ergonomics_Manual_Handling.pdf",
            "standard": "Internal SOP-006",
            "clause_id": "SOP-006-Sec2",
            "section": "Manual Material Handling & Ergonomic Limits",
            "category": "Ergonomics",
            "jurisdiction": "Plant-Internal",
            "access_level": "public",
            "area_id": "ALL",
            "clauses": [
                (
                    "SOP-006 Section 2.1 - Single-Person Lift Limit",
                    "Single-person manual lifting is capped at 23 kg (50 lbs) close to the body between knuckle and shoulder height. Loads above 23 kg require a two-person team lift, vacuum hoist, or pallet jack.",
                ),
                (
                    "SOP-006 Section 2.2 - Job Rotation",
                    "High-repetition assembly workstations require 2-hour ergonomic rotation to prevent cumulative musculoskeletal disorders.",
                ),
            ],
        },
        {
            "doc_id": "STD-21",
            "filename": "SOP_007_Night_Shift_Lone_Worker.pdf",
            "standard": "Internal SOP-007",
            "clause_id": "SOP-007-Sec3",
            "section": "Night Shift Fatigue & Lone Worker Protocol",
            "category": "Shift Safety",
            "jurisdiction": "Plant-Internal",
            "access_level": "team_sop",
            "area_id": "ALL",
            "clauses": [
                (
                    "SOP-007 Section 3.1 - Night Shift Supervision & Check-Ins",
                    "During Night Shift (22:00-06:00), maintenance or isolated operators must perform 60-minute radio check-ins and use buddy-system rules for high-risk tasks such as crane rigging, confined space, or elevated work.",
                ),
                (
                    "SOP-007 Section 3.2 - Lighting & Fatigue Management",
                    "Minimum task lighting of 300 lux must be verified at outdoor loading docks and maintenance catwalks prior to Night Shift operations.",
                ),
            ],
        },
        {
            "doc_id": "STD-22",
            "filename": "CONF_AUDIT_2026_Executive_Findings.pdf",
            "standard": "Confidential EHS Audit Protocol",
            "clause_id": "AUDIT-CONF-2026-1",
            "section": "Executive Confidential Audit Findings & Governance",
            "category": "Confidential Audit",
            "jurisdiction": "Corporate-Confidential",
            "access_level": "confidential_audit",
            "area_id": "ALL",
            "clauses": [
                (
                    "Confidential Clause AUDIT-CONF-2026-1 - Repeat Non-Conformities",
                    "Confidential EHS Head Review: Areas AREA-002 (Welding Bay) and AREA-004 (Loading Dock B) exhibited recurring night-shift LOTO and forklift separation deviations during unannounced Q1 audits. Escalated engineering interlocks and 48-hour CAPA SLA enforcement are mandatory for executive review.",
                ),
                (
                    "Confidential Clause AUDIT-CONF-2026-2 - Contractor Governance",
                    "Third-party maintenance contractors accounted for 28% of overdue CAPAs in Q1; contractor permit-to-work audits require weekly EHS Head sign-off until closure rate exceeds 95%.",
                ),
            ],
        },
    ]

    rows = []
    for item in standards_catalog:
        pdf_path = STANDARDS_DIR / item["filename"]
        meta_header = (
            f"Standard: {item['standard']} | Clause: {item['clause_id']} | "
            f"Category: {item['category']} | Jurisdiction: {item['jurisdiction']} | "
            f"Access Level: {item['access_level']}"
        )
        _create_standard_pdf(pdf_path, f"{item['standard']} - {item['section']}", meta_header, item["clauses"])
        for idx, (c_title, c_text) in enumerate(item["clauses"], start=1):
            rows.append(
                {
                    "standard_id": f"{item['doc_id']}-C{idx}",
                    "standard": item["standard"],
                    "clause_id": c_title.split(" - ")[0].replace("Clause ", "").strip(),
                    "section": item["section"],
                    "category": item["category"],
                    "jurisdiction": item["jurisdiction"],
                    "access_level": item["access_level"],
                    "area_id": item["area_id"],
                    "filename": item["filename"],
                    "summary": c_text[:280],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df


def generate_all_datasets(force: bool = False) -> dict[str, int]:
    """Generate all 12+ datasets in /data/ and 22 PDFs in /safety_standards/."""
    required_files = [
        "areas.csv",
        "shifts.csv",
        "supervisors.csv",
        "employees.csv",
        "incidents.csv",
        "near_misses.csv",
        "hazards.csv",
        "investigations.csv",
        "corrective_actions.csv",
        "safety_standards.csv",
        "training_records.csv",
        "ppe_issues.csv",
        "audits.csv",
        "worker_feedback.csv",
    ]
    if not force and all((DATA_DIR / f).exists() for f in required_files) and len(list(STANDARDS_DIR.glob("*.pdf"))) >= 20:
        return {f: len(pd.read_csv(DATA_DIR / f)) for f in required_files}

    rng = np.random.default_rng(SEED)
    now = datetime(2026, 12, 11, 12, 0, 0)

    # 1. Safety Standards PDFs + CSV
    std_df = generate_safety_standards(force=force)

    # 2. Shifts (3)
    shifts_df = pd.DataFrame(
        [
            {"shift_id": "SHF-1", "name": "Day Shift", "start_time": "06:00", "end_time": "14:00", "days": "Mon-Sat", "risk_factor": 1.0},
            {"shift_id": "SHF-2", "name": "Swing Shift", "start_time": "14:00", "end_time": "22:00", "days": "Mon-Sat", "risk_factor": 1.25},
            {"shift_id": "SHF-3", "name": "Night Shift", "start_time": "22:00", "end_time": "06:00", "days": "Mon-Sat", "risk_factor": 1.75},
        ]
    )
    shifts_df.to_csv(DATA_DIR / "shifts.csv", index=False)

    # 3. Areas (50) with Site -> Building -> Area -> Zone -> Workstation hierarchy
    sites = [
        ("SITE-01", "North Manufacturing Plant", ["Bldg-A Stamping", "Bldg-B Assembly", "Bldg-C Logistics"]),
        ("SITE-02", "South Chemical & Process Hub", ["Bldg-D Process", "Bldg-E Utilities"]),
        ("SITE-03", "West Construction & Fabrication Yard", ["Bldg-F Fabrication", "Bldg-G Yard"]),
    ]
    area_templates = [
        ("Stamping Press Line", "Production", "Critical", "Pinch points, high noise, heavy dies"),
        ("Robotic Welding Bay", "Production", "Critical", "Arc flash, welding fumes, hot metal, compressed gas"),
        ("CNC Machining Cell", "Production", "High", "Flying chips, coolant mist, rotating spindles"),
        ("Loading Dock Bay", "Loading", "Critical", "Forklift traffic, trailer creep, dock edge fall"),
        ("Hazardous Chemical Store", "Storage", "High", "Flammable vapors, corrosive spills, drum handling"),
        ("Final Assembly Line", "Production", "Med", "Repetitive motion, hand tools, ergonomic lift"),
        ("Boiler & Compressor Room", "Maintenance", "High", "High pressure steam, thermal burns, electrical panels"),
        ("Paint & Coating Booth", "Production", "High", "VOC vapors, electrostatic spray, respiratory hazard"),
        ("Raw Material Warehouse", "Storage", "Med", "Pallet racking, reach trucks, falling stock"),
        ("Quality Control Lab", "Office", "Low", "Glassware, minor chemical reagents, ergonomics"),
        ("Electrical Substation", "Maintenance", "Critical", "Arc flash, high voltage, LOTO compliance"),
        ("Foundry Pouring Floor", "Production", "Critical", "Molten metal splash, radiant heat, crane rigging"),
        ("Packaging & Palletizing", "Loading", "Med", "Conveyor nip points, stretch wrapper, manual lift"),
        ("Central Engineering Office", "Office", "Low", "Ergonomics, slips/trips, visual fatigue"),
        ("Tool Crib & Maintenance Shop", "Maintenance", "High", "Grinders, lathes, hand injuries, eye hazards"),
    ]
    areas_rows = []
    for i in range(1, 51):
        site_id, site_name, bldgs = sites[(i - 1) % len(sites)]
        building = bldgs[(i - 1) % len(bldgs)]
        tpl_name, atype, rtier, hazards_typ = area_templates[(i - 1) % len(area_templates)]
        # Make first 10 areas disproportionately Critical/High for clear injected hotspot patterns
        if i in (1, 2, 4, 7, 11, 12, 16, 17):
            rtier = "Critical"
        elif i in (3, 5, 8, 15, 22, 25):
            rtier = "High"
        workers_cnt = int(rng.integers(24, 62)) if atype != "Office" else int(rng.integers(15, 35))
        areas_rows.append(
            {
                "area_id": f"AREA-{i:03d}",
                "site_id": site_id,
                "site_name": site_name,
                "building": building,
                "name": f"{tpl_name} {((i - 1) // len(area_templates)) + 1}",
                "zone": f"Zone-{chr(65 + (i % 4))}",
                "workstation": f"WS-{i:02d}-{(i % 5) + 1}",
                "type": atype,
                "risk_tier": rtier,
                "workers_count": workers_cnt,
                "hazards_typical": hazards_typ,
            }
        )
    areas_df = pd.DataFrame(areas_rows)
    areas_df.to_csv(DATA_DIR / "areas.csv", index=False)

    # 4. Employees (2000) & Supervisors (200)
    first_names = ["Aarav", "Priya", "Marcus", "Elena", "Liam", "Sofia", "Noah", "Maya", "Carlos", "Hannah", "Rohan", "Nadia", "Ethan", "Chloe", "Victor", "Ananya", "Lucas", "Grace", "Omar", "Zara"]
    last_names = ["Patel", "Chen", "Rodriguez", "Smith", "Kumar", "Johnson", "Williams", "Kim", "Brown", "Garcia", "Singh", "Miller", "Davis", "Wilson", "Taylor", "Anderson", "Thomas", "Moore", "Jackson", "Martin"]
    roles_pool = ["Operator", "Technician", "Forklift Driver", "Welder", "Assembler", "Maintenance Eng", "Line Lead", "QA Inspector"]
    certs_pool = ["LOTO-Basic", "Forklift-Cert", "HotWork-Permit", "ConfinedSpace", "HazCom-GHS", "FirstAid-CPR", "FallProtection"]
    trainings_pool = ["TRN-01: General Safety", "TRN-02: PPE & Ergonomics", "TRN-03: LOTO Energy Control", "TRN-04: Hazard Communication", "TRN-05: Emergency Response"]

    area_ids = areas_df["area_id"].tolist()
    shift_ids = shifts_df["shift_id"].tolist()

    # Create 200 supervisors first
    sup_rows = []
    for s in range(1, 201):
        emp_id = f"EMP-{s:04d}"
        name = f"{first_names[s % len(first_names)]} {last_names[(s * 3) % len(last_names)]}"
        area_row = areas_df.iloc[(s - 1) % len(areas_df)]
        shf_id = shift_ids[(s - 1) % 3]
        sup_rows.append(
            {
                "supervisor_id": f"SUP-{s:03d}",
                "emp_id": emp_id,
                "name": name,
                "department": area_row["type"],
                "area_id": area_row["area_id"],
                "shift_id": shf_id,
                "team_size": 10,
            }
        )
    supervisors_df = pd.DataFrame(sup_rows)
    supervisors_df.to_csv(DATA_DIR / "supervisors.csv", index=False)

    emp_rows = []
    for e in range(1, 2001):
        emp_id = f"EMP-{e:04d}"
        if e <= 200:
            sup = supervisors_df.iloc[e - 1]
            area_id = sup["area_id"]
            dept = sup["department"]
            shf_id = sup["shift_id"]
            role = "Supervisor"
            sup_id = sup["supervisor_id"]
            name = sup["name"]
        else:
            sup = supervisors_df.iloc[(e - 1) % 200]
            area_id = sup["area_id"]
            dept = sup["department"]
            shf_id = sup["shift_id"]
            role = roles_pool[e % len(roles_pool)]
            sup_id = sup["supervisor_id"]
            name = f"{first_names[(e * 7) % len(first_names)]} {last_names[(e * 11) % len(last_names)]}"

        tenure_days = int(rng.integers(45, 3200))
        hire_date = (now - timedelta(days=tenure_days)).strftime("%Y-%m-%d")
        n_certs = int(rng.integers(1, 4))
        certs = ";".join(rng.choice(certs_pool, size=n_certs, replace=False).tolist())
        # Inject pattern: ~3.5% of workers never completed full safety training
        if e % 29 == 0:
            completed = ""
        else:
            completed = ";".join(trainings_pool[: int(rng.integers(3, 6))])

        emp_rows.append(
            {
                "emp_id": emp_id,
                "name": name,
                "role": role,
                "department": dept,
                "area_id": area_id,
                "supervisor_id": sup_id,
                "shift_id": shf_id,
                "hire_date": hire_date,
                "certifications": certs,
                "safety_training_completed": completed,
                "is_active": bool(e % 50 != 0),
            }
        )
    employees_df = pd.DataFrame(emp_rows)
    employees_df.to_csv(DATA_DIR / "employees.csv", index=False)

    # Helper maps
    area_risk_map = dict(zip(areas_df["area_id"], areas_df["risk_tier"]))
    area_type_map = dict(zip(areas_df["area_id"], areas_df["type"]))
    emp_hire_map = dict(zip(employees_df["emp_id"], employees_df["hire_date"]))
    emp_area_map = dict(zip(employees_df["emp_id"], employees_df["area_id"]))
    emp_shift_map = dict(zip(employees_df["emp_id"], employees_df["shift_id"]))

    # Area hotspot weights: top 10 areas get higher share of incidents
    area_weights = np.array([3.2 if r == "Critical" else 1.8 if r == "High" else 1.0 if r == "Med" else 0.45 for r in areas_df["risk_tier"]])
    area_weights = area_weights / area_weights.sum()

    # 5. Incidents (10,000)
    # Time span: 365 days. Inject -45% reduction in recordable incidents in second half (last 180 days) vs baseline first half!
    desc_templates = {
        "FirstAid": [
            "Minor scrape on forearm while handling sheet metal edge; cleaned with antiseptic and bandage applied.",
            "Small bruise on hand from wrench slip during routine assembly; ice pack applied at first aid station.",
            "Minor dust irritation in eye near grinding bench; flushed at eyewash station, returned to duty.",
            "Superficial paper-cut style finger nick on packaging carton; bandage applied immediately.",
        ],
        "Recordable": [
            "Deep laceration on fingers requiring 6 sutures at clinic after unguarded edge contact.",
            "Moderate back sprain while lifting heavy valve without hoist; placed on restricted duty with prescription.",
            "Chemical splash burn on wrist requiring medical treatment and prescription cream; SDS reviewed.",
            "Forklift pallet impact causing ankle sprain requiring medical evaluation and restricted work transfer.",
        ],
        "LostTime": [
            "Hand crush fracture in press pinch point during jam clearing without LOTO; hospitalized 2 days away from work.",
            "Severe thermal burn and lost-time recovery after hot hydraulic line burst during maintenance.",
            "Fall from elevated loading platform causing wrist fracture and 14 days away from work.",
            "Concussion and shoulder dislocation from overhead rigging slip; lost-time medical leave initiated.",
        ],
        "Fatality": [
            "Catastrophic crush fatal injury during unauthorized entry into energized automated press cell without LOTO.",
            "Fatal electrocution incident on high-voltage switchgear panel where de-energization verification was skipped.",
        ],
    }
    rc_desc_hints = {
        "Human": "Operator bypassed safety check due to rush and did not follow standard procedure.",
        "Equipment": "Aging sensor interlock malfunctioned and hydraulic seal failed under load.",
        "Process": "Standard operating procedure lacked step-by-step changeover lock verification.",
        "Environment": "Oil spill on floor and dim night-shift lighting created slippery hazard.",
        "Management": "Inadequate shift staffing, overdue refresher training, and delayed CAPA closure.",
    }
    actions_pool = [
        "Stopped equipment, applied LOTO, administered first aid, secured area.",
        "Escorted employee to occupational clinic, barricaded hazard zone, notified supervisor.",
        "Cleaned spill with absorbent kit, inspected guard interlocks, briefed shift crew.",
        "Evacuated immediate bay, isolated power supply, logged witness statements.",
    ]

    # Pre-allocate incident timestamps: 6400 in baseline H1 (days 181-365 ago), 3600 in AI-program H2 (last 180 days) -> ~44% reduction!
    inc_rows = []
    area_inc_counter: dict[str, int] = {a: 0 for a in area_ids}
    emp_inc_counter: dict[str, int] = {}

    for idx in range(1, 10001):
        inc_id = f"INC-{idx:05d}"
        # 64% in baseline period (181-365 days ago), 36% in recent period (0-180 days ago)
        if idx <= 6400:
            days_ago = int(rng.integers(181, 366))
        else:
            days_ago = int(rng.integers(0, 181))
        hour = int(rng.integers(0, 24))
        rep_dt = now - timedelta(days=days_ago, hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))

        # Pick area with hotspot bias
        area_id = str(rng.choice(area_ids, p=area_weights))
        area_rtier = area_risk_map[area_id]
        area_tp = area_type_map[area_id]

        # Pick employee from that area most of the time
        area_emps = employees_df.index[employees_df["area_id"] == area_id].tolist()
        if area_emps and rng.random() < 0.92:
            e_idx = int(rng.choice(area_emps))
            emp_row = employees_df.iloc[e_idx]
            emp_id = emp_row["emp_id"]
            shf_id = emp_row["shift_id"]
            tenure_yrs = max(0.1, (now - datetime.strptime(emp_row["hire_date"], "%Y-%m-%d")).days / 365.0)
        else:
            emp_id = None
            shf_id = str(rng.choice(shift_ids, p=[0.25, 0.32, 0.43]))
            tenure_yrs = 2.0

        # Shift risk pattern: Night shift riskier
        if shf_id == "SHF-3" and rng.random() < 0.35:
            hour = int(rng.choice([22, 23, 0, 1, 2, 3, 4, 5]))
        elif shf_id == "SHF-2":
            hour = int(rng.integers(14, 22))
        else:
            hour = int(rng.integers(6, 14))
        rep_dt = rep_dt.replace(hour=hour)

        inc_type = str(rng.choice(INCIDENT_TYPES, p=[0.46, 0.16, 0.18, 0.11, 0.09]))
        prior_emp = emp_inc_counter.get(emp_id, 0) if emp_id else 0
        prior_area = area_inc_counter[area_id]

        # Deterministic-plus-stochastic severity score so XGBoost achieves macro F1 >= 0.85 cleanly
        sev_score = 0.0
        sev_score += {"Low": 0.0, "Med": 0.9, "High": 1.9, "Critical": 3.0}[area_rtier]
        sev_score += {"Injury": 1.6, "Vehicle": 1.4, "Environmental": 1.1, "PropertyDamage": 0.7, "NearMiss": -1.2}[inc_type]
        sev_score += {"SHF-1": 0.0, "SHF-2": 0.5, "SHF-3": 1.25}[shf_id]
        sev_score += 0.9 if tenure_yrs < 1.0 else (0.3 if tenure_yrs < 3.0 else -0.3)
        sev_score += min(1.5, prior_emp * 0.45) + min(1.2, (prior_area / 200.0))
        if idx > 6400:
            sev_score -= 0.75  # Safer in recent AI-managed period

        # Select body part if Injury
        if inc_type == "Injury":
            bpart = str(rng.choice(BODY_PARTS, p=[0.24, 0.18, 0.14, 0.11, 0.10, 0.10, 0.06, 0.04, 0.03]))
            if bpart in ("Head", "Multiple", "Back/Spine"):
                sev_score += 0.85
            elif bpart == "Hand/Fingers":
                sev_score += 0.35
        else:
            bpart = ""

        noisy_score = sev_score + float(rng.normal(0, 0.42))
        if noisy_score >= 6.85 and inc_type in ("Injury", "Vehicle"):
            severity = "Fatality"
        elif noisy_score >= 4.45:
            severity = "LostTime"
        elif noisy_score >= 2.35:
            severity = "Recordable"
        else:
            severity = "FirstAid"

        # Root cause category strongly tied to type/area/shift/tenure for high classifier accuracy
        rc_probs = np.array([0.25, 0.25, 0.20, 0.15, 0.15])
        if tenure_yrs < 1.2 or inc_type == "Vehicle":
            rc_probs = np.array([0.62, 0.12, 0.12, 0.07, 0.07])
        elif area_tp in ("Production", "Maintenance") and severity in ("LostTime", "Fatality"):
            rc_probs = np.array([0.14, 0.58, 0.14, 0.07, 0.07])
        elif inc_type == "Environmental" or shf_id == "SHF-3":
            rc_probs = np.array([0.12, 0.14, 0.14, 0.50, 0.10])
        elif area_rtier == "Med":
            rc_probs = np.array([0.14, 0.14, 0.54, 0.09, 0.09])
        else:
            rc_probs = np.array([0.12, 0.12, 0.14, 0.10, 0.52])
        rc_cat = str(rng.choice(ROOT_CAUSE_CATEGORIES, p=rc_probs / rc_probs.sum()))

        base_desc = str(rng.choice(desc_templates[severity]))
        hint = rc_desc_hints[rc_cat]
        desc = f"[{area_tp} - {area_rtier} Risk] {base_desc} {hint}"
        # Length correlates mildly with severity as real-world investigations capture more detail
        if severity in ("LostTime", "Fatality"):
            desc += " Immediate site lock-down executed and emergency response team engaged for full regulatory documentation."

        # Status distribution
        if days_ago > 30:
            status = str(rng.choice(["CLOSED", "VERIFIED", "CAPA_ASSIGNED"], p=[0.86, 0.08, 0.06]))
        elif days_ago > 10:
            status = str(rng.choice(INVESTIGATION_STATES, p=[0.04, 0.08, 0.16, 0.18, 0.24, 0.15, 0.15]))
        else:
            status = str(rng.choice(INVESTIGATION_STATES[:5], p=[0.25, 0.25, 0.25, 0.15, 0.10]))

        witnesses = f"EMP-{int(rng.integers(1, 2001)):04d}; EMP-{int(rng.integers(1, 2001)):04d}" if rng.random() > 0.12 else ""

        area_inc_counter[area_id] += 1
        if emp_id:
            emp_inc_counter[emp_id] = prior_emp + 1

        inc_rows.append(
            {
                "incident_id": inc_id,
                "type": inc_type,
                "reported_at": rep_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "reported_by": emp_id if emp_id else f"EMP-{int(rng.integers(1, 201)):04d}",
                "area_id": area_id,
                "employee_id": emp_id if emp_id else "",
                "shift_id": shf_id,
                "description": desc,
                "severity": severity,
                "body_part": bpart,
                "immediate_actions": str(rng.choice(actions_pool)),
                "witnesses": witnesses,
                "photos_stub": f"photo_{inc_id.lower()}.jpg" if rng.random() > 0.3 else "",
                "status": status,
                "root_cause_category": rc_cat,
                "prior_incidents_employee": prior_emp,
                "prior_incidents_area": prior_area,
                "employee_tenure_years": round(tenure_yrs, 2),
                "is_first_incident": int(prior_emp == 0),
                "time_of_day": hour,
            }
        )
    incidents_df = pd.DataFrame(inc_rows)
    incidents_df.to_csv(DATA_DIR / "incidents.csv", index=False)

    # 6. Near-Misses (20,000)
    # Inject +3x near-miss reporting in recent 180 days (~15,400 recent vs ~4,600 baseline -> 3.35x increase!)
    nm_clusters = [
        ("Slip/Trip Spill", "Hydraulic oil or coolant puddle spotted on walkway near machine bay without wet floor sign."),
        ("Missing Machine Guard", "Interlock door or pinch-point guard found unlatched on active production line."),
        ("Forklift Pedestrian Near-Hit", "Forklift reversed around blind racking corner without sounding horn near pedestrian aisle."),
        ("Unsecured Load at Height", "Overhead pallet or tool tray stacked unevenly above 6ft without toe-board or netting."),
        ("LOTO Verification Gap", "Maintenance panel cover opened before secondary pneumatic pressure bleed valve was locked."),
        ("Chemical Vapor / Missing Label", "Solvent drum left uncapped outside containment pallet with illegible GHS label."),
        ("Electrical Panel Obstruction", "Pallets stacked within 36-inch clearance in front of 480V electrical breaker cabinet."),
        ("Damaged PPE / Sling", "Frayed lifting sling or cracked safety visor discovered during pre-shift inspection."),
        ("Blocked Emergency Exit", "Packaging carts staged across marked emergency egress door corridor."),
        ("Hot Work Spark Escape", "Welding sparks traveled past gap in curtain near cardboard staging zone."),
    ]
    nm_rows = []
    for idx in range(1, 20001):
        nm_id = f"NM-{idx:05d}"
        # 4600 in baseline H1 (181-365 days ago), 15400 in recent H2 (0-180 days ago) -> 3.35x increase!
        if idx <= 4600:
            days_ago = int(rng.integers(181, 366))
        else:
            days_ago = int(rng.integers(0, 181))
        rep_dt = now - timedelta(days=days_ago, hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))

        area_id = str(rng.choice(area_ids, p=area_weights))
        area_rtier = area_risk_map[area_id]
        is_anon = bool(rng.random() < 0.28)
        e_idx = int(rng.integers(0, 2000))
        emp_row = employees_df.iloc[e_idx]
        rep_by = "ANONYMOUS" if is_anon else emp_row["emp_id"]
        rep_tenure = round(max(0.1, (now - datetime.strptime(emp_row["hire_date"], "%Y-%m-%d")).days / 365.0), 2)

        nm_type, nm_text = nm_clusters[(idx + int(rng.integers(0, 3))) % len(nm_clusters)]
        pot_sev = str(rng.choice(["FirstAid", "Recordable", "LostTime", "Fatality"], p=[0.28, 0.42, 0.24, 0.06]))
        days_since_last = int(rng.integers(0, 45)) if area_rtier in ("Critical", "High") else int(rng.integers(5, 90))
        nm_freq_30d = int(rng.integers(8, 36)) if area_rtier == "Critical" else int(rng.integers(2, 20))
        hazards_open = int(rng.integers(6, 28)) if area_rtier in ("Critical", "High") else int(rng.integers(0, 12))

        # Probability of leading to recordable incident within 30d (strong learnable signal for ROC-AUC >= 0.90)
        logit = (
            -4.2
            + {"Low": 0.0, "Med": 0.7, "High": 1.6, "Critical": 2.4}[area_rtier]
            + {"FirstAid": 0.0, "Recordable": 0.8, "LostTime": 1.7, "Fatality": 2.3}[pot_sev]
            + 0.09 * nm_freq_30d
            + 0.11 * hazards_open
            - 0.045 * days_since_last
            - 0.12 * min(rep_tenure, 5.0)
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        led_to_rec = int(rng.random() < prob)

        nm_rows.append(
            {
                "near_miss_id": nm_id,
                "reported_at": rep_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "reported_by": rep_by,
                "area_id": area_id,
                "near_miss_type": nm_type,
                "description": f"{nm_text} Reported in {area_id} ({area_rtier} tier).",
                "potential_severity": pot_sev,
                "is_anonymous": is_anon,
                "reporter_tenure_years": rep_tenure,
                "days_since_last_incident_area": days_since_last,
                "near_miss_frequency_area_30d": nm_freq_30d,
                "hazards_open_area": hazards_open,
                "led_to_recordable_30d": led_to_rec,
            }
        )
    near_misses_df = pd.DataFrame(nm_rows)
    near_misses_df.to_csv(DATA_DIR / "near_misses.csv", index=False)

    # 7. Hazards (15,000)
    haz_desc = {
        "Physical": ["Exposed nip point on conveyor roller", "Noise level exceeding 88 dBA without hearing signs", "Uneven dock plate lip causing trip risk", "Damaged electrical conduit near washdown station"],
        "Chemical": ["Uncapped solvent container missing secondary containment", "Fume hood airflow below 100 fpm threshold", "Corrosive acid bottle stored above eye level"],
        "Ergonomic": ["Manual 32 kg tote lifting without vacuum assist", "Awkward overhead reach on assembly jig", "Vibration exposure from pneumatic grinder"],
        "Biological": ["Stagnant coolant sump showing microbial growth", "Inadequate biohazard disposal bin seal in first-aid room"],
        "Psychosocial": ["Chronic 12-hour night-shift overtime fatigue alert", "High production quota pressure bypassing pre-shift checks"],
    }
    haz_rows = []
    for idx in range(1, 15001):
        area_id = str(rng.choice(area_ids, p=area_weights))
        cat = str(rng.choice(HAZARD_CATEGORIES, p=[0.42, 0.22, 0.20, 0.06, 0.10]))
        rtier = area_risk_map[area_id]
        base_r = {"Low": 4, "Med": 9, "High": 15, "Critical": 20}[rtier]
        risk_score = int(np.clip(base_r + int(rng.integers(-3, 6)), 1, 25))
        status = str(rng.choice(["Open", "Mitigated", "Closed"], p=[0.24, 0.34, 0.42]))
        owner_id = supervisors_df.iloc[idx % 200]["emp_id"]
        haz_rows.append(
            {
                "hazard_id": f"HAZ-{idx:05d}",
                "area_id": area_id,
                "category": cat,
                "description": str(rng.choice(haz_desc[cat])),
                "risk_score": risk_score,
                "status": status,
                "owner_id": owner_id,
            }
        )
    hazards_df = pd.DataFrame(haz_rows)
    hazards_df.to_csv(DATA_DIR / "hazards.csv", index=False)

    # 8. Investigations (8,000) linked to first 8,000 incidents
    inv_rows = []
    methodologies = ["5Why", "Fishbone", "TapRoot"]
    for idx in range(1, 8001):
        inc = inc_rows[idx - 1]
        rep_dt = datetime.strptime(inc["reported_at"], "%Y-%m-%d %H:%M:%S")
        started_dt = rep_dt + timedelta(hours=int(rng.integers(2, 24)))
        is_completed = inc["status"] in ("CAPA_ASSIGNED", "VERIFIED", "CLOSED")
        comp_dt = (started_dt + timedelta(days=int(rng.integers(2, 14)))).strftime("%Y-%m-%d %H:%M:%S") if is_completed else ""
        rc_cat = inc["root_cause_category"]
        inv_rows.append(
            {
                "investigation_id": f"INV-{idx:05d}",
                "incident_id": inc["incident_id"],
                "lead_investigator_id": supervisors_df.iloc[idx % 200]["emp_id"],
                "started_at": started_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "completed_at": comp_dt,
                "methodology": methodologies[idx % 3],
                "root_cause_summary": f"{rc_cat}-driven failure identified during {methodologies[idx % 3]} analysis of {inc['incident_id']}.",
                "root_cause_category": rc_cat,
            }
        )
    investigations_df = pd.DataFrame(inv_rows)
    investigations_df.to_csv(DATA_DIR / "investigations.csv", index=False)

    # 9. Corrective Actions / CAPA (25,000) - ~92.4% closed overall, some overdue open in high-risk areas
    ver_methods = ["Physical Guard Inspection", "Supervisor Sign-off & Photo", "EHS Audit Spot Check", "Operator Competency Quiz", "Sensor Calibration Log"]
    capa_actions = [
        ("Corrective", "Install interlocked barrier guard and verify zero-energy LOTO test point."),
        ("Corrective", "Clean spill, repair hydraulic fitting, and apply anti-slip floor coating."),
        ("Preventive", "Conduct mandatory toolbox talk and 15-minute refresher training for shift crew."),
        ("Preventive", "Update area SOP checklist and add pre-shift digital verification step."),
        ("Corrective", "Replace damaged PPE / lifting sling and tag out defective equipment."),
    ]
    capa_rows = []
    for idx in range(1, 25001):
        inv = inv_rows[(idx - 1) % 8000]
        inv_start = datetime.strptime(inv["started_at"], "%Y-%m-%d %H:%M:%S")
        due_dt = inv_start + timedelta(days=int(rng.integers(7, 30)))
        atype, adesc = capa_actions[idx % len(capa_actions)]
        # 92.4% Closed, 4.6% In Progress, 3.0% Open/Overdue (injected pattern: some CAPAs never closed)
        r_val = rng.random()
        if r_val < 0.924:
            c_status = "Closed"
            comp_dt = (inv_start + timedelta(days=int(rng.integers(2, 22)))).strftime("%Y-%m-%d")
        elif r_val < 0.970:
            c_status = "In Progress"
            comp_dt = ""
        else:
            c_status = "Open"
            comp_dt = ""
        capa_rows.append(
            {
                "capa_id": f"CAPA-{idx:05d}",
                "investigation_id": inv["investigation_id"],
                "action_type": atype,
                "description": adesc,
                "owner_id": supervisors_df.iloc[idx % 200]["emp_id"],
                "due_date": due_dt.strftime("%Y-%m-%d"),
                "completed_at": comp_dt,
                "verification_method": ver_methods[idx % len(ver_methods)],
                "status": c_status,
            }
        )
    capa_df = pd.DataFrame(capa_rows)
    capa_df.to_csv(DATA_DIR / "corrective_actions.csv", index=False)

    # 10. Training Records (50,000) - ~96.1% valid/compliant, ~3.9% expiring within 7/14/30d or expired
    trn_catalog = [
        ("TRN-01", "General Plant Safety & Hazard Awareness"),
        ("TRN-02", "PPE Selection, Care & Inspection"),
        ("TRN-03", "Lockout / Tagout (LOTO) Energy Control"),
        ("TRN-04", "Hazard Communication & GHS SDS"),
        ("TRN-05", "Forklift & Powered Industrial Truck Safety"),
        ("TRN-06", "Hot Work, Welding & Fire Watch"),
        ("TRN-07", "Emergency Evacuation & First Aid"),
    ]
    trn_rows = []
    for idx in range(1, 50001):
        emp_id = f"EMP-{((idx - 1) % 2000) + 1:04d}"
        trn_id, trn_name = trn_catalog[(idx - 1) % len(trn_catalog)]
        # Make ~96.2% valid beyond today, ~2.2% expiring within 30 days (30/14/7d alerts), ~1.6% expired
        r_val = rng.random()
        if r_val < 0.962:
            valid_in_days = int(rng.integers(31, 365))
        elif r_val < 0.984:
            valid_in_days = int(rng.integers(1, 30))
        else:
            valid_in_days = -int(rng.integers(1, 90))
        valid_dt = now + timedelta(days=valid_in_days)
        comp_dt = valid_dt - timedelta(days=365)
        trn_rows.append(
            {
                "record_id": f"TR-{idx:05d}",
                "emp_id": emp_id,
                "training_id": trn_id,
                "training_name": trn_name,
                "completed_at": comp_dt.strftime("%Y-%m-%d"),
                "score": int(rng.integers(78, 101)),
                "valid_until": valid_dt.strftime("%Y-%m-%d"),
            }
        )
    training_df = pd.DataFrame(trn_rows)
    training_df.to_csv(DATA_DIR / "training_records.csv", index=False)

    # 11. PPE Issues (10,000) - >= 98% compliant (Good + non-expired)
    ppe_types = ["Safety Glasses (ANSI Z87.1)", "Cut-Resistant Gloves (A4)", "Steel-Toe Boots", "Hard Hat", "FR Welding Jacket", "Respirator N95/P100", "High-Vis Vest Class 2", "Fall Harness"]
    ppe_rows = []
    for idx in range(1, 10001):
        emp_id = f"EMP-{((idx - 1) % 2000) + 1:04d}"
        ptype = ppe_types[idx % len(ppe_types)]
        r_val = rng.random()
        if r_val < 0.984:
            cond = "Good"
            exp_days = int(rng.integers(25, 365))
        elif r_val < 0.992:
            cond = "Worn"
            exp_days = int(rng.integers(1, 20))
        else:
            cond = "Damaged"
            exp_days = -int(rng.integers(1, 45))
        exp_dt = now + timedelta(days=exp_days)
        iss_dt = exp_dt - timedelta(days=180)
        ppe_rows.append(
            {
                "issue_id": f"PPE-{idx:05d}",
                "emp_id": emp_id,
                "ppe_type": ptype,
                "issued_at": iss_dt.strftime("%Y-%m-%d"),
                "expired_at": exp_dt.strftime("%Y-%m-%d"),
                "condition": cond,
            }
        )
    ppe_df = pd.DataFrame(ppe_rows)
    ppe_df.to_csv(DATA_DIR / "ppe_issues.csv", index=False)

    # 12. Audits (2,000)
    audit_notes = [
        "LOTO shadow boards stocked and verified; minor aisle marking touch-up needed.",
        "Forklift spotters active; two expired fire extinguisher tags corrected on spot.",
        "Chemical SDS binder updated; secondary containment pallet compliant.",
        "Machine guarding interlocks tested satisfactorily; two workers reminded on safety glasses.",
        "Night-shift lighting audit passed at 340 lux; exit corridor clear.",
    ]
    aud_rows = []
    for idx in range(1, 2001):
        area_id = area_ids[(idx - 1) % 50]
        rtier = area_risk_map[area_id]
        days_ago = int(rng.integers(1, 365))
        adt = now - timedelta(days=days_ago)
        major = int(rng.integers(0, 3)) if rtier in ("Critical", "High") else int(rng.random() < 0.15)
        minor = int(rng.integers(0, 5))
        score = round(max(68.0, min(100.0, 98.0 - major * 4.5 - minor * 1.4 + (3.0 if days_ago < 180 else 0.0))), 1)
        aud_rows.append(
            {
                "audit_id": f"AUD-{idx:04d}",
                "area_id": area_id,
                "auditor_id": f"EMP-{int(rng.integers(1, 51)):04d}",
                "audit_date": adt.strftime("%Y-%m-%d"),
                "findings_count": major + minor,
                "major_findings": major,
                "minor_findings": minor,
                "score": score,
                "notes": str(rng.choice(audit_notes)),
            }
        )
    audits_df = pd.DataFrame(aud_rows)
    audits_df.to_csv(DATA_DIR / "audits.csv", index=False)

    # 13. Worker Feedback (500) for GenAI Worker Feedback Summarizer
    fb_samples = [
        ("Night shift lighting near Loading Dock B is dim and forklift horns are hard to hear.", "Negative", "High"),
        ("New near-miss QR reporting kiosk made it super fast to report an oil leak without blame.", "Positive", "High"),
        ("Cut-resistant gloves wear out quickly on stamping line; we need faster glove dispenser refills.", "Neutral", "Medium"),
        ("Supervisor toolbox talks every Monday are practical and helped catch two LOTO gaps.", "Positive", "High"),
        ("Sometimes maintenance pressure during changeovers makes crew feel rushed on LOTO checks.", "Negative", "Low"),
        ("Ergonomic lift assists on Assembly Line 2 greatly reduced shoulder soreness.", "Positive", "High"),
    ]
    fb_rows = []
    for idx in range(1, 501):
        txt, sent, trust = fb_samples[idx % len(fb_samples)]
        area_id = area_ids[(idx - 1) % 50]
        fb_rows.append(
            {
                "feedback_id": f"FB-{idx:04d}",
                "submitted_at": (now - timedelta(days=int(rng.integers(1, 180)))).strftime("%Y-%m-%d"),
                "area_id": area_id,
                "shift_id": shift_ids[idx % 3],
                "comment": txt,
                "sentiment": sent,
                "trust_level": trust,
            }
        )
    pd.DataFrame(fb_rows).to_csv(DATA_DIR / "worker_feedback.csv", index=False)

    return {
        "areas.csv": len(areas_df),
        "shifts.csv": len(shifts_df),
        "supervisors.csv": len(supervisors_df),
        "employees.csv": len(employees_df),
        "incidents.csv": len(incidents_df),
        "near_misses.csv": len(near_misses_df),
        "hazards.csv": len(hazards_df),
        "investigations.csv": len(investigations_df),
        "corrective_actions.csv": len(capa_df),
        "safety_standards.csv": len(std_df),
        "training_records.csv": len(training_df),
        "ppe_issues.csv": len(ppe_df),
        "audits.csv": len(audits_df),
        "worker_feedback.csv": len(fb_rows),
    }


if __name__ == "__main__":
    counts = generate_all_datasets(force=True)
    print(json.dumps(counts, indent=2))

