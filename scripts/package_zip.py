"""Package final submission ZIP: Report PDF + Source_Code/ + requirements.txt (no extra folders)."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from pypdf import PdfReader

from src.config import BASE_DIR, REPORTS_DIR


def create_submission_zip(
    report_pdf_path: Path,
    zip_filename: str = "AgentAI-059_StudentID_YourName.zip",
) -> dict:
    """Create clean submission ZIP strictly matching Page 13 structure."""
    if not report_pdf_path.exists():
        raise FileNotFoundError(f"Report PDF not found: {report_pdf_path}")

    page_count = len(PdfReader(str(report_pdf_path)).pages)
    zip_path = BASE_DIR / zip_filename

    include_dirs = ["src", "scripts", "data", "safety_standards", "chroma_db", "models", "output", "logs"]
    include_root_files = ["app.py", "README.md", ".env.example", "requirements.txt", "safety_system.db"]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Root Report PDF
        zf.write(report_pdf_path, arcname=report_pdf_path.name)
        # 2. Root requirements.txt
        req_path = BASE_DIR / "requirements.txt"
        if req_path.exists():
            zf.write(req_path, arcname="requirements.txt")

        # 3. Source_Code/ folder (no Screenshots/ or Video/)
        for rf in include_root_files:
            p = BASE_DIR / rf
            if p.exists():
                zf.write(p, arcname=f"Source_Code/{rf}")

        for dname in include_dirs:
            dpath = BASE_DIR / dname
            if not dpath.exists():
                continue
            for item in dpath.rglob("*"):
                if item.is_file() and "__pycache__" not in item.parts:
                    rel = item.relative_to(BASE_DIR)
                    zf.write(item, arcname=f"Source_Code/{rel.as_posix()}")

    return {
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
        "report_pages": page_count,
    }


if __name__ == "__main__":
    info = create_submission_zip(REPORTS_DIR / "SafetyGuard_AI_Project_Report.pdf")
    print(info)

