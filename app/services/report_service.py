"""Report persistence and Markdown/PDF export service with approval enforcement."""

from __future__ import annotations

import re
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

from app.database.models import ResearchReport, SavedReportRecord, utc_now_iso
from app.database.repository import ResearchRepository
from app.services.approval_service import ApprovalService


class ReportService:
    """Validates publication approval and stores/exports research reports."""

    def __init__(
        self,
        repository: ResearchRepository,
        approval_service: ApprovalService,
        reports_dir: Path,
    ) -> None:
        self.repository = repository
        self.approval_service = approval_service
        self.reports_dir = Path(reports_dir).resolve()
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def render_markdown(report: ResearchReport, workflow_id: str) -> str:
        """Render a structured ResearchReport Pydantic model into Markdown."""
        lines: list[str] = [
            f"# {report.title}",
            "",
            f"- **Workflow ID:** `{workflow_id}`",
            f"- **Overall Confidence:** {report.confidence_levels.get('overall', 'N/A')}",
            "",
            "## Executive Summary",
            report.executive_summary,
            "",
        ]
        if report.research_objectives:
            lines.append("## Research Objectives")
            for obj in report.research_objectives:
                lines.append(f"- {obj}")
            lines.append("")

        lines.extend([
            "## Research Methodology",
            report.methodology,
            "",
            "## Key Findings",
        ])
        for idx, finding in enumerate(report.findings, start=1):
            lines.append(f"{idx}. {finding}")

        lines.extend(["", "## Evidence and Citations"])
        if report.evidence_and_citations:
            for idx, claim in enumerate(report.evidence_and_citations, start=1):
                lines.append(
                    f"- **Claim {idx}:** {claim.claim}\n"
                    f"  - *Source:* `{claim.document_name}` (Page {claim.page_number}, Chunk `{claim.chunk_id}`)\n"
                    f"  - *Confidence:* {claim.confidence_score:.2f}\n"
                    f"  - *Supporting Passage:* \"{claim.supporting_evidence}\""
                )
        else:
            lines.append("- No grounded evidence claims recorded.")

        lines.extend(["", "## Confidence Levels"])
        for k, v in report.confidence_levels.items():
            lines.append(f"- **{k}:** {v}")

        lines.extend(["", "## Contradictory Findings"])
        if report.contradictory_findings:
            for item in report.contradictory_findings:
                lines.append(f"- {item}")
        else:
            lines.append("- None identified across retrieved sources.")

        lines.extend(["", "## Unresolved Questions"])
        if report.unresolved_questions:
            for item in report.unresolved_questions:
                lines.append(f"- {item}")
        else:
            lines.append("- None.")

        lines.extend(["", "## Limitations"])
        if report.limitations:
            for item in report.limitations:
                lines.append(f"- {item}")
        else:
            lines.append("- Analysis is strictly bounded by documents in the local knowledge base.")

        if report.conclusion:
            lines.extend(["", "## Conclusion", report.conclusion])

        return "\n".join(lines).strip() + "\n"

    def save_approved_report(
        self,
        workflow_id: str,
        title: str,
        report_content: str,
        citations: list[dict[str, Any]],
        approval_reference: str,
        confidence_score: float = 0.0,
    ) -> SavedReportRecord:
        """Persist a final report ONLY if explicit human publication approval is verified."""
        if not self.approval_service.is_publication_approved(workflow_id, approval_reference):
            raise PermissionError(
                f"Unauthorized report save rejected: valid APPROVE publication approval "
                f"is required for workflow '{workflow_id}' and approval '{approval_reference}'."
            )

        safe_wf = re.sub(r"[^a-zA-Z0-9_-]", "_", workflow_id)
        report_id = f"rep_{uuid.uuid4().hex[:12]}"
        target_path = (self.reports_dir / f"{safe_wf}_{report_id}.md").resolve()
        target_path.relative_to(self.reports_dir)

        target_path.write_text(report_content, encoding="utf-8")

        record = SavedReportRecord(
            report_id=report_id,
            workflow_id=workflow_id,
            title=title,
            approval_id=approval_reference,
            markdown_path=str(target_path),
            markdown_content=report_content,
            citations=citations,
            confidence_score=confidence_score,
            created_at=utc_now_iso(),
        )
        return self.repository.save_report(record)

    @staticmethod
    def export_pdf_bytes(report: SavedReportRecord) -> bytes:
        """Render a saved Markdown report into clean PDF bytes using ReportLab."""
        from reportlab.lib.pagesizes import LETTER
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=LETTER,
            leftMargin=0.8 * inch,
            rightMargin=0.8 * inch,
            topMargin=0.8 * inch,
            bottomMargin=0.8 * inch,
        )
        styles = getSampleStyleSheet()
        story = []

        for raw_line in report.markdown_content.splitlines():
            line = raw_line.strip()
            if not line:
                story.append(Spacer(1, 6))
                continue
            escaped = (
                line.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            if line.startswith("# "):
                story.append(Paragraph(escaped[2:], styles["Title"]))
            elif line.startswith("## "):
                story.append(Spacer(1, 6))
                story.append(Paragraph(escaped[3:], styles["Heading2"]))
            elif line.startswith("- ") or line.startswith("* "):
                story.append(Paragraph(f"&bull; {escaped[2:]}", styles["BodyText"]))
            else:
                story.append(Paragraph(escaped, styles["BodyText"]))

        doc.build(story)
        return buffer.getvalue()
