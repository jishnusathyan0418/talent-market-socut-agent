"""
Pydantic v2 data contracts for the Talent Market Scout Agent.

Senior Architect Note:
    Every boundary in this system—user intake, LLM structured output,
    normalized job postings, and the final Market Brief—is validated by
    Pydantic models. We NEVER parse free-form LLM text with regex.
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLevel = Literal["Favourable", "Competitive", "Hard to fill"]
WorkMode = Literal["remote", "hybrid", "on-site", "any"]
SalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly", "unknown"]


class HiringRequest(BaseModel):
    """Normalized hiring request captured at Step 1 (Intake)."""

    role: str = Field(..., description="Target job role or title, e.g. 'Data Analyst'.")
    location: str = Field(..., description="Target city, state, country, or 'Remote'.")
    seniority: str | None = Field(
        default=None,
        description="Optional seniority level, e.g. 'Junior', 'Mid', 'Senior', 'Staff'.",
    )
    work_mode: WorkMode = Field(
        default="any",
        description="Work arrangement preference: remote, hybrid, on-site, or any.",
    )
    currency: str = Field(
        default="USD",
        description="Target ISO currency code for compensation reporting (e.g. USD, INR, EUR, GBP).",
    )
    extra_notes: str | None = Field(
        default=None,
        description="Any additional context from the client or CSM.",
    )

    @field_validator("currency")
    @classmethod
    def _uppercase_currency(cls, value: str) -> str:
        cleaned = (value or "USD").strip().upper()
        return cleaned if len(cleaned) == 3 else "USD"


class ClarificationAssessment(BaseModel):
    """
    LLM output for Step 2: decides whether the hiring request is clear enough
    to search immediately, or whether 1-3 clarifying questions are needed.
    """

    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to run a targeted job search.",
    )
    reason: str = Field(
        ...,
        description="Brief explanation of why the request is clear or ambiguous.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 concise, targeted clarifying questions if is_clear is False.",
    )


class SearchPlan(BaseModel):
    """
    Structured search plan created in Step 3 before calling jobs API tools.
    Can also be reviewed/edited by the user in the optional second HITL pause.
    """

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="1-5 job title search variants (e.g. ['Data Analyst', 'Business Data Analyst']).",
    )
    location: str = Field(..., description="Normalized location query for the jobs API.")
    country_code: str = Field(
        default="us",
        description="2-letter country code for Adzuna (e.g. 'us', 'in', 'gb', 'de').",
    )
    date_range_days: int = Field(
        default=30,
        ge=7,
        le=90,
        description="Lookback window in days for job postings.",
    )
    target_postings: int = Field(
        default=40,
        ge=10,
        le=250,
        description="Target number of postings to gather.",
    )
    rationale: str = Field(
        default="",
        description="Why these title variants and parameters were chosen.",
    )


class JobPosting(BaseModel):
    """
    Canonical representation of a single job posting across any provider
    (Adzuna, Remotive, Arbeitnow, Himalayas, or Offline Demo).
    """

    id: str
    source: str
    title: str
    company: str
    location: str
    remote: bool = False
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = "USD"
    salary_period: SalaryPeriod = "unknown"
    annualized_min: float | None = None
    annualized_max: float | None = None
    normalized_currency: str = "USD"
    posted_at: str = ""
    description: str = ""
    url: str = ""
    extracted_skills: list[str] = Field(default_factory=list)


class PostingSkillEntry(BaseModel):
    """Extracted skills for a single job posting ID (Gemini-safe structured schema)."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkillExtraction(BaseModel):
    """
    Structured LLM output for a single batch of postings (Step 4).
    Uses a typed list of entries so every LLM provider's JSON Schema validator accepts it.
    """

    entries: list[PostingSkillEntry] = Field(
        default_factory=list,
        description="List of {posting_id, skills} for every posting in the batch.",
    )
    batch_observations: list[str] = Field(
        default_factory=list,
        description="1-3 notable patterns observed in this batch (e.g. tools, domain focus).",
    )


class InsightItem(BaseModel):
    """A single evidence-backed finding in the Market Brief."""

    dimension: Literal["Demand & Volume", "Compensation", "Skills"]
    finding: str = Field(..., description="Clear, specific insight backed by numbers.")
    confidence: ConfidenceLevel = Field(
        ...,
        description="High (>=20 postings), Medium (8-19 postings), or Low (<8 postings).",
    )
    posting_count: int = Field(
        ...,
        ge=0,
        description="Exact number of postings supporting this finding.",
    )
    evidence_posting_ids: list[str] = Field(
        default_factory=list,
        description="Sample posting IDs from which this insight is derived.",
    )


class Recommendations(BaseModel):
    """Actionable hiring and job-ad recommendations for the CSM to hand to a client."""

    suggested_job_title: str = Field(
        ...,
        description="Primary job title that balances search volume and role clarity.",
    )
    title_ab_variants: list[str] = Field(
        default_factory=list,
        description="2-3 alternative title variants for Joveo publisher A/B testing.",
    )
    salary_band: str = Field(
        ...,
        description="Recommended competitive salary range in the target currency and annual period.",
    )
    top_skills_to_lead: list[str] = Field(
        default_factory=list,
        description="Top 5-7 canonical skills to feature at the top of the job description.",
    )
    publisher_channel_tips: str = Field(
        default="",
        description="Joveo-focused guidance on job board mix (broad aggregators vs niche boards).",
    )


class BriefSynthesis(BaseModel):
    """
    LLM structured output for Step 5: synthesizes verified analytics into
    executive narrative, confidence-tagged insights, recommendations, and outlook.
    """

    summary: str = Field(
        ...,
        description="2-3 crisp sentences summarizing the talent market for this role and location.",
    )
    insights: list[InsightItem] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3-6 insights across Demand & Volume, Compensation, and Skills.",
    )
    recommendations: Recommendations
    hiring_outlook: HiringOutlookLevel
    outlook_reason: str = Field(
        ...,
        description="One-line justification for the chosen hiring outlook.",
    )


class DemandMetrics(BaseModel):
    """Deterministic demand & volume metrics computed from deduplicated postings."""

    total_postings: int
    recent_7d_count: int
    recent_30d_count: int
    remote_share_pct: float
    top_employers: list[dict[str, int | str]] = Field(default_factory=list)


class CompensationMetrics(BaseModel):
    """Deterministic compensation metrics normalized to one currency and annual period."""

    target_currency: str
    period: str = "annual"
    disclosed_count: int
    disclosed_share_pct: float
    min_salary: float | None = None
    p25_salary: float | None = None
    median_salary: float | None = None
    p75_salary: float | None = None
    max_salary: float | None = None


class SkillCount(BaseModel):
    """Canonicalized skill frequency (counted at most once per posting)."""

    skill: str
    count: int
    share_pct: float


class RunNotes(BaseModel):
    """Full audit trail for transparency and live-interview explainability."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: dict[str, str] = Field(default_factory=dict)
    postings_fetched_raw: int = 0
    postings_analysed: int = 0
    search_retries_used: int = 0
    sources_used: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    confidence_thresholds: str = (
        "High: >=20 postings; Medium: 8-19 postings; Low: <8 postings "
        "(compensation insights capped at Medium if <5 postings disclose pay)."
    )


class MarketBrief(BaseModel):
    """
    Final deliverable produced by the Talent Market Scout Agent.
    Supports both JSON serialization (`model_dump_json`) and Markdown (`to_markdown`).
    """

    role: str
    location: str
    generated_at: str
    summary: str
    hiring_outlook: HiringOutlookLevel
    outlook_reason: str
    insights: list[InsightItem]
    recommendations: Recommendations
    demand_metrics: DemandMetrics
    compensation_metrics: CompensationMetrics
    top_skills: list[SkillCount]
    run_notes: RunNotes

    def to_markdown(self) -> str:
        """Render a clean, client-ready Markdown brief a CSM can hand directly to a client."""
        comp = self.compensation_metrics
        if comp.median_salary is not None:
            comp_line = (
                f"**{comp.target_currency} {comp.median_salary:,.0f}/yr** median "
                f"(middle 50%: {comp.target_currency} {comp.p25_salary:,.0f} – "
                f"{comp.p75_salary:,.0f}; disclosed in {comp.disclosed_count}/"
                f"{self.demand_metrics.total_postings} postings, {comp.disclosed_share_pct:.0f}%)"
            )
        else:
            comp_line = (
                f"Insufficient pay data (0/{self.demand_metrics.total_postings} postings "
                f"disclosed salary in {comp.target_currency})."
            )

        employers_str = ", ".join(
            f"{e['company']} ({e['count']})" for e in self.demand_metrics.top_employers[:5]
        ) or "Various employers"

        skills_lines = "\n".join(
            f"- **{s.skill}**: {s.count} postings ({s.share_pct:.0f}%)"
            for s in self.top_skills[:10]
        ) or "- No standardized skills extracted"

        insights_lines = "\n".join(
            f"- **[{i.confidence} Confidence | {i.posting_count} postings]** "
            f"*{i.dimension}*: {i.finding}"
            for i in self.insights
        )

        qa_lines = (
            "\n".join(
                f"  - **Q:** {q}\n    **A:** {self.run_notes.answers_given.get(q, 'N/A')}"
                for q in self.run_notes.questions_asked
            )
            if self.run_notes.questions_asked
            else "  - None (initial request was clear; clarifying pause skipped)."
        )

        assumptions_lines = "\n".join(f"  - {a}" for a in self.run_notes.assumptions) or "  - None"

        return f"""# Talent Market Brief: {self.role} — {self.location}

*Generated at {self.generated_at}*

## Executive Summary
{self.summary}

**Hiring Outlook:** **{self.hiring_outlook}** — {self.outlook_reason}

---

## Key Market Snapshot
- **Relevant Postings Analysed:** {self.demand_metrics.total_postings} (last 7d: {self.demand_metrics.recent_7d_count}, last 30d: {self.demand_metrics.recent_30d_count}, remote: {self.demand_metrics.remote_share_pct:.0f}%)
- **Top Hiring Employers:** {employers_str}
- **Compensation ({comp.target_currency}, Annual):** {comp_line}

---

## Evidence-Backed Insights
{insights_lines}

---

## Top Requested Skills (Counted Once Per Posting)
{skills_lines}

---

## Client & Job Ad Recommendations
- **Suggested Job Title:** `{self.recommendations.suggested_job_title}`
- **Title A/B Test Variants:** {", ".join(f"`{v}`" for v in self.recommendations.title_ab_variants) or "N/A"}
- **Recommended Salary Band:** {self.recommendations.salary_band}
- **Lead Skills for Job Description:** {", ".join(self.recommendations.top_skills_to_lead)}
- **Publisher & Channel Strategy:** {self.recommendations.publisher_channel_tips}

---

## Run Notes & Methodology
- **Sources Used:** {", ".join(self.run_notes.sources_used) or "N/A"}
- **Raw Postings Fetched:** {self.run_notes.postings_fetched_raw} | **Deduplicated & Analysed:** {self.run_notes.postings_analysed} | **Search Broadening Retries:** {self.run_notes.search_retries_used}/2
- **Confidence Thresholds:** {self.run_notes.confidence_thresholds}
- **Clarifying Questions & Answers:**
{qa_lines}
- **Assumptions & Limitations:**
{assumptions_lines}
"""
