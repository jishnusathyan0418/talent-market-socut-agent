"""
Deterministic market analytics, salary normalization, and skill canonicalization.

Senior Architect Note:
    LLMs are great at summarizing and synthesizing, but unreliable at arithmetic
    (medians, percentiles, deduplicating counts across 200+ postings).
    Therefore, ALL numbers in the Market Brief—median salary, middle 50% (p25-p75),
    pay disclosure %, and skill counts—are computed deterministically here in Python
    and passed to the LLM as ground-truth facts. Every number traces back to real postings.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable

from src.config import Settings
from src.schemas import (
    CompensationMetrics,
    ConfidenceLevel,
    DemandMetrics,
    JobPosting,
    SalaryPeriod,
    SkillCount,
)

# Approximate FX rates relative to USD for cross-currency normalization.
# Clearly documented as an assumption in RunNotes.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "INR": 0.0118,  # ~84.7 INR = 1 USD
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
}

# Annualization multipliers by pay period (standard 40h/wk, 52 wks/yr).
PERIOD_TO_ANNUAL: dict[SalaryPeriod, float] = {
    "annual": 1.0,
    "monthly": 12.0,
    "weekly": 52.0,
    "daily": 260.0,
    "hourly": 2080.0,
    "unknown": 1.0,
}

# Canonical skill map: merges spelling/abbreviation variants into one clean label.
SKILL_CANONICAL_MAP: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "tsql": "SQL",
    "t-sql": "SQL",
    "sql": "SQL",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "es6": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI / GenAI",
    "genai": "AI / GenAI",
    "generative ai": "AI / GenAI",
    "llm": "LLMs",
    "llms": "LLMs",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "git": "Git",
    "github": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "looker": "Looker",
    "terraform": "Terraform",
    "java": "Java",
    "go": "Go",
    "golang": "Go",
    "c#": "C#",
    "c++": "C++",
    "r": "R",
    "etl": "ETL",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "restful": "REST APIs",
    "graphql": "GraphQL",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "statistics": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    # Mechanical / Civil / Electrical / Industrial Engineering skills
    "solidworks": "SolidWorks",
    "solid works": "SolidWorks",
    "autocad": "AutoCAD",
    "auto cad": "AutoCAD",
    "cad": "CAD",
    "creo": "Creo",
    "catia": "CATIA",
    "nx": "Siemens NX",
    "fea": "FEA",
    "finite element analysis": "FEA",
    "ansys": "ANSYS",
    "cfd": "CFD",
    "gd&t": "GD&T",
    "matlab": "MATLAB",
    "simulink": "Simulink",
    "hvac": "HVAC",
    "mep": "MEP",
    "revit": "Revit",
    "plc": "PLC",
    "cnc": "CNC",
    "six sigma": "Six Sigma",
    "lean manufacturing": "Lean Manufacturing",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize a raw skill name, merging common variants like 'Postgres' -> 'PostgreSQL'."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_CANONICAL_MAP:
        return SKILL_CANONICAL_MAP[lowered]
    # Preserve standard acronyms or title-case multi-word skills cleanly.
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned.title() if cleaned.islower() else cleaned


def extract_skills_rule_based(text: str) -> list[str]:
    """
    Fast deterministic fallback skill extractor using word-boundary regexes.
    Used when offline or to augment LLM batch extraction.
    """
    if not text:
        return []
    lowered = text.lower()
    found: set[str] = set()
    for alias, canonical in SKILL_CANONICAL_MAP.items():
        # Escape special chars like c++ / c# and match whole tokens.
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(canonical)
    return sorted(found)


def infer_salary_period(
    min_val: float | None,
    max_val: float | None,
    explicit_period: SalaryPeriod = "unknown",
) -> SalaryPeriod:
    """
    Infer whether a salary figure is hourly, daily, monthly, or annual when
    the upstream API does not specify the period.
    """
    if explicit_period != "unknown":
        return explicit_period
    sample = max_val or min_val
    if sample is None or sample <= 0:
        return "unknown"
    if sample < 250:
        return "hourly"
    if sample < 1500:
        return "daily"
    if sample < 12000:
        return "monthly"
    return "annual"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert an amount between supported currencies via USD pivot."""
    src = (from_currency or "USD").upper()
    dst = (to_currency or "USD").upper()
    if src == dst:
        return amount
    usd_rate = FX_TO_USD.get(src, 1.0)
    dst_rate = FX_TO_USD.get(dst, 1.0)
    return (amount * usd_rate) / dst_rate


def normalize_posting_salary(posting: JobPosting, target_currency: str) -> JobPosting:
    """
    Return a copy of `posting` with `annualized_min` and `annualized_max`
    normalized to `target_currency` and an annual period.
    """
    if posting.salary_min is None and posting.salary_max is None:
        return posting.model_copy(update={"normalized_currency": target_currency})

    period = infer_salary_period(posting.salary_min, posting.salary_max, posting.salary_period)
    multiplier = PERIOD_TO_ANNUAL[period]

    ann_min = (
        round(convert_currency(posting.salary_min * multiplier, posting.salary_currency, target_currency), 2)
        if posting.salary_min is not None
        else None
    )
    ann_max = (
        round(convert_currency(posting.salary_max * multiplier, posting.salary_currency, target_currency), 2)
        if posting.salary_max is not None
        else None
    )

    return posting.model_copy(
        update={
            "salary_period": period,
            "annualized_min": ann_min,
            "annualized_max": ann_max,
            "normalized_currency": target_currency,
        }
    )


def deduplicate_postings(postings: Iterable[JobPosting]) -> list[JobPosting]:
    """
    Remove duplicate postings across multiple API calls/sources using
    normalized (company, title) keys or identical URLs.
    """
    seen_keys: set[str] = set()
    seen_urls: set[str] = set()
    unique: list[JobPosting] = []

    for p in postings:
        norm_title = re.sub(r"[^a-z0-9]+", " ", p.title.lower()).strip()
        norm_company = re.sub(r"[^a-z0-9]+", " ", p.company.lower()).strip()
        dedup_key = f"{norm_company}::{norm_title}"

        if p.url and p.url in seen_urls:
            continue
        if dedup_key in seen_keys:
            continue

        if p.url:
            seen_urls.add(p.url)
        seen_keys.add(dedup_key)
        unique.append(p)

    return unique


def _days_since(date_str: str) -> int | None:
    """Parse ISO-like date string and return days elapsed since today (UTC)."""
    if not date_str:
        return None
    try:
        cleaned = date_str[:10]
        dt = datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        return max(0, (now - dt).days)
    except ValueError:
        return None


def compute_demand_metrics(postings: list[JobPosting]) -> DemandMetrics:
    """Compute posting volume, recency (7d/30d), remote share, and top employers."""
    total = len(postings)
    recent_7d = 0
    recent_30d = 0
    remote_count = 0
    employer_counter: Counter[str] = Counter()

    for p in postings:
        days = _days_since(p.posted_at)
        if days is not None:
            if days <= 7:
                recent_7d += 1
            if days <= 30:
                recent_30d += 1
        if p.remote or "remote" in p.location.lower():
            remote_count += 1
        company = (p.company or "Unknown").strip()
        if company and company.lower() not in {"unknown", "confidential"}:
            employer_counter[company] += 1

    top_employers = [
        {"company": comp, "count": cnt}
        for comp, cnt in employer_counter.most_common(6)
    ]

    return DemandMetrics(
        total_postings=total,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        remote_share_pct=round((remote_count / total) * 100, 1) if total else 0.0,
        top_employers=top_employers,
    )


def compute_compensation_metrics(
    postings: list[JobPosting], target_currency: str
) -> CompensationMetrics:
    """
    Compute annual salary range (min, p25, median, p75, max) and disclosure rate
    in a single target currency. Uses midpoint when both min & max are given.
    """
    midpoints: list[float] = []
    for p in postings:
        norm = normalize_posting_salary(p, target_currency)
        if norm.annualized_min is not None and norm.annualized_max is not None:
            midpoints.append((norm.annualized_min + norm.annualized_max) / 2.0)
        elif norm.annualized_min is not None:
            midpoints.append(norm.annualized_min)
        elif norm.annualized_max is not None:
            midpoints.append(norm.annualized_max)

    total = len(postings)
    disclosed = len(midpoints)
    if disclosed == 0:
        return CompensationMetrics(
            target_currency=target_currency,
            disclosed_count=0,
            disclosed_share_pct=0.0,
        )

    midpoints.sort()
    if disclosed >= 4:
        quantiles = statistics.quantiles(midpoints, n=4)
        p25, median_val, p75 = quantiles[0], quantiles[1], quantiles[2]
    else:
        median_val = statistics.median(midpoints)
        p25 = midpoints[0]
        p75 = midpoints[-1]

    return CompensationMetrics(
        target_currency=target_currency,
        disclosed_count=disclosed,
        disclosed_share_pct=round((disclosed / total) * 100, 1) if total else 0.0,
        min_salary=round(midpoints[0], 0),
        p25_salary=round(p25, 0),
        median_salary=round(median_val, 0),
        p75_salary=round(p75, 0),
        max_salary=round(midpoints[-1], 0),
    )


def compute_skill_counts(
    postings: list[JobPosting],
    llm_posting_skills: dict[str, list[str]] | None = None,
    top_n: int = 15,
) -> list[SkillCount]:
    """
    Merge LLM-extracted skills + rule-based skills, canonicalize spelling variants,
    and count each skill AT MOST ONCE per posting.
    """
    total = len(postings)
    if total == 0:
        return []

    skill_counter: Counter[str] = Counter()
    llm_map = llm_posting_skills or {}

    for p in postings:
        per_posting_set: set[str] = set()
        # Combine rule-based extraction + LLM batch extraction
        raw_list = list(p.extracted_skills) + extract_skills_rule_based(
            f"{p.title} {p.description}"
        )
        raw_list.extend(llm_map.get(p.id, []))

        for raw in raw_list:
            canon = canonicalize_skill(raw)
            if canon:
                per_posting_set.add(canon)

        # Count once per posting
        for skill in per_posting_set:
            skill_counter[skill] += 1

    return [
        SkillCount(
            skill=skill,
            count=count,
            share_pct=round((count / total) * 100, 1),
        )
        for skill, count in skill_counter.most_common(top_n)
    ]


def determine_confidence(posting_count: int, settings: Settings) -> ConfidenceLevel:
    """Explicit, justifiable confidence thresholds per the assessment rubric."""
    if posting_count >= settings.high_confidence_min_postings:
        return "High"
    if posting_count >= settings.medium_confidence_min_postings:
        return "Medium"
    return "Low"
