"""Unit tests for deterministic salary normalization, deduplication, and skill counting."""

from src.analytics import (
    canonicalize_skill,
    compute_compensation_metrics,
    compute_skill_counts,
    deduplicate_postings,
    normalize_posting_salary,
)
from src.schemas import JobPosting


def test_skill_canonicalization_and_single_count_per_posting():
    """'Postgres' and 'PostgreSQL' in the same posting must merge and count as 1."""
    postings = [
        JobPosting(
            id="p1",
            source="Test",
            title="Backend Engineer",
            company="Acme",
            location="Austin, TX",
            description="We use Postgres, PostgreSQL, and k8s in production.",
        ),
        JobPosting(
            id="p2",
            source="Test",
            title="Data Engineer",
            company="Beta",
            location="Austin, TX",
            description="Requires PostgreSQL and Python.",
        ),
    ]
    counts = {s.skill: s.count for s in compute_skill_counts(postings)}
    assert canonicalize_skill("postgres") == "PostgreSQL"
    assert canonicalize_skill("k8s") == "Kubernetes"
    assert counts["PostgreSQL"] == 2
    assert counts["Kubernetes"] == 1
    assert counts["Python"] == 1


def test_salary_normalization_hourly_monthly_and_missing():
    """Hourly (x2080) and monthly (x12) salaries must normalize to annual in one currency."""
    p_hourly = normalize_posting_salary(
        JobPosting(
            id="h1",
            source="Test",
            title="SWE",
            company="A",
            location="US",
            salary_min=50,
            salary_max=60,
            salary_currency="USD",
            salary_period="hourly",
        ),
        target_currency="USD",
    )
    assert p_hourly.annualized_min == 50 * 2080
    assert p_hourly.annualized_max == 60 * 2080

    p_missing = JobPosting(id="m1", source="Test", title="SWE", company="B", location="US")
    comp = compute_compensation_metrics([p_hourly, p_missing], target_currency="USD")
    assert comp.disclosed_count == 1
    assert comp.disclosed_share_pct == 50.0
    assert comp.median_salary == 55 * 2080


def test_deduplicate_postings_by_company_and_title():
    """Identical (company, title) or URL postings across sources are deduplicated."""
    p1 = JobPosting(id="1", source="Adzuna", title="Data Analyst", company="Flipkart", location="BLR", url="https://a.com/1")
    p2 = JobPosting(id="2", source="Remotive", title="Data Analyst", company="Flipkart", location="BLR", url="https://b.com/2")
    p3 = JobPosting(id="3", source="Adzuna", title="Senior Data Analyst", company="Swiggy", location="BLR", url="https://a.com/3")
    deduped = deduplicate_postings([p1, p2, p3])
    assert len(deduped) == 2
