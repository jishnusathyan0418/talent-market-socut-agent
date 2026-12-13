"""
Jobs API LangChain Tools (@tool) with graceful error handling & multi-source support.

Senior Architect Note:
    The assessment requires exposing the jobs API as a LangChain `@tool` bound
    to the LLM (`model.bind_tools(...)`), so the model decides *which* tool(s)
    and arguments to invoke.
    - Primary source: Adzuna API (recommended in the PDF).
    - Zero-key public fallbacks: Remotive & Arbeitnow (real public JSON APIs,
      no scraping, so the repo works out-of-the-box even without Adzuna keys).
    - Offline demo dataset: Only used when `OFFLINE_DEMO_MODE=true` for tests.
    Every tool catches timeouts, HTTP 429 rate limits, and network errors and
    returns a structured JSON payload instead of crashing the graph.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from langchain_core.tools import tool

from src.config import get_settings
from src.schemas import JobPosting


def _strip_html(raw_html: str) -> str:
    """Remove HTML tags and normalize whitespace for clean LLM & skill parsing."""
    text = re.sub(r"<style[^>]*>.*?</style>", " ", raw_html, flags=re.I | re.S)
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _safe_http_get(url: str, params: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    """
    Perform a synchronous GET request with explicit timeout and rate-limit handling.
    Returns `{"ok": True, "data": ...}` or `{"ok": False, "error": ...}`.
    """
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": "TalentMarketScoutAgent/1.0"}) as client:
            resp = client.get(url, params=params)
            if resp.status_code == 429:
                return {"ok": False, "error": "Rate limit (HTTP 429) hit on upstream jobs API."}
            resp.raise_for_status()
            return {"ok": True, "data": resp.json()}
    except httpx.TimeoutException:
        return {"ok": False, "error": f"Request timed out after {timeout}s for {url}."}
    except httpx.HTTPStatusError as exc:
        return {"ok": False, "error": f"HTTP {exc.response.status_code} from {url}."}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Network error calling {url}: {exc}"}


@tool
def search_adzuna_jobs(
    query: str,
    location: str = "",
    country_code: str = "us",
    max_days_old: int = 30,
    results_per_page: int = 30,
) -> str:
    """
    Search live job postings from the Adzuna Jobs API.

    Args:
        query: Job title or keywords, e.g. 'Data Analyst' or 'Software Engineer'.
        location: City, state, or region, e.g. 'Austin, TX' or 'Bangalore'.
        country_code: 2-letter Adzuna country code ('us', 'in', 'gb', 'de', 'au', 'ca').
        max_days_old: Only return postings published within this many days (7-90).
        results_per_page: Number of postings to fetch (10-50).

    Returns:
        JSON string containing `source`, `postings` (list of normalized dicts), and optional `error`.
    """
    settings = get_settings()
    if settings.offline_demo_mode:
        demo = get_demo_postings(query=query, location=location)
        return json.dumps({"source": "Adzuna (Demo)", "postings": [p.model_dump() for p in demo], "error": None})

    if not settings.has_adzuna_keys:
        return json.dumps({
            "source": "Adzuna",
            "postings": [],
            "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY not configured. Use Remotive/Arbeitnow or add keys in .env.",
        })

    cc = (country_code or settings.adzuna_country or "us").lower()
    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/1"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": query,
        "results_per_page": min(max(results_per_page, 10), 50),
        "max_days_old": min(max(max_days_old, 7), 90),
        "content-type": "application/json",
    }
    if location and location.lower() != "remote":
        params["where"] = location

    res = _safe_http_get(url, params=params)
    if not res["ok"]:
        return json.dumps({"source": "Adzuna", "postings": [], "error": res["error"]})

    currency_by_cc = {"us": "USD", "in": "INR", "gb": "GBP", "de": "EUR", "au": "AUD", "ca": "CAD"}
    default_currency = currency_by_cc.get(cc, "USD")

    postings: list[dict[str, Any]] = []
    for item in res["data"].get("results", []):
        loc_name = item.get("location", {}).get("display_name") or location or "Unknown"
        title = item.get("title") or query
        desc = _strip_html(item.get("description") or "")
        sal_min = item.get("salary_min")
        sal_max = item.get("salary_max")
        postings.append(
            JobPosting(
                id=f"adzuna_{item.get('id', len(postings))}",
                source="Adzuna",
                title=title,
                company=(item.get("company") or {}).get("display_name", "Unknown Company"),
                location=loc_name,
                remote="remote" in f"{title} {loc_name} {desc}".lower(),
                salary_min=float(sal_min) if sal_min is not None else None,
                salary_max=float(sal_max) if sal_max is not None else None,
                salary_currency=default_currency,
                salary_period="annual" if (sal_min or sal_max) else "unknown",
                posted_at=(item.get("created") or "")[:10],
                description=desc[:2500],
                url=item.get("redirect_url") or "",
            ).model_dump()
        )

    return json.dumps({"source": "Adzuna", "postings": postings, "error": None})


@tool
def search_remotive_jobs(query: str, limit: int = 30) -> str:
    """
    Search live remote-friendly job postings from the public Remotive Jobs API (no API key required).

    Args:
        query: Role or skill keywords, e.g. 'Data Analyst' or 'Python'.
        limit: Maximum number of postings to return (up to 50).
    """
    settings = get_settings()
    if settings.offline_demo_mode:
        demo = get_demo_postings(query=query, location="Remote")
        return json.dumps({"source": "Remotive (Demo)", "postings": [p.model_dump() for p in demo], "error": None})

    res = _safe_http_get(
        "https://remotive.com/api/remote-jobs",
        params={"search": query, "limit": min(max(limit, 5), 50)},
    )
    if not res["ok"]:
        return json.dumps({"source": "Remotive", "postings": [], "error": res["error"]})

    postings: list[dict[str, Any]] = []
    for item in res["data"].get("jobs", []):
        sal_min, sal_max, curr = _parse_salary_text(item.get("salary") or "")
        postings.append(
            JobPosting(
                id=f"remotive_{item.get('id', len(postings))}",
                source="Remotive",
                title=item.get("title") or query,
                company=item.get("company_name") or "Unknown Company",
                location=item.get("candidate_required_location") or "Remote",
                remote=True,
                salary_min=sal_min,
                salary_max=sal_max,
                salary_currency=curr,
                salary_period="unknown" if (sal_min or sal_max) else "unknown",
                posted_at=(item.get("publication_date") or "")[:10],
                description=_strip_html(item.get("description") or "")[:2500],
                url=item.get("url") or "",
            ).model_dump()
        )

    return json.dumps({"source": "Remotive", "postings": postings, "error": None})


@tool
def search_arbeitnow_jobs(query: str, location: str = "") -> str:
    """
    Search live job postings from the public Arbeitnow Jobs API (no API key required).
    Filters returned postings by keyword match against title, tags, and location.

    Args:
        query: Role keywords, e.g. 'Software Engineer' or 'Data Analyst'.
        location: Optional city or country filter.
    """
    settings = get_settings()
    if settings.offline_demo_mode:
        demo = get_demo_postings(query=query, location=location)
        return json.dumps({"source": "Arbeitnow (Demo)", "postings": [p.model_dump() for p in demo], "error": None})

    res = _safe_http_get("https://www.arbeitnow.com/api/job-board-api")
    if not res["ok"]:
        return json.dumps({"source": "Arbeitnow", "postings": [], "error": res["error"]})

    q_tokens = [t for t in re.split(r"\W+", query.lower()) if len(t) > 2]
    loc_lower = (location or "").lower().strip()

    postings: list[dict[str, Any]] = []
    for item in res["data"].get("data", []):
        title = item.get("title") or ""
        loc = item.get("location") or ""
        desc = _strip_html(item.get("description") or "")
        haystack = f"{title} {' '.join(item.get('tags') or [])}".lower()

        if q_tokens and not any(tok in haystack for tok in q_tokens):
            continue
        if loc_lower and loc_lower not in {"remote", "any"} and loc_lower not in loc.lower():
            continue

        postings.append(
            JobPosting(
                id=f"arbeitnow_{item.get('slug', len(postings))}",
                source="Arbeitnow",
                title=title,
                company=item.get("company_name") or "Unknown Company",
                location=loc or "Remote",
                remote=bool(item.get("remote")),
                posted_at="",
                description=desc[:2500],
                url=item.get("url") or "",
            ).model_dump()
        )
        if len(postings) >= 30:
            break

    return json.dumps({"source": "Arbeitnow", "postings": postings, "error": None})


def _parse_salary_text(salary_str: str) -> tuple[float | None, float | None, str]:
    """Best-effort parser for free-text salary strings like '$90k - $120k' or '₹12,00,000'."""
    if not salary_str:
        return None, None, "USD"
    curr = "USD"
    if "₹" in salary_str or "inr" in salary_str.lower():
        curr = "INR"
    elif "€" in salary_str or "eur" in salary_str.lower():
        curr = "EUR"
    elif "£" in salary_str or "gbp" in salary_str.lower():
        curr = "GBP"

    matches = re.findall(r"(\d[\d,\.]*)\s*(k|m)?", salary_str.lower())
    nums: list[float] = []
    for num_str, suffix in matches:
        try:
            val = float(num_str.replace(",", ""))
            if suffix == "k":
                val *= 1000
            elif suffix == "m":
                val *= 1_000_000
            if val > 10:
                nums.append(val)
        except ValueError:
            continue

    if not nums:
        return None, None, curr
    if len(nums) == 1:
        return nums[0], nums[0], curr
    return min(nums[0], nums[1]), max(nums[0], nums[1]), curr


def get_demo_postings(query: str, location: str = "") -> list[JobPosting]:
    """
    Deterministic, realistic sample postings for offline testing & CI.
    Covers both INR (Bangalore Data Analyst) and USD (Austin Software Engineer)
    including hourly vs annual and missing-salary edge cases.
    """
    q_lower = query.lower()
    loc_lower = (location or "").lower()

    if "bangalore" in loc_lower or "bengaluru" in loc_lower or "analyst" in q_lower:
        base = [
            ("Flipkart", "Data Analyst", "Bangalore, India", 1100000, 1500000, "INR", "annual", "2026-12-10",
             "Strong SQL, Python, Tableau, Excel, and A/B testing for e-commerce funnel analytics."),
            ("Swiggy", "Senior Data Analyst", "Bangalore, India", 1400000, 2000000, "INR", "annual", "2026-12-09",
             "Looking for SQL, PostgreSQL, Python, Power BI, and Statistics to optimize delivery logistics."),
            ("Razorpay", "Product Data Analyst", "Bangalore, India", 1200000, 1800000, "INR", "annual", "2026-12-08",
             "Analyze fintech payments with SQL, BigQuery, Looker, Python, and Pandas."),
            ("Meesho", "Business Data Analyst", "Bangalore, India", 950000, 1350000, "INR", "annual", "2026-12-11",
             "Build dashboards in Tableau and Excel; write Postgres queries and ETL pipelines."),
            ("PhonePe", "Data Analyst", "Bangalore, India", 1300000, 1750000, "INR", "annual", "2026-12-06",
             "Experience with SQL, Python, Spark, Airflow, and A/B testing."),
            ("CRED", "Analytics Engineer / Data Analyst", "Bangalore, India", None, None, "INR", "unknown", "2026-12-05",
             "Own dbt models, Snowflake, SQL, and Looker dashboards."),
            ("Zomato", "Data Analyst", "Bangalore, India", 85000, 115000, "INR", "monthly", "2026-12-04",
             "SQL, Excel, Power BI, Python for restaurant growth analytics."),
            ("Freshworks", "Marketing Data Analyst", "Bangalore, India", 1000000, 1400000, "INR", "annual", "2026-11-28",
             "SQL, Tableau, Google BigQuery, Excel, Statistics."),
            ("Atlassian", "Data Analyst", "Bangalore, India (Remote)", 1800000, 2400000, "INR", "annual", "2026-12-12",
             "SQL, Python, dbt, Snowflake, A/B testing in a collaborative remote team."),
            ("Infosys", "Data Analyst", "Bangalore, India", None, None, "INR", "unknown", "2026-11-25",
             "SQL, Power BI, Excel, ETL, and Python."),
            ("Accenture", "Business & Data Analyst", "Bangalore, India", 900000, 1250000, "INR", "annual", "2026-12-01",
             "SQL, Tableau, Excel, AWS, Python."),
            ("Groww", "Data Analyst", "Bangalore, India", 1250000, 1650000, "INR", "annual", "2026-12-07",
             "PostgreSQL, Python, Pandas, Looker, Statistics."),
            ("Zerodha", "Data Analyst", "Bangalore, India", None, None, "INR", "unknown", "2026-12-03",
             "Postgres, Python, SQL, Linux, ETL."),
            ("Ola", "Operations Data Analyst", "Bangalore, India", 900000, 1300000, "INR", "annual", "2026-11-29",
             "SQL, Excel, Power BI, Python."),
            ("InMobi", "Data Analyst", "Bangalore, India", 1150000, 1600000, "INR", "annual", "2026-12-02",
             "SQL, BigQuery, Python, Tableau, A/B testing."),
            ("Target India", "Senior Data Analyst", "Bangalore, India", 1500000, 2100000, "INR", "annual", "2026-12-10",
             "SQL, Python, Spark, Airflow, Tableau."),
        ]
    else:
        base = [
            ("Oracle", "Software Engineer", "Austin, TX", 130000, 165000, "USD", "annual", "2026-12-11",
             "Java, Python, Kubernetes, Docker, AWS, PostgreSQL, REST APIs."),
            ("Dell Technologies", "Software Engineer", "Austin, TX", 120000, 155000, "USD", "annual", "2026-12-09",
             "Python, Go, Kubernetes, CI/CD, AWS, Terraform."),
            ("Indeed", "Software Engineer", "Austin, TX (Remote)", 145000, 185000, "USD", "annual", "2026-12-12",
             "Java, TypeScript, React, PostgreSQL, Docker, AWS."),
            ("Tesla", "Backend Software Engineer", "Austin, TX", 135000, 175000, "USD", "annual", "2026-12-08",
             "Python, Go, Postgres, Docker, Kubernetes, REST APIs."),
            ("Atlassian", "Full Stack Software Engineer", "Austin, TX (Remote)", 150000, 190000, "USD", "annual", "2026-12-10",
             "TypeScript, React, Node.js, AWS, GraphQL, Docker."),
            ("Visa", "Software Engineer", "Austin, TX", 125000, 160000, "USD", "annual", "2026-12-06",
             "Java, Spring, SQL, Kubernetes, CI/CD, REST APIs."),
            ("H-E-B Digital", "Software Engineer", "Austin, TX", 65, 80, "USD", "hourly", "2026-12-05",
             "TypeScript, React, Python, PostgreSQL, GCP."),
            ("Charles Schwab", "Software Engineer", "Austin, TX", 115000, 145000, "USD", "annual", "2026-11-30",
             "C#, .NET, SQL Server, Docker, Azure, CI/CD."),
            ("Cloudflare", "Systems Software Engineer", "Austin, TX", 155000, 195000, "USD", "annual", "2026-12-11",
             "Go, Rust, Kubernetes, Docker, Linux, Git."),
            ("IBM", "Software Developer", "Austin, TX", None, None, "USD", "unknown", "2026-11-27",
             "Python, Docker, Kubernetes, AWS, CI/CD."),
            ("CrowdStrike", "Software Engineer", "Austin, TX (Remote)", 140000, 180000, "USD", "annual", "2026-12-09",
             "Go, Python, AWS, Kubernetes, Postgres."),
            ("Apple", "Software Engineer", "Austin, TX", None, None, "USD", "unknown", "2026-12-04",
             "Python, Java, Kubernetes, AWS, SQL."),
            ("PayPal", "Backend Software Engineer", "Austin, TX", 130000, 170000, "USD", "annual", "2026-12-07",
             "Java, Node.js, PostgreSQL, Docker, GCP."),
            ("DoorDash", "Software Engineer", "Austin, TX", 155000, 200000, "USD", "annual", "2026-12-10",
             "Python, Go, Kubernetes, AWS, PostgreSQL."),
            ("Whole Foods Market", "Software Engineer", "Austin, TX", 120000, 150000, "USD", "annual", "2026-12-01",
             "TypeScript, React, Node.js, AWS, GraphQL."),
            ("Scale AI", "Software Engineer", "Austin, TX (Remote)", 145000, 185000, "USD", "annual", "2026-12-12",
             "Python, TypeScript, React, PostgreSQL, LLMs, FastAPI."),
        ]

    return [
        JobPosting(
            id=f"demo_{idx+1}",
            source="DemoDataset",
            title=title,
            company=company,
            location=loc,
            remote="remote" in loc.lower(),
            salary_min=smin,
            salary_max=smax,
            salary_currency=curr,
            salary_period=period,  # type: ignore[arg-type]
            posted_at=posted,
            description=desc,
            url=f"https://example.com/jobs/demo_{idx+1}",
        )
        for idx, (company, title, loc, smin, smax, curr, period, posted, desc) in enumerate(base)
    ]


# Exported list of LangChain tools bound to the model in `fetch_postings`.
ALL_JOBS_TOOLS = [search_adzuna_jobs, search_remotive_jobs, search_arbeitnow_jobs]
