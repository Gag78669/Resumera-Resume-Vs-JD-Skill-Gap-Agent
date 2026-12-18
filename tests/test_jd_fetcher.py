"""Unit tests for SSRF-safe JD URL fetching and HTML/JSON-LD extraction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.jd_fetcher import (  # noqa: E402
    JDFetchError,
    fetch_jd_from_url,
    parse_jd_html,
    validate_public_http_url,
)


def test_ssrf_and_scheme_validation() -> None:
    for bad in (
        "",
        "ftp://example.com/job",
        "file:///etc/passwd",
        "http://localhost:8501/job",
        "http://127.0.0.1:11434/api/tags",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "https://my-host.local/job",
    ):
        try:
            validate_public_http_url(bad, resolve_dns=False)
        except JDFetchError:
            pass
        else:
            raise AssertionError(f"Expected JDFetchError for unsafe URL: {bad}")

    assert validate_public_http_url("https://jobs.example.com/role/123", resolve_dns=False) == (
        "https://jobs.example.com/role/123"
    )


def test_json_ld_job_posting_extraction() -> None:
    ld_payload = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Senior AI Engineer",
        "hiringOrganization": {"@type": "Organization", "name": "Acme AI"},
        "jobLocation": {
            "@type": "Place",
            "address": {"addressLocality": "Bengaluru", "addressCountry": "IN"},
        },
        "description": (
            "<p>Build production LLM and RAG systems.</p>"
            "<h3>Required Skills</h3>"
            "<ul><li>Python</li><li>PyTorch</li><li>RAG</li></ul>"
        ),
        "skills": ["Docker", "FastAPI"],
    }
    html_doc = f"""<!doctype html>
    <html><head>
      <title>Ignored Page Title</title>
      <script type="application/ld+json">{json.dumps(ld_payload)}</script>
    </head><body><nav>Menu</nav><main>Short snippet</main></body></html>
    """
    parsed = parse_jd_html(html_doc, url="https://jobs.acme.ai/1")
    assert parsed.source_type == "json_ld"
    assert parsed.title == "Senior AI Engineer"
    assert parsed.company == "Acme AI"
    assert parsed.location == "Bengaluru, IN"
    assert "Job Title: Senior AI Engineer" in parsed.text
    assert "Company: Acme AI" in parsed.text
    assert "- Python" in parsed.text
    assert "- Docker" in parsed.text


def test_semantic_html_fallback_strips_nav_and_preserves_bullets() -> None:
    html_doc = """<!doctype html>
    <html>
      <head>
        <title>Applied ML Engineer at NovaLabs | Careers</title>
        <meta property="og:title" content="Applied ML Engineer - NovaLabs" />
      </head>
      <body>
        <nav>Home Jobs About Sign In</nav>
        <main>
          <h1>Applied ML Engineer</h1>
          <p>Join NovaLabs to train, quantize, and serve open-weight language models in production.</p>
          <h2>Requirements</h2>
          <ul>
            <li>Python and PyTorch proficiency</li>
            <li>Hands-on experience with Quantization, ONNX, and TensorRT</li>
            <li>Familiarity with Docker and REST APIs</li>
          </ul>
        </main>
        <footer>Privacy Policy Terms</footer>
      </body>
    </html>
    """
    parsed = parse_jd_html(html_doc, url="https://careers.novalabs.example/ml")
    assert parsed.source_type == "semantic_html"
    assert parsed.title == "Applied ML Engineer"
    assert parsed.company == "NovaLabs"
    assert "Python and PyTorch proficiency" in parsed.text
    assert "Privacy Policy" not in parsed.text
    assert "Home Jobs About" not in parsed.text


def test_blocked_and_http_error_responses() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "blocked" in str(request.url):
            return httpx.Response(403, text="Forbidden")
        if "authwall" in str(request.url):
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<html><body>Sign in to LinkedIn to view this job</body></html>",
            )
        if "redir" in str(request.url):
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8000/secret"})
        ld = json.dumps(
            {
                "@type": "JobPosting",
                "title": "Backend Engineer",
                "hiringOrganization": {"name": "CloudCo"},
                "description": "<p>Design scalable Python and PostgreSQL services on Kubernetes and AWS.</p>",
            }
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=f'<script type="application/ld+json">{ld}</script>',
        )

    transport = httpx.MockTransport(handler)
    for url in (
        "https://example.com/blocked",
        "https://example.com/authwall",
        "https://example.com/redir",
    ):
        try:
            fetch_jd_from_url(url, transport=transport, resolve_dns=False)
        except JDFetchError:
            pass
        else:
            raise AssertionError(f"Expected JDFetchError for {url}")

    ok = fetch_jd_from_url("https://example.com/jobs/1", transport=transport, resolve_dns=False)
    assert ok.title == "Backend Engineer"
    assert ok.company == "CloudCo"
    assert "PostgreSQL" in ok.text


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} tests passed.")
