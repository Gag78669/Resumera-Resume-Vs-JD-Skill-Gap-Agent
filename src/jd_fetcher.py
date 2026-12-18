"""Fetch and extract job descriptions from public job posting URLs.

Extraction runs in the UI/ingestion layer before staging into ``data/custom/``
so the LangGraph agent preserves its strict <= 4 MCP tools cap and
``recursion_limit=6``.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx

DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_REDIRECTS = 5
MAX_HTML_BYTES = 2_000_000

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_BLOCKED_STATUS_CODES = {401, 403, 407, 429, 451}
_AUTHWALL_URL_MARKERS = (
    "/login",
    "/signin",
    "/sign-in",
    "/authwall",
    "/uas/login",
    "/checkpoint/challenge",
)
_BLOCKED_BODY_MARKERS = (
    "verify you are human",
    "cf-browser-verification",
    "attention required! | cloudflare",
    "just a moment...",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "sign in to linkedin",
    "join linkedin",
    "authwall",
    "access denied",
)


class JDFetchError(ValueError):
    """Raised when a job URL is invalid, blocked, or yields no JD text."""


@dataclass(frozen=True)
class FetchedJobDescription:
    """Structured output extracted from a public job posting URL."""

    url: str
    final_url: str
    title: str
    company: str
    location: str
    text: str
    source_type: str
    warnings: list[str] = field(default_factory=list)


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_http_url(url: str, *, resolve_dns: bool = True) -> str:
    """Validate that ``url`` is a public http(s) URL (basic SSRF safeguard)."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise JDFetchError("Please enter a job description URL.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise JDFetchError("Job URL must start with http:// or https://.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise JDFetchError("Job URL is missing a valid domain name.")
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal")):
        raise JDFetchError("Local or internal network URLs are not allowed.")

    try:
        ipaddress.ip_address(host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        if _is_disallowed_ip(host):
            raise JDFetchError("Private or loopback IP addresses are not allowed.")
        return cleaned

    if resolve_dns:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise JDFetchError(f"Could not resolve domain '{host}': {exc}") from exc
        resolved_ips = {info[4][0] for info in infos if info and info[4]}
        if not resolved_ips or any(_is_disallowed_ip(ip) for ip in resolved_ips):
            raise JDFetchError(f"Target host '{host}' resolved to a restricted network address.")

    return cleaned


class _HTMLPageParser(HTMLParser):
    """Lightweight HTML parser extracting metadata, JSON-LD blocks, and semantic text."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe"}
    _CHROME_TAGS = {"nav", "footer", "aside", "form"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "main", "header", "br", "hr", "tr"}
    _HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.json_ld_blocks: list[str] = []
        self.all_text_tokens: list[str] = []
        self.main_text_tokens: list[str] = []

        self._skip_depth = 0
        self._chrome_depth = 0
        self._main_depth = 0
        self._in_title = False
        self._in_json_ld = False
        self._json_ld_buf: list[str] = []

    def _emit(self, token: str) -> None:
        self.all_text_tokens.append(token)
        if self._main_depth > 0:
            self.main_text_tokens.append(token)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag_lower = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag_lower == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").strip().lower()
            content = attr_map.get("content", "").strip()
            if key and content and key not in self.meta:
                self.meta[key] = html.unescape(content)
            return

        if tag_lower == "title":
            self._in_title = True
            return

        if tag_lower == "script":
            script_type = attr_map.get("type", "").lower()
            if "ld+json" in script_type:
                self._in_json_ld = True
                self._json_ld_buf = []
            self._skip_depth += 1
            return

        if tag_lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag_lower in self._CHROME_TAGS:
            self._chrome_depth += 1
            return

        if tag_lower in ("main", "article"):
            self._main_depth += 1

        if self._skip_depth > 0 or self._chrome_depth > 0:
            return

        if tag_lower in self._HEADING_TAGS:
            self._emit("\n\n")
        elif tag_lower == "li":
            self._emit("\n- ")
        elif tag_lower in ("td", "th"):
            self._emit(" ")
        elif tag_lower in self._BLOCK_TAGS:
            self._emit("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower == "title":
            self._in_title = False
            return

        if tag_lower == "script":
            if self._in_json_ld:
                raw_json = "".join(self._json_ld_buf).strip()
                if raw_json:
                    self.json_ld_blocks.append(raw_json)
                self._in_json_ld = False
                self._json_ld_buf = []
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if tag_lower in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if tag_lower in self._CHROME_TAGS:
            self._chrome_depth = max(0, self._chrome_depth - 1)
            return

        if self._skip_depth == 0 and self._chrome_depth == 0:
            if tag_lower in self._HEADING_TAGS:
                self._emit("\n")
            elif tag_lower in ("p", "li", "section", "article", "main", "ul", "ol", "tr"):
                self._emit("\n")

        if tag_lower in ("main", "article"):
            self._main_depth = max(0, self._main_depth - 1)

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._in_json_ld:
            self._json_ld_buf.append(data)
            return
        if self._skip_depth > 0 or self._chrome_depth > 0:
            return
        if data:
            self._emit(data)


_TRAILING_BOILERPLATE_MARKERS = (
    "apply for this job",
    "create a job alert",
    "voluntary self-identification",
    "global data privacy notice",
    "equal employment opportunity",
)


def _trim_trailing_boilerplate(text: str) -> str:
    """Drop trailing job-portal application forms or EEO/privacy boilerplate."""
    kept: list[str] = []
    char_count = 0
    for line in text.splitlines():
        normalized = re.sub(r"[:\s]+$", "", line.strip()).lower()
        if char_count >= 300 and any(normalized.startswith(marker) for marker in _TRAILING_BOILERPLATE_MARKERS):
            break
        kept.append(line)
        char_count += len(line)
    return "\n".join(kept).strip()


def _normalize_extracted_text(raw_text: str) -> str:
    text = html.unescape(raw_text)
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    lines: list[str] = []
    for raw_line in text.splitlines():
        cleaned = re.sub(r"[ \t]+", " ", raw_line).strip()
        if cleaned == "-":
            continue
        lines.append(cleaned)
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _html_fragment_to_text(fragment: str) -> str:
    # Some JSON-LD descriptions are double-escaped HTML (&lt;p&gt;...&lt;/p&gt;).
    unescaped = html.unescape(fragment)
    parser = _HTMLPageParser()
    parser.feed(unescaped)
    parser.close()
    return _normalize_extracted_text("".join(parser.all_text_tokens))


def _find_job_posting_node(payload: Any) -> Optional[dict[str, Any]]:
    if isinstance(payload, list):
        for item in payload:
            found = _find_job_posting_node(item)
            if found is not None:
                return found
        return None
    if isinstance(payload, dict):
        node_type = payload.get("@type")
        types = [node_type] if isinstance(node_type, str) else list(node_type or [])
        if any(str(t).lower() == "jobposting" for t in types):
            return payload
        if "@graph" in payload:
            found = _find_job_posting_node(payload["@graph"])
            if found is not None:
                return found
        for val in payload.values():
            if isinstance(val, (dict, list)):
                found = _find_job_posting_node(val)
                if found is not None:
                    return found
    return None


def _extract_location(job_posting: dict[str, Any]) -> str:
    loc = job_posting.get("jobLocation")
    if isinstance(loc, list) and loc:
        loc = loc[0]
    if isinstance(loc, dict):
        addr = loc.get("address")
        if isinstance(addr, dict):
            parts = [
                str(addr.get(k, "")).strip()
                for k in ("addressLocality", "addressRegion", "addressCountry")
                if str(addr.get(k, "")).strip()
            ]
            if parts:
                return ", ".join(parts)
        if isinstance(addr, str) and addr.strip():
            return addr.strip()
        if isinstance(loc.get("name"), str):
            return loc["name"].strip()
    if isinstance(job_posting.get("jobLocationType"), str):
        return job_posting["jobLocationType"].strip()
    return ""


def _split_title_and_company(raw_title: str, site_name: str = "") -> tuple[str, str]:
    cleaned = re.sub(r"\s+", " ", html.unescape(raw_title or "")).strip()
    if not cleaned:
        return "", site_name.strip()
    for sep in (" | ", " - ", " — ", " – "):
        if sep in cleaned:
            parts = [p.strip() for p in cleaned.split(sep) if p.strip()]
            if len(parts) >= 2:
                title = parts[0]
                company = site_name.strip() or parts[1]
                # Handle "Job Application for <Role> at <Company>"
                at_match = re.match(r"^(?:job application for\s+)?(.+?)\s+at\s+(.+)$", title, re.IGNORECASE)
                if at_match:
                    return at_match.group(1).strip(), at_match.group(2).strip()
                return title, company
    at_match = re.match(r"^(?:job application for\s+)?(.+?)\s+at\s+(.+)$", cleaned, re.IGNORECASE)
    if at_match:
        return at_match.group(1).strip(), at_match.group(2).strip()
    return cleaned, site_name.strip()


def _format_jd_document(
    *,
    title: str,
    company: str,
    location: str,
    body: str,
) -> str:
    headers: list[str] = []
    body_lower = body.lower()
    if title and "job title:" not in body_lower:
        headers.append(f"Job Title: {title}")
    if company and "company:" not in body_lower:
        headers.append(f"Company: {company}")
    if location and "location:" not in body_lower:
        headers.append(f"Location: {location}")
    if headers:
        return "\n".join(headers) + "\n\n" + body
    return body


def _detect_blocked_html(html_text: str, final_url: str) -> Optional[str]:
    lower_url = final_url.lower()
    if any(marker in lower_url for marker in _AUTHWALL_URL_MARKERS):
        return (
            "This job link redirected to a sign-in or verification page. "
            "Please copy and paste the job description text or upload a PDF/TXT instead."
        )
    sample = html_text[:20_000].lower()
    if any(marker in sample for marker in _BLOCKED_BODY_MARKERS):
        return (
            "This portal blocked automated access or requires sign-in/human verification. "
            "Please copy and paste the job description text or upload a PDF/TXT instead."
        )
    return None


def parse_jd_html(html_text: str, *, url: str, final_url: Optional[str] = None) -> FetchedJobDescription:
    """Extract structured job description text from raw HTML."""
    resolved_url = final_url or url
    parser = _HTMLPageParser()
    parser.feed(html_text)
    parser.close()

    # Layer 1: schema.org JobPosting JSON-LD (preferred when present)
    for raw_block in parser.json_ld_blocks:
        try:
            payload = json.loads(raw_block, strict=False)
        except json.JSONDecodeError:
            continue
        job = _find_job_posting_node(payload)
        if job is None:
            continue

        title = str(job.get("title") or job.get("name") or "").strip()
        org = job.get("hiringOrganization")
        company = ""
        if isinstance(org, dict):
            company = str(org.get("name") or "").strip()
        elif isinstance(org, str):
            company = org.strip()
        location = _extract_location(job)

        sections: list[str] = []
        desc = job.get("description")
        if isinstance(desc, str) and desc.strip():
            sections.append(_html_fragment_to_text(desc))

        for field_name, heading in (
            ("qualifications", "Qualifications"),
            ("experienceRequirements", "Experience Requirements"),
            ("skills", "Required Skills"),
        ):
            val = job.get(field_name)
            if isinstance(val, list):
                items = [f"- {str(v).strip()}" for v in val if str(v).strip()]
                if items:
                    sections.append(f"{heading}\n" + "\n".join(items))
            elif isinstance(val, str) and val.strip():
                cleaned_val = _html_fragment_to_text(val)
                if cleaned_val and cleaned_val not in "\n".join(sections):
                    sections.append(f"{heading}\n{cleaned_val}")

        body = "\n\n".join(s for s in sections if s.strip()).strip()
        if len(body) >= 60:
            formatted = _format_jd_document(title=title, company=company, location=location, body=body)
            return FetchedJobDescription(
                url=url,
                final_url=resolved_url,
                title=title,
                company=company,
                location=location,
                text=formatted,
                source_type="json_ld",
            )

    # Check for authwall / anti-bot interstitials before semantic fallback
    blocked_reason = _detect_blocked_html(html_text, resolved_url)
    if blocked_reason:
        raise JDFetchError(blocked_reason)

    # Layer 2: semantic HTML (<main>/<article> first, then full body)
    main_text = _trim_trailing_boilerplate(_normalize_extracted_text("".join(parser.main_text_tokens)))
    all_text = _trim_trailing_boilerplate(_normalize_extracted_text("".join(parser.all_text_tokens)))
    body = main_text if len(main_text) >= 200 else all_text

    if len(body) < 80:
        raise JDFetchError(
            "Could not extract enough job description text from that page "
            "(it may require JavaScript rendering or login). Please paste the JD text instead."
        )

    og_title = parser.meta.get("og:title") or parser.meta.get("twitter:title") or ""
    page_title = "".join(parser.title_parts)
    site_name = parser.meta.get("og:site_name", "")
    title, company = _split_title_and_company(og_title or page_title, site_name=site_name)
    if (not company or not title) and page_title:
        fallback_title, fallback_company = _split_title_and_company(page_title, site_name=site_name)
        title = title or fallback_title
        company = company or fallback_company
    formatted = _format_jd_document(title=title, company=company, location="", body=body)
    return FetchedJobDescription(
        url=url,
        final_url=resolved_url,
        title=title,
        company=company,
        location="",
        text=formatted,
        source_type="semantic_html",
    )


def fetch_jd_from_url(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
    resolve_dns: bool = True,
) -> FetchedJobDescription:
    """Fetch a public job posting URL and extract clean JD text."""
    current_url = validate_public_http_url(url, resolve_dns=resolve_dns)
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    with httpx.Client(
        timeout=timeout,
        headers=headers,
        follow_redirects=False,
        transport=transport,
    ) as client:
        response: Optional[httpx.Response] = None
        for _ in range(MAX_REDIRECTS + 1):
            validate_public_http_url(current_url, resolve_dns=resolve_dns)
            try:
                response = client.get(current_url)
            except httpx.HTTPError as exc:
                raise JDFetchError(f"Could not fetch URL: {exc}") from exc

            if response.is_redirect:
                location = response.headers.get("location", "").strip()
                if not location:
                    break
                next_url = urljoin(str(response.url), location)
                if any(marker in next_url.lower() for marker in _AUTHWALL_URL_MARKERS):
                    raise JDFetchError(
                        "This link redirected to a login or verification page. "
                        "Please copy and paste the job description text instead."
                    )
                current_url = next_url
                continue
            break
        else:
            raise JDFetchError("Too many redirects while loading the job URL.")

    assert response is not None
    if response.status_code in _BLOCKED_STATUS_CODES:
        raise JDFetchError(
            f"The job site returned HTTP {response.status_code} (login required or automated access blocked). "
            "Please copy and paste the job description text or upload a PDF/TXT instead."
        )
    if response.status_code >= 400:
        raise JDFetchError(f"Could not load the job URL (HTTP {response.status_code}).")

    content_type = response.headers.get("content-type", "").lower()
    raw_text = response.text[:MAX_HTML_BYTES]
    looks_like_html = raw_text.lstrip().lower().startswith(("<!doctype html", "<html"))
    if ("text/plain" in content_type or "text/markdown" in content_type) and not looks_like_html:
        blocked_reason = _detect_blocked_html(raw_text, str(response.url))
        if blocked_reason:
            raise JDFetchError(blocked_reason)
        cleaned = _normalize_extracted_text(raw_text)
        if len(cleaned) < 40:
            raise JDFetchError("The URL returned empty text.")
        return FetchedJobDescription(
            url=url,
            final_url=str(response.url),
            title="",
            company="",
            location="",
            text=cleaned,
            source_type="plain_text",
        )

    if "application/json" in content_type:
        try:
            payload = response.json()
            job = _find_job_posting_node(payload)
            if job is not None:
                fake_html = (
                    f'<script type="application/ld+json">{json.dumps(job)}</script>'
                )
                return parse_jd_html(fake_html, url=url, final_url=str(response.url))
        except Exception:
            pass

    return parse_jd_html(raw_text, url=url, final_url=str(response.url))
