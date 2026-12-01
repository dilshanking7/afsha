"""Bounded public-web search and page extraction skills."""

from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx
from ddgs import DDGS

from core.skill_registry import register_skill

MAX_PAGE_BYTES = 2_000_000
MAX_PAGE_CHARS = 2_500
REQUEST_TIMEOUT = 12.0
_REDIRECTS = {301, 302, 303, 307, 308}
_SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}
_BLOCK_TAGS = {
    "article", "br", "dd", "div", "footer", "h1", "h2", "h3", "h4", "header",
    "li", "main", "ol", "p", "section", "tr", "ul",
}


class _PageText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self.in_title = True
        elif tag in _SKIP_TAGS:
            self.skip_depth += 1
        elif not self.skip_depth and tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag in _SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        elif not self.skip_depth and tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
        if not self.skip_depth:
            self.parts.append(data)


def _validate_public_url(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must use http or https and include a hostname.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")
    if parsed.port not in (None, 80, 443):
        raise ValueError("Only standard HTTP and HTTPS ports are allowed.")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("Local and private network URLs are not allowed.")
    try:
        addresses = {
            ipaddress.ip_address(info[4][0].split("%", 1)[0])
            for info in socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        }
    except (OSError, ValueError) as error:
        raise ValueError(f"Unable to resolve public URL host {hostname!r}: {error}") from error
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("URL must resolve exclusively to public IP addresses.")
    return url


def _extract_page(content: str, content_type: str) -> tuple[str, str]:
    if "html" in content_type.lower() or re.search(r"<\s*(?:html|body|article|main)\b", content[:2048], re.I):
        parser = _PageText()
        parser.feed(content)
        text = "".join(parser.parts)
        title = " ".join("".join(parser.title_parts).split())
    else:
        text = content
        title = ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)[:MAX_PAGE_CHARS], title


def _extract_text(content: str, content_type: str) -> str:
    return _extract_page(content, content_type)[0]


@register_skill
def web_search(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Search the public web with DuckDuckGo and return concise source results.

    Args:
        query: A concise search query.
        max_results: Number of results to return, from 1 through 10; defaults to 3.
    """
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")
    results = DDGS(timeout=REQUEST_TIMEOUT).text(query.strip(), max_results=max_results)
    return [
        {
            "title": str(item.get("title", "")),
            "url": str(item.get("href", item.get("url", ""))),
            "snippet": str(item.get("body", item.get("snippet", "")))[:1000],
        }
        for item in results
    ]


@register_skill
def fetch_webpage(url: str) -> dict[str, str]:
    """Fetch and extract readable text from a public HTTP(S) webpage.

    Args:
        url: A public webpage URL; local and private network addresses are blocked.
    """
    current_url = _validate_public_url(url)
    headers = {"User-Agent": "AfshaResearch/1.0", "Accept": "text/html,text/plain"}
    with httpx.Client(timeout=REQUEST_TIMEOUT, follow_redirects=False) as client:
        for redirect_count in range(4):
            with client.stream("GET", current_url, headers=headers) as response:
                if response.status_code in _REDIRECTS:
                    if redirect_count == 3:
                        raise RuntimeError("Webpage exceeded the redirect limit.")
                    location = response.headers.get("location")
                    if not location:
                        raise RuntimeError("Redirect response did not include a Location header.")
                    current_url = _validate_public_url(urljoin(current_url, location))
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if content_type and not any(
                    kind in content_type.lower()
                    for kind in ("text/", "application/xhtml+xml", "application/xml")
                ):
                    raise ValueError(f"Unsupported webpage content type: {content_type}")
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > MAX_PAGE_BYTES:
                        raise ValueError("Webpage exceeds the 2 MB response limit.")
                    chunks.append(chunk)
                encoding = response.encoding or "utf-8"
                text = b"".join(chunks).decode(encoding, errors="replace")
                clean_text, title = _extract_page(text, content_type)
                return {
                    "url": current_url,
                    "title": title,
                    "text": clean_text,
                }
    raise RuntimeError("Webpage could not be fetched.")
