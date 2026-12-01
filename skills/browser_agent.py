"""Persistent, public-web-only Playwright browser skills."""

from __future__ import annotations

import asyncio
import os
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from core.skill_registry import register_skill
from skills.web_research import _validate_public_url
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

MAX_CLICKABLE_ELEMENTS = 40
MAX_PAGE_TEXT_CHARS = 8_000
ACTION_TIMEOUT_MS = 8_000
NAVIGATION_TIMEOUT_MS = 20_000
SENSITIVE_QUERY_KEYS = re.compile(
    r"(?:token|key|secret|password|credential|auth)", re.IGNORECASE
)


def _headless_setting() -> bool:
    value = os.getenv("AFSHA_BROWSER_HEADLESS", "true").strip().lower()
    return value not in {"false", "0", "no", "off"}


def _safe_display_url(url: str) -> str:
    parsed = urlsplit(url)
    query = [
        (key, "[redacted]" if SENSITIVE_QUERY_KEYS.search(key) else value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
    ]
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(query), "")
    )


def _safe_error_text(error: Exception) -> str:
    text = str(error)
    return re.sub(
        r"https?://[^\s\"'<>]+",
        lambda match: _safe_display_url(match.group(0).rstrip(").,;")),
        text,
    )


class BrowserSession:
    """Reuse one Chromium page and retain a bounded, redacted action timeline."""

    def __init__(self) -> None:
        self.memory_dir = Path.cwd() / ".afsha_memory"
        self.screenshot_path = self.memory_dir / "browser_latest.png"
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._lock = asyncio.Lock()
        self._history: deque[dict[str, str]] = deque(maxlen=50)
        self._active_count = 0
        self._active = False
        self._current_action = "Browser is idle."
        self._last_error: str | None = None

    async def set_active(self, active: bool) -> None:
        self._active_count = max(
            0,
            self._active_count + (1 if active else -1),
        )
        self._active = self._active_count > 0

    async def _ensure_page(self) -> Any:
        if self._page is not None and not self._page.is_closed():
            return self._page
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=_headless_setting()
        )
        context = await self._browser.new_context(
            viewport={"width": 1440, "height": 900},
            accept_downloads=False,
        )
        self._page = await context.new_page()
        await self._page.route_web_socket("**/*", self._guard_websocket)
        await self._page.route("**/*", self._guard_request)
        return self._page

    async def _guard_websocket(self, route: Any) -> None:
        parsed = urlsplit(route.url)
        if parsed.scheme not in {"ws", "wss"}:
            await route.close(code=1008, reason="Only public web sockets are allowed.")
            return
        public_url = urlunsplit(
            (
                "https" if parsed.scheme == "wss" else "http",
                parsed.netloc,
                parsed.path,
                parsed.query,
                "",
            )
        )
        try:
            _validate_public_url(public_url)
        except ValueError:
            await route.close(code=1008, reason="Private network connections are blocked.")
            return
        route.connect_to_server()

    async def _guard_request(self, route: Any) -> None:
        url = route.request.url
        scheme = urlsplit(url).scheme.lower()
        if scheme in {"data", "blob", "about"}:
            await route.continue_()
            return
        try:
            _validate_public_url(url)
        except ValueError:
            await route.abort("blockedbyclient")
            return
        await route.continue_()

    async def _record(
        self,
        action: str,
        details: str,
        operation: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        async with self._lock:
            self._current_action = f"{action}: {details}"
            self._last_error = None
            result: Any = None
            error: Exception | None = None
            try:
                page = await self._ensure_page()
                result = await operation(page)
            except Exception as caught:
                error = caught
                self._last_error = _safe_error_text(caught)
            finally:
                if self._page is not None and not self._page.is_closed():
                    try:
                        self.memory_dir.mkdir(parents=True, exist_ok=True)
                        screenshot = await self._page.screenshot(
                            full_page=False,
                            animations="disabled",
                            timeout=ACTION_TIMEOUT_MS,
                        )
                        temporary_path = self.screenshot_path.with_suffix(".png.tmp")
                        temporary_path.write_bytes(screenshot)
                        temporary_path.replace(self.screenshot_path)
                    except Exception as screenshot_error:
                        if error is None:
                            error = screenshot_error
                            self._last_error = _safe_error_text(screenshot_error)
                self._history.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "action": action,
                        "details": details,
                        "url": _safe_display_url(self._page.url) if self._page else "",
                        "status": "error" if error else "complete",
                        "message": _safe_error_text(error)[:500] if error else "",
                    }
                )
                self._current_action = (
                    f"{action} failed: {_safe_error_text(error)}"
                    if error
                    else f"{action} complete."
                )
            if error is not None:
                raise error
            return result

    async def navigate(self, url: str) -> dict[str, Any]:
        safe_url = _validate_public_url(url)

        async def operation(page: Any) -> dict[str, Any]:
            await page.goto(
                safe_url,
                wait_until="domcontentloaded",
                timeout=NAVIGATION_TIMEOUT_MS,
            )
            await _wait_for_page(page)
            return {
                "url": _safe_display_url(page.url),
                "elements": await _clickable_elements(page),
            }

        return await self._record("navigate", _safe_display_url(safe_url), operation)

    async def click(self, selector_or_text: str) -> dict[str, str]:
        target = selector_or_text.strip()
        if not target or len(target) > 500:
            raise ValueError("A selector or visible text of 1-500 characters is required.")

        async def operation(page: Any) -> dict[str, str]:
            locator = await _find_locator(page, target)
            await locator.click(timeout=ACTION_TIMEOUT_MS)
            await _wait_for_page(page)
            return {"url": _safe_display_url(page.url), "clicked": target}

        return await self._record("click", target, operation)

    async def type_text(
        self,
        selector_or_text: str,
        text: str,
        press_enter: bool = True,
    ) -> dict[str, str]:
        target = selector_or_text.strip()
        if not target or len(target) > 500:
            raise ValueError("An input selector or label of 1-500 characters is required.")
        if len(text) > 10_000:
            raise ValueError("Text input cannot exceed 10,000 characters.")

        async def operation(page: Any) -> dict[str, str]:
            locator = await _find_locator(page, target, input_only=True)
            await locator.fill(text, timeout=ACTION_TIMEOUT_MS)
            if press_enter:
                await locator.press("Enter", timeout=ACTION_TIMEOUT_MS)
                await _wait_for_page(page)
            return {
                "url": _safe_display_url(page.url),
                "typed_into": target,
                "pressed_enter": str(press_enter).lower(),
            }

        return await self._record("type", f"into {target}", operation)

    async def scroll(self, direction: str = "down") -> dict[str, str]:
        if direction not in {"up", "down"}:
            raise ValueError("Scroll direction must be 'up' or 'down'.")

        async def operation(page: Any) -> dict[str, str]:
            distance = -700 if direction == "up" else 700
            await page.evaluate("(distance) => window.scrollBy(0, distance)", distance)
            await page.wait_for_timeout(250)
            return {"url": _safe_display_url(page.url), "scrolled": direction}

        return await self._record("scroll", direction, operation)

    async def read_page(self) -> dict[str, Any]:
        async def operation(page: Any) -> dict[str, Any]:
            result = await page.evaluate(
                """() => ({
                    text: (document.body?.innerText || '').replace(/\\n{3,}/g, '\\n\\n'),
                    links: Array.from(document.querySelectorAll('a[href]'))
                        .filter(a => a.innerText.trim())
                        .slice(0, 40)
                        .map(a => ({text: a.innerText.trim().slice(0, 200), href: a.href}))
                })"""
            )
            result["text"] = result["text"][:MAX_PAGE_TEXT_CHARS]
            result["links"] = [
                {"text": link["text"], "url": _safe_display_url(link["href"])}
                for link in result["links"]
            ]
            result["url"] = _safe_display_url(page.url)
            return result

        return await self._record("read_page", "extract text and links", operation)

    async def status(self) -> dict[str, Any]:
        page_open = self._page is not None and not self._page.is_closed()
        screenshot_exists = self.screenshot_path.is_file()
        return {
            "active": self._active,
            "browser_ready": page_open,
            "url": _safe_display_url(self._page.url) if page_open else "",
            "action": self._current_action,
            "error": self._last_error,
            "history": list(self._history),
            "screenshot_available": screenshot_exists,
            "screenshot_url": "/api/browser/screenshot" if screenshot_exists else None,
        }

    async def close(self) -> None:
        async with self._lock:
            if self._browser is not None:
                await self._browser.close()
            if self._playwright is not None:
                await self._playwright.stop()
            self._page = None
            self._browser = None
            self._playwright = None


async def _wait_for_page(page: Any) -> None:
    try:
        await page.wait_for_load_state("domcontentloaded", timeout=3_000)
    except PlaywrightTimeoutError:
        pass


async def _clickable_elements(page: Any) -> list[dict[str, str]]:
    locator = page.locator(
        "a[href], button, input[type=button], input[type=submit], "
        "[role=button], [role=link]"
    )
    count = min(await locator.count(), MAX_CLICKABLE_ELEMENTS)
    elements: list[dict[str, str]] = []
    for index in range(count):
        item = locator.nth(index)
        if not await item.is_visible():
            continue
        text = (
            await item.get_attribute("aria-label")
            or await item.inner_text()
            or await item.get_attribute("value")
            or await item.get_attribute("title")
            or ""
        )
        text = " ".join(text.split())[:180]
        if not text:
            continue
        elements.append(
            {
                "number": str(len(elements) + 1),
                "text": text,
                "tag": await item.evaluate("(element) => element.tagName.toLowerCase()"),
            }
        )
    return elements


async def _find_locator(page: Any, target: str, input_only: bool = False) -> Any:
    candidates = [page.locator(target)]
    if input_only:
        candidates.append(page.get_by_role("textbox", name=target))
    candidates.extend([page.get_by_label(target), page.get_by_placeholder(target)])
    if not input_only:
        candidates.extend(
            [
                page.get_by_role("button", name=target),
                page.get_by_role("link", name=target),
            ]
        )
    candidates.append(page.get_by_text(target, exact=True))
    for locator in candidates:
        try:
            if await locator.count() and await locator.first.is_visible():
                return locator.first
        except Exception:
            continue
    raise LookupError(f"No visible page element matched {target!r}.")


browser_session = BrowserSession()


@register_skill
async def browser_navigate(url: str) -> dict[str, Any]:
    """Open a public HTTP(S) page and list visible clickable elements.

    Args:
        url: Public HTTP or HTTPS URL; private and local network addresses are blocked.
    """
    return await browser_session.navigate(url)


@register_skill
async def browser_click(selector_or_text: str) -> dict[str, str]:
    """Click a visible element by CSS selector or accessible text.

    Args:
        selector_or_text: CSS selector, button/link name, label, or exact visible text.
    """
    return await browser_session.click(selector_or_text)


@register_skill
async def browser_type(
    selector_or_text: str,
    text: str,
    press_enter: bool = True,
) -> dict[str, str]:
    """Fill a visible input and optionally submit it with Enter.

    Args:
        selector_or_text: CSS selector, accessible input name, label, or placeholder.
        text: Text to enter into the page.
        press_enter: Whether to press Enter after filling the input.
    """
    return await browser_session.type_text(selector_or_text, text, press_enter)


@register_skill
async def browser_scroll(direction: str = "down") -> dict[str, str]:
    """Scroll the active page up or down.

    Args:
        direction: Scroll direction; either 'up' or 'down'.
    """
    return await browser_session.scroll(direction)


@register_skill
async def browser_read_page() -> dict[str, Any]:
    """Read clean visible page text and a bounded list of links."""
    return await browser_session.read_page()
