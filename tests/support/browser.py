"""Launch a Chromium-family browser for end-to-end tests and benchmarks."""

from __future__ import annotations

import os

from playwright.sync_api import Browser, Error, Playwright


def launch_browser(playwright: Playwright, **options) -> Browser:
    """Launch Playwright's Chromium, falling back to an installed browser.

    ``E2E_BROWSER_CHANNEL`` forces a specific channel such as ``chrome`` or
    ``msedge``.

    Args:
        playwright: Running Playwright instance.
        **options: Extra launch options.

    Returns:
        The launched browser.
    """
    forced = os.environ.get("E2E_BROWSER_CHANNEL")
    channels = [forced] if forced else [None, "chrome", "msedge"]
    failures = []
    for channel in channels:
        try:
            return playwright.chromium.launch(channel=channel, **options)
        except Error as error:
            failures.append(f"{channel or 'bundled chromium'}: {error.message[:200]}")
    raise RuntimeError("No usable browser found. " + " | ".join(failures))
