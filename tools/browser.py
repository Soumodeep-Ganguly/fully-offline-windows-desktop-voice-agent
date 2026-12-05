"""Browser tools — open a site in the default or a named browser.

Two extras make voice phrasing work:

* well-known sites are recognised by name ("open youtube for me"), including
  a search on that site ("search youtube for lo-fi beats");
* when the user names a browser that is not installed, the result says which
  ones are, so the assistant can ask instead of failing silently.

Nothing here automates a browser; it hands a URL to an executable (or to the
system default handler) and returns.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus, urlparse

from tools.registry import Tool, ToolContext

# ---------------------------------------------------------------- site names

_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "whatsapp": "https://web.whatsapp.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "perplexity": "https://www.perplexity.ai",
    "maps": "https://www.google.com/maps",
    "drive": "https://drive.google.com",
    "calendar": "https://calendar.google.com",
    "docs": "https://docs.google.com",
    "sheets": "https://docs.google.com/spreadsheets",
    "slides": "https://docs.google.com/presentation",
    "photos": "https://photos.google.com",
    "netflix": "https://www.netflix.com",
    "primevideo": "https://www.primevideo.com",
    "hotstar": "https://www.hotstar.com",
    "spotify": "https://open.spotify.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "linkedin": "https://www.linkedin.com",
    "reddit": "https://www.reddit.com",
    "stackoverflow": "https://stackoverflow.com",
    "amazon": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "wikipedia": "https://en.wikipedia.org",
    "telegram": "https://web.telegram.org",
    "discord": "https://discord.com/app",
    "slack": "https://app.slack.com",
    "outlook": "https://outlook.live.com",
    "notion": "https://www.notion.so",
    "figma": "https://www.figma.com",
    "canva": "https://www.canva.com",
    "zomato": "https://www.zomato.com",
    "swiggy": "https://www.swiggy.com",
    "irctc": "https://www.irctc.co.in",
    "quora": "https://www.quora.com",
    "medium": "https://medium.com",
    "twitch": "https://www.twitch.tv",
    "bing": "https://www.bing.com",
    "duckduckgo": "https://duckduckgo.com",
}

# Sites that support a search with a URL template ({q} is the query).
_SEARCH_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "google": "https://www.google.com/search?q={q}",
    "maps": "https://www.google.com/maps/search/{q}",
    "github": "https://github.com/search?q={q}",
    "stackoverflow": "https://stackoverflow.com/search?q={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "spotify": "https://open.spotify.com/search/{q}",
    "amazon": "https://www.amazon.in/s?k={q}",
    "flipkart": "https://www.flipkart.com/search?q={q}",
    "netflix": "https://www.netflix.com/search?q={q}",
    "reddit": "https://www.reddit.com/search/?q={q}",
}

_GOOGLE_SEARCH = "https://www.google.com/search?q={q}"

# Words people append to a site name ("open whatsapp web", "the youtube site").
_NOISE = {"the", "web", "site", "website", "page", "app", "dot", "com", "in", "co"}


def _norm(text: str) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def _site_key(site: str) -> str | None:
    """Map a spoken site name to a key in _SITES (None if unknown)."""
    raw = _norm(site)
    if not raw:
        return None
    if raw in _SITES:
        return raw
    # "youtubecom", "whatsappweb", "theyoutubesite"
    stripped = raw
    for word in sorted(_NOISE, key=len, reverse=True):
        if stripped.startswith(word) and stripped != word:
            stripped = stripped[len(word):]
        if stripped.endswith(word) and stripped != word:
            stripped = stripped[: -len(word)]
    if stripped in _SITES:
        return stripped
    # "youtube music", "google drive" -> first known name inside the phrase
    by_length = sorted(_SITES, key=len, reverse=True)
    for key in by_length:
        if len(key) >= 4 and key in raw:
            return key
    return None


def _site_url(site: str, query: str = "") -> str | None:
    """Resolve a spoken site (or URL) to a URL, optionally with a search."""
    raw = str(site or "").strip()
    if not raw:
        return None
    query = str(query or "").strip()
    if raw.startswith(("http://", "https://")):
        return raw
    key = _site_key(raw)
    if key in _SEARCH_URLS and query:
        return _SEARCH_URLS[key].format(q=quote_plus(query))
    if key in _SITES:
        return _SITES[key]
    if "." in raw and " " not in raw:
        return f"https://{raw}"
    # Unknown name: search for it — that is what the user wants by ear.
    return _GOOGLE_SEARCH.format(q=quote_plus(f"{raw} {query}".strip()))


def _site_label(site: str, url: str) -> str:
    key = _site_key(site)
    if key:
        prettier = {"yt": "YouTube", "primevideo": "Prime Video", "stackoverflow": "Stack Overflow"}
        return prettier.get(key, key.title())
    host = urlparse(url).netloc or url
    return host[4:] if host.startswith("www.") else host


# ----------------------------------------------------------- browsers on disk

@dataclass(frozen=True)
class Browser:
    key: str
    label: str
    exe: str


# Ordered by how common they are, so the suggestion lists read naturally.
_BROWSERS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("chrome", "Chrome", ("chrome.exe",),
     (r"Google\Chrome\Application\chrome.exe",
      r"Google\Chrome Beta\Application\chrome.exe")),
    ("edge", "Edge", ("msedge.exe",),
     (r"Microsoft\Edge\Application\msedge.exe",)),
    ("brave", "Brave", ("brave.exe",),
     (r"BraveSoftware\Brave-Browser\Application\brave.exe",)),
    ("firefox", "Firefox", ("firefox.exe",),
     (r"Mozilla Firefox\firefox.exe",)),
    ("opera", "Opera", ("opera.exe",),
     (r"Programs\Opera\opera.exe", r"Opera\launcher.exe")),
    ("vivaldi", "Vivaldi", ("vivaldi.exe",),
     (r"Vivaldi\Application\vivaldi.exe",)),
    ("chromium", "Chromium", ("chromium.exe",),
     (r"Chromium\Application\chrome.exe",)),
)

_ALIASES = {
    "googlechrome": "chrome", "chrome": "chrome", "chromium": "chromium",
    "microsoftedge": "edge", "edge": "edge", "msedge": "edge",
    "mozillafirefox": "firefox", "firefox": "firefox",
    "bravebrowser": "brave", "brave": "brave",
    "opera": "opera", "operagx": "opera", "vivaldi": "vivaldi",
}

_cache: list[Browser] | None = None


def _labels() -> dict[str, str]:
    return {key: label for key, label, _exes, _paths in _BROWSERS}


def _browser_key(name: str) -> str | None:
    """Normalise a spoken browser name to a canonical key."""
    raw = _norm(name)
    if not raw:
        return None
    if raw in _ALIASES:
        return _ALIASES[raw]
    for key, _label, _exes, _paths in _BROWSERS:
        if key in raw:
            return key
    return None


def _app_paths(exe_name: str) -> str | None:
    """Path registered under App Paths (how Windows itself finds browsers)."""
    if os.name != "nt":
        return None
    try:
        import winreg  # type: ignore
    except Exception:
        return None
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (0, getattr(winreg, "KEY_WOW64_64KEY", 0)):
            sub = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
            try:
                with winreg.OpenKey(root, sub, 0,
                                    winreg.KEY_READ | view) as handle:
                    value, _ = winreg.QueryValueEx(handle, "")
                    if value and Path(value).is_file():
                        return str(value)
            except OSError:
                continue
    return None


def _install_roots() -> list[Path]:
    roots = []
    for env in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if base:
            roots.append(Path(base))
    return roots


def _locate(exe_names: tuple[str, ...], relative_paths: tuple[str, ...]) -> str | None:
    for exe in exe_names:
        found = shutil.which(exe)
        if found:
            return found
        registered = _app_paths(exe)
        if registered:
            return registered
    for base in _install_roots():
        for relative in relative_paths:
            candidate = base / relative
            if candidate.is_file():
                return str(candidate)
    return None


def installed_browsers(refresh: bool = False) -> list[Browser]:
    """Browsers installed on this machine, common ones first."""
    global _cache
    if _cache is not None and not refresh:
        return list(_cache)
    found: list[Browser] = []
    for key, label, exes, paths in _BROWSERS:
        exe = _locate(exes, paths)
        if exe:
            found.append(Browser(key=key, label=label, exe=exe))
    _cache = found
    return list(found)


def _reset_cache() -> None:
    global _cache
    _cache = None


def _join_names(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _launch(exe: str, url: str) -> None:
    """Start a browser with a URL — separate so tests can fake it."""
    subprocess.Popen([exe, url], shell=False, close_fds=True)  # noqa: S603 - fixed exe path


def _open_website(site: str, browser: str = "", query: str = "",
                  _ctx: ToolContext = None) -> dict:
    url = _site_url(site, query)
    if not url:
        return {"success": False, "output": "Which site should I open?"}
    label = _site_label(site, url)
    wanted = str(browser or "").strip()
    if not wanted and _ctx is not None:
        # Reuse the browser opened earlier this session rather than silently
        # falling back to the default browser for a follow-up request.
        wanted = str(getattr(_ctx, "last_browser", "") or "").strip()
    if not wanted:
        try:
            webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001 - tool boundary
            return {"success": False, "output": f"Could not open the site: {exc}"}
        return {
            "success": True,
            "output": f"Opening {label} in your default browser.",
            "data": {"url": url, "browser": ""},
        }

    browsers = installed_browsers()
    key = _browser_key(wanted)
    chosen = next((b for b in browsers if b.key == key), None)
    if chosen is None:
        available = [b.label for b in browsers]
        missing = _labels().get(key or "", wanted.strip().title())
        if available:
            reply = (f"I don't have {missing} installed. I found "
                     f"{_join_names(available)} — should I open it in one of those?")
        else:
            reply = (f"I don't have {missing} installed, and I couldn't find any "
                     f"other browser I can start.")
        return {
            "success": False,
            "output": reply,
            "data": {"missing": missing, "available": available, "url": url},
        }

    try:
        _launch(chosen.exe, url)
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return {"success": False, "output": f"Could not start {chosen.label}: {exc}"}
    if _ctx is not None:
        _ctx.last_browser = chosen.key
    return {
        "success": True,
        "output": f"Opening {label} in {chosen.label}.",
        "data": {"url": url, "browser": chosen.label.lower()},
    }


def _open_url(url: str, _ctx: ToolContext) -> dict:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        # Allow bare domains and mailto links; reject anything exotic.
        if "." not in url or " " in url:
            return {"success": False, "output": "Invalid URL"}
        url = f"https://{url}"
    try:
        webbrowser.open(url)
        return {"success": True, "output": "Opening the link in your browser."}
    except Exception as exc:
        return {"success": False, "output": f"Could not open the link: {exc}"}


def build_tools() -> list:
    return [
        Tool(
            name="open_website",
            description=(
                "Open a website for the user, optionally in a named browser. "
                "Knows common sites by name (youtube, gmail, whatsapp, github, "
                "netflix, spotify, google drive, chatgpt, maps, amazon…) and "
                "accepts a URL or domain too. Use 'query' to run a search on the "
                "site (e.g. site='youtube', query='lo-fi beats'). Leave 'browser' "
                "empty to reuse the browser already used this session (falling "
                "back to the default browser). If the named browser is not "
                "installed the result lists the browsers that are: ask the user "
                "which one to use, then call again with that browser."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "site": {"type": "string",
                             "description": "Site name, domain, or full URL"},
                    "browser": {"type": "string",
                                "description": "Browser name (chrome, brave, firefox, edge…); empty = default"},
                    "query": {"type": "string",
                              "description": "Optional search text on that site"},
                },
                "required": ["site"],
            },
            handler=_open_website,
        ),
        Tool(
            name="open_url",
            description="Open a URL in the user's default web browser.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string", "description": "http(s) URL or domain"}},
                "required": ["url"],
            },
            handler=_open_url,
        ),
    ]
