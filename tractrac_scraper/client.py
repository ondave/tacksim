"""
A polite HTTP client for retrieving TracTrac race data.

Read this before using it
-------------------------
``https://live.tractrac.com/rest-api/events/`` — the endpoint behind the
public events list — is **disallowed by TracTrac's robots.txt**. The
``/events-list`` page itself is a JavaScript application with no server-rendered
listing, so there is no way to enumerate events by scraping the page either.

This client therefore honours ``robots.txt`` by default and will refuse a
disallowed path rather than fetch it. That is deliberate. To collect ILCA data
at the scale the project needs, the route that actually works is to ask
TracTrac for access: the client bundle references an ``apiToken`` parameter, so
an authenticated API exists, and a documented bulk export is both more robust
and far less fragile than reverse-engineered endpoints that change whenever
they redeploy the front end.

Set ``respect_robots=False`` only where you have explicit written permission
from the site operator; you are then responsible for staying within it.

Endpoints observed in the client bundle and in a race ``meta.json``
-------------------------------------------------------------------
These are recorded for reference. Only the first is confirmed working from a
real file; the rest are inferred from the bundle and are not verified.

* ``https://liveserver1.tractrac.com/events/{event_db}/jsonservice.php``
  — event JSON service. ``meta.json`` names this as ``eventJSON``.
* ``https://em.liveserver1.tractrac.com/api/v2/events/{event_id}/next_race``
* ``https://em.liveserver1.tractrac.com/api/v2/events/{event_id}/banners.json``
* ``https://live.tractrac.com/rest-api/events/`` — **robots-disallowed**
* ``.../exports/competitor_kml?race_id=...``

How the ``.mtb`` URL is actually reached
----------------------------------------
``getDataProviderURI`` in the client bundle shows the binary URL is not
constructed from a template. It comes out of the race parameter set as a
mapping with ``all``, ``controls`` and ``classes`` keys, whose values are
``.mtb`` (or ``.json``) URLs; the viewer picks ``all`` unless it is filtering by
class. So the flow is:

    event JSON  ->  races  ->  race parameters  ->  {'all': '<...>.mtb', ...}

:func:`extract_data_uris` implements the selection logic from that function.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass
from typing import Any, Iterable, Optional

__all__ = [
    "RobotsDisallowed",
    "TracTracClient",
    "extract_data_uris",
    "EVENT_JSON_URL",
]

EVENT_JSON_URL = "https://liveserver1.tractrac.com/events/{event_db}/jsonservice.php"

DEFAULT_USER_AGENT = (
    "tacksim-research/0.1 (+contact: set CONTACT in your config) "
    "python-urllib"
)


class RobotsDisallowed(RuntimeError):
    """Raised when robots.txt forbids the requested URL."""


@dataclass
class _Robots:
    parser: Optional[urllib.robotparser.RobotFileParser]
    fetched_ok: bool


class TracTracClient:
    """Rate-limited, robots-aware HTTP client.

    Parameters
    ----------
    token:
        Value for the ``apiToken`` query parameter, if you have been issued one.
    user_agent:
        Identify yourself honestly, with a contact address. Sites are far more
        willing to grant access to a crawler they can reach.
    min_interval:
        Minimum seconds between requests to the same host. Default 2 s; do not
        lower it without agreement from the operator.
    respect_robots:
        Leave this true unless you have explicit written permission.
    """

    def __init__(
        self,
        token: Optional[str] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        min_interval: float = 2.0,
        respect_robots: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self.token = token
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.respect_robots = respect_robots
        self.timeout = timeout
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, _Robots] = {}

    # -- robots ------------------------------------------------------------

    def _robots_for(self, url: str) -> _Robots:
        parts = urllib.parse.urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host in self._robots:
            return self._robots[host]
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(f"{host}/robots.txt")
        try:
            parser.read()
            entry = _Robots(parser=parser, fetched_ok=True)
        except Exception:
            # Could not read robots.txt. Treat as disallowed when respecting
            # robots — failing closed is the conservative choice.
            entry = _Robots(parser=None, fetched_ok=False)
        self._robots[host] = entry
        return entry

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        entry = self._robots_for(url)
        if not entry.fetched_ok or entry.parser is None:
            return False
        return entry.parser.can_fetch(self.user_agent, url)

    # -- fetching ----------------------------------------------------------

    def _throttle(self, url: str) -> None:
        host = urllib.parse.urlsplit(url).netloc
        last = self._last_request.get(host)
        if last is not None:
            wait = self.min_interval - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_request[host] = time.monotonic()

    def _with_token(self, url: str) -> str:
        if not self.token:
            return url
        parts = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parts.query))
        query.setdefault("apiToken", self.token)
        return urllib.parse.urlunsplit(
            parts._replace(query=urllib.parse.urlencode(query))
        )

    def get_bytes(self, url: str) -> bytes:
        """Fetch a URL, honouring robots.txt and the rate limit."""
        if not self.allowed(url):
            raise RobotsDisallowed(
                f"robots.txt disallows {url}\n"
                "This client will not fetch it. If you need this data, request "
                "API access from TracTrac — an authenticated API exists "
                "(the client bundle takes an 'apiToken'), and a documented "
                "export is more reliable than scraping."
            )
        self._throttle(url)
        request = urllib.request.Request(
            self._with_token(url), headers={"User-Agent": self.user_agent}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return response.read()

    def get_json(self, url: str) -> Any:
        return json.loads(self.get_bytes(url).decode("utf-8"))

    def download(self, url: str, dest: str, skip_existing: bool = True) -> bool:
        """Download to ``dest``. Returns True if a fetch happened."""
        import os

        if skip_existing and os.path.exists(dest) and os.path.getsize(dest) > 0:
            return False
        payload = self.get_bytes(url)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        tmp = dest + ".part"
        with open(tmp, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, dest)
        return True

    # -- higher level ------------------------------------------------------

    def event_json(self, event_db: str) -> Any:
        """Fetch an event's JSON service payload, e.g. ``event_20260723_ILCAUKOpen``."""
        return self.get_json(EVENT_JSON_URL.format(event_db=event_db))


def extract_data_uris(
    parameter_set: dict, class_ids: Optional[Iterable[str]] = None
) -> list[str]:
    """Select the track-data URIs from a race parameter set.

    Mirrors ``getDataProviderURI`` in the client bundle: when the mapping has an
    ``all`` key, the viewer uses that unless it is filtering by class, in which
    case it takes ``controls`` plus one entry per requested class. Only ``.mtb``
    and ``.json`` values are data URIs — anything else is a websocket endpoint
    for live racing and is not useful for historical work.
    """
    if not isinstance(parameter_set, dict):
        return []

    candidates: list[str] = []
    if class_ids:
        wanted = list(class_ids)
        classes = parameter_set.get("classes") or {}
        if all(c in classes for c in wanted):
            controls = parameter_set.get("controls")
            if controls:
                candidates.append(controls)
            candidates.extend(classes[c] for c in wanted)
    if not candidates:
        value = parameter_set.get("all")
        if isinstance(value, str):
            candidates.append(value)
        elif isinstance(value, list):
            candidates.extend(v for v in value if isinstance(v, str))

    return [u for u in candidates if u.endswith(".mtb") or u.endswith(".json")]
