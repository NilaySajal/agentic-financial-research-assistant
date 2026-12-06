"""A small, polite HTTP fetcher with an on-disk cache and an offline mode.

* SEC EDGAR asks for at most 10 requests/second and a descriptive User-Agent.
* Every response is cached on disk, so a second run (or a demo with OFFLINE=true)
  works without the network.
"""

from __future__ import annotations

import hashlib
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_USER_AGENT = "agentic-financial-research-assistant/0.1"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    """Raised when a URL cannot be fetched (or is not cached in offline mode)."""


class HttpFetcher:
    def __init__(
        self,
        user_agent: str = DEFAULT_USER_AGENT,
        cache_dir: Path | None = None,
        *,
        offline: bool = False,
        min_interval: float = 0.15,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.offline = offline
        self.min_interval = min_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._last_request = 0.0
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ cache
    @staticmethod
    def cache_key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]

    def cache_path(self, url: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / f"{self.cache_key(url)}.bin"

    def put(self, url: str, data: bytes) -> None:
        """Store a response in the cache (also used by tests to load fixtures)."""
        path = self.cache_path(url)
        if path is not None:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)

    def _read_cache(self, url: str, ttl: float | None) -> bytes | None:
        path = self.cache_path(url)
        if path is None or not path.exists():
            return None
        if ttl is not None and not self.offline and time.time() - path.stat().st_mtime > ttl:
            return None
        return path.read_bytes()

    # ------------------------------------------------------------------ fetch
    def get(self, url: str, *, ttl: float | None = None) -> bytes:
        """Return the response body for ``url``.

        ``ttl`` (seconds) limits how old a cached copy may be; ``None`` means the
        cached copy never expires (right for immutable filing documents).
        """
        cached = self._read_cache(url, ttl)
        if cached is not None:
            return cached
        if self.offline:
            raise FetchError(f"Offline mode: no cached response for {url}")
        data = self._download(url)
        self.put(url, data)
        return data

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def _download(self, url: str) -> bytes:
        if urllib.parse.urlsplit(url).scheme != "https":
            raise FetchError(f"Refusing non-HTTPS URL: {url}")
        # Scheme is checked above, so file:// and custom schemes can never be opened.
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent, "Accept": "*/*"})  # noqa: S310
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:  # noqa: S310 - https only (checked above)
                    return response.read()
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in RETRY_STATUSES:
                    raise FetchError(f"HTTP {exc.code} for {url}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            time.sleep(min(2**attempt, 8))
        raise FetchError(f"Failed to fetch {url}: {last_error}")