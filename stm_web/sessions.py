"""Session and cache management for cube data.

Caches parsed cube data keyed by SHA-256 hash of the uploaded file.
Entries expire after a configurable TTL.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from stm_sim.io import CubeData, read_cube

DEFAULT_TTL = 7200  # 2 hours


@dataclass
class _CacheEntry:
    cube: CubeData
    cube_path: Path
    created: float = field(default_factory=time.time)


class SessionCache:
    """Thread-safe in-memory cache for parsed cube files.

    Each entry is keyed by the SHA-256 of the raw file content.
    A background cleanup removes entries older than *ttl* seconds.
    """

    def __init__(self, ttl: int = DEFAULT_TTL) -> None:
        self._cache: dict[str, _CacheEntry] = {}
        self._lock = threading.Lock()
        self._ttl = ttl
        self._tmpdir = Path(tempfile.mkdtemp(prefix="stm_sessions_"))

    # -- public API --

    def file_hash(self, data: bytes) -> str:
        """Return hex SHA-256 of raw file bytes."""
        return hashlib.sha256(data).hexdigest()

    def get(self, key: str) -> CubeData | None:
        """Retrieve a cached CubeData, or *None* if not cached / expired."""
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            if time.time() - entry.created > self._ttl:
                self._evict(key)
                return None
            return entry.cube

    def store_cube(self, key: str, raw: bytes, filename: str) -> CubeData:
        """Write *raw* bytes to a temp file, parse, and cache.

        If the key already exists and is not expired, returns the cached
        version without re-parsing.
        """
        cached = self.get(key)
        if cached is not None:
            return cached

        cube_path = self._tmpdir / f"{key[:16]}_{filename}"
        cube_path.write_bytes(raw)
        cube = read_cube(cube_path)

        with self._lock:
            self._cache[key] = _CacheEntry(cube=cube, cube_path=cube_path)

        return cube

    def cleanup_expired(self) -> int:
        """Remove all expired entries. Returns count of removed entries."""
        now = time.time()
        removed = 0
        with self._lock:
            expired = [
                k for k, v in self._cache.items()
                if now - v.created > self._ttl
            ]
            for k in expired:
                self._evict(k)
                removed += 1
        return removed

    def clear(self) -> None:
        """Remove all entries and temp files."""
        with self._lock:
            for k in list(self._cache):
                self._evict(k)
        if self._tmpdir.exists():
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def evict(self, key: str) -> None:
        """Remove a single entry by key."""
        with self._lock:
            self._evict(key)

    # -- internal --

    def _evict(self, key: str) -> None:
        entry = self._cache.pop(key, None)
        if entry and entry.cube_path.exists():
            entry.cube_path.unlink(missing_ok=True)
