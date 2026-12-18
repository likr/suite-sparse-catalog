"""Fetch, cache, parse, and filter SuiteSparse Matrix Collection metadata."""

from __future__ import annotations

import csv
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SSSTATS_URL = "https://sparse.tamu.edu/files/ssstats.csv"
USER_AGENT = "Mozilla/5.0"

PILOT_IDS: tuple[str, ...] = (
    "Norris/heart1",
    "HB/bcsstk30",
    "Bourchtein/atmosmodd",
    "SNAP/roadNet-CA",
    "SNAP/wiki-Talk",
)


@dataclass(frozen=True)
class MatrixEntry:
    """Metadata row from SuiteSparse ssstats.csv."""

    group: str
    name: str
    nrows: int
    ncols: int
    nnz: int
    is_real: int
    is_binary: int
    is_2d3d: int
    is_spd: int
    pattern_symmetry: float
    numeric_symmetry: float
    kind: str
    pattern_entries: int

    @property
    def id(self) -> str:
        return f"{self.group}/{self.name}"

    @property
    def slug(self) -> str:
        return f"{self.group}__{self.name}"

    @property
    def tar_url(self) -> str:
        return f"https://sparse.tamu.edu/MM/{self.group}/{self.name}.tar.gz"

    @property
    def page_url(self) -> str:
        return f"https://sparse.tamu.edu/{self.group}/{self.name}"


def _download_ssstats(cache_path: Path, timeout_s: float = 60.0) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    last_exc: Exception | None = None
    try:
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    SSSTATS_URL,
                    headers={"User-Agent": USER_AGENT},
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    with open(tmp_path, "wb") as fp:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            fp.write(chunk)
                        fp.flush()
                        os.fsync(fp.fileno())
                os.replace(tmp_path, cache_path)
                return
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                if attempt < 2:
                    time.sleep(1.5 * (2**attempt))
        assert last_exc is not None
        raise last_exc
    finally:
        tmp_path.unlink(missing_ok=True)


def load_ssstats(cache_path: Path, refresh: bool = False) -> list[MatrixEntry]:
    """
    Load and filter square matrices with 1,000,000 <= nnz <= 10,000,000 from ssstats.csv.
    Downloads atomically to `cache_path` if missing or `refresh=True`.
    """
    path = Path(cache_path)
    if refresh or not path.exists():
        _download_ssstats(path)

    entries: list[MatrixEntry] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fp:
        reader = csv.reader(fp)
        # Line 0: total matrix count; Line 1: index generation timestamp.
        next(reader, None)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            if len(row) < 13:
                raise ValueError(f"Expected 13 columns in ssstats.csv, got {len(row)}: {row!r}")
            nrows = int(row[2])
            ncols = int(row[3])
            nnz = int(row[4])
            if nrows != ncols or not (1_000_000 <= nnz <= 10_000_000):
                continue
            entries.append(
                MatrixEntry(
                    group=row[0].strip(),
                    name=row[1].strip(),
                    nrows=nrows,
                    ncols=ncols,
                    nnz=nnz,
                    is_real=int(row[5]),
                    is_binary=int(row[6]),
                    is_2d3d=int(row[7]),
                    is_spd=int(row[8]),
                    pattern_symmetry=float(row[9]),
                    numeric_symmetry=float(row[10]),
                    kind=row[11].strip(),
                    pattern_entries=int(row[12]),
                )
            )

    entries.sort(key=lambda e: (e.group.lower(), e.name.lower(), e.group, e.name))
    return entries
