"""Paths + session names for the manual_AL032 cohort.

Self-contained (no ``import config``) so ``code/config.py`` can import from
here without circulars.
"""
from __future__ import annotations
from pathlib import Path

# AL032 raw mtscomp recordings live under am15577's tree. CLAUDE.md normally
# forbids reading /scratch/am15577/, but the user explicitly authorized this
# narrow purpose: ingest of the .cbin/.ch/.meta triplet for AL032 only.
AL032_MANUAL_RAW_ROOT = Path("/scratch/am15577/UnitMatch/RawData_AL032")

SESSION_DATES_AL032 = [
    "2019-11-21", "2019-11-22", "2019-12-03", "2019-12-13",
    "2020-01-07", "2020-01-16", "2020-02-04", "2020-02-19",
    "2020-03-06", "2020-03-19", "2020-03-31", "2020-06-03",
]

SESSIONS_AL032_MANUAL: list[str] = [f"manual_AL032_{d}" for d in SESSION_DATES_AL032]


def is_manual_al032(session: str) -> bool:
    return session.startswith("manual_AL032_")


def manual_to_al032(session: str) -> str:
    """`manual_AL032_2019-11-21` → `AL032_2019-11-21` (the underlying session
    name used to look up SAFE_END_SAMPLE etc.)."""
    assert is_manual_al032(session), f"not a manual_AL032 session: {session}"
    return session.removeprefix("manual_")


def manual_al032_raw_dir(session: str) -> Path:
    return AL032_MANUAL_RAW_ROOT / manual_to_al032(session)
