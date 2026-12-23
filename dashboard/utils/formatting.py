"""Formatting helpers for metrics, checksums, and UI badges."""

from __future__ import annotations

from typing import Any, Optional


def fmt_ms(val: Optional[float], decimals: int = 3) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{decimals}f} ms"


def fmt_pct(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{decimals}f}%"


def fmt_num(val: Any, suffix: str = "", decimals: int = 1) -> str:
    if val is None or val == "":
        return "N/A"
    try:
        return f"{float(val):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def short_sha(sha: Optional[str], chars: int = 12) -> str:
    if not sha:
        return "N/A"
    return f"{sha[:chars]}..."
