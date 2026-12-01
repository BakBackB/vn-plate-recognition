"""quality_report.py — short text summary of what the quality gates rejected."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Optional


def count_reasons(reasons: Iterable[Optional[str]]) -> Counter:
    """Count rejection reasons; empty / None entries (accepted plates) are ignored."""
    return Counter(r for r in reasons if r)


def format_reason_stats(total: int, reasons: Mapping[str, int]) -> str:
    """'plates: total 30 | kept 21 | rejected 9' plus one line per reason."""
    rejected = sum(reasons.values())
    lines = [f"plates: total {total} | kept {total - rejected} | rejected {rejected}"]
    for reason, n in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {reason:<18s} {n}")
    return "\n".join(lines)