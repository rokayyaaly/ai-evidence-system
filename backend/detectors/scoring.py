"""Turns individual findings into one risk score and verdict.

Each finding has a suspicion between 0 and 1 and a weight between 0 and 1.
They are combined as a "noisy OR": one strong indicator is enough to raise
the score, and several weak ones add up without any single one dominating.

The thresholds are hand-set starting points, not calibrated against a
labelled dataset. Use scripts/evaluate.py on real data to tune them.
"""

from dataclasses import asdict, dataclass

LOW_MAX = 25
HIGH_MIN = 55


@dataclass
class Finding:
    id: str
    label: str
    value: str
    suspicion: float
    weight: float
    detail: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["suspicion"] = round(float(self.suspicion), 3)
        return d


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at or below lo, 1 at or above hi, linear in between."""
    if hi == lo:
        return 1.0 if x >= hi else 0.0
    return clamp01((x - lo) / (hi - lo))


def combine(findings: list[Finding]) -> dict:
    keep = 1.0
    for f in findings:
        keep *= 1.0 - clamp01(f.weight) * clamp01(f.suspicion)
    score = round(100.0 * (1.0 - keep), 1)

    if score >= HIGH_MIN:
        level, verdict = "high", "Likely manipulated"
    elif score > LOW_MAX:
        level, verdict = "medium", "Inconclusive: needs expert review"
    else:
        level, verdict = "low", "No strong signs of manipulation"

    return {
        "score": score,
        "level": level,
        "verdict": verdict,
        "findings": [f.to_dict() for f in findings],
    }
