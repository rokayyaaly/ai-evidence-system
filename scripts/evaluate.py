"""Measure how well the detectors separate genuine from manipulated files.

Usage (from the repository root):
    python scripts/evaluate.py path/to/dataset [--details]

The dataset folder needs two subfolders:
    authentic/   files known to be genuine
    tampered/    files known to be manipulated

It prints every file's score, then accuracy, false-alarm rate and miss rate
at the current thresholds and at the threshold that would work best on this
data. Use a real labelled set (e.g. CASIA v2, Columbia, or your own cases)
before trusting any threshold.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.analyzer import analyze_bytes  # noqa: E402
from backend.detectors.scoring import HIGH_MIN  # noqa: E402


def score_folder(folder: Path, details: bool) -> list[float]:
    scores = []
    for path in sorted(p for p in folder.iterdir() if p.is_file()):
        try:
            result = analyze_bytes(path.read_bytes())
        except ValueError as e:
            print(f"  skip {path.name}: {e}")
            continue
        scores.append(result["score"])
        print(f"  {result['score']:5.1f}  {result['level']:6}  {path.name}")
        if details:
            for f in result["findings"]:
                if f["weight"]:
                    print(f"           {f['id']:16} {f['suspicion']:.2f}  {f['value']}")
    return scores


def rates(auth: list[float], tamp: list[float], threshold: float) -> tuple[float, float, float]:
    false_alarms = sum(s >= threshold for s in auth) / max(len(auth), 1)
    misses = sum(s < threshold for s in tamp) / max(len(tamp), 1)
    correct = sum(s < threshold for s in auth) + sum(s >= threshold for s in tamp)
    return correct / max(len(auth) + len(tamp), 1), false_alarms, misses


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--details", action="store_true", help="print each finding")
    args = ap.parse_args()

    print("authentic/")
    auth = score_folder(args.dataset / "authentic", args.details)
    print("tampered/")
    tamp = score_folder(args.dataset / "tampered", args.details)

    acc, fa, miss = rates(auth, tamp, HIGH_MIN)
    print(f"\nAt the current threshold ({HIGH_MIN}): accuracy {acc:.0%}, "
          f"false alarms {fa:.0%}, misses {miss:.0%}")

    best = max(range(0, 101), key=lambda t: rates(auth, tamp, t)[0])
    acc, fa, miss = rates(auth, tamp, best)
    print(f"Best threshold on this data ({best}): accuracy {acc:.0%}, "
          f"false alarms {fa:.0%}, misses {miss:.0%}")


if __name__ == "__main__":
    main()
