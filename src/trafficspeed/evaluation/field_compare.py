"""Compare speed estimates with an independent reference from a field-test log.

Usage:
    python -m trafficspeed.evaluation.field_compare docs/field-test-log.csv --results results/

Log CSV columns (see docs/field-test-log-template.csv):
    pass_id, clip, direction, target_kmh, ref_method, ref_kmh, ref_sigma_kmh, status, note
results/<pass_id>.jsonl holds the stdout of ``trafficspeed --video <clip> ...`` for that pass.

Every logged pass is reported, including passes with no reference, no estimate,
several estimates or a direction mismatch, so the summary is not computed only
over the clips that happened to work. When the results were produced with
``--baseline``, the naive frame-count estimates are compared with the same
reference, so both methods are scored on exactly the same passes.
Pure standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PassResult:
    pass_id: str
    direction: str
    target_kmh: str
    ref_kmh: float | None
    ai_kmh: float | None
    ai_sigma_kmh: float | None
    outcome: str  # COMPARED, NO_REFERENCE, NO_ESTIMATE, MULTIPLE_ESTIMATES, DIRECTION_MISMATCH, EXCLUDED
    baseline_1frame_kmh: float | None = None
    baseline_mean_kmh: float | None = None

    def _diff(self, value: float | None) -> float | None:
        if self.outcome != "COMPARED" or value is None:
            return None
        return value - self.ref_kmh

    @property
    def diff_kmh(self) -> float | None:
        return self._diff(self.ai_kmh)

    @property
    def baseline_1frame_diff_kmh(self) -> float | None:
        return self._diff(self.baseline_1frame_kmh)

    @property
    def baseline_mean_diff_kmh(self) -> float | None:
        return self._diff(self.baseline_mean_kmh)


def _float(value: str | None) -> float | None:
    try:
        v = float(value) if value not in (None, "") else None
    except ValueError:
        return None
    return v if v is not None and math.isfinite(v) else None


def load_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if "status" in record:
            events.append(record)
    return events


def evaluate_pass(row: dict, events: list[dict]) -> PassResult:
    direction = (row.get("direction") or "").strip()
    ref = _float(row.get("ref_kmh"))
    measured = [e for e in events if e.get("status") == "OK"]
    base = dict(pass_id=row["pass_id"], direction=direction, target_kmh=(row.get("target_kmh") or "").strip())
    if (row.get("status") or "").strip().lower() in ("excluded", "repeat", "invalid"):
        return PassResult(ref_kmh=ref, ai_kmh=None, ai_sigma_kmh=None, outcome="EXCLUDED", **base)
    if len(measured) > 1:
        return PassResult(ref_kmh=ref, ai_kmh=None, ai_sigma_kmh=None, outcome="MULTIPLE_ESTIMATES", **base)
    ai = measured[0] if measured else None
    ai_kmh = ai.get("speed_kmh") if ai else None
    ai_sigma = ai.get("sigma_kmh") if ai else None
    if ai is None:
        outcome = "NO_ESTIMATE"
    elif ref is None:
        outcome = "NO_REFERENCE"
    elif direction and ai.get("direction") and ai["direction"] != direction:
        outcome = "DIRECTION_MISMATCH"
    else:
        outcome = "COMPARED"
    return PassResult(
        ref_kmh=ref,
        ai_kmh=ai_kmh,
        ai_sigma_kmh=ai_sigma,
        outcome=outcome,
        baseline_1frame_kmh=_float(str(ai.get("baseline_1frame_kmh", ""))) if ai else None,
        baseline_mean_kmh=_float(str(ai.get("baseline_mean_kmh", ""))) if ai else None,
        **base,
    )


def _baseline_summary(items: list[PassResult]) -> dict:
    """Mean absolute error of the naive baseline, on the passes it covers, next to the two-gate error there."""
    out = {}
    for name in ("baseline_1frame", "baseline_mean"):
        pairs = [
            (getattr(r, f"{name}_diff_kmh"), r.diff_kmh)
            for r in items
            if getattr(r, f"{name}_diff_kmh") is not None and r.diff_kmh is not None
        ]
        if pairs:
            out[f"{name}_compared"] = len(pairs)
            out[f"{name}_mean_abs_diff_kmh"] = round(statistics.fmean(abs(b) for b, _ in pairs), 2)
            out[f"{name}_two_gate_mean_abs_diff_kmh"] = round(statistics.fmean(abs(a) for _, a in pairs), 2)
    return out


def summarize(results: list[PassResult]) -> list[dict]:
    groups: dict[tuple[str, str], list[PassResult]] = defaultdict(list)
    for r in results:
        groups[(r.direction, r.target_kmh)].append(r)
        groups[("ALL", "ALL")].append(r)
    rows = []
    for (direction, target), items in sorted(groups.items(), key=lambda kv: (kv[0][0] == "ALL", kv[0])):
        diffs = [r.diff_kmh for r in items if r.diff_kmh is not None]
        rel = [r.diff_kmh / r.ref_kmh * 100 for r in items if r.diff_kmh is not None and r.ref_kmh]
        counts = defaultdict(int)
        for r in items:
            counts[r.outcome] += 1
        rows.append(
            {
                "direction": direction,
                "target_kmh": target,
                "passes": len(items),
                "compared": len(diffs),
                "no_estimate": counts["NO_ESTIMATE"],
                "no_reference": counts["NO_REFERENCE"],
                "other_failures": counts["MULTIPLE_ESTIMATES"] + counts["DIRECTION_MISMATCH"],
                "excluded": counts["EXCLUDED"],
                "mean_diff_kmh": round(statistics.fmean(diffs), 2) if diffs else None,
                "sd_diff_kmh": round(statistics.stdev(diffs), 2) if len(diffs) > 1 else None,
                "mean_abs_diff_kmh": round(statistics.fmean(abs(d) for d in diffs), 2) if diffs else None,
                "max_abs_diff_kmh": round(max(abs(d) for d in diffs), 2) if diffs else None,
                "mean_diff_pct": round(statistics.fmean(rel), 2) if rel else None,
                **_baseline_summary(items),
            }
        )
    return rows


def run(log_path: Path, results_dir: Path) -> tuple[list[PassResult], list[dict]]:
    with log_path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("pass_id") or "").strip()]
    results = [evaluate_pass(r, load_events(results_dir / f"{r['pass_id'].strip()}.jsonl")) for r in rows]
    return results, summarize(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trafficspeed-field-compare", description=__doc__.split("\n\n")[0])
    parser.add_argument("log", type=Path, help="field-test log CSV")
    parser.add_argument("--results", type=Path, required=True, help="directory of <pass_id>.jsonl files")
    args = parser.parse_args(argv)
    results, summary = run(args.log, args.results)
    writer = csv.writer(sys.stdout)
    writer.writerow(["pass_id", "direction", "target_kmh", "ref_kmh", "ai_kmh", "ai_sigma_kmh", "diff_kmh", "outcome",
                     "baseline_1frame_kmh", "baseline_mean_kmh"])
    for r in results:
        diff = r.diff_kmh
        writer.writerow([r.pass_id, r.direction, r.target_kmh, r.ref_kmh, r.ai_kmh, r.ai_sigma_kmh,
                         None if diff is None else round(diff, 2), r.outcome,
                         r.baseline_1frame_kmh, r.baseline_mean_kmh])
    print()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
