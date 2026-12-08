"""Replay a weak-signal contour fallback gated by recent larger-face estimates."""
import argparse
from collections import deque
import json
from pathlib import Path
from statistics import median

from probe_rgb_leads import read_rows, stats

HISTORY_LANES = ("contour_with_history", "contour_with_strong_history", "contour_with_agreeing_history")
LANES = ("baseline", "contour_without_history", *HISTORY_LANES)
HISTORY_SECONDS = 12
MAX_DEVIATION_BPM = 5
MIN_PEAK_FRACTION = .55


def replay(windows, sampling_rows):
    history = {lane: deque(maxlen=3) for lane in HISTORY_LANES}
    session = None
    rows = []
    for window, sampled in zip(windows, sampling_rows, strict=True):
        end = window["end_s"]
        if end != sampled["end"] or window["bpm"] != sampled["estimates"]["baseline"]:
            raise ValueError("Sampling report and baseline window differ")
        if window["session"] != session:
            session = window["session"]
            for recent in history.values():
                recent.clear()
        for recent in history.values():
            while recent and end-recent[0][0] > HISTORY_SECONDS:
                recent.popleft()
        baseline = window["bpm"]
        weak = window["unavailable_reason"] == "spectral_rejection"
        candidate = sampled["estimates"]["contours"] if weak else None
        centers = {
            lane: median(bpm for _, bpm in recent) if len(recent) >= 2 else None
            for lane, recent in history.items()
        }
        values = {"baseline": baseline, "contour_without_history": candidate if weak else baseline}
        accepted = {}
        for lane, center in centers.items():
            accepted[lane] = (
                candidate is not None and center is not None and abs(candidate-center) <= MAX_DEVIATION_BPM
            )
            values[lane] = candidate if accepted[lane] else baseline
        rows.append(dict(end=end, reference=sampled["reference"], estimates=values,
                         contour_candidate=candidate, recent_median=centers["contour_with_history"],
                         accepted=accepted["contour_with_history"], medians=centers, accepted_by_lane=accepted))
        if baseline is not None:
            quality = window["quality"]
            fraction = quality["face_skin_pos"].get("peak_fraction")
            history["contour_with_history"].append((end, baseline))
            if fraction is not None and fraction >= MIN_PEAK_FRACTION:
                history["contour_with_strong_history"].append((end, baseline))
                if quality["method_agreement"]["status"] == "agreement":
                    history["contour_with_agreeing_history"].append((end, baseline))
        elif window["unavailable_reason"] in (
            "missing_face_skin_samples", "original_quality_exclusions", "no_selected_support"
        ):
            for recent in history.values():
                recent.clear()
    return dict(rows=rows, scores={lane: stats(rows, lane) for lane in LANES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, type=Path, action="append", required=True,
                        metavar=("WINDOW_LOG", "SAMPLING_REPORT"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    results = {
        report.stem: replay(read_rows(log, "window"), json.loads(report.read_text())["rows"])
        for log, report in args.case
    }
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
