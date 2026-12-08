"""Offline source ablations using the original validation windows and green check."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, periodogram

from pulsetrace.agreement import method_agreement
from pulsetrace.signal import analyze, pulse_source

LEADS = ("baseline", "ASF", "CDF", "LGI", "OMIT", "regional_mean", "regional_weighted", "regional_spectrum", "prior_spectrum", "harmonic_quality", "harmonic_rank", "short_corroboration", "short_tiebreak")


def source(rgb, fs, method):
    if method == "baseline":
        return pulse_source(rgb, fs)
    if method in ("LGI", "OMIT"):
        if method == "LGI":
            axis = np.linalg.svd(rgb.T, full_matrices=False)[0][:, 0]
        else:
            axis = np.linalg.qr(rgb.T)[0][:, 0]
        return rgb[:, 1] - (rgb @ axis) * axis[1]
    mean = rgb.mean(axis=0)
    spectrum = np.fft.rfft(rgb / mean - 1, axis=0)
    if method == "ASF":
        amplitude = abs(spectrum[:, 0]) / len(rgb)
        weights = np.ones_like(amplitude)
        strong = amplitude >= .002
        weights[strong] = .0001 / amplitude[strong]
    elif method == "CDF":
        power = np.sum(abs(spectrum)**2, axis=1)
        projected = spectrum @ (np.array([-1., 2., -1.]) / np.sqrt(6))
        weights = np.divide(abs(projected)**2, power, out=np.zeros_like(power), where=power > 0)
        bpm = 60 * np.fft.rfftfreq(len(rgb), 1 / fs)
        weights *= (bpm >= 40) & (bpm <= 200)
    else:
        raise ValueError(method)
    restored = mean * (1 + np.fft.irfft(spectrum * weights[:, None], n=len(rgb), axis=0))
    return pulse_source(restored, fs)


def regional(time, regions, rgb):
    # Phase-preserving waveform fusion on identical grids. Use the original
    # channel comparison downstream. Flat regions contribute zero weight.
    from pulsetrace.signal import prepare_series
    waves, weights = [], []
    for region in regions:
        _, values, fs, _, _ = prepare_series(time, region)
        result = analyze(time, region)
        wave = pulse_source(values, fs)
        waves.append(wave / max(wave.std(), 1e-12))
        quality = result.peak_fraction
        weights.append((quality / max(1-quality, .05))**2)
    if sum(weights) == 0:
        return None
    combined = np.average(waves, axis=0, weights=weights)
    return analyze(time, rgb, _source=lambda values, fs: combined).bpm


def harmonic_estimate(current, *, rank=False):
    """Score the fundamental and its second harmonic on the same filtered trace."""
    band = (current.frequencies * 60 >= 40) & (current.frequencies * 60 <= 200)
    freq, power = current.frequencies[band], current.power[band]
    total = power.sum()
    if total < 1e-16 or current.pulse.std() < 1e-7:
        return None
    peak = np.argmax(power)
    if peak in (0, len(power)-1):
        return None

    def concentration(index):
        near = (abs(freq-freq[index]) <= .12) | (abs(freq-2*freq[index]) <= .12)
        return power[near].sum() / total

    if rank:
        # Evaluate only peaks with at least half the tallest peak's power.
        # This limits selection of a weak subharmonic supported by a strong peak.
        peaks = [i for i in find_peaks(power)[0] if power[i] >= .5*power[peak]]
        peak = max(peaks, key=concentration)
    if concentration(peak) < .55:
        return None
    bpm = current.bpm
    if bpm is not None and peak == np.argmax(power):
        return bpm
    left, center, right = np.log(np.maximum(power[peak-1:peak+2], 1e-30))
    curvature = left - 2*center + right
    offset = .5*(left-right)/curvature if curvature < -1e-12 else 0.
    return float(60*(freq[peak] + np.clip(offset, -.5, .5)*(freq[1]-freq[0])))


def short_corroboration(time, regions, candidate):
    # Same trailing support for all three regions, with no reference BPM.
    if candidate is None or not np.isfinite(regions).all():
        return False
    tail = time >= time[-1] - 4
    if time[tail][-1] - time[tail][0] < 3.85:
        return False
    # Use the full filtered tail for the short spectral check. The ordinary
    # one-second edge trim on both ends would leave fewer than three beats.
    votes = []
    for region in regions:
        try:
            pulse = analyze(time[tail], region[tail], min_seconds=3.85)
        except ValueError:
            continue
        if pulse.pulse.std() < 1e-7:
            continue
        freq, power = periodogram(pulse.pulse, fs=pulse.sample_rate, window="hann",
                                 nfft=8*len(pulse.pulse))
        band = (freq*60 >= 40) & (freq*60 <= 200)
        grid, in_band = freq[band], power[band]
        peak = in_band.argmax()
        if 0 < peak < len(grid)-1:
            votes.append(grid[peak]*60)
    return sum(abs(v-candidate) <= 5 for v in votes) >= 2


def predictions(time, rgb, regions, green, previous=None):
    current = analyze(time, rgb)
    estimates = {}
    short_support = short_corroboration(time, regions, current.bpm)
    baseline_agrees = method_agreement(green, current.bpm)["status"] != "method_disagreement"
    for lead in LEADS:
        if lead == "short_corroboration":
            estimates[lead] = current.bpm if baseline_agrees and short_support else None
            continue
        if lead == "short_tiebreak":
            estimates[lead] = current.bpm if baseline_agrees or short_support else None
            continue
        if lead == "baseline" or (lead == "prior_spectrum" and previous is None):
            candidate = current.bpm
        elif lead.startswith("harmonic"):
            candidate = harmonic_estimate(current, rank=lead == "harmonic_rank")
        elif lead == "prior_spectrum":
            prior = np.interp(current.frequencies, previous.frequencies, previous.power)
            persistent = np.sqrt(current.power * prior)
            candidate = analyze(time, rgb, _spectrum=lambda pulse, fs: (current.frequencies, persistent)).bpm
        elif lead.startswith("regional") and not np.isfinite(regions).all():
            candidate = None
        elif lead == "regional_spectrum":
            # Exploratory spatial consensus. Unit-sum power per region gives each
            # region one vote regardless of brightness or signal amplitude.
            spectra = [analyze(time, region) for region in regions]
            band = (spectra[0].frequencies * 60 >= 40) & (spectra[0].frequencies * 60 <= 200)
            totals = [s.power[band].sum() for s in spectra]
            candidate = None
            if all(total >= 1e-16 for total in totals):
                normalized = [s.power / total for s, total in zip(spectra, totals)]
                shared = np.prod(normalized, axis=0) ** (1 / len(regions))
                candidate = analyze(time, rgb, _spectrum=lambda pulse, fs: (spectra[0].frequencies, shared)).bpm
        elif lead == "regional_weighted":
            candidate = regional(time, regions, rgb)
        elif lead == "regional_mean":
            candidate = analyze(time, regions.mean(axis=0)).bpm
        else:
            candidate = analyze(time, rgb, _source=lambda values, fs: source(values, fs, lead)).bpm
        agrees = method_agreement(green, candidate)["status"] != "method_disagreement"
        estimates[lead] = candidate if agrees else None
    return estimates, current


def read_rows(path, kind):
    with path.open() as stream:
        return [row for line in stream if (row := json.loads(line))["type"] == kind]


def probe(folder):
    comparison = folder / "comparison.json"
    archive = folder / "capture" if comparison.exists() else folder
    reference = json.loads(comparison.read_text())["windows"] if comparison.exists() else None
    events = read_rows(archive / "stream.jsonl", "window")
    samples = read_rows(archive / "samples.jsonl", "sample")
    times = np.array([s["time_s"] for s in samples])
    rows = []
    history = []
    for event, ref in zip(events, reference if reference is not None else [None]*len(events), strict=True):
        quality = event["quality"]
        if ref is not None:
            assert (event["start_s"], event["end_s"]) == (ref["start_s"], ref["end_s"])
        lo, hi = quality["selected_support_start_s"], quality["selected_support_end_s"]
        indices = np.flatnonzero((times >= lo) & (times <= hi)) if lo is not None else np.array([], int)
        if ref is not None:
            assert hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest() == ref["selected_indices_sha256"]
        values = dict.fromkeys(LEADS)
        peaks = []
        if len(indices) and sum(quality["usable_regions_on_selected_support"].values()) >= 2:
            rgb = np.array([samples[i]["face_skin"]["rgb"] for i in indices], float)
            regions = np.array([[samples[i]["rgb"][name] for i in indices]
                                for name in ("forehead", "left_cheek", "right_cheek")], float)
            if np.isfinite(rgb).all():
                previous = next((result for end, result in reversed(history) if 0 < lo - end <= 2.1), None)
                values, current = predictions(times[indices], rgb, regions, quality["face_skin_green"]["bpm"], previous)
                history.append((hi, current))
                band = (current.frequencies * 60 >= 40) & (current.frequencies * 60 <= 200)
                power = current.power[band]
                maxima = find_peaks(power)[0]
                for index in sorted(maxima, key=power.__getitem__, reverse=True)[:2]:
                    peaks.append(dict(bpm=current.frequencies[band][index] * 60,
                                      relative_power=power[index] / power.max()))
                if not all(quality["usable_regions_on_selected_support"].values()):
                    for lead in LEADS:
                        if lead.startswith(("regional", "short")):
                            values[lead] = event["bpm"] if lead == "short_tiebreak" else None
        assert values["baseline"] == event["bpm"]
        reference_rate = None
        if ref is not None:
            assert values["baseline"] == ref["outcomes"]["current_face_pos"]["bpm"]
            if ref["nominal_reference"]["bpm"] is not None:
                reference_rate = (ref["actual_reference"] or {}).get("bpm")
        rows.append(dict(end=event["end_s"], reference=reference_rate, estimates=values, face_pos_peaks=peaks))
    return rows


def stats(rows, lead):
    returned = [r for r in rows if r["estimates"][lead] is not None]
    scored = [r for r in returned if r["reference"] is not None]
    common = [r for r in scored if r["estimates"]["baseline"] is not None]
    def errors(records, method):
        return [abs(r["estimates"][method] - r["reference"]) for r in records]
    diff = errors(scored, lead)
    return dict(returned=len(returned), scored=len(scored), mean=np.mean(diff) if diff else None,
                worst=max(diff, default=None), common=len(common),
                common_mean=np.mean(errors(common, lead)) if common else None,
                common_baseline=np.mean(errors(common, "baseline")) if common else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = {}
    for folder in args.folders:
        rows = probe(folder)
        scores = {lead: stats(rows, lead) for lead in LEADS}
        results[folder.name] = dict(rows=rows, scores=scores)
        print(folder.name, json.dumps(scores), flush=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
