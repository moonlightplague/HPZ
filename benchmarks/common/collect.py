"""Join host, CUDA trace and device samples and calculate particle compression metrics."""

import csv
import json
import math
import sqlite3
from statistics import median

CODECS = ("HPZ-FAST", "XnYGZip", "GPZ")
DATASETS = {"HACC": 280953867, "HM1": 531441000, "EXAALT": 2869440}
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)
REPEATS = 5


def kernel_times(path):
    """Union kernel intervals across streams between synchronized markers."""
    samples = {"encode_ns": [], "decode_ns": []}
    phase = None
    transitions = {
        "xyz_begin": (None, "encode_ns"),
        "xyz_decode": ("encode_ns", "decode_ns"),
        "xyz_end": ("decode_ns", None),
    }
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT value, start, end
            FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON StringIds.id = shortName
            ORDER BY start
        """)
        for name, start, end in rows:
            marker = name.split("(")[0]
            if marker in transitions:
                expected, next_phase = transitions[marker]
                if phase != expected:
                    raise ValueError(f"Unexpected marker {name} in {path}")
                if phase:
                    if not elapsed or last > start:
                        raise ValueError(f"Empty or overlapping phase in {path}")
                    samples[phase].append(elapsed)
                phase = next_phase
                elapsed, last = 0, end
            elif phase:
                elapsed += max(0, end - max(start, last))
                last = max(last, end)
    if phase or any(len(v) != REPEATS * len(TARGETS) for v in samples.values()):
        raise ValueError(f"Incomplete CUDA trace in {path}")
    return samples


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith('{"codec":')]
    if tuple(r["target"] for r in rows) != TARGETS:
        raise ValueError(f"Missing or unexpected targets in {path}")
    return rows


def collect(directory, datasets):
    results = []
    for dataset in datasets:
        for codec in CODECS:
            host = directory / "host" / dataset / codec
            device = directory / "device" / dataset / codec
            runs = records(host.with_suffix(".jsonl"))
            traced = records(host.with_suffix(".log"))
            gpu = records(device.with_suffix(".jsonl"))
            times = kernel_times(host.with_suffix(".sqlite"))
            for i, (h, t, d) in enumerate(zip(runs, traced, gpu)):
                if any(h[k] != t[k] for k in ("points", "codec", "target", "bytes")):
                    raise ValueError(f"Profile disagrees with {host} at {h['target']}")
                for r in (h, d):
                    if r.pop("codec") != codec or r.pop("points") != DATASETS[dataset]:
                        raise ValueError(f"Unexpected codec or point count for {dataset} {codec}")
                    r.pop("target")
                if h["ranges"] != d.pop("ranges"):
                    raise ValueError(f"Host and device ranges differ for {dataset} {codec}")
                start = i * REPEATS
                kernels = {k: v[start:start + REPEATS] for k, v in times.items()}
                results.append(dict(dataset=dataset, codec=codec, target=TARGETS[i],
                                    points=DATASETS[dataset], ranges=h.pop("ranges"),
                                    host=h, device=d, kernels=kernels))
    return results


def validate(values, count, positive=True):
    if len(values) != count or not all(math.isfinite(v) and (v > 0 if positive else v >= 0)
                                       for v in values):
        raise ValueError(f"Invalid measurement: {values}")


def summarize(r, fields):
    n, spans = r["points"], r["ranges"]
    raw = 4 * fields * n
    h, d, k = r["host"], r["device"], r["kernels"]
    if n != DATASETS[r["dataset"]] or d["range_scan_timed"] is not False:
        raise ValueError("Unexpected point count or GPU timing boundary")
    validate(spans, fields)
    row = {key: r[key] for key in ("dataset", "target", "codec", "points")}
    for key in ("bytes", "max_error", "sse"):
        if h[key] != d[key]:
            raise ValueError(f"Host and device {key} differ for {row}")
    validate([h["bytes"]], 1)
    validate(h["max_error"], fields, False)
    validate(h["sse"], fields, False)
    axes = ("x", "y", "z", "vx", "vy", "vz")[:fields]
    over = [axis for axis, error, span in zip(axes, h["max_error"], spans)
            if error > r["target"] * span]
    row["package_bytes"] = h["bytes"]
    row["compression_ratio"] = raw / h["bytes"]
    row["bits_per_point"] = 8 * h["bytes"] / n
    if fields == 6:
        # Equal field weighting avoids adding squared distances to squared speeds.
        normalized_sse = sum(e / (span * span) for e, span in zip(h["sse"], spans))
        row["psnr_db"] = 10 * math.log10(6 * n / normalized_sse)
        for group, start in (("position", 0), ("velocity", 3)):
            peak = sum(x*x for x in spans[start:start+3])
            row[group + "_psnr_db"] = 10 * math.log10(n * peak / sum(h["sse"][start:start+3]))
    else:
        row["psnr_db"] = 10 * math.log10(n * sum(x*x for x in spans) / sum(h["sse"]))
    row["axes_over_target"] = ("|" if fields == 6 else "").join(over) or "none"
    validate(d["wall_ms"], REPEATS)
    validate([d["first_ms"]], 1)
    for key, times, scale in (
        ("host_encode", h["encode_ms"], 1e6), ("host_decode", h["decode_ms"], 1e6),
        ("gpu_encode", d["event_ms"], 1e6),
        ("kernel_encode", k["encode_ns"], 1), ("kernel_decode", k["decode_ns"], 1),
    ):
        validate(times, REPEATS)
        row[key + "_GB_s"] = raw / (median(times) * scale)
    if fields == 6:
        for axis, span, error, sse in zip(axes, spans, h["max_error"], h["sse"]):
            row[axis + "_psnr_db"] = 10 * math.log10(n * span**2 / sse)
            row[axis + "_bound_fraction"] = error / (r["target"] * span)
    return row


def report(data, output):
    datasets = data["datasets"]
    samples = data["samples"]
    keys = [(ds, t, c) for ds in datasets for t in TARGETS for c in CODECS]
    index = {(r["dataset"], r["target"], r["codec"]): r for r in samples}
    if not datasets or len(index) != len(samples) or len(set(keys)) != len(keys) or set(index) != set(keys):
        raise ValueError("Expected one sample per dataset, target and codec")
    for ds in datasets:
        if len({tuple(r["ranges"]) for r in samples if r["dataset"] == ds}) != 1:
            raise ValueError(f"Input range mismatch for {ds}")
    fields = data.get("fields", 3)
    if fields not in (3, 6):
        raise ValueError("Expected three or six fields")
    rows = [summarize(index[key], fields) for key in keys]
    name = "six-field" if fields == 6 else "xyz"
    output.mkdir(parents=True, exist_ok=True)
    with (output / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    return rows
