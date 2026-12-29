"""Record the HACC resident throughput matrix with a separate CLI pool run."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import median
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    particles = (args.dataset / "xx.f32").stat().st_size // 4
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["location", "streams", "fields", "mode", "entry_point", "pool_target_bytes",
                     "particles", "samples", "compressed_bytes", "compress_ms", "decompress_ms",
                     "compress_cpu_ms", "compress_GB_s", "decompress_GB_s"])
    sizes = {}
    cases = list(product(("host", "device"), (3, 6), ("fast", "high"), ("api",)))
    cases.append(("device", 6, "fast", "cli"))
    for location, fields, mode, entry in cases:
        streams = 1
        command = [str(args.binary.resolve()), str(args.dataset), str(particles), str(fields),
                   "rel", "0.001", mode, "token", str(args.device), str(args.repeats),
                   location, str(streams)]
        # Leave the default implicit to catch changes to the benchmark entry point.
        if entry == "cli":
            command.append(entry)
        run = json.loads(subprocess.check_output(command))
        samples = run["samples"]
        if (run["streams"] != streams or run["entry_point"] != entry or
                bool(run["pool_target_bytes"]) != (entry == "cli")):
            raise ValueError(f"Unexpected compression policy for {command}")
        size = sizes.setdefault((fields, mode), samples[0]["compressed_bytes"])
        if any(s["compressed_bytes"] != size for s in samples):
            raise ValueError(f"Inconsistent archive sizes for {fields} fields in {mode}")
        enc, dec, cpu = [median(s[key] for s in samples) for key in
                         ("compress_ms", "decompress_ms", "compress_cpu_ms")]
        mb = run["raw_bytes"] / 1e6
        writer.writerow([location, streams, fields, mode, entry, run["pool_target_bytes"],
                         particles, len(samples), size, enc, dec, cpu,
                         round(mb / enc, 2), round(mb / dec, 2)])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
