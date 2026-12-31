#!/usr/bin/env python3
"""Export a native HyperMillennium cfg/dat snapshot as HPZ float32 fields."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile

import numpy as np

FIELDS = ("xx", "yy", "zz")


def read_snapshot(config):
    stem = config.name.removeprefix("cfg_").rsplit(".", 1)[0]
    partitions = {}
    metadata = None
    for path in config.parent.glob(f"cfg_{stem}.*"):
        values = path.read_text().split()
        if len(values) != 43:
            raise ValueError(f"Expected 43 native configuration values in {path}")
        rank, ranks, total = map(int, values[:3])
        particle_mass, box_kpc_h, redshift = (float(values[i]) for i in (3, 4, 8))
        count = int(values[9])
        current = (ranks, total, particle_mass, box_kpc_h, redshift)
        if metadata is None:
            metadata = current
        if current != metadata or not 0 <= rank < ranks or rank in partitions or count < 0:
            raise ValueError(f"Inconsistent partition metadata in {path}")
        data = path.with_name(path.name.replace("cfg_", "dat_", 1))
        # Three int32 positions, three float32 velocities, and one uint64 ID per row.
        if (data.stat().st_size if data.exists() else 0) != count * 32:
            raise ValueError(f"Native data size does not match particle count in {path}")
        partitions[rank] = (data, count)
    if metadata is None:
        raise ValueError(f"No native configurations matched {config}")
    ranks, total, particle_mass, box_kpc_h, redshift = metadata
    if len(partitions) != ranks or sum(count for _, count in partitions.values()) != total or total <= 0:
        raise ValueError("Native snapshot is incomplete")
    if not all(math.isfinite(value) and value > 0 for value in (box_kpc_h, particle_mass)) or not math.isfinite(redshift):
        raise ValueError("Invalid native box size, particle mass or redshift")
    return stem, [partitions[rank] for rank in sorted(partitions)], {
        "particles": total, "box_mpc_h": box_kpc_h / 1000, "redshift": redshift,
        "particle_mass_msun_h": particle_mass * 1e10,
    }


def export_fields(partitions, output, metadata):
    fields = metadata["fields"]
    box_int = metadata["box_int"]
    scale = metadata["box_mpc_h"] / box_int
    max_rounding = [0.0, 0.0, 0.0]
    with ExitStack() as stack:
        streams = [stack.enter_context((output / f"{field}.f32").open("wb")) for field in fields]
        for path, count in partitions:
            if not count:
                continue
            for axis, stream in enumerate(streams):
                dtype = "<i4" if axis < 3 else "<f4"
                values = np.memmap(path, mode="r", dtype=dtype, offset=axis * count * 4, shape=(count,))
                for offset in range(0, count, 1 << 20):
                    block = values[offset:offset + (1 << 20)]
                    if axis < 3:
                        if int(block.min()) < 0 or int(block.max()) >= box_int:
                            raise ValueError(f"Native positions are outside --box-int in {path}")
                        converted = np.multiply(block, scale, dtype=np.float64)
                        block = converted.astype("<f4")
                        max_rounding[axis] = max(max_rounding[axis], float(np.max(np.abs(converted - block))))
                    if not np.all(np.isfinite(block)):
                        raise ValueError(f"Non-finite {fields[axis]} values in {path}")
                    block.tofile(stream)
    return max_rounding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="any cfg_<snapshot>.<rank> from the full snapshot")
    parser.add_argument("output", type=Path, help="new directory for raw HPZ fields")
    parser.add_argument("--box-int", type=int, required=True, help="periodic box length in native integer units")
    parser.add_argument("--velocities", action="store_true", help="also export native vx, vy, vz")
    args = parser.parse_args()
    if not args.config.is_file() or not args.config.name.startswith("cfg_") or "." not in args.config.name:
        parser.error("Pass a native cfg_<snapshot>.<rank> file")
    if not 0 < args.box_int <= 2**31:
        parser.error("--box-int must be between 1 and 2147483648")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}")
    stem, partitions, metadata = read_snapshot(args.config)
    metadata.update(snapshot=stem, nonempty_partitions=sum(count > 0 for _, count in partitions),
                    box_int=args.box_int)
    metadata["fields"] = FIELDS + (("vx", "vy", "vz") if args.velocities else ())
    with tempfile.TemporaryDirectory(prefix="hpz-hm-", dir=args.output.parent) as directory:
        staging = Path(directory) / "fields"
        staging.mkdir()
        metadata["position_export_max_rounding_mpc_h"] = export_fields(partitions, staging, metadata)
        (staging / "snapshot.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        staging.rename(args.output)


if __name__ == "__main__":
    main()
