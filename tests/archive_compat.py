"""Compare v2 chunks to a v1 build and verify both archives against HACC."""

import argparse
from itertools import product
from pathlib import Path
import struct
import subprocess
import tempfile

from hacc_golden import write_prefix


def records(path, version):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 16)[0]
    if struct.unpack_from("<H", data, 4)[0] != version or count != 4:
        raise ValueError(f"Unexpected version or chunk count in {path}")
    stride = 24 if version == 1 else 20
    cursor = 64 + count * stride
    blocks = []
    for index in range(count):
        start, size, rows = struct.unpack_from("<QQI", data, 64 + index * stride)
        if start != cursor or start + size > len(data):
            raise ValueError(f"Bad directory entry {index} in {path}")
        cursor += size
        blocks.append((rows, data[start:cursor]))
    if cursor != len(data):
        raise ValueError(f"Trailing bytes in {path}")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hpz-compat-") as directory:
        work = Path(directory)
        source = work / "input"
        write_prefix(args.dataset, source, 4_000_000, ("xx", "yy", "zz", "vx", "vy", "vz"))
        for mode, entropy, fields in product(("fast", "high"), ("token", "golomb"), (6, 3)):
            blocks = []
            for version, binary in enumerate((args.legacy, args.current), 1):
                path = work / f"v{version}.hpz"
                options = ["--pos-only"] if fields == 3 else []
                subprocess.run([binary.resolve(), "-x", "-i", source, "-o", path, "--" + mode,
                                "--entropy", entropy, "--chunk", "1048576", "-m", "rel", "-e", "0.001",
                                *options], check=True, stdout=subprocess.DEVNULL)
                blocks.append(records(path, version))
                subprocess.run([args.current.resolve(), "-d", "-i", path, "-o", work / "output",
                                "-v", source], check=True, stdout=subprocess.DEVNULL)
            if blocks[0] != blocks[1]:
                raise ValueError(f"Chunk mismatch for {mode} {entropy} {fields}")
            print(f"Passed {mode} {entropy} {fields} fields", flush=True)


if __name__ == "__main__":
    main()
