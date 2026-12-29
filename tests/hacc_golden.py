"""Check v2 HACC prefixes against the original v1 chunk and stream hashes."""

import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile


# (particles, mode, bound, v1 chunk SHA-256, streams + run totals SHA-256)
POSITION_GOLDEN = (
    (1_000_000, "abs", "0.25",
     "aee2ba09767bfb7177149510edaf60c853c924c0e39f90d79f1f9bb10d0e99fd",
     "b18a2b82212b49bdbc512fd3b536b808a3b83a5a1889b51deed3e445bb368ed1"),
    (1_000_000, "abs", "0.025",
     "810b45f9e3ee5d78b6d8f1aed3915b916b99b530096c2483c5610c35702778ed",
     "9d4c15bf2395f86e86be3624b118067a402fc9539246fa7f1f8cffd11e58153e"),
    (1_000_000, "rel", "0.01",
     "4fa910beff27528e4a304cc9330077d1a2ea41f8a0673c97963275494980dc9f",
     "39d15cdacf23e45424b5fd97a8f1d27bdf4472eccccbce78a70b701f3854938c"),
    (1_000_000, "rel", "0.001",
     "3a9f05d5620a035523eb8bb57e92ce6e9240cd0fe6a1c24d72602946e858d068",
     "8baed37d0c213626bcb3765c3443062f2ecb62bf6528f7f4a2789f6243449a6d"),
    (1_000_000, "rel", "0.0001",
     "da3667fdeaebebf048d41c865e9a3a0c1d610a71608fcf2b9cc49fd5e6042c96",
     "7dd822a380959c47108ae0c39b788c7997fd13b768011f9b326859c5361d18b6"),
    (4_000_000, "abs", "0.25",
     "2a5a592bd45aeed242f17b86971c79ded2f395de1164b36eb67bd22eb616277b",
     "c735a11ff442b81c21dbb3a5688d4acb17691bf4fcd0b3362a7ddc7e06f66f44"),
    (4_000_000, "abs", "0.025",
     "f257e880bb5c5ef4d2aac1186d22d31b9be7a2e7dce130ad8b7f2f4f419d7731",
     "5b23735b739860357f471c07079d5a452f37ecebb11a07f62c9d045669f4b60d"),
    (4_000_000, "rel", "0.01",
     "e1163cf7345a24164b69cfce7600c5abf66001cccca86df1a09bc87c44897914",
     "261f7b309ffcde337880f88ee31e054a90274a8cf587cf4c05c5529f9090c695"),
    (4_000_000, "rel", "0.001",
     "771b921253f86195460dbe0948b1fe5691bd7245388bbf2d90833dcf104092e1",
     "212c4ae9daeab3c4c6748f34411dca3b60e0ec48e04985b7b34ca4557885a3af"),
    (4_000_000, "rel", "0.0001",
     "0a31dce0757af7fad1fec01c69914d7b74e978ebc47a947a3ff5f9908d542a1a",
     "b84493d000645ebcf7bf04ba774133e36f9cf4c03e50750a2bd545515953e99d"),
)

SIX_FIELD_GOLDEN = (
    (1_000_000, "rel", "0.01",
     "997f4bb49a35e1dddc260f5e78310633fa88beb21e24e981107d5f32b98620d5",
     "a7c40ca9d1182df86eb9851133c175c7ab0282b8c833e916fc116bc4a9361d43"),
    (1_000_000, "rel", "0.001",
     "0419531c2be66a9040af72436409ac4fde68d6e9eac5415846b6cba11ae7d902",
     "475fc17d845b86479af402b8077a9f02bf69a2070da73c12d4368f9946dc5b61"),
    (1_000_000, "rel", "0.0001",
     "11ba8a356299084e5565b35785a67d5f1565124d4b003f649eacf1cd862d5828",
     "5434c6ab528e41f2bb66b3053520d2b0b807ca8a576eca922ce94a75b5023b84"),
    (4_000_000, "rel", "0.01",
     "d852fded042283f05545ba25178ab6ba385377a838ee02fb50abbfcd8660b377",
     "fa89441f21e30c5ed919e13ca5158e95740abd6ec1fd162b108d366c441e62cf"),
    (4_000_000, "rel", "0.001",
     "32878e66bf06a3236d20a6376bcc887727e9de1187e81b4248b5bfc60ad3bcbc",
     "f9814e540dec02160a33b71efda9433c32be27cfc8dc1c9ccf21051d1dc2ff08"),
    (4_000_000, "rel", "0.0001",
     "dcd30c56ea1009be7ad339286f31d9572f67b637ba02389a5f80b3bae88deb43",
     "ba7042de068d589cfd7c2fc5692eaa1a896191c5a8c9716397576c0fa734296c"),
)


def write_prefix(source, prefix, count, fields):
    prefix.mkdir()
    for name in fields:
        path = source / f"{name}.f32"
        with path.open("rb") as stream:
            data = stream.read(count * 4)
        if len(data) != count * 4:
            raise ValueError(f"{path} has fewer than {count} particles")
        (prefix / path.name).write_bytes(data)


def check_golden(binary, source, device, six_fields):
    cases = [(True, POSITION_GOLDEN)]
    fields = ("xx", "yy", "zz")
    if six_fields:
        cases.append((False, SIX_FIELD_GOLDEN))
        fields += ("vx", "vy", "vz")

    with tempfile.TemporaryDirectory(prefix="hpz-hacc-") as directory:
        work = Path(directory)
        for count in sorted({case[0] for _, suite in cases for case in suite}):
            write_prefix(source, work / str(count), count, fields)

        output = work / "particles.hpz"
        for positions_only, suite in cases:
            options = ["--pos-only"] if positions_only else []
            channels = 3 if positions_only else 6
            for count, mode, bound, expected_chunk, expected_streams in suite:
                subprocess.run([
                    str(binary), "-x", "-i", str(work / str(count)), "-o", str(output),
                    *options, "--high", "--entropy", "golomb", "-m", mode, "-e", bound,
                    "--device", str(device),
                ], check=True, stdout=subprocess.DEVNULL)
                encoded = output.read_bytes()
                total, chunks = struct.unpack_from("<QI", encoded, 8)
                offset, size, rows = struct.unpack_from("<QQI", encoded, 64)
                if struct.unpack_from("<H", encoded, 4)[0] != 2 or offset != 84:
                    raise ValueError("Expected a one-chunk HPZ v2 directory")
                if (total, chunks, rows, offset + size) != (count, 1, count, len(encoded)):
                    raise ValueError("Unexpected HACC prefix directory")
                chunk = encoded[offset:]
                chunk_hash = hashlib.sha256(chunk).hexdigest()
                # Sliced K streams add four code-byte lengths to the stream table.
                extra = 16 if chunk[19] & 1 else 0
                streams = chunk[128 + chunk[124] * 22 + extra:]
                streams_hash = hashlib.sha256(streams).hexdigest()
                case = f"{count:,} particles, {channels} fields, {mode} {bound}"
                if chunk_hash != expected_chunk or streams_hash != expected_streams:
                    raise ValueError(f"Golden mismatch for {case}: {chunk_hash}, {streams_hash}")
                print(f"Passed {case}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hpz", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--six-fields", action="store_true", help="also check the six-field prefixes")
    args = parser.parse_args()
    check_golden(args.hpz.resolve(), args.dataset, args.device, args.six_fields)
