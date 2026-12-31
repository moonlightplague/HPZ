"""CPU-only checks for the benchmark report and native column export."""

from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from common.collect import DATASETS, summarize
from common.hypermillennium import export_fields


class ReportTest(unittest.TestCase):
    def setUp(self):
        n = DATASETS["EXAALT"]
        spans = [1, 2, 4, 10, 20, 40]
        errors = [s * 1e-3 for s in spans]
        measurements = dict(bytes=6*n, max_error=errors, sse=[n * e**2 for e in errors])
        ms = [1, 4, 2, 3, 100]
        ns = [v * 1_000_000 for v in ms]
        self.sample = dict(
            dataset="EXAALT", target=1e-3, points=n, codec="GPZ", ranges=spans,
            host=dict(**measurements, encode_ms=ms, decode_ms=ms),
            device=dict(**deepcopy(measurements), event_ms=ms, wall_ms=ms, first_ms=50, range_scan_timed=False),
            kernels=dict(encode_ns=ns, decode_ns=ns),
        )

    def test_six_field_accounting(self):
        row = summarize(self.sample, 6)
        self.assertEqual(row["compression_ratio"], 4)
        self.assertEqual(row["bits_per_point"], 48)
        self.assertEqual(row["axes_over_target"], "none")
        for key, value in row.items():
            if key.endswith("_GB_s"):
                self.assertAlmostEqual(value, 24 * self.sample["points"] / 3e6)
            if key.endswith("psnr_db"):
                self.assertAlmostEqual(value, 60)

    def test_normalization_and_strict_bound(self):
        for path in ("host", "device"):
            self.sample[path]["max_error"][4] *= 2
            self.sample[path]["sse"][4] *= 4
        row = summarize(self.sample, 6)
        self.assertEqual(row["axes_over_target"], "vy")
        self.assertAlmostEqual(row["psnr_db"], 60 - 10 * math.log10(9 / 6))
        self.assertAlmostEqual(row["vy_bound_fraction"], 2)

    def test_reject_inconsistent_device_archive(self):
        self.sample["device"]["bytes"] += 1
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            summarize(self.sample, 6)

    def test_rank_order_and_velocity_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            meta = dict(box_int=8, box_mpc_h=4, fields=("xx", "yy", "zz", "vx", "vy", "vz"))
            parts = []
            for rank in (0, 1):
                source = path / str(rank)
                with source.open("wb") as handle:
                    (np.arange(6, dtype="<i4") + rank).tofile(handle)
                    (np.arange(6, dtype="<f4") - 10*rank).tofile(handle)
                    np.zeros(2, dtype="<u8").tofile(handle)
                parts.append((source, 2))
            export_fields(parts, path, meta)
            np.testing.assert_array_equal(np.fromfile(path / "yy.f32", "<f4"), [1, 1.5, 1.5, 2])
            np.testing.assert_array_equal(np.fromfile(path / "vz.f32", "<f4"), [4, 5, -6, -5])


if __name__ == "__main__":
    unittest.main()
