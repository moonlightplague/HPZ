#!/usr/bin/env python3
"""Compare CIC matter power spectra and optionally halo mass functions."""

import argparse
import json
from pathlib import Path

import numpy as np


def particle_files(path):
    axes = [np.memmap(path / f"{axis}.f32", dtype="<f4", mode="r") for axis in ("xx", "yy", "zz")]
    if not all(len(axis) == len(axes[0]) for axis in axes):
        raise ValueError(f"Position files have different particle counts in {path}")
    return axes


def density(axes, mesh, origin, box, batch):
    grid = np.zeros(mesh, dtype=np.float64)
    flat = grid.ravel()
    scale = np.asarray(mesh) / box
    n = len(axes[0])
    for offset in range(0, n, batch):
        head, low, fraction = [], [], []
        for axis in range(3):
            coordinate = np.remainder(axes[axis][offset:offset + batch] - origin[axis], box[axis]) * scale[axis]
            index = np.floor(coordinate).astype(np.int64)
            fraction.append(coordinate - index)
            low.append(index % mesh[axis])
            head.append((index + 1) % mesh[axis])
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    switches = (dx, dy, dz)
                    idx = [(head[a] if switch else low[a]) for a, switch in enumerate(switches)]
                    weights = [fraction[a] if switch else 1 - fraction[a] for a, switch in enumerate(switches)]
                    address = (idx[0] * mesh[1] + idx[1]) * mesh[2] + idx[2]
                    np.add.at(flat, address, weights[0] * weights[1] * weights[2])
    if not np.isclose(grid.sum(), n, rtol=1e-12):
        raise ValueError("CIC mass conservation failed")
    return grid * (grid.size / n) - 1


def power(density_grid, box, bins):
    mesh = density_grid.shape
    volume = np.prod(box)
    spacing = box / np.asarray(mesh)
    transformed = np.fft.rfftn(density_grid)
    power_grid = np.abs(transformed) ** 2 * volume / density_grid.size ** 2
    waves = [
        2 * np.pi * np.fft.fftfreq(mesh[0], spacing[0]),
        2 * np.pi * np.fft.fftfreq(mesh[1], spacing[1]),
        2 * np.pi * np.fft.rfftfreq(mesh[2], spacing[2]),
    ]
    k = np.sqrt(waves[0][:, None, None] ** 2 +
                waves[1][None, :, None] ** 2 +
                waves[2][None, None, :] ** 2)
    nyquist = np.min(np.pi / spacing)
    edges = np.linspace(0, nyquist, bins + 1)
    modes = (k > 0) & (k <= nyquist)
    multiplicity = np.full(len(waves[2]), 2.0)
    multiplicity[0] = 1
    if mesh[2] % 2 == 0:
        multiplicity[-1] = 1
    weights = np.broadcast_to(multiplicity, k.shape)[modes]
    count, _ = np.histogram(k[modes], edges, weights=weights)
    sum_k, _ = np.histogram(k[modes], edges, weights=weights * k[modes])
    sum_power, _ = np.histogram(k[modes], edges, weights=weights * power_grid[modes])
    valid = count > 0
    return sum_k[valid] / count[valid], sum_power[valid] / count[valid], count[valid].astype(np.int64)


def mass_function(original, decoded, volume, bins):
    masses = [np.loadtxt(path, ndmin=1) for path in (original, decoded)]
    if any(array.ndim != 1 or len(array) == 0 or not np.all(np.isfinite(array) & (array > 0))
           for array in masses):
        raise ValueError("Halo catalogs must contain one finite positive mass per row")
    bounds = (min(m.min() for m in masses), max(m.max() for m in masses))
    if bounds[0] == bounds[1]:
        raise ValueError("Halo mass bins require a nonzero range")
    edges = np.geomspace(*bounds, bins + 1)
    normalizer = volume * np.diff(np.log10(edges))
    original_count, decoded_count = (np.histogram(m, edges)[0] for m in masses)
    return [
        {
            "mass_lower": float(edges[i]), "mass_upper": float(edges[i + 1]),
            "original_count": int(original_count[i]), "decoded_count": int(decoded_count[i]),
            "original_dndlog10m": float(original_count[i] / normalizer[i]),
            "decoded_dndlog10m": float(decoded_count[i] / normalizer[i]),
            "ratio": float(decoded_count[i] / original_count[i]) if original_count[i] else None,
        }
        for i in range(bins)
    ]


def triples(value, dtype):
    result = np.array(value.split(","), dtype=dtype)
    if len(result) != 3 or not np.all(np.isfinite(result)):
        raise argparse.ArgumentTypeError("Provide three finite comma-separated values")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("decoded", type=Path)
    parser.add_argument("--box", type=lambda value: triples(value, float), required=True)
    parser.add_argument("--origin", type=lambda value: triples(value, float), default=np.zeros(3))
    parser.add_argument("--mesh", type=lambda value: triples(value, int), default=np.array([64, 256, 256]))
    parser.add_argument("--bins", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1 << 20)
    parser.add_argument("--original-halos", type=Path)
    parser.add_argument("--decoded-halos", type=Path)
    parser.add_argument("--halo-bins", type=int, default=24)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if np.any(args.box <= 0) or np.any(args.mesh < 2) or min(args.bins, args.batch, args.halo_bins) <= 0:
        parser.error("Positive box dimensions, mesh extents of at least 2, and positive counts are required")
    if bool(args.original_halos) != bool(args.decoded_halos):
        parser.error("Provide both halo catalogs to compare their mass functions")

    original, decoded = (particle_files(path) for path in (args.original, args.decoded))
    n = len(original[0])
    if n == 0 or n != len(decoded[0]):
        raise ValueError("The original and decoded snapshots must have the same nonzero particle count")
    mesh = tuple(args.mesh)
    results = [
        power(density(axes, mesh, args.origin, args.box, args.batch), args.box, args.bins)
        for axes in (original, decoded)
    ]
    k, reference, count = results[0]
    restored = results[1][1]
    fractional = [
        float(new / old - 1) if old > 0 else None
        for old, new in zip(reference, restored)
    ]
    valid = [abs(value) for value in fractional if value is not None]
    report = {
        "particles": n, "periodic_box": args.box.tolist(), "origin": args.origin.tolist(), "mesh": args.mesh.tolist(),
        "mass_assignment": "CIC", "window_deconvolution": False, "shot_noise_subtraction": False,
        "max_absolute_fractional_power_change": max(valid, default=None),
        "power": [
            {"k": float(wave), "modes": int(modes), "original": float(old), "decoded": float(new),
             "fractional_change": change}
            for wave, modes, old, new, change in zip(k, count, reference, restored, fractional)
        ],
    }
    if args.original_halos:
        report["halo_mass_function"] = mass_function(args.original_halos, args.decoded_halos,
                                                      float(np.prod(args.box)), args.halo_bins)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
