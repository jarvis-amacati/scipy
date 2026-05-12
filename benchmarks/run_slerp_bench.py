"""
Standalone benchmark runner for geometric_slerp.

Measures the current (numpy) implementation across a range of parameters
and saves results to JSON. Run this before and after introducing the xp
backend to quantify overhead.

Usage:
    python benchmarks/run_slerp_bench.py [--out results.json] [--repeats N]

Output format:
    {
      "metadata": {
        "implementation": "numpy_baseline",
        "scipy_version": "...",
        "numpy_version": "...",
        "timestamp": "...",
        "repeats": N
      },
      "results": {
        "GeometricSlerpBatch/time_slerp": [
          {"n_pts": 1, "ndim": 2, "mean_s": ..., "std_s": ..., "min_s": ...},
          ...
        ],
        "GeometricSlerpScalar/time_slerp_scalar_t": [...],
        "GeometricSlerpDegenerate/time_slerp_degenerate": [...]
      }
    }
"""
import argparse
import json
import statistics
import timeit
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _make_points(ndim, rng):
    pts = rng.standard_normal((2, ndim))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts[0], pts[1]


def _time(stmt, setup, repeats):
    times = timeit.repeat(stmt=stmt, setup=setup, number=1, repeat=repeats)
    return {
        "mean_s": statistics.mean(times),
        "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_s": min(times),
    }


def run_batch(repeats):
    from scipy.spatial import geometric_slerp

    n_pts_vals = [1, 10, 100, 1000, 10000]
    ndim_vals = [2, 3, 5, 10]
    rows = []
    rng = np.random.default_rng(1234)

    for ndim in ndim_vals:
        start, end = _make_points(ndim, rng)
        for n_pts in n_pts_vals:
            t = np.linspace(0, 1, n_pts)
            timing = _time(
                stmt=lambda s=start, e=end, tv=t: geometric_slerp(s, e, tv),
                setup="pass",
                repeats=repeats,
            )
            rows.append({"n_pts": n_pts, "ndim": ndim, **timing})
            print(f"  batch  n_pts={n_pts:>6}  ndim={ndim:>2}  "
                  f"mean={timing['mean_s']*1e6:.2f} µs")
    return rows


def run_scalar(repeats):
    from scipy.spatial import geometric_slerp

    ndim_vals = [2, 3, 5, 10]
    rows = []
    rng = np.random.default_rng(1234)

    for ndim in ndim_vals:
        start, end = _make_points(ndim, rng)
        timing = _time(
            stmt=lambda s=start, e=end: geometric_slerp(s, e, 0.5),
            setup="pass",
            repeats=repeats,
        )
        rows.append({"ndim": ndim, **timing})
        print(f"  scalar ndim={ndim:>2}  mean={timing['mean_s']*1e6:.2f} µs")
    return rows


def run_degenerate(repeats):
    from scipy.spatial import geometric_slerp

    n_pts_vals = [1, 100, 10000]
    ndim_vals = [2, 3, 5, 10]
    rows = []
    rng = np.random.default_rng(1234)

    for ndim in ndim_vals:
        pt = rng.standard_normal(ndim)
        pt /= np.linalg.norm(pt)
        for n_pts in n_pts_vals:
            t = np.linspace(0, 1, n_pts)
            timing = _time(
                stmt=lambda p=pt, tv=t: geometric_slerp(p, p, tv),
                setup="pass",
                repeats=repeats,
            )
            rows.append({"n_pts": n_pts, "ndim": ndim, **timing})
            print(f"  degen  n_pts={n_pts:>6}  ndim={ndim:>2}  "
                  f"mean={timing['mean_s']*1e6:.2f} µs")
    return rows


def main():
    import scipy
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="slerp_bench_baseline.json")
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    print(f"scipy {scipy.__version__}, numpy {np.__version__}")
    print(f"Repeats: {args.repeats}\n")

    print("GeometricSlerpBatch:")
    batch = run_batch(args.repeats)

    print("\nGeometricSlerpScalar:")
    scalar = run_scalar(args.repeats)

    print("\nGeometricSlerpDegenerate:")
    degenerate = run_degenerate(args.repeats)

    output = {
        "metadata": {
            "implementation": "numpy_baseline",
            "scipy_version": scipy.__version__,
            "numpy_version": np.__version__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "repeats": args.repeats,
        },
        "results": {
            "GeometricSlerpBatch/time_slerp": batch,
            "GeometricSlerpScalar/time_slerp_scalar_t": scalar,
            "GeometricSlerpDegenerate/time_slerp_degenerate": degenerate,
        },
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
