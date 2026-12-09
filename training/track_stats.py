"""track_stats.py — measure every track: length, width, and how twisty it is.

Run:  docker compose run --rm train python training/track_stats.py [--csv out.csv]

How "twistiness" is measured (from the centerline only):
  1. Resample the closed centerline every 0.25 m.
  2. Heading angle at each point; smooth it over ~2 m to remove the pixel
     "staircase" of the CSV (otherwise every tiny wiggle looks like a corner).
  3. Curvature k = d(heading)/d(distance), in 1/m. Corner radius R = 1/|k|.
Metrics:
  turn_deg_per_100m  total steering of the track, per 100 m (higher = twistier)
  tight_pct          % of the lap in tight corners (R < TIGHT_R)
  n_tight            number of distinct tight corners
  min_R              tightest corner radius (m)
  long_straight_m    longest stretch that is nearly straight (R > STRAIGHT_R)
"""

from __future__ import annotations

import argparse

import numpy as np

import sim_path  # noqa: F401
import env_simulation as E
import env as R

STEP_M = 0.25        # resampling step
SMOOTH_M = 2.0       # heading smoothing window
TIGHT_R = 3.0        # m: below this radius a corner is "tight" (v ~ sqrt(mu*g*R) ~ 5 m/s dry)
STRAIGHT_R = 25.0    # m: above this radius the track is "straight" (full speed)
MIN_CORNER_M = 1.0   # a tight section must last this long to count as a corner


def _csv_path(name: str) -> str:
    if name == "example":
        return f"{E._EXAMPLES_DIR}/example_centerline.csv"
    return f"{sim_path.MAPS_DIR}/{name}/{name}_centerline.csv"


def _runs(mask: np.ndarray) -> list[int]:
    """Lengths (in samples) of consecutive True runs, on a closed loop."""
    if mask.all():
        return [len(mask)]
    if not mask.any():
        return []
    k = int(np.argmin(mask))              # rotate so the loop starts on a False
    m = np.roll(mask, -k).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return list(ends - starts)


def track_stats(name: str) -> dict:
    data = np.loadtxt(_csv_path(name), delimiter=",", comments="#")
    xy, widths = data[:, :2], data[:, 2] + data[:, 3]          # full width = right + left

    # Closed loop, resampled at a constant step
    loop = np.vstack([xy, xy[:1]])
    seg = np.hypot(*np.diff(loop, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(s[-1])
    s_new = np.arange(0.0, length, STEP_M)
    pts = np.column_stack([np.interp(s_new, s, loop[:, 0]), np.interp(s_new, s, loop[:, 1])])

    # Heading of each small segment, on the closed loop
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    # Heading change between consecutive segments, wrapped to [-pi, pi]
    dtheta = np.angle(np.exp(1j * (np.roll(heading, -1) - heading)))
    # Curvature, smoothed with a circular moving average (the loop has no ends)
    win = max(1, int(round(SMOOTH_M / STEP_M)))
    pad = np.concatenate([dtheta[-win:], dtheta, dtheta[:win]])
    k = np.convolve(pad, np.ones(win) / win, mode="same")[win:-win] / STEP_M
    absk = np.abs(k)
    radius = 1.0 / np.maximum(absk, 1e-9)

    tight = radius < TIGHT_R
    tight_runs = [r for r in _runs(tight) if r * STEP_M >= MIN_CORNER_M]
    straight_runs = _runs(radius > STRAIGHT_R)

    return {
        "track": name,
        "length_m": length,
        "avg_width_m": float(widths.mean()),
        "min_width_m": float(widths.min()),
        "turn_deg_per_100m": float(np.degrees(absk.sum() * STEP_M) / length * 100),
        "tight_pct": float(100 * tight.mean()),
        "n_tight": len(tight_runs),
        "min_R_m": float(radius.min()),
        "long_straight_m": float(max(straight_runs, default=0) * STEP_M),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None, help="also write the table to this CSV file")
    args = p.parse_args()

    rows = [track_stats(m) for m in R.ALL_MAPS]
    rows.sort(key=lambda r: r["turn_deg_per_100m"], reverse=True)
    cols = ["track", "length_m", "avg_width_m", "min_width_m", "turn_deg_per_100m",
            "tight_pct", "n_tight", "min_R_m", "long_straight_m"]
    head = ["track", "length", "avg w", "min w", "turn°/100m", "tight%", "#tight", "min R", "longest str."]
    print(" | ".join(f"{h:>12}" for h in head))
    for r in rows:
        print(" | ".join(f"{r[c]:>12}" if isinstance(r[c], str) else
                         f"{r[c]:>12d}" if isinstance(r[c], int) else f"{r[c]:>12.2f}" for c in cols))
    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwritten {args.csv}")


if __name__ == "__main__":
    main()
