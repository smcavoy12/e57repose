#!/usr/bin/env python3
"""
optimize_scanner_pos.py

Refine a scanner position to maximise point-cloud visibility, then
optionally write the result back to an E57 file with an updated pose.

Supported input formats
-----------------------
  .txt / .xyz / .asc   whitespace-delimited (X Y Z …)
  .las / .laz          LAS/LAZ via laspy
  .e57                 via pye57 — existing pose translation is used as the
                       default seed (override with --seed if needed)

Score = weighted sum of:
  1. Occlusion fraction  — % of sampled rays unoccluded (3-D DDA voxel march)
  2. Angular coverage    — Shannon entropy of spherical direction histogram

Distance is NOT a factor: far points are just as visible as near ones.
Their lower density already means fewer rays in the sample naturally.

Usage
-----
  # Text / LAS / LAZ — provide seed explicitly
  python optimize_scanner_pos.py scan.txt  --seed -56.086 -9.308 1.191
  python optimize_scanner_pos.py scan.laz  --seed X Y Z

  # E57 with existing pose — seed taken from pose automatically
  python optimize_scanner_pos.py scan.e57

  # E57 → write refined pose back to a new E57
  python optimize_scanner_pos.py scan.e57 --write-e57 scan_refined.e57

  # Override seed even for E57
  python optimize_scanner_pos.py scan.e57 --seed X Y Z --write-e57 out.e57
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Unified point cloud loader
# ---------------------------------------------------------------------------

def load_pointcloud(filepath, max_points=None, scan_index=0):
    """
    Load XYZ from .txt/.xyz/.asc, .las/.laz, or .e57.

    Returns
    -------
    points      : (N, 3) float64  — world-coordinate XYZ
    seed        : (3,) float64 or None  — pose translation read from file
                  (only set for E57 with a pose; None for text/LAS)
    raw_e57     : open pye57.E57 handle in read mode, or None
                  (kept open so caller can re-use it for write-back)
    """
    path = Path(filepath)
    suffix = path.suffix.lower()

    if suffix in ('.txt', '.xyz', '.asc', '.pts'):
        points, seed = _load_text(path, max_points)
        return points, seed, None

    elif suffix in ('.las', '.laz'):
        points, seed = _load_las(path, max_points)
        return points, seed, None

    elif suffix == '.e57':
        points, seed, e57_handle = _load_e57(path, max_points, scan_index)
        return points, seed, e57_handle

    else:
        sys.exit(f"Unsupported format: {suffix}  "
                 f"(expected .txt/.xyz/.asc/.pts, .las/.laz, or .e57)")


def _subsample(arr, max_points):
    if max_points and len(arr) > max_points:
        idx = np.random.default_rng(0).choice(len(arr), max_points, replace=False)
        arr = arr[idx]
        print(f"  Subsampled to {len(arr):,} points")
    return arr


def _load_text(path, max_points):
    print(f"Loading text file: {path} …")
    data = np.loadtxt(path, usecols=(0, 1, 2), dtype=np.float64)
    print(f"  {len(data):,} points")
    return _subsample(data, max_points), None


def _load_las(path, max_points):
    try:
        import laspy
    except ImportError:
        sys.exit("laspy is required for .las/.laz files:  pip install laspy[lazrs]")

    print(f"Loading LAS/LAZ: {path} …")
    lf = laspy.read(str(path))
    xyz = np.stack([
        lf.x.astype(np.float64),
        lf.y.astype(np.float64),
        lf.z.astype(np.float64),
    ], axis=1)
    print(f"  {len(xyz):,} points")
    return _subsample(xyz, max_points), None


def _load_e57(path, max_points, scan_index=0):
    try:
        import pye57
    except ImportError:
        sys.exit("pye57 is required for .e57 files:  pip install pye57")

    print(f"Loading E57: {path}  (scan {scan_index}) …")
    e57 = pye57.E57(str(path), mode='r')

    if e57.scan_count == 0:
        sys.exit("E57 file contains no scans.")
    if scan_index >= e57.scan_count:
        sys.exit(f"scan_index {scan_index} out of range "
                 f"(file has {e57.scan_count} scan(s)).")

    # Read points in world coordinates (transform=True applies the pose)
    scan = e57.read_scan(scan_index, ignore_missing_fields=True, transform=True)
    xyz = np.stack([
        scan['cartesianX'].astype(np.float64),
        scan['cartesianY'].astype(np.float64),
        scan['cartesianZ'].astype(np.float64),
    ], axis=1)
    print(f"  {len(xyz):,} points (world coords after pose transform)")

    # Extract existing pose translation as seed
    seed = None
    try:
        root  = e57.image_file.root()
        pose  = root["data3D"][scan_index]["pose"]
        trans = pose["translation"]
        seed  = np.array([
            trans["x"].value(),
            trans["y"].value(),
            trans["z"].value(),
        ], dtype=np.float64)
        print(f"  Existing pose translation: "
              f"[{seed[0]:.4f}, {seed[1]:.4f}, {seed[2]:.4f}]")
    except Exception:
        print("  No pose/translation found in E57 — provide --seed manually.")

    return _subsample(xyz, max_points), seed, e57


# ---------------------------------------------------------------------------
# E57 write-back
# ---------------------------------------------------------------------------

def write_e57(source_path, output_path, best_pos, scan_index=0,
              scanner_name=None):
    """
    Read the original E57 scan (scanner-local coords, no transform),
    then write a new E57 with the refined translation and identity rotation.

    The points are re-centred to the new scanner position so that
    local_coords + new_translation == world_coords.
    """
    try:
        import pye57
    except ImportError:
        sys.exit("pye57 required for E57 write-back.")

    print(f"\nWriting refined E57 → {output_path}")

    src = pye57.E57(str(source_path), mode='r')

    # Read points WITHOUT transform to get scanner-local coords as stored
    raw = src.read_scan(scan_index, ignore_missing_fields=True, transform=False)

    # Also read WITH transform to get world coords
    world = src.read_scan(scan_index, ignore_missing_fields=True, transform=True)

    wx = world['cartesianX'].astype(np.float64)
    wy = world['cartesianY'].astype(np.float64)
    wz = world['cartesianZ'].astype(np.float64)

    # Re-centre to new scanner position
    new_local_x = wx - best_pos[0]
    new_local_y = wy - best_pos[1]
    new_local_z = wz - best_pos[2]

    data = {
        'cartesianX': new_local_x,
        'cartesianY': new_local_y,
        'cartesianZ': new_local_z,
    }

    # Carry over intensity and colour if present
    for field in ('intensity', 'colorRed', 'colorGreen', 'colorBlue'):
        if field in raw:
            data[field] = raw[field]

    # Determine scan name
    name = scanner_name
    if name is None:
        try:
            root = src.image_file.root()
            name = root["data3D"][scan_index]["name"].value()
            name = f"{name} (refined)"
        except Exception:
            name = "Refined scan"

    src.close()

    dst = pye57.E57(str(output_path), mode='w')
    dst.write_scan_raw(
        data,
        name=name,
        translation=np.asarray(best_pos, dtype=np.float64),
        rotation=np.array([1, 0, 0, 0], dtype=np.float64),  # identity quaternion
    )
    dst.close()

    print(f"  Scanner position: [{best_pos[0]:.4f}, {best_pos[1]:.4f}, {best_pos[2]:.4f}]")
    print(f"  Points stored in scanner-local coords; pose transforms to world.")
    print(f"  ✓ Written: {output_path}")


# ---------------------------------------------------------------------------
# Voxel occupancy grid
# ---------------------------------------------------------------------------

def build_voxel_grid(points, voxel_size):
    print(f"Building voxel occupancy grid (cell size = {voxel_size} m) …")
    origin  = points.min(axis=0)
    indices = np.floor((points - origin) / voxel_size).astype(np.int32)
    occupied = set(map(tuple, indices))
    print(f"  {len(occupied):,} occupied voxels")
    return occupied, origin, voxel_size


def ray_is_clear(scanner, point, occupied, origin, voxel_size, max_steps=200):
    """
    3-D DDA ray march from scanner to point.
    Returns True if no occupied voxel is hit before the endpoint.
    """
    direction = point - scanner
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return True
    direction /= length

    def to_voxel(p):
        return tuple(np.floor((p - origin) / voxel_size).astype(np.int32))

    start_vox = to_voxel(scanner)
    end_vox   = to_voxel(point)
    if start_vox == end_vox:
        return True

    ix, iy, iz = start_vox
    ex, ey, ez = end_vox

    step     = np.sign(direction).astype(np.int32)
    safe_dir = np.where(np.abs(direction) < 1e-12, 1e-12, direction)
    t_delta  = np.abs(voxel_size / safe_dir)
    frac     = ((scanner - origin) / voxel_size
                - np.floor((scanner - origin) / voxel_size))
    t_max    = np.where(step > 0, (1 - frac) * t_delta, frac * t_delta)

    for _ in range(max_steps):
        axis = int(np.argmin(t_max))
        if   axis == 0: ix += step[0]; t_max[0] += t_delta[0]
        elif axis == 1: iy += step[1]; t_max[1] += t_delta[1]
        else:           iz += step[2]; t_max[2] += t_delta[2]

        if (ix, iy, iz) == end_vox:
            return True
        if (ix, iy, iz) in occupied:
            return False
        if (step[0]*(ix-ex) > 0 or step[1]*(iy-ey) > 0 or step[2]*(iz-ez) > 0):
            return True

    return True


# ---------------------------------------------------------------------------
# Angular coverage
# ---------------------------------------------------------------------------

def angular_entropy(directions, n_az=16, n_el=8):
    """Shannon entropy of a spherical direction histogram (normalised 0–1)."""
    az = np.arctan2(directions[:, 1], directions[:, 0])
    el = np.arcsin(np.clip(directions[:, 2], -1, 1))

    az_bins = np.floor((az + np.pi)   / (2*np.pi / n_az)).astype(int).clip(0, n_az-1)
    el_bins = np.floor((el + np.pi/2) / (np.pi   / n_el)).astype(int).clip(0, n_el-1)

    counts = np.bincount(az_bins*n_el + el_bins,
                         minlength=n_az*n_el).astype(float)
    probs  = counts / (counts.sum() + 1e-9)
    probs  = probs[probs > 0]
    return -np.sum(probs * np.log(probs)) / np.log(n_az * n_el)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def estimate_floor_z(points, bin_size=0.05, search_fraction=0.3):
    """
    Estimate the floor Z elevation from a point cloud using a Z histogram.

    The floor is almost always the densest horizontal surface in a terrestrial
    scan — it produces a sharp, tall spike in a fine-grained Z histogram.
    We search only the lower fraction of the Z range (default: bottom 30%)
    to avoid picking up dense ceiling or wall returns in tall spaces.

    Works correctly regardless of coordinate datum (local, UTM, etc.) because
    it finds the peak in absolute Z, not relative to zero.

    Parameters
    ----------
    bin_size         : histogram bin width in metres (0.05 m resolves
                       separate floor/plinth/step levels)
    search_fraction  : only examine the bottom this fraction of the Z range

    Returns
    -------
    floor_z : float — Z coordinate of the estimated floor surface
    """
    z        = points[:, 2]
    z_min    = z.min()
    z_range  = z.max() - z_min

    # Restrict histogram to the lower portion of the cloud
    search_top = z_min + z_range * search_fraction
    z_low      = z[z <= search_top]

    if len(z_low) < 100:
        z_low = z  # fallback: too few low points, use full cloud

    n_bins         = max(10, int((z_low.max() - z_low.min()) / bin_size))
    counts, edges  = np.histogram(z_low, bins=n_bins)
    peak_bin       = int(np.argmax(counts))
    floor_z        = float(0.5 * (edges[peak_bin] + edges[peak_bin + 1]))

    return floor_z


def z_prior_penalty(candidate_z, floor_z, z_min=0.8, z_max=2.0, sigma=0.4):
    """
    Soft Gaussian penalty that discourages unrealistic scanner heights.

    The scanner is assumed to sit between z_min and z_max metres above the
    detected floor surface.  Outside that band the penalty rises as a
    half-Gaussian so the optimizer is pulled back rather than hard-stopped.

    floor_z     : Z coordinate of the floor (from estimate_floor_z or explicit)
    z_min/z_max : plausible scanner height bracket above floor_z (metres)
    sigma       : softness of the penalty walls (metres); 0.4 m means the
                  score has lost ~60% of its weight 0.4 m outside the bracket

    Returns a multiplier in (0, 1] — multiplies the raw visibility score.
    """
    height_above_floor = candidate_z - floor_z
    if z_min <= height_above_floor <= z_max:
        return 1.0
    dist = max(z_min - height_above_floor, height_above_floor - z_max)
    return float(np.exp(-0.5 * (dist / sigma) ** 2))


def visibility_score(candidate, points, occupied, vox_origin, vox_size,
                     n_rays=2000, w_occl=0.6, w_ang=0.4,
                     ground_z=None, z_min=0.8, z_max=2.0, z_sigma=0.4,
                     rng=None):
    """
    Returns (total_score, occl_score, ang_score, z_penalty) — all in [0, 1].

    ground_z: if None, auto-detected via Z histogram peak (estimate_floor_z).
    The Z prior is applied as a multiplicative penalty on the final score so
    XY optimisation is unaffected but unrealistic heights are suppressed.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_rays = min(n_rays, len(points))
    pts    = points[rng.choice(len(points), n_rays, replace=False)]
    vecs   = pts - candidate

    visible = np.array([
        ray_is_clear(candidate, pts[i], occupied, vox_origin, vox_size)
        for i in range(n_rays)
    ])
    occl_score = visible.mean()

    if visible.sum() > 10:
        vis_vecs  = vecs[visible]
        vis_norms = vis_vecs / (np.linalg.norm(vis_vecs, axis=1, keepdims=True) + 1e-9)
        ang_score = angular_entropy(vis_norms)
    else:
        ang_score = 0.0

    raw_score = w_occl * occl_score + w_ang * ang_score

    if ground_z is None:
        ground_z = estimate_floor_z(points)
    z_pen = z_prior_penalty(candidate[2], ground_z, z_min, z_max, z_sigma)

    return raw_score * z_pen, occl_score, ang_score, z_pen


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------

class OptimisationTracer:
    def __init__(self):
        self.history = []
        self._call   = 0

    def objective(self, candidate, points, occupied, vox_origin, vox_size,
                  n_rays, ground_z, z_min, z_max, z_sigma, rng):
        score, occl, ang, z_pen = visibility_score(
            candidate, points, occupied, vox_origin, vox_size,
            n_rays=n_rays, ground_z=ground_z,
            z_min=z_min, z_max=z_max, z_sigma=z_sigma, rng=rng
        )
        self._call += 1
        self.history.append((self._call, *candidate, score))
        if self._call % 10 == 0:
            print(f"  iter {self._call:4d}  score={score:.4f}  "
                  f"[occl={occl:.3f} ang={ang:.3f} z_pen={z_pen:.3f}]  "
                  f"pos=({candidate[0]:.3f}, {candidate[1]:.3f}, "
                  f"{candidate[2]:.3f})")
        return -score


def optimise(points, seed, vox_size=0.2, n_rays=2000,
             search_radius=25.0, max_iter=300,
             ground_z=None, z_min=0.8, z_max=2.0, z_sigma=0.4):
    """
    Nelder-Mead refinement from seed.
    Returns (best_pos, best_score, seed_score, tracer).

    ground_z : explicit floor Z; if None, auto-detected via Z histogram peak.
               Pass explicitly for georeferenced clouds or unusual spaces.
    z_min/z_max : plausible scanner height bracket above ground (metres).
    z_sigma  : softness of the height penalty walls (metres).
    """
    print("\n--- Building preprocessing structures ---")
    occupied, vox_origin, _ = build_voxel_grid(points, vox_size)
    rng = np.random.default_rng(0)

    # Resolve ground_z once so it's consistent across all evaluations
    if ground_z is None:
        ground_z = estimate_floor_z(points)
    print(f"  Floor Z (histogram peak):  {ground_z:.4f} m")
    print(f"  Scanner height bracket above ground: [{z_min:.2f}, {z_max:.2f}] m  "
          f"(sigma={z_sigma:.2f} m)")

    print(f"\n--- Scoring seed position {np.round(seed, 4)} ---")
    seed_score, s_occl, s_ang, s_zpen = visibility_score(
        np.asarray(seed), points, occupied, vox_origin, vox_size,
        n_rays=n_rays, ground_z=ground_z,
        z_min=z_min, z_max=z_max, z_sigma=z_sigma
    )
    print(f"  Seed score: {seed_score:.4f}  "
          f"[occl={s_occl:.3f} ang={s_ang:.3f} z_pen={s_zpen:.3f}]")

    delta = search_radius / 4
    x0    = np.asarray(seed, dtype=float)
    initial_simplex = np.vstack([
        x0,
        x0 + [delta, 0,     0    ],
        x0 + [0,     delta, 0    ],
        x0 + [0,     0,     delta],
    ])

    tracer  = OptimisationTracer()
    max_fev = max_iter * 4
    print(f"\n--- Nelder-Mead (max {max_iter} iterations / {max_fev} evals, "
          f"search radius ≈ {search_radius} m) ---")

    result = minimize(
        tracer.objective,
        x0,
        args=(points, occupied, vox_origin, vox_size,
              n_rays, ground_z, z_min, z_max, z_sigma, rng),
        method='Nelder-Mead',
        options={
            'maxiter':         max_iter,
            'maxfev':          max_fev,
            'xatol':           0.05,
            'fatol':           1e-4,
            'initial_simplex': initial_simplex,
        },
    )

    best_pos   = result.x
    best_score = -result.fun
    delta_xyz  = best_pos - x0

    print(f"\n--- Result ---")
    print(f"  Seed  : ({x0[0]:.4f}, {x0[1]:.4f}, {x0[2]:.4f})  "
          f"score={seed_score:.4f}")
    print(f"  Best  : ({best_pos[0]:.4f}, {best_pos[1]:.4f}, {best_pos[2]:.4f})  "
          f"score={best_score:.4f}")
    print(f"  Shift : ΔX={delta_xyz[0]:.4f}  ΔY={delta_xyz[1]:.4f}  "
          f"ΔZ={delta_xyz[2]:.4f}  "
          f"(Euclidean {np.linalg.norm(delta_xyz):.4f} m)")
    pct = (best_score - seed_score) / (seed_score + 1e-9) * 100
    print(f"  Improvement : {pct:+.1f}%")
    print(f"  Converged   : {result.success}  ({result.message})")

    return best_pos, best_score, seed_score, tracer


# ---------------------------------------------------------------------------
# Score grid (optional visualisation)
# ---------------------------------------------------------------------------

def score_grid(points, occupied, vox_origin, vox_size,
               centre, radius, grid_steps=7,
               height_offsets=(-0.5, 0.0, 0.5), n_rays=500):
    offsets = np.linspace(-radius, radius, grid_steps)
    results = []
    total   = grid_steps**2 * len(height_offsets)
    done    = 0
    rng     = np.random.default_rng(1)
    print(f"\nScoring {total} grid positions …")
    for dz in height_offsets:
        for dx in offsets:
            for dy in offsets:
                pos = np.array(centre) + [dx, dy, dz]
                score, *_ = visibility_score(
                    pos, points, occupied, vox_origin, vox_size,
                    n_rays=n_rays, rng=rng
                )
                results.append((*pos, score))
                done += 1
                if done % 20 == 0:
                    print(f"  {done}/{total}")
    return results


def write_score_ply(grid_results, filepath):
    arr    = np.array(grid_results)
    t      = (arr[:, 3] - arr[:, 3].min()) / (arr[:, 3].ptp() + 1e-9)
    R      = (t   * 255).astype(np.uint8)
    G      = np.zeros_like(R)
    B      = ((1-t) * 255).astype(np.uint8)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(arr)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float score\nend_header\n"
    )
    with open(filepath, 'w') as f:
        f.write(header)
        for i in range(len(arr)):
            f.write(f"{arr[i,0]:.4f} {arr[i,1]:.4f} {arr[i,2]:.4f} "
                    f"{R[i]} {G[i]} {B[i]} {arr[i,3]:.5f}\n")
    print(f"Score grid PLY → {filepath}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Refine scanner position to maximise point visibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Input formats
-------------
  .txt / .xyz / .asc / .pts    whitespace-delimited, first 3 cols = X Y Z
  .las / .laz                  LAS/LAZ (requires laspy[lazrs])
  .e57                         reads world coords via pose; seed auto-extracted

Examples
--------
  python optimize_scanner_pos.py scan.txt --seed -56.086 -9.308 1.191
  python optimize_scanner_pos.py scan.laz --seed X Y Z
  python optimize_scanner_pos.py scan.e57
  python optimize_scanner_pos.py scan.e57 --write-e57 scan_refined.e57
  python optimize_scanner_pos.py scan.e57 --seed X Y Z --write-e57 out.e57
  python optimize_scanner_pos.py scan.e57 --scan-index 2 --write-e57 out.e57

Notes
-----
  For multi-scan E57 files use --scan-index to select which scan to refine.
  The write-back re-centres all points to the refined position and stores
  the new translation in the pose; rotation is kept as identity quaternion.
        """
    )
    parser.add_argument("input_file",
                        help="Point cloud file (.txt/.xyz/.asc/.pts, .las/.laz, .e57)")
    parser.add_argument("--seed",        type=float, nargs=3, default=None,
                        metavar=("X", "Y", "Z"),
                        help="Seed scanner position (auto-read from E57 pose if omitted)")
    parser.add_argument("--scan-index",  type=int,   default=0,
                        help="Which scan to use from a multi-scan E57 (default 0)")
    parser.add_argument("--write-e57",   type=str,   default=None,
                        metavar="OUTPUT.e57",
                        help="Write refined pose back to this E57 file "
                             "(only valid when input is .e57)")
    parser.add_argument("--n-sample",    type=int,   default=50_000,
                        help="Max points to load for scoring (default 50000)")
    parser.add_argument("--n-rays",      type=int,   default=2_000,
                        help="Rays cast per score evaluation (default 2000)")
    parser.add_argument("--voxel",       type=float, default=0.2,
                        help="Voxel cell size in metres (default 0.2)")
    parser.add_argument("--radius",      type=float, default=25.0,
                        help="Search radius in metres (default 25.0)")
    parser.add_argument("--max-iter",    type=int,   default=300,
                        help="Nelder-Mead max iterations (default 300)")
    parser.add_argument("--ground-z",    type=float, default=None,
                        help="Floor Z coordinate (default: auto-detected via Z histogram peak)")
    parser.add_argument("--z-min",       type=float, default=0.8,
                        help="Min plausible scanner height above ground in metres (default 0.8)")
    parser.add_argument("--z-max",       type=float, default=2.0,
                        help="Max plausible scanner height above ground in metres (default 2.0)")
    parser.add_argument("--z-sigma",     type=float, default=0.4,
                        help="Softness of Z penalty walls in metres (default 0.4)")
    parser.add_argument("--no-z-prior",  action="store_true",
                        help="Disable the height prior entirely (free Z optimisation)")
    parser.add_argument("--write-grid",  action="store_true",
                        help="Write a score-grid PLY around the best position")
    parser.add_argument("--out-csv",     type=str,   default=None,
                        help="Output CSV for optimisation trace (default: auto)")

    args = parser.parse_args()

    in_path = Path(args.input_file)
    if not in_path.exists():
        sys.exit(f"Error: {args.input_file} not found")

    if args.write_e57 and in_path.suffix.lower() != '.e57':
        sys.exit("--write-e57 is only valid when the input is an .e57 file")

    # --- Load ---
    points, file_seed, e57_handle = load_pointcloud(
        in_path, max_points=args.n_sample, scan_index=args.scan_index
    )

    # --- Resolve seed ---
    seed = args.seed
    if seed is None:
        if file_seed is not None:
            seed = file_seed
        else:
            sys.exit(
                "No seed position available.\n"
                "For .txt/.las/.laz files, provide --seed X Y Z.\n"
                "For .e57 files without a pose, also provide --seed X Y Z."
            )
    else:
        seed = np.asarray(seed, dtype=float)

    if e57_handle is not None:
        e57_handle.close()

    # With --no-z-prior, use a huge bracket so the penalty never fires
    z_min   = 0.0   if args.no_z_prior else args.z_min
    z_max   = 999.0 if args.no_z_prior else args.z_max
    z_sigma = args.z_sigma

    # --- Optimise ---
    best_pos, best_score, seed_score, tracer = optimise(
        points,
        seed          = seed,
        vox_size      = args.voxel,
        n_rays        = args.n_rays,
        search_radius = args.radius,
        max_iter      = args.max_iter,
        ground_z      = args.ground_z,
        z_min         = z_min,
        z_max         = z_max,
        z_sigma       = z_sigma,
    )

    # --- Trace CSV ---
    csv_path = args.out_csv or (in_path.stem + "_optimizer_trace.csv")
    with open(csv_path, 'w') as f:
        f.write("iteration,x,y,z,score\n")
        for row in tracer.history:
            f.write(",".join(str(v) for v in row) + "\n")
    print(f"\nOptimisation trace → {csv_path}")

    # --- Ready-to-paste command for e57repose.py ---
    print(f"\nTo apply with e57repose.py:")
    print(f"  python e57repose.py <input.txt> <output.e57> "
          f"--scanner {best_pos[0]:.4f} {best_pos[1]:.4f} {best_pos[2]:.4f}")

    # --- E57 write-back ---
    if args.write_e57:
        write_e57(
            source_path  = in_path,
            output_path  = args.write_e57,
            best_pos     = best_pos,
            scan_index   = args.scan_index,
        )

    # --- Optional score grid PLY ---
    if args.write_grid:
        occupied, vox_origin, _ = build_voxel_grid(points, args.voxel)
        grid = score_grid(
            points, occupied, vox_origin, args.voxel,
            centre  = best_pos,
            radius  = args.radius,
            n_rays  = 500,
        )
        ply_path = in_path.stem + "_score_grid.ply"
        write_score_ply(grid, ply_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
