#!/usr/bin/env python3
"""
batch_repose_e57.py

Batch-refine scanner positions for every E57 in a directory.
Each file is processed independently: the existing pose translation is
used as the seed, the optimizer runs, and a new E57 is written with the
refined pose.

Usage
-----
  # Basic — process all .e57 in a folder, write *_refined.e57 alongside
  python batch_repose_e57.py /path/to/scans/

  # Write refined files to a separate output directory
  python batch_repose_e57.py /path/to/scans/ --out-dir /path/to/refined/

  # Override Z bracket for a specific site (e.g. pole-mounted scanner)
  python batch_repose_e57.py /path/to/scans/ --z-min 1.5 --z-max 3.5

  # Dry run — show what would be processed without writing anything
  python batch_repose_e57.py /path/to/scans/ --dry-run

  # Glob pattern to select a subset
  python batch_repose_e57.py /path/to/scans/ --pattern "station_*.e57"

  # Resume — skip files whose output already exists
  python batch_repose_e57.py /path/to/scans/ --skip-existing
"""

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

# Reuse everything from the single-file optimizer
from e57repose.optimize_scanner_pos import (
    load_pointcloud,
    optimise,
    write_e57,
)


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------

def process_one(e57_path, out_path, args):
    """
    Load, optimise, and write one E57 file.

    Returns a result dict with keys:
        file, status, seed, best_pos, improvement_pct, floor_z, error
    """
    result = {
        'file':            e57_path.name,
        'status':          'pending',
        'seed':            None,
        'best_pos':        None,
        'improvement_pct': None,
        'floor_z':         None,
        'error':           None,
    }

    try:
        # --- Load ---
        points, file_seed, e57_handle = load_pointcloud(
            e57_path,
            max_points=args.n_sample,
            scan_index=args.scan_index,
        )
        if e57_handle is not None:
            e57_handle.close()

        # --- Resolve seed ---
        if args.seed:
            seed = np.asarray(args.seed, dtype=float)
            print(f"  Using manual seed override: {seed}")
        elif file_seed is not None:
            seed = file_seed
        else:
            raise ValueError(
                "No pose/translation found in E57 and no --seed provided. "
                "Skipping."
            )
        result['seed'] = seed.tolist()

        # --- Z bracket ---
        z_min   = 0.0   if args.no_z_prior else args.z_min
        z_max   = 999.0 if args.no_z_prior else args.z_max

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
            z_max         = args.z_max,
            z_sigma       = args.z_sigma,
        )
        result['best_pos'] = best_pos.tolist()
        pct = (best_score - seed_score) / (seed_score + 1e-9) * 100
        result['improvement_pct'] = round(pct, 2)

        # --- Write refined E57 ---
        if not args.dry_run:
            write_e57(
                source_path = e57_path,
                output_path = out_path,
                best_pos    = best_pos,
                scan_index  = args.scan_index,
            )

        # --- Write per-file trace CSV ---
        if not args.dry_run and not args.no_csv:
            csv_path = out_path.with_suffix('.csv')
            with open(csv_path, 'w') as f:
                f.write("iteration,x,y,z,score\n")
                for row in tracer.history:
                    f.write(",".join(str(v) for v in row) + "\n")
            print(f"  Trace CSV → {csv_path.name}")

        result['status'] = 'dry_run' if args.dry_run else 'ok'

    except Exception as e:
        result['status'] = 'error'
        result['error']  = str(e)
        print(f"  ERROR: {e}")
        if args.verbose:
            traceback.print_exc()

    return result


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def write_summary(results, summary_path):
    """Write a CSV summary of all processed files."""
    with open(summary_path, 'w') as f:
        f.write("file,status,seed_x,seed_y,seed_z,"
                "best_x,best_y,best_z,improvement_pct,error\n")
        for r in results:
            seed = r['seed']   or ['']*3
            best = r['best_pos'] or ['']*3
            f.write(
                f"{r['file']},"
                f"{r['status']},"
                f"{seed[0]},{seed[1]},{seed[2]},"
                f"{best[0]},{best[1]},{best[2]},"
                f"{r['improvement_pct'] or ''},"
                f"{r['error'] or ''}\n"
            )
    print(f"\nSummary CSV → {summary_path}")


def print_summary(results):
    ok      = [r for r in results if r['status'] == 'ok']
    skipped = [r for r in results if r['status'] == 'skipped']
    errors  = [r for r in results if r['status'] == 'error']
    dry     = [r for r in results if r['status'] == 'dry_run']

    print("\n" + "="*60)
    print(f"Batch complete:  {len(results)} files")
    print(f"  Refined   : {len(ok)}")
    if dry:
        print(f"  Dry run   : {len(dry)}")
    if skipped:
        print(f"  Skipped   : {len(skipped)}")
    if errors:
        print(f"  Errors    : {len(errors)}")
        for r in errors:
            print(f"    {r['file']}: {r['error']}")

    if ok:
        improvements = [r['improvement_pct'] for r in ok
                        if r['improvement_pct'] is not None]
        if improvements:
            print(f"\nScore improvement across refined files:")
            print(f"  Mean  : {np.mean(improvements):+.1f}%")
            print(f"  Median: {np.median(improvements):+.1f}%")
            print(f"  Range : {min(improvements):+.1f}% … {max(improvements):+.1f}%")
    print("="*60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Batch-refine scanner positions for a directory of E57 files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  python batch_repose_e57.py /scans/
  python batch_repose_e57.py /scans/ --out-dir /scans/refined/
  python batch_repose_e57.py /scans/ --pattern "stn_*.e57" --skip-existing
  python batch_repose_e57.py /scans/ --z-min 1.5 --z-max 3.5 --dry-run
        """
    )

    # I/O
    parser.add_argument("input_dir",
                        help="Directory containing .e57 files")
    parser.add_argument("--out-dir",       type=str, default=None,
                        help="Output directory (default: same as input)")
    parser.add_argument("--suffix",        type=str, default="_refined",
                        help="Suffix appended to output filenames (default: _refined)")
    parser.add_argument("--pattern",       type=str, default="*.e57",
                        help="Glob pattern to select files (default: *.e57)")
    parser.add_argument("--scan-index",    type=int, default=0,
                        help="Which scan to refine in each E57 (default: 0)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip files whose output already exists")
    parser.add_argument("--dry-run",       action="store_true",
                        help="Run optimizer but do not write any files")
    parser.add_argument("--no-csv",        action="store_true",
                        help="Do not write per-file trace CSVs")
    parser.add_argument("--verbose",       action="store_true",
                        help="Print full tracebacks on errors")

    # Seed override (rarely needed — normally taken from each file's pose)
    parser.add_argument("--seed",          type=float, nargs=3, default=None,
                        metavar=("X", "Y", "Z"),
                        help="Force this seed for every file (overrides per-file pose)")

    # Optimizer tuning
    parser.add_argument("--n-sample",   type=int,   default=50_000,
                        help="Max points loaded per file (default 50000)")
    parser.add_argument("--n-rays",     type=int,   default=2_000,
                        help="Rays per score evaluation (default 2000)")
    parser.add_argument("--voxel",      type=float, default=0.2,
                        help="Voxel cell size in metres (default 0.2)")
    parser.add_argument("--radius",     type=float, default=25.0,
                        help="Search radius in metres (default 25.0)")
    parser.add_argument("--max-iter",   type=int,   default=300,
                        help="Nelder-Mead max iterations per file (default 300)")

    # Z prior
    parser.add_argument("--ground-z",   type=float, default=None,
                        help="Floor Z (default: auto-detected per file)")
    parser.add_argument("--z-min",      type=float, default=0.8,
                        help="Min scanner height above floor in metres (default 0.8)")
    parser.add_argument("--z-max",      type=float, default=2.0,
                        help="Max scanner height above floor in metres (default 2.0)")
    parser.add_argument("--z-sigma",    type=float, default=0.4,
                        help="Softness of Z penalty walls in metres (default 0.4)")
    parser.add_argument("--no-z-prior", action="store_true",
                        help="Disable the height prior (free Z optimisation)")

    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        sys.exit(f"Error: {args.input_dir} is not a directory")

    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect files
    files = sorted(in_dir.glob(args.pattern))
    if not files:
        sys.exit(f"No files matching '{args.pattern}' in {in_dir}")

    print(f"Found {len(files)} file(s) in {in_dir}")
    if args.dry_run:
        print("DRY RUN — no files will be written")

    results = []
    for i, e57_path in enumerate(files, 1):
        out_path = out_dir / (e57_path.stem + args.suffix + ".e57")

        print(f"\n[{i}/{len(files)}] {e57_path.name}")

        if args.skip_existing and out_path.exists():
            print(f"  Skipping — output already exists: {out_path.name}")
            results.append({
                'file': e57_path.name, 'status': 'skipped',
                'seed': None, 'best_pos': None,
                'improvement_pct': None, 'floor_z': None, 'error': None,
            })
            continue

        print(f"  Output → {out_path.name}")
        result = process_one(e57_path, out_path, args)
        results.append(result)

    # Summary
    print_summary(results)

    if not args.dry_run and not args.no_csv:
        ts           = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = out_dir / f"batch_repose_summary_{ts}.csv"
        write_summary(results, summary_path)

    n_errors = sum(1 for r in results if r['status'] == 'error')
    return 1 if n_errors else 0


if __name__ == "__main__":
    sys.exit(main())
