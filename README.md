# e57repose

**Refine and rewrite scanner pose translations in E57 point cloud files using geometric visibility optimisation.**

Terrestrial laser scanners embed a pose (position + rotation) in the E57 file header that records where the instrument stood in world coordinates. When this pose is missing, approximate, or reconstructed from external metadata, the scanner position may be off by several metres — enough to introduce significant misalignment in multi-station registrations.

`e57repose` recovers a geometrically consistent scanner position by finding the point in space that maximises *visibility* of the point cloud: the position from which the most points are unoccluded, with the most uniform angular coverage across the hemisphere. The refined translation is written back into a new E57 file with the corrected pose.

---

## Background and test dataset

This tool was developed as part of the digital reconstruction of the **Temple of Bel, Palmyra** — a 1st-century CE Roman-era temple destroyed by ISIS in August 2015 and among the most significant heritage losses of the Syrian conflict. The reconstruction project integrates pre-destruction terrestrial LiDAR captured by Kiyohide Saito (Archaeological Institute of Kashihara, Nara) with panoramic imagery and crowdsourced photographs from the [#NewPalmyra](https://newpalmyra.org/) project.

The raw LiDAR data and refined derivatives used to develop and test this tool are openly available via OpenHeritage3D:

> Kiyohide Saito, Archaeological Institute of Kashihara, Nara, Directorate of Antiquities and Museums of Palmyra 2026: *Temple of Bel, Palmyra, LiDAR Derivatives — LiDAR — Terrestrial.* Distributed by Open Heritage 3D. [https://doi.org/10.34946/D6CP4M](https://doi.org/10.34946/D6CP4M)

The raw scans and transformed derivatives are available under the **Data Derivatives** section of the dataset page at [openheritage3d.org/project.php?id=D6CP4M](https://openheritage3d.org/project.php?id=D6CP4M).

---

## How it works

### Scoring function

For a candidate scanner position **P**, the visibility score is:

```
score(P) = w_occl × occlusion_fraction + w_ang × angular_coverage
           × z_prior_penalty(P)
```

**Occlusion fraction** — a stratified random sample of points is drawn from the cloud. For each sampled point, a ray is marched from **P** to that point through a voxel occupancy grid using a 3-D DDA (digital differential analyser). The fraction of rays that reach their target unobstructed is the occlusion score. A real scanner can only see points it has direct line-of-sight to; this term rewards positions that maximise that count.

**Angular coverage** — the Shannon entropy of a spherical histogram of visible ray directions. A position that sees points distributed uniformly across the hemisphere scores high; one that sees points clustered in a single direction scores low. This prevents the optimizer from converging on geometrically central but physically implausible positions.

**Z prior penalty** — a multiplicative Gaussian penalty that suppresses candidate positions at unrealistic scanner heights above the detected floor. The floor elevation is estimated automatically from the dominant peak in a fine-grained Z histogram of the lower portion of the cloud, which is robust to arbitrary coordinate datums (local, UTM, or otherwise). The XY landscape is unaffected when the candidate is within the plausible bracket; the penalty only fires when Z drifts outside it.

Distance is intentionally *not* a scoring factor. Far points are just as visible as near ones assuming line-of-sight. Their lower density in the cloud already means they contribute proportionally fewer rays in the sample — no explicit falloff is needed or appropriate.

### Optimiser

The objective is non-smooth (the voxel occupancy function has discontinuities at cell boundaries), so gradient-based methods are unsuitable. `e57repose` uses **Nelder-Mead** (scipy), a gradient-free simplex method, initialised with a simplex of four vertices spaced `radius/4` metres around the seed position. Both `maxiter` and `maxfev` are set explicitly to prevent scipy's default behaviour of running the evaluation budget to ~4× the stated iteration limit.

---

## Installation

```bash
pip install e57repose
```

Or from source:

```bash
git clone https://github.com/smcavoy/e57repose
cd e57repose
pip install -e .
```

**Dependencies:** `numpy`, `scipy`, `pye57`, `laspy[lazrs]`

---

## Quick start

### Single file — E57 with existing pose

```bash
# Seed is read automatically from the existing pose translation
e57repose-opt scan.e57 --write-e57 scan_refined.e57
```

### Single file — text or LAS/LAZ (seed required)

```bash
e57repose-opt scan.laz --seed -56.086 -9.308 1.191 --write-e57 scan_refined.e57
e57repose-opt scan.txt --seed X Y Z --write-e57 scan_refined.e57
```

### Manual repose without optimisation

```bash
# Write an E57 with a known scanner position, no optimisation
e57repose scan.txt scan.e57 --scanner -56.086 -9.308 1.191
```

### Batch — refine a whole directory

```bash
# Write *_refined.e57 alongside each original
e57repose-batch /path/to/scans/

# Separate output folder
e57repose-batch /path/to/scans/ --out-dir /path/to/refined/

# Resume an interrupted batch
e57repose-batch /path/to/scans/ --out-dir refined/ --skip-existing

# Dry run — optimise but write nothing
e57repose-batch /path/to/scans/ --dry-run
```

---

## CLI reference

### `e57repose` — manual repose

Write an E57 with a manually specified scanner position (no optimisation).

```
e57repose <input.txt> <output.e57> --scanner X Y Z [--name "Scanner name"]
```

Input is a whitespace-delimited text file with columns `X Y Z R G B [Nx Ny Nz]`. RGB values are expected in 0–1 range.

---

### `e57repose-opt` — optimise a single file

```
e57repose-opt <input> [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--seed X Y Z` | from E57 pose | Seed scanner position |
| `--write-e57 <path>` | — | Write refined E57 (required for E57 input) |
| `--scan-index N` | 0 | Which scan in a multi-scan E57 |
| `--n-sample N` | 50000 | Max points loaded for scoring |
| `--n-rays N` | 2000 | Rays cast per score evaluation |
| `--voxel M` | 0.2 | Voxel cell size in metres |
| `--radius M` | 25.0 | Search radius in metres |
| `--max-iter N` | 300 | Nelder-Mead max iterations |
| `--ground-z Z` | auto | Floor Z coordinate (auto-detected if omitted) |
| `--z-min M` | 0.8 | Min plausible scanner height above floor (m) |
| `--z-max M` | 2.0 | Max plausible scanner height above floor (m) |
| `--z-sigma M` | 0.4 | Softness of Z penalty walls (m) |
| `--no-z-prior` | — | Disable height prior (free Z optimisation) |
| `--write-grid` | — | Write a score-grid PLY for CloudCompare inspection |
| `--out-csv <path>` | auto | Output CSV for optimisation trace |

**Supported input formats:** `.txt` / `.xyz` / `.asc` / `.pts`, `.las` / `.laz`, `.e57`

---

### `e57repose-batch` — batch process a directory

```
e57repose-batch <input_dir> [options]
```

All options from `e57repose-opt` are available, plus:

| Option | Default | Description |
|--------|---------|-------------|
| `--out-dir <path>` | input dir | Output directory for refined E57s |
| `--suffix <str>` | `_refined` | Suffix appended to output filenames |
| `--pattern <glob>` | `*.e57` | Glob to select a subset of files |
| `--skip-existing` | — | Skip files whose output already exists |
| `--dry-run` | — | Optimise but write no files |
| `--no-csv` | — | Suppress per-file trace CSVs |
| `--verbose` | — | Print full tracebacks on errors |

After the batch completes a `batch_repose_summary_<timestamp>.csv` is written to the output directory with one row per file: original seed XYZ, refined XYZ, improvement percentage, and any error messages.

---

## Tuning guide

| Symptom | Remedy |
|---------|--------|
| Optimizer barely moves from seed | Increase `--radius` |
| Running too slow | Decrease `--n-rays` to 500–1000 |
| Thin walls being seen through | Decrease `--voxel` to 0.1 |
| Z still drifting high | Tighten `--z-max`; or pass `--ground-z` explicitly |
| Outdoor / sloped terrain | Pass `--ground-z` from a surveyed benchmark |
| Pole-mounted or vehicle scanner | Adjust `--z-min` and `--z-max` accordingly |
| Want a visual heatmap of the score landscape | Add `--write-grid`; open the PLY in CloudCompare (blue = low score, red = high) |

---

## Python API

```python
from e57repose import load_pointcloud, optimise, write_e57

points, seed, handle = load_pointcloud("scan.e57", max_points=50_000)
if handle:
    handle.close()

best_pos, best_score, seed_score, tracer = optimise(
    points,
    seed          = seed,
    search_radius = 25.0,
    max_iter      = 300,
)

write_e57("scan.e57", "scan_refined.e57", best_pos)
```

---

## Project context

Developed at the [UC San Diego Cultural Heritage Engineering Initiative (CHEI)](https://qi.ucsd.edu/), Qualcomm Institute, in collaboration with the Cyprus University of Technology and [OpenHeritage3D.org](https://openheritage3d.org).

---

## Citation

If you use this tool in published work, please cite both the software and the dataset:

**Software**
```
McAvoy, S. (2026). e57repose: Visibility-based scanner pose refinement for E57
point cloud files (Version 0.1.0). GitHub. https://github.com/smcavoy/e57repose
```

**Dataset**
```
Kiyohide Saito, Archaeological Institute of Kashihara, Nara, Directorate of
Antiquities and Museums of Palmyra (2026). Temple of Bel, Palmyra, LiDAR
Derivatives — LiDAR — Terrestrial. Distributed by Open Heritage 3D.
https://doi.org/10.34946/D6CP4M
```

---

## License

MIT — see [LICENSE](LICENSE).
