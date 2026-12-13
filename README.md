# HydroTwin: hidden hydraulic structures in LiDAR-derived digital twins

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25165469.svg)](https://doi.org/10.5281/zenodo.25165469)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25165842.svg)](https://doi.org/10.5281/zenodo.25165842)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for the paper:

> Safi, I. U. H., Shoeb, M., & Haiderzai, M. D. (2026). *Hidden hydraulic structures in LiDAR-derived digital twins: detecting, conditioning and preserving culverts and bridges across interoperable 3D formats.* Submitted to *Environmental Modelling & Software*.

LiDAR cannot see through culverts or under bridge decks, so road crossings become "digital dams" in
LiDAR terrain models. This repository contains the full, automatic pipeline used in the paper:

1. **Patches and weak labels** from AHN4 LiDAR and OpenStreetMap (8 classes, incl. culvert opening, road fill, bridge deck).
2. **Segmentation** with Point Transformer V3 and a SpUNet baseline (Pointcept configurations), and evaluation in unseen regions (RQ1).
3. **DEM conditioning** (raw, deck removed, map burn, aligned, and the recommended **map axis + ditch links** repair) and a **spill-elevation connectivity test** per structure (RQ2).
4. **Independent check** against the Dutch water boards' register of culverts and bridges (PDOK).
5. **Automatic export** of every twin to 3D Tiles 1.1, glTF 2.0, OpenUSD, FBX and OBJ by a naive and a hydro-aware route, with read-back by independent tools, official validators and **nine interoperability checks**, including whether water still flows after conversion (RQ3).
6. **In-engine check in CesiumJS** (headless Chrome) and **hydro-aware adaptive simplification** for real-time platforms.

- **Software** (this repository; all versions, always resolves to the newest release): [https://doi.org/10.5281/zenodo.25165469](https://doi.org/10.5281/zenodo.25165469). Each release also has its own DOI, shown on that Zenodo page; the paper cites release v1.0.1.
- **Data** (DEMs, structure files, result tables): [https://doi.org/10.5281/zenodo.25165842](https://doi.org/10.5281/zenodo.25165842).

---

## Installation

Linux and Python 3.11 or newer were tested (Python 3.13 for the paper's final runs).

```bash
# conda (recommended: brings PROJ, PDAL and the geoid grids)
conda env create -f env/environment.yml
conda activate hydrotwin
export PYTHONPATH=$PWD/src

# or pip
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

Extra tools:

| Tool | Needed for | How to get it |
|---|---|---|
| PROJ grids `nl_nsgi_nlgeo2018.tif` and `nl_nsgi_rdcorr2018.tif` | official Dutch height transformation (RQ3) | `conda install -c conda-forge proj-data`, or `projsync --file nl_nsgi_nlgeo2018.tif` |
| Node.js + `3d-tiles-validator` 0.6.1 | official 3D Tiles validation | `bash env/setup_node_tools.sh` |
| Open Asset Import Library (`assimp`) 5.3 | FBX and OBJ export and read-back | `conda install -c conda-forge assimp` or your system package manager |
| Pointcept + an NVIDIA GPU | training PTv3 and SpUNet (RQ1 only) | `bash scripts/setup_pointcept.sh` |
| Google Chrome + Playwright, CesiumJS 1.147 | in-engine CesiumJS check | `pip install playwright && playwright install chromium` |

The pipeline refuses to run RQ3 if the NLGEO2018 geoid grid is missing, so heights are never converted silently with a wrong datum.

Paths for the cluster where the paper was run are set (as `/path/to/...` placeholders) in `config/project.yaml` and the `hpc/*.pbs` job files; change them for your own machine.

Run the tests:

```bash
python -m pytest -q tests
```

---

## Reproducing the paper

Each step reads the output of the step before. Folder names below are examples.
The Zenodo data deposit contains the outputs of steps 1, 3, 4 and all result tables, so you can start at any step.

| Step | Command | Paper |
|---|---|---|
| 1. Find AHN4 sheets and rank sub-tiles by crossings | `python scripts/find_sheets.py Lopik Benschop`, `python scripts/rank_subtiles.py --sheets 38AZ2 --top 10` | Section 3 |
| 1. Make patches and weak labels | `python scripts/make_all_patches.py` (regions in `config/regions.yaml`) | Sections 3, 4.2 |
| 2. Train PTv3 and SpUNet (3 seeds each) | `hpc/train_ptv3.pbs`, `hpc/train_job.pbs` with the configs in `src/hydrotwin/seg/` | Section 4.3 |
| 3. DEM variants and connectivity test | `python scripts/run_phase2.py --workers 4` → `rq2/<split>/<patch>/` | Sections 4.4, 5.1–5.7 |
| 3b. Recommended map-axis repair | `python scripts/build_mapaxis_dem.py rq2 patch_meta rq2_axis` | Sections 4.4, 5.8 |
| 3c. Compare all burn variants | `python scripts/compare_burn_variants.py rq2 patch_meta` | Section 5.8, Table 10 |
| 4. RQ1 evaluation (confusion, detection, connectivity with predicted labels) | `python scripts/rq1_eval.py --test <test patches> --runs <runs> --rq2 rq2 --out rq1_eval` | Section 5.9 |
| 5. Water-board records | `python scripts/fetch_pdok.py --out pdok` | Section 4.7 |
| 5. Water-board check | `python scripts/pdok_validation.py --pdok pdok --aligned test_structures_aligned.json --test <test patches> --runs <runs> --out pdok_validation` | Section 5.8 |
| 6. Export to five formats and nine checks | `python scripts/run_rq3.py --rq2 rq2_axis --out rq3_out --geoid official --workers 4` | Section 5.10 |
| 6. Check matrix | `python scripts/summarise_rq3.py --dir rq3_out` | Fig. 6, Table 13 |
| 7. CesiumJS in-engine check | `python scripts/prep_cesium_check.py --rq2 rq2_axis --files rq3_out/files --out cesium_check`, then `python scripts/run_cesium_check.py --jobs cesium_check/jobs.json --out cesium_check` | Section 5.11 |
| 8. Adaptive simplification | `python scripts/run_adaptive.py --rq2 rq2_axis --out adaptive` | Section 5.12 |

`scripts/usd_platform_check.py` can be pasted into the NVIDIA Omniverse Script Editor (or `usdview`) to repeat the OpenUSD checks inside a USD platform. More detail on the export routes and checks is in `docs/RQ3.md`.

### Data layout (as in the Zenodo deposit)

```
rq2/<split>/<patch>/
    dem_raw.tif          raw LiDAR DEM (0.5 m, RD New EPSG:28992, NAP heights)
    dem_bridge.tif       bridge decks removed
    dem_cond_osm.tif     map burn
    dem_cond.tif         aligned repair
    structures.geojson   culverts, bridges and road fills with attributes
    connectivity.json    test points and results per structure
rq2_axis/<split>/<patch>/dem_cond.tif    recommended repair (map axis + ditch links)
patch_meta/<split>/<patch>/meta.json       patch origin, size, region
```

---

## How to cite

Please cite the paper, the software (https://doi.org/10.5281/zenodo.25165469) and, where you use the data, the dataset (https://doi.org/10.5281/zenodo.25165842). GitHub's "Cite this repository" button gives the software citation.

## Licence

Code: MIT licence (see `LICENSE`). Data: see the Zenodo data deposit. AHN4 point clouds, OpenStreetMap
(© OpenStreetMap contributors, ODbL) and the PDOK water-board register are open data from their providers.

## Contact

Corresponding author: Mohd Shoeb, Department of Earth Sciences & Geophysics, The School of Mines, King Abdulaziz University, Jeddah 21589, Saudi Arabia, mshoeb@stu.kau.edu.sa.

Software: Ihsan Ul Haq Safi, Department of Computer Science, Faculty of Computing and Information Technology, King Abdulaziz University, Jeddah 21589, Saudi Arabia.
Please use GitHub issues for questions about the code.
