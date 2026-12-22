# archimedean-kirigami

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25517895.svg)](https://doi.org/10.5281/zenodo.25517895)

Code accompanying

> Y. Suzuki and T. Yoshino, *Deployability and Classification of Kirigami
> Structures Derived from Archimedean Tilings*, submitted to Proceedings of
> the Royal Society A (preprint: arXiv:2612.23049).

Python 3 (tested with 3.15, NumPy 2.5, SciPy 1.18, Matplotlib 3.11).
`verify_3cycle/` uses the standard library only.

```bash
pip install -r requirements.txt
```

## 1. 3-cycles of the tile-adjacency graphs (`verify_3cycle/`)

`three_cycles.py` grows a patch of each of the eleven Archimedean tilings
from its vertex configuration, checks the patch, and enumerates the
3-cycles of its tile-adjacency graph, classified as (i) three tiles with a
common vertex or (ii) three tiles enclosing a region (Theorem 1 of the
article).  The docstring explains why a patch of radius 12 is exhaustive.

```bash
cd verify_3cycle
python3 three_cycles.py 12      # reproduces result_R12.txt
```

## 2. Deployment paths and maximal-area states (`deploy_path/`)

Run the scripts from inside `deploy_path/`.

| File | Purpose |
|---|---|
| `linkage.py` | General periodic rigid-polygon linkage: builds a structure from a parent tiling, a supercell and a removal rule; enumerates hinge assignments; traces the deployment from the compact state by ascent of the unit-cell area on the constraint set (lattice vectors free), with non-overlap and hinge-opening constraints. |
| `test_linkage.py` | Driver and helpers used by `table3.py`. |
| `table3.py` | Recomputes the porosity φ and magnification factor M (maximal-area state) for the rows of Table 3. `python3 table3.py 12 14` runs selected rows; `SEEDS=8` adds randomly perturbed restarts. |
| `draw_max.py` | Draws the compact and the maximal-area configuration of a row: `python3 draw_max.py 14 row14.png`. |
| `k31212.py` | (3,12,12) with all triangles and one dodecagon class removed: kagome linkage of dodecagons; examines all 2³ hinge choices and traces the path. |
| `fig31212b.py` | Snapshots and M(θ) for (3,12,12), compared with M = cos²(15°−θ)/cos²15°. |
| `snub_enum.py`, `snub_path.py` | (3,3,3,3,6) with the hexagons removed (Table 3, row 12): hinge assignments and their deployment. |
| `snub_p3.py` | Row 12 path preserving the threefold symmetry; writes `snub_p3_traj.npy`. |
| `fig_paths.py` | Figure 6 of the article (needs `snub_p3_traj.npy`): `python3 snub_p3.py && python3 fig_paths.py Fig06_paths.pdf`. |
| `esm_movies.py` | Electronic supplementary material, movies 1 and 2 (the paths of Figure 6; needs `ffmpeg`): `python3 esm_movies.py OUTDIR`. |
| `row16_sig.py`, `row16_sig_lib.py`, `row16_fig.py` | Table 3, No. 16 and No. 11: hinge layouts in larger supercells, classified by the hinge positions on each tile (`SQGAP=0` for No. 11); `row16_fig.py` draws the layout with M = 3.478. |
| `typeB_suzuki.py` | Table 3, No. 4–6 (Type B): enumerates the hinge placements at the hinged vertices of the physical models and deploys each connected layout to maximal area: `python3 typeB_suzuki.py 4 5 6`. |
| `row11_fig.py` | Table 3, No. 11: draws every deploying layout in a doubled cell, e.g. `python3 row11_fig.py '[[1,1],[1,-1]]' d`. |
| `mixed.py` | Section 4.5: combination of cells with and without removal, e.g. one square removed in every 2×2 block of (4,4,4,4). |
| `fig_tilings.py` | Figure 2 of the article: the eleven tilings with the status of the design types. |
| `fig3_rearrange.py` | Utility used to arrange the photographs of Figure 4 (python-pptx); not needed to reproduce results. |

Conventions: unit edge length; the compact state is the parent tiling and
S_compact is the area of its unit cell including removed polygons; the
deployed state is the configuration of maximal unit-cell area.

## License

MIT (see `LICENSE`).  If you use this code, please cite the article
(`CITATION.cff`).  Archived versions: Zenodo, doi:10.5281/zenodo.25517895
(all versions); v1.0, doi:10.5281/zenodo.25517896.
