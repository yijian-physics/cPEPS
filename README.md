# Efficient simulation of interacting quantum field theories with continuous tensor networks

Reproduction code for Yijian Zou's calculation of the $(2+1)$-dimensional Ising critical point on the sphere and the square torus.

One command regenerates the four figures, six tables, mass fit, operator product coefficients and statistical fidelity bounds from the archived Monte Carlo measurements. The repository contains the required data. After installing Python dependencies, the replay runs offline on a CPU.

## Reproduce the paper

Use Python 3.12. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

A successful run writes `results/verified.json` last. The full replay took about 50 seconds on the Linux CPU used for verification. It checks the input hashes, solves the spectral problems, compares the estimates and uncertainties with archived values, and checks all 99 table rows and 29 additional numbers at manuscript precision.

| Result | Where to find it under `results/` |
| --- | --- |
| Fig. 1, free-field fluctuations and excess energy | `figures/figure1.pdf`, `figure1.csv` |
| Fig. 2(a), Table I and Table SI, sphere at $R=3$ | `figures/figure2.pdf`, `tower.csv`, `tableI.csv` |
| Fig. 2(b), five-radius mass fit and covariance | `sphere_K17.csv`, `fit.json` |
| Fig. 2(c) and Table SII, 25 torus levels | `torus_comparison.csv`, `torus_jackknife.npz` |
| Table SIII, numerical settings | `tables/tableSIII.tex`, `summary.json` |
| End Matter B and Table SIV, fidelity estimates | `fidelity.json`, `fidelity_torus.json` |
| S5, two-parameter vacuum and 38 multiplets | `figures/figureS1.pdf`, `figureS1.csv`, `summary.json` |
| S6, auxiliary-field spectrum and Table SV | `figures/figureS2.pdf`, `figureS2.csv`, `tableSV.csv` |

All six tables are also available as LaTeX rows in `results/tables/`. The `joint.F` entries in the two fidelity files are the estimated lower bounds on squared overlap. They give **99.9158% on the sphere** and **99.9895% on the torus**. The estimates with doubled statistical margins are in `margin200.F`.

## Other ways to run

```bash
python reproduce.py --quick --out results/quick
python reproduce.py --paper /path/to/main.tex --latex
python -m unittest discover -s tests -v
```

- `--quick` reuses saved S6 solves for spins 0, 1 and 2. The default run reconstructs them from the measured moments, including the block deletions and separate ensembles.
- `--paper` also compares all six tables and the other checked numbers with a supplied copy of the final manuscript. The manuscript is optional. Its source hash is in [the provenance list](docs/source-archives.sha256).
- `--latex` uses the original LaTeX style for Fig. 1. It needs a working LaTeX installation with Computer Modern, AMS packages, `type1cm` and `type1ec`. The default uses Matplotlib fonts for the same curves.
- `--out` selects the output directory. Reruns replace generated files. Use ordinary Python with assertions enabled.

## Starting points

The standard run begins with measured block matrices, path statistics, training features and fitted inputs. It redoes the numerical analysis, including the S5 energy minimization. The S6 mass calibration starts from seven sets of spacing roots and their jackknife replicates. The [data guide](docs/data.md) describes the inputs and error propagation.

For new sampling, see the [native simulation instructions](simulation/README.md). They cover the main sphere and torus, the mass study, S5 and the S6 action fit and raw auxiliary draws. The S6 moment reduction and spin-three data enter the paper replay through the archive. A complete regeneration of every historical chain from seeds is outside the scope of the one-command run.

## Repository layout

- `ctns/` contains the estimators, error analysis, table generation and checks.
- `data/` contains the inputs. `expected/` holds reference values for regression tests.
- `figures/` contains the plotting scripts. They read values from the current calculation.
- `simulation/` contains the optional C++ and Python sampling programs.
- `tests/` checks the numerical conventions and paper replay.

The versioned files include all numerical inputs. No Git LFS setup, cloud credentials or private archive paths are required.
