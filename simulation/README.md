# Running the Monte Carlo codes

Use the [main replay](../README.md) to obtain the published results from archived measurements. Use the programs here for new ensembles. They stage each job with its own parameters and native extensions in a separate working directory.

Use Linux x86-64, Python 3.12, Bash, `flock`, GCC with C++17 and the SciPy OpenBLAS wheel. Install `libfftw3.so.3` for auxiliary sampling. From the repository root, in the environment from the main README, run the S5 fit with

```bash
python3 -m pip install -r simulation/requirements.txt
python3 simulation/stage.py two work/two
bash work/two/campaign.sh fit
python3 simulation/analyze.py two work/two
```

To continue through 196,608 held-out fields, run `bash work/two/campaign.sh` and repeat the analysis command. The same sequence with `auxiliary` fits the S6 potential from 6,144 configurations. Only these two jobs have a separate `fit` stage. Use `build` to compile any job without sampling.

For a full job, set `job` to one of the names below and use a new directory.

```bash
job=sphere
python3 simulation/stage.py "$job" "work/$job"
bash "work/$job/campaign.sh"
python3 simulation/analyze.py "$job" "work/$job"
```

| Job | What runs | Inputs held fixed |
| --- | --- | --- |
| `sphere` | Fits the parent and corrected vacuum. Trains the excitation basis, measures the spectrum and insertions, samples open and closed paths. | $R=3$, $m=0.235$, $K=13$, uncapped trajectories and the original proposal. |
| `mass` | Regenerates the two measurement streams at four radii and solves the spacing equation. | Trained vacua, pilot scales and selected directions for $K=17$ at $R=2,2.5,3,3.5$. |
| `r4` | Repeats the vacuum fit, pilots, selection and 131,072 measurements. Exports the grade-17 matrices. | The original joint grade 17, 19, 21 run, angular cutoff 72 and seed offset. |
| `torus` | Fits the vacuum, measures six momentum sectors at grade 17 and evaluates the path integrals. | $R=2$ and the unrounded sphere intercept and its error in `T20/params.py`. |
| `two` | Fits the two S5 coefficients and selects excitations on separate draws. Projects held-out fields at grade 13. | The two filter powers, Gaussian kernel and proposal. |
| `auxiliary` | Refits the eight S6 action coordinates, then writes two sets of four raw production streams. | The original pilot mass, starting vector and auxiliary proposal. |

`analyze.py` writes into the job's `analysis/` directory. For `mass` and `r4` it reports the individual roots and errors. After running both, use `python3 simulation/analyze.py fit work` to fit the curvature from all five files.

For `auxiliary`, the analysis checks the refit. The S6 spectral replay uses the distributed compressed moments, seven sets of calibration roots and separate spin-three measurements. The native job ends at raw configurations. Converting new auxiliary streams into all those archived inputs is outside this distribution.

## Execution details

- Each generated `campaign.sh` gives the exact command sequence. Keep jobs separate. The C++ builds are CPU specific.
- The sphere run uses three workers by default. Set `JOBS` to change it. The torus uses `WORKERS=4` and `FIT_BLAS=4`. The original $R=4$ driver requires nine available CPUs. The largest torus training sector has 8,341 basis functions. One dense real matrix of that size is about 531 MiB. Provision multiple matrices, work arrays and disk space for field batches.
- The `mass` job validates field hashes against the pilot archive. A different instruction set, compiler or math library can change those hashes. Preserve a failed run for comparison. The replay uses stored projections and works independently of the native code.
- The historical comparison in the S5 feature generator uses the `energy112` checkpoint. The fit uses Hamiltonian features 3 and 6 and solves for just two coefficients.
- The S6 proposal uses reference parameters. The fit uses $g=58$ and the stored shift in the mass coefficient. Its seed for stream $j$ is $267410000+30000+j$. The fit uses stream 30 with four chains of 1,536 retained configurations. Production uses streams 63 through 66 and 81 through 84 with four chains of 4,096 configurations each.
