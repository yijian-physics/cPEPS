# Data and estimators

All paths here are relative to the repository root. The [archive hashes](source-archives.sha256) document the original sources. Those ZIP files are unnecessary for a replay. `SHA256SUMS` covers the inputs and reference files distributed here.

The calculation uses $\Lambda=4$, $\mu=0.5$ and $g=58$. It separates the mass measurement at $K=17$ from the $R=3$ spectrum at $K=13$. Substituting the mass from the curvature fit into the sphere spectrum would change the reported calculation.

## Free field and main vacuum

`ctns/gaussian.py` evaluates the two variances, both energy curves and the three-point Gauss–Jacobi rule. It checks the first six moments against numerical integration. It computes the finite-geometry Wick shifts by summing angular momentum shells with an analytic tail on the sphere and using a Poisson sum on the torus.

In `data/sphere/new.npz` and `data/torus/new.npz`, `parent` holds the twelve initial optimized coefficients. They fix the second-order correction. The thirteen entries of `b` include its fitted amplitude. The replay records both vectors in `summary.json` under `gaussian.settings`. The twelve coefficients correspond to $d=2,4,6$ and $k=1,2,3,4$. Training used 96 batches of 128 fields per geometry. The sphere selection maps and both torus pilot scales are retained for inspection.

## Mass calibration and spectroscopy

For a block observable the replay computes the full estimate, then repeats the entire reduction with each block deleted. If $x_i$ is a deletion estimate and there are $n$ blocks, its contribution is $\sqrt{(n-1)/n}\,(x_i-\bar x)$. The norm of that vector is the jackknife standard error. Deletions in different channels use the same block indices.

| Directory | Independent measurements | Reduction |
| --- | --- | --- |
| `data/mass` | Two streams of 256 batches at each of the first four radii and 512 at $R=4$. Each batch has 128 fields. | Sum four consecutive batches. Solve $3(E_{\partial\sigma}-E_\sigma)=E_T-E_0$ on each deletion. Fit $M+c/R^2$ with inverse jackknife variances. |
| `data/sphere` | 48 blocks of 512 fields, $m=0.235$, $K=13$. | Rediagonalize within spin and parity. Normalize by one third of the stress gap. Evaluate the three insertions on the same eigensystems. |
| `data/torus` | 128 blocks of 512 fields, $R=2$, $K=17$. | Use the fitted intercept $M$ and divide all gaps by the lowest odd gap at zero momentum. Vary $M$ by one standard error in both directions in the same subspaces. |

The operator axis of the main block arrays contains overlap, Hamiltonian and the mass derivative. The sphere `ins` array contains the odd probe between parity sectors and the even probe in each sector. Integer keys encode the spin or momentum followed by the parity bit, with 0 even. On the torus the momentum code is $10n_x+n_y$. In the zero-momentum even sector rank 1 skips the vacuum.

`ctns/scalar.py` checks the central insertions against a direct generalized eigensolver. The difference of the two estimates related by permutation symmetry is evaluated before the jackknife error. `ctns/ritz.py` independently checks the torus eigenvalues. The five-point fit uses the absolute covariance $(X^T W X)^{-1}$. The unrounded intercept is 0.21726925184486162.

## Fidelity

Both `fidelity.npz` files contain the inputs for `ctns/fidelity.py`.

| Key | Meaning |
| --- | --- |
| `Z` | 640 groups of 40 symmetry-projected closed paths |
| `dZ` | 192 groups of 40 omitted-mode correction paths on the sphere. The torus array is empty. |
| `moments` | Sums for 128-field batches. Four batches give one block. Column 0 is the denominator. Columns 1, 2 and 4 through 7 give the energy difference, $C(0)$ and four squared norms. |
| `paths` | One row for each of 128 independent midpoints. Columns 0 and 3 are the denominator and numerator of $C(t)$ after combining distinct half paths. |

`stats` in the output holds the central ratio, standard error and upper limit. Each limit solves the one-sided Student equation in S4. The nine sphere and eight torus limits use a tail probability of 0.0025 each. The nominal joint failure allowance is 4.25%. The code solves for $\gamma$, $a$ and $b_0$, adds the three norm bounds at full precision, squares the sum and subtracts it from one. `peak` gives the largest block share of the estimated variance. `margin200` repeats the calculation with doubled statistical margins.

## S5 and S6

`data/two/fit.npz` stores the 8,192 training observations for the quadratic and quartic features. `F`, `D`, `H`, `V` and `ll` enter the weighted energy gradient in `ctns/spectra.py`. The archived K=13 measurement matrices in `blocks.npz` have axes for block, sector, operator, row and column. Sector 14 contains the scalar basis with the trial vacuum first. The solve restricts the excited states to its orthogonal complement. Each of the 384 deletions removes 512 fields.

`data/auxiliary/action.json` records the original proposal and fitted S6 parameters. The final parameters are `base.theta` and `base.t`, with the coupling and pilot mass in `refit`. The proposal stored in `st` retains its reference Hamiltonian. `ctns/parameters.py` converts the quadratic form and normal-ordered quartic into ordinary coefficients. In `summary.json`, `finite.parameters.c2` and `c4` use increasing $m$ in $u_1^m u_2^{d-m}$. The eight fixed Gaussian terms come from `data/two/gaussian.csv`.

The S6 fit uses `mass_roots.npz`, with the central value followed by the matched deletion roots at each of seven radii. The $R=3$ blocks also enter the spectrum. `ctns/finite.py` adds the mass and spectral contributions for the shared blocks before taking the norm of the influence vector.

For $J=0,1,2$, the files `spinJ_0A.npz` through `spinJ_3B.npz` contain the measured moments. Each fold contains 16 blocks from each ensemble, with 1,024 configurations per block. The product tensors and channel metadata reconstruct the overlap, Hamiltonian, mass derivative and scalar probes. The full run repeats the four-fold solve with every block deleted and checks against `spinJ.npz`. The latter files also support `--quick`. Two displaced solves at $m\pm0.001$ give the mass derivative. The analysis repeats the fixed-mass solves on the two independent halves for the comparison in Table SV.

The four `E300_19_*.npz` files contain 32 separate spin-three blocks. They use two folds and their own scalar and stress-tensor normalization. The uncertainties in this sector are at fixed mass. Together the three low spins and spin three supply the 14 plotted multiplets.

## Reference values

`data/benchmarks` supplies external comparisons and level assignments. The scalar references are from [Chang et al.](https://doi.org/10.1007/JHEP03(2025)136). The sphere assignments also use [Läuchli et al.](https://doi.org/10.21468/SciPostPhys.19.3.076) and [Simmons-Duffin](https://doi.org/10.1007/JHEP03(2017)086). For the torus, `lattice.csv` uses Supplemental Table II of [Schuler et al.](https://doi.org/10.1103/PhysRevLett.117.210401). The discretization comparison uses the ratios printed separately in Fig. 2 of that work.

`expected/` contains the final TeX rows and independent reference exports. The numerical comparisons use relative tolerance $10^{-7}$ and absolute tolerance $3\times10^{-10}$. The formatted table rows must match exactly. Reproducibility checks measure agreement with the archived analysis. They do not assign sampling errors to the external reference values.
