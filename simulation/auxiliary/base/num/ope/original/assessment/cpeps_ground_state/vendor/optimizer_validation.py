"""Fresh, paired physical-energy validation for the general sphere cPEPS.

This module does not optimize parameters.  Its default insertion is the original
physical energy from general_auxiliary, independent of the optimizer's optional
Stein estimator.  Gaussian control coefficients are fitted on a disjoint pilot
and frozen before validation.  Independent Sobol scramble means, not individual
Sobol points, define the reported empirical uncertainty.

The Student-t intervals are diagnostics, not rigorous heavy-tail error bounds.
Self-normalized importance bias remains and must be checked by sample doubling.
See OPTIMIZER_PROTOCOL.md for the prospective acceptance rules.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp
from scipy.stats import f as f_distribution, t as student_t


def _summary(values, confidence=.95):
    """Independent-replicate mean, SE, and empirical Student-t interval."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("At least two finite scalar replicate values are required")
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    width = float(student_t.ppf((1 + confidence) / 2, len(x) - 1) * se)
    return dict(mean=mean, SE=se, confidence=float(confidence),
                interval=[mean-width, mean+width], replicates=int(len(x)))


def physical_signature(model):
    """Actual Hamiltonian identity; variational auxiliary parameters excluded."""
    projected = bool(model.physical_projection)
    return dict(physical=asdict(model.p), physical_projection=projected,
                physical_cutoff_L=int(getattr(model, "physical_cutoff_L", model.L))
                if projected else None, normal_ordering="fixed_H0")


def state_record(model, theta):
    data = model.parameter_metadata(np.asarray(theta, float))
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(sha256=hashlib.sha256(encoded.encode()).hexdigest(), model=data)


def load_state(path, key=None):
    """Load a frozen state; KEY may be a dot-separated path into a JSON file."""
    from general_heldout import model_from_record
    data = json.loads(Path(path).read_text())
    if key:
        for component in key.split("."):
            data = data[int(component)] if isinstance(data, list) else data[component]
    else:
        for candidate in ("selected_state", "model", "state", "final_state",
                          "frozen_projected_model"):
            if "theta" in data and "model_class" in data:
                break
            if candidate in data and isinstance(data[candidate], dict):
                data = data[candidate]
                break
    if data.get("model_class") == "SeparateCutoffSOS":
        from general_separate_cutoffs import SeparateCutoffSOS
        return SeparateCutoffSOS.from_record(data)
    return model_from_record(data)


def quartic_stein_insertion(model, theta, z, arrays):
    """Independent NumPy implementation of the exact cross-replica identity.

    The model must use QuadraticAbsorbedSOS or an equivalent frozen wrapper.
    The original insertion remains available for a paired identity diagnostic.
    Its degree-six kinetic polynomial is replaced by a degree-four insertion.
    """
    inner = getattr(model, "inner", model)
    base_theta = model.split(theta)[0] if hasattr(model, "split") else theta
    a = arrays["a"]
    if "minus_chol" not in a or "physical_responses" not in a:
        raise TypeError("quartic_stein requires the quadratic-absorbed representation")
    t = np.einsum("nij,bjn->bin", a["chol"], z[:, 0])
    d = np.einsum("nij,bjn->bin", a["minus_chol"], z[:, 1])
    x, xp = (t+d)/np.sqrt(2), (t-d)/np.sqrt(2)
    coefficients = inner.action_coefficients(base_theta).copy()
    coefficients[inner.ndirections:] = 0.
    _, features, paired_features = inner._features(x, xp, physical_responses=a["physical_responses"])
    h = np.einsum("ban,a->bn", features, coefficients)
    hp = np.einsum("ban,a->bn", paired_features, coefficients)
    mean = np.sum(inner.gamma*t, axis=1)/(np.sqrt(2)*a["B"])
    residual = np.sum(inner.gamma*x, axis=1)-a["P"]*mean
    paired_residual = np.sum(inner.gamma*xp, axis=1)-a["P"]*mean
    original_kinetic = .5*np.sum(inner.A*h*hp, axis=1)
    stein_kinetic = -.25*np.sum(inner.A*(hp*residual+h*paired_residual), axis=1)
    insertion = arrays["e"]-original_kinetic+stein_kinetic
    if "known_base_energy" in arrays:
        known = arrays["known_base_energy"]
    else:
        # QuadraticAbsorbedSOS already reports the Gaussian base mean.
        known = arrays["known_energy"]
    return insertion, float(known)


def _arrays(model, theta, z, batch, moments, energy_mode="original"):
    chunks = {key: [] for key in ("S", "e", "control")}
    if moments:
        chunks.update(m2=[], m4=[])
    if energy_mode == "quartic_stein":
        chunks.update(original_energy=[], original_control=[])
    elif energy_mode != "original":
        raise ValueError("energy_mode must be original or quartic_stein")
    known = None
    for start in range(0, len(z), batch):
        a = model.arrays(z[start:start+batch], theta, observables=moments)
        chunks["S"].append(a["S"])
        energy = a["e"]
        control = a["ebase"]
        known_energy = float(a["known_energy"])
        if energy_mode == "quartic_stein":
            chunks["original_energy"].append(energy)
            chunks["original_control"].append(control)
            energy, known_energy = quartic_stein_insertion(model, theta, z[start:start+batch], a)
            control = energy
        chunks["e"].append(energy)
        # FullControlSOS exposes the full insertion as ebase.  Other supported
        # classes expose their exact Gaussian base insertion here instead.
        chunks["control"].append(control)
        if moments:
            chunks["m2"].append(a["m2"])
            chunks["m4"].append(a["m4"])
        here = {"energy": known_energy}
        if energy_mode == "quartic_stein":
            here["original_energy"] = float(a["known_energy"])
        if moments:
            here.update(m2=float(a["known_m2"]), m4=float(a["known_m4"]))
        if known is not None and here != known:
            raise RuntimeError("Gaussian control mean changed within a frozen evaluation")
        known = here
    result = {key: np.concatenate(value) for key, value in chunks.items()}
    if any(not np.all(np.isfinite(value)) for value in result.values()):
        raise FloatingPointError("Nonfinite validation action or insertion")
    probability = np.exp(-result["S"] - logsumexp(-result["S"]))
    result.update(probability=probability, known=known)
    result["raw"] = {"energy": float(probability @ result["e"])}
    if energy_mode == "quartic_stein":
        result["raw"]["original_energy"] = float(probability @ result["original_energy"])
    if moments:
        result["raw"].update({key: float(probability @ result[key]) for key in ("m2", "m4")})
    return result


def _influence(arrays, key):
    insertion = arrays["e"] if key == "energy" else arrays[key]
    return len(insertion) * arrays["probability"] * (insertion-arrays["raw"][key])


def _control_array(arrays, key):
    return arrays["control"] if key == "energy" else arrays["original_control"] if key == "original_energy" else arrays[key]


def _fit_controls(target, controls, ridge=1e-6, eigen_cut=1e-8):
    """Pilot least squares in standardized controls with prespecified ridge.

    Only controls with a known Gaussian expectation are passed.  Ridge and
    truncation affect efficiency, not the expectation of the frozen control.
    The finite ratio estimator itself retains self-normalization bias.
    """
    c = np.asarray(controls, float)
    if c.ndim == 1:
        c = c[:, None]
    center = c-c.mean(axis=0)
    scales = np.sqrt(np.mean(center*center, axis=0))
    usable = scales > 1e-14
    safe = np.where(usable, scales, 1.)
    standardized = center/safe
    covariance = standardized.T @ standardized / len(c)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    keep = eigenvalues > eigen_cut*max(float(eigenvalues[-1]), 1.)
    projected = eigenvectors[:, keep].T @ (standardized.T @ target / len(c))
    solution = eigenvectors[:, keep] @ (projected/(eigenvalues[keep]+ridge))
    coefficients = np.where(usable, solution/safe, 0.)
    residual = target-center@coefficients
    variance = float(np.var(target))
    return dict(coefficients=coefficients.tolist(), ridge=float(ridge),
                relative_eigen_cut=float(eigen_cut), retained_rank=int(keep.sum()),
                control_correlation_eigenvalues=eigenvalues.tolist(),
                pilot_variance_ratio=float(np.var(residual)/variance) if variance > 1e-30 else 0.)


def _pilot(old, new, moments, paired_control_basis="difference"):
    keys = ("energy", "m2", "m4") if moments else ("energy",)
    if "original_energy" in old:
        keys += ("original_energy",)
    individual = []
    for a in (old, new):
        individual.append({key: _fit_controls(_influence(a, key), _control_array(a, key))
                           for key in keys})
    if paired_control_basis == "separate":
        paired_controls = np.column_stack([old["control"], new["control"]])
    elif paired_control_basis == "difference":
        # Standardizing the small difference separately preserves a useful
        # derivative control that a ridge on two nearly equal columns erases.
        paired_controls = np.column_stack([old["control"], new["control"]-old["control"]])
    else:
        raise ValueError("paired_control_basis must be separate or difference")
    paired = _fit_controls(_influence(new, "energy")-_influence(old, "energy"), paired_controls)
    paired["basis"] = paired_control_basis
    coefficients = np.asarray(paired["coefficients"])
    paired["equivalent_separate_coefficients"] = (coefficients if paired_control_basis == "separate"
        else np.array([coefficients[0]-coefficients[1], coefficients[1]])).tolist()
    return dict(individual=individual, paired_energy=paired)


def _diagnostics(a):
    p, e = a["probability"], a["e"]
    count = len(p)
    top = max(1, int(np.ceil(.01*count)))
    by_weight = np.argpartition(p, -top)[-top:]
    absolute = np.abs(p*e)
    denominator = max(float(absolute.sum()), 1e-300)
    return dict(ess_fraction=float(1/(count*(p@p))),
                normalized_weight_max=float(p.max()),
                largest_one_percent_weight_mass=float(p[by_weight].sum()),
                largest_one_percent_weights_energy_absolute_share=float(absolute[by_weight].sum()/denominator),
                largest_one_percent_energy_terms_absolute_share=float(np.partition(absolute, -top)[-top:].sum()/denominator),
                action_range=[float(a["S"].min()), float(a["S"].max())],
                raw_insertion_range=[float(e.min()), float(e.max())],
                log_mean_weight=float(logsumexp(-a["S"])-np.log(count)),
                poor_importance_warning=bool(1/(count*(p@p)) < .05 or p.max() > .01))


def _measure(a, pilot, moments):
    keys = ("energy", "m2", "m4") if moments else ("energy",)
    if "original_energy" in a:
        keys += ("original_energy",)
    corrections = {key: float(_control_array(a, key).mean()-a["known"][key])
                   for key in keys}
    controlled = {key: a["raw"][key]-pilot[key]["coefficients"][0]*corrections[key]
                  for key in keys}
    if moments:
        controlled["binder"] = float(1-controlled["m4"]/(3*controlled["m2"]**2))
    return dict(raw=a["raw"], controlled=controlled,
                gaussian_control_errors=corrections, exact_gaussian_means=a["known"],
                diagnostics=_diagnostics(a))


def paired_qmc_compare(old_model, old_theta, new_model, new_theta, power=17,
                       seeds=(810011, 810013, 810017, 810019, 810023, 810031,
                              810037, 810041), pilot_power=13, pilot_seed=810001,
                       batch=1024, moments=True, progress=None, energy_mode="original",
                       paired_control_basis="difference"):
    """Validate frozen NEW minus OLD energy with fresh common Gaussian samples.

    At least six distinct production scrambles are required for a promotion
    decision.  Call at two powers with disjoint seeds to check importance bias.
    ``progress`` is an optional callback receiving one compact completed row.
    This function never changes theta or chooses a state using its moments.
    """
    started = time.perf_counter()
    seeds = tuple(map(int, seeds))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or pilot_seed in seeds:
        raise ValueError("Use distinct production seeds and a disjoint pilot seed")
    old_theta, new_theta = np.asarray(old_theta, float), np.asarray(new_theta, float)
    signature = physical_signature(old_model)
    if signature != physical_signature(new_model):
        raise ValueError("The candidate comparison must use exactly the same physical Hamiltonian")
    if old_model.channels != new_model.channels or old_model.sample_bits != new_model.sample_bits:
        raise ValueError("Common Gaussian coordinates require equal channel count and Sobol bits")
    generator = max((old_model, new_model), key=lambda o: o.n)
    old_record, new_record = state_record(old_model, old_theta), state_record(new_model, new_theta)

    def evaluate_pair(sample_power, sample_seed):
        z = generator.samples(sample_power, int(sample_seed))
        a = _arrays(old_model, old_theta, z[..., :old_model.n], batch, moments, energy_mode)
        b = _arrays(new_model, new_theta, z[..., :new_model.n], batch, moments, energy_mode)
        return a, b

    a, b = evaluate_pair(pilot_power, pilot_seed)
    controls = _pilot(a, b, moments, paired_control_basis)
    pilot_seconds = time.perf_counter()-started
    del a, b
    records = []
    for seed in seeds:
        tick = time.perf_counter()
        a, b = evaluate_pair(power, seed)
        old = _measure(a, controls["individual"][0], moments)
        new = _measure(b, controls["individual"][1], moments)
        raw = new["raw"]["energy"]-old["raw"]["energy"]
        corrections = np.array([old["gaussian_control_errors"]["energy"],
                                new["gaussian_control_errors"]["energy"]])
        if paired_control_basis == "difference":
            corrections[1] -= corrections[0]
        paired = raw-float(corrections@np.asarray(controls["paired_energy"]["coefficients"]))
        row = dict(seed=seed, power=int(power), old=old, new=new,
                   delta_energy_raw=float(raw), delta_energy_paired_control=float(paired),
                   delta_energy_individual_controls=float(new["controlled"]["energy"]-old["controlled"]["energy"]),
                   wall_seconds=time.perf_counter()-tick)
        records.append(row)
        if progress:
            progress({key: row[key] for key in ("seed", "power", "delta_energy_raw",
                                                "delta_energy_paired_control", "wall_seconds")})
        del a, b
    summary = {}
    for label in ("old", "new"):
        summary[label] = {key: _summary([row[label]["controlled"][key] for row in records])
                          for key in records[0][label]["controlled"]}
        summary[label]["raw_energy"] = _summary([row[label]["raw"]["energy"] for row in records])
        summary[label]["control_minus_raw_energy"] = _summary([
            row[label]["controlled"]["energy"]-row[label]["raw"]["energy"] for row in records])
        if energy_mode == "quartic_stein":
            summary[label]["original_minus_stein_energy"] = _summary([
                row[label]["controlled"]["original_energy"]-row[label]["controlled"]["energy"] for row in records])
    for key in ("delta_energy_raw", "delta_energy_paired_control", "delta_energy_individual_controls"):
        summary[key] = _summary([row[key] for row in records])
    interval = summary["delta_energy_paired_control"]["interval"]
    enough = len(seeds) >= 6
    poor = any(row[label]["diagnostics"]["poor_importance_warning"]
               for row in records for label in ("old", "new"))
    decision = ("insufficient_replicates" if not enough else "importance_diagnostics_require_independent_check"
                if poor else "resolved_energy_decrease" if interval[1] < 0 else
                "resolved_energy_increase" if interval[0] > 0 else "energy_change_unresolved")
    return dict(purpose="Fresh paired physical-energy validation; no optimization or CFT target",
                Hamiltonian=signature, old_state=old_record, new_state=new_record,
                power=int(power), seeds=list(seeds), pilot_power=int(pilot_power),
                pilot_seed=int(pilot_seed), pilot_controls=controls,
                pilot_seconds=pilot_seconds, summary=summary, decision=decision,
                resolved_improvement_at_this_power=bool(enough and not poor and interval[1] < 0),
                promotion_requires="Fresh confirmatory seeds plus sample-count/tail consistency; this run alone does not certify convergence",
                uncertainty_scope="Empirical independent-scramble sampling uncertainty; excludes variational, truncation, ratio bias, finite-size and boundary-contraction errors",
                energy_mode=energy_mode,
                oracle_version="2_explicit_paired_control_basis",
                paired_control_basis=paired_control_basis,
                energy_insertion="Original physical insertion" if energy_mode == "original" else "Exact quartic Stein insertion with original physical insertion recorded independently",
                moments_are_diagnostic_only=True, rows=records,
                wall_seconds=time.perf_counter()-started)


def gradient_stationarity(block_gradients, metric=None, metric_eigen_cut=1e-7,
                          covariance_eigen_cut=1e-8):
    """Fresh block-gradient SNR in a stated metric, without a false certificate.

    Blocks must already be long relative to autocorrelation and include every
    chain.  Metric eigenvectors select identifiable/scaled directions.  The
    optional Hotelling diagnostic assumes approximately independent normal
    block means; it is not used as proof that all descent directions vanish.
    """
    blocks = np.asarray(block_gradients, float)
    if blocks.ndim != 2 or len(blocks) < 4 or not np.all(np.isfinite(blocks)):
        raise ValueError("Need at least four finite independent block-gradient vectors")
    count, parameters = blocks.shape
    metric = np.eye(parameters) if metric is None else np.asarray(metric, float)
    if metric.shape != (parameters, parameters):
        raise ValueError("Metric shape does not match gradient parameter count")
    values, vectors = np.linalg.eigh((metric+metric.T)/2)
    keep = values > max(float(values[-1]), 1e-30)*metric_eigen_cut
    if not np.any(keep):
        raise ValueError("Metric resolves no parameter directions")
    transform = vectors[:, keep]/np.sqrt(values[keep])
    transformed = blocks@transform
    mean = transformed.mean(axis=0)
    covariance = np.atleast_2d(np.cov(transformed, rowvar=False, ddof=1)/count)
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    zscore = np.divide(mean, standard_errors, out=np.zeros_like(mean), where=standard_errors > 0)
    cvalues, cvectors = np.linalg.eigh(covariance)
    use = cvalues > max(float(cvalues[-1]), 1e-30)*covariance_eigen_cut
    rank = int(use.sum())
    joint = float(np.sum((cvectors[:, use].T@mean)**2/cvalues[use])) if rank else None
    hotelling = None
    if rank and count > rank+2:
        statistic = (count-rank)*joint/(rank*(count-1))
        hotelling = dict(F=float(statistic), numerator_df=rank, denominator_df=count-rank,
                         p_value=float(f_distribution.sf(statistic, rank, count-rank)),
                         assumption="Approximately independent Gaussian block-gradient means")
    return dict(blocks=int(count), parameter_count=int(parameters), metric_rank=int(keep.sum()),
                covariance_rank=rank, metric_eigenvalues=values.tolist(),
                metric_eigen_cut=float(metric_eigen_cut),
                raw_gradient_mean=blocks.mean(axis=0).tolist(),
                transformed_gradient_mean=mean.tolist(), transformed_gradient_SE=standard_errors.tolist(),
                transformed_component_SNR=zscore.tolist(), max_absolute_component_SNR=float(np.max(np.abs(zscore))),
                joint_gradient_noise_distance_squared=joint, hotelling_diagnostic=hotelling,
                stationarity_claim=False,
                interpretation="A resolved gradient motivates an independently tested descent step; an unresolved gradient only bounds detection at this sample size")


def sample_count_consistency(lower, higher):
    """Compare disjoint-power validations; no hidden automatic promotion."""
    if set(lower["seeds"]) & set(higher["seeds"]):
        raise ValueError("This comparison assumes disjoint production scrambles")
    if lower["old_state"]["sha256"] != higher["old_state"]["sha256"] or lower["new_state"]["sha256"] != higher["new_state"]["sha256"]:
        raise ValueError("Sample-count comparison requires exactly the same frozen states")
    result = {}
    for label in ("old", "new", "delta_energy_paired_control"):
        a = lower["summary"][label]["energy"] if label in ("old", "new") else lower["summary"][label]
        b = higher["summary"][label]["energy"] if label in ("old", "new") else higher["summary"][label]
        se = float(np.hypot(a["SE"], b["SE"]))
        difference = b["mean"]-a["mean"]
        result[label] = dict(higher_minus_lower=float(difference), independent_SE=se,
                             drift_in_SE=float(difference/se) if se else 0.)
    result["resolved_decrease_both_powers"] = bool(lower["resolved_improvement_at_this_power"] and higher["resolved_improvement_at_this_power"])
    result["scope"] = "Empirical sample-count check; does not bound an unobserved importance tail"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--old-key")
    parser.add_argument("--new-key")
    parser.add_argument("--power", type=int, default=17)
    parser.add_argument("--pilot-power", type=int, default=13)
    parser.add_argument("--pilot-seed", type=int, default=810001)
    parser.add_argument("--seeds", default="810011,810013,810017,810019,810023,810031,810037,810041")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--energy-mode", choices=("original", "quartic_stein"), default="original")
    parser.add_argument("--paired-control-basis", choices=("separate", "difference"), default="difference")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    old, ot = load_state(args.old, args.old_key)
    new, nt = load_state(args.new, args.new_key)
    report = paired_qmc_compare(old, ot, new, nt, power=args.power,
                               seeds=tuple(map(int, args.seeds.split(","))),
                               pilot_power=args.pilot_power, pilot_seed=args.pilot_seed,
                               batch=args.batch, energy_mode=args.energy_mode,
                               paired_control_basis=args.paired_control_basis,
                               progress=lambda row: print(json.dumps(row), flush=True))
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(dict(decision=report["decision"], summary=report["summary"],
                          wall_seconds=report["wall_seconds"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
