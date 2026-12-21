"""Independent-scramble QMC physical-energy gradients with frozen controls.

This is a precision backend for the same non-Gaussian auxiliary density. It is
complementary to direct HMC: Gaussian draws carry exp(-S) importance weights,
and the full physical insertion has a known Gaussian polynomial expectation.
One independently fitted control coefficient is held fixed during all value
and gradient evaluations. Finite-sample ratio bias is checked by sample-size
escalation; uncertainty is measured across independent scrambles, not points.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t
from optimizer_gradients import evaluate_samples, fixed_auxiliary_fisher, _inner


def gaussian_energy_mean(model, theta, *, derivatives=False, fd_step=1e-5,
                         energy_mode='raw'):
    theta = np.asarray(theta, dtype=float)

    def mean_at(point, quartic_derivative=False):
        inner, base = _inner(model, point)
        a = inner.gaussian(base[0])
        value = a['eg']+inner.area*(inner.p.r*a['dc']/2+inner.p.g*a['dc']**2/8)
        gradient = np.zeros(6)
        if energy_mode == 'raw':
            coefficients = inner.action_coefficients(base)[:inner.ndirections]
            matrix = inner.gaussian_energy_control_matrix(base)
            value += coefficients@matrix@coefficients
            if quartic_derivative:
                jac = inner.action_parameter_jacobian(base)[:inner.ndirections, :6]
                gradient = (2*matrix@coefficients)@jac
        elif energy_mode != 'quartic_stein':
            raise ValueError('energy_mode must be raw or quartic_stein')
        return float(value), gradient

    value, quartic = mean_at(theta, derivatives)
    if not derivatives:
        return value
    gradient = np.zeros(len(theta))
    gradient[2:8] = quartic
    try:
        for j in [0, 1]+list(range(8, len(theta))):
            h = fd_step*max(1., abs(theta[j]))
            for attempt in range(12):
                plus, minus = theta.copy(), theta.copy()
                plus[j] += h
                minus[j] -= h
                try:
                    a, b = mean_at(plus)[0], mean_at(minus)[0]
                    gradient[j] = (a-b)/(2*h)
                    break
                except (ValueError, np.linalg.LinAlgError):
                    h *= .5
            else:
                raise ValueError(f'No Gaussian control derivative for coordinate {j}')
    finally:
        model.freeze_parameters(theta)
        model.gaussian(theta[0])
    return value, gradient


def fit_gaussian_control(model, theta, *, power=12, seed=510019,
                         batch_size=512, energy_mode='raw'):
    """Pilot-only scalar energy control; never fitted on production scrambles."""
    started = time.perf_counter()
    z = model.samples(power, seed)
    arrays = evaluate_samples(model, theta, z, derivatives=False, observables=False,
                              batch_size=batch_size, energy_mode=energy_mode)
    e, S = arrays['e'], arrays['S']
    probability = np.exp(-S-logsumexp(-S))
    raw = float(probability@e)
    variance = float(np.var(e))
    weighted_variance = float(probability@((e-raw)**2))
    unbounded = weighted_variance/variance if variance > 1e-30 else 0.
    coefficient = float(np.clip(unbounded, 0., 1.))
    return dict(coefficient=coefficient, unclipped_coefficient=float(unbounded),
                pilot_seed=int(seed), pilot_power=int(power), energy_mode=energy_mode,
                fit_scope='Independent pilot; coefficient held fixed during production and differentiation.',
                pilot_ess_fraction=float(1/(len(S)*np.sum(probability**2))),
                wall_seconds=time.perf_counter()-started)


def weighted_energy_gradient(arrays, known, known_gradient, coefficient):
    """Exact derivative of the finite QMC objective with a frozen coefficient."""
    e, de, dS, S = arrays['e'], arrays['de'], arrays['dS'], arrays['S']
    probability = np.exp(-S-logsumexp(-S))
    raw_energy = float(probability@e)
    score_mean = probability@dS
    raw_gradient = probability@de-(probability*(e-raw_energy))@dS
    correction = float(e.mean()-known)
    energy = raw_energy-coefficient*correction
    gradient = raw_gradient-coefficient*(de.mean(axis=0)-known_gradient)
    ess = float(1/np.sum(probability**2))
    order = np.argsort(probability)
    tail = max(1, len(e)//100)
    diagnostics = dict(ess=ess, ess_fraction=ess/len(e), maximum_normalized_weight=float(probability.max()),
         largest_one_percent_weight_mass=float(probability[order[-tail:]].sum()),
         raw_energy=raw_energy, raw_gradient=raw_gradient,
         gaussian_sample_energy=float(e.mean()), gaussian_known_energy=float(known),
         gaussian_energy_correction=correction, control_coefficient=float(coefficient),
         normalized_score_mean=score_mean)
    return energy, gradient, probability, diagnostics


def qmc_gradient_batch(model, theta, *, power=14, seeds=(520001, 520009, 520021, 520031),
                       pilot_power=12, pilot_seed=510019, frozen_control=None,
                       energy_mode='raw', batch_size=512, fd_step=1e-5,
                       compute_metric=True, metric_max_samples=4096,
                       return_replicate_samples=False):
    """Return energy, gradient, across-scramble covariance, and auxiliary Fisher.

    Distinct seeds define independent randomized Sobol estimates. Returned
    covariance is the sampling covariance of their mean, including correlations
    between every gradient coordinate. Four scrambles only resolve three noise
    directions; increase replication for decisions sensitive to this rank.
    """
    theta = np.asarray(theta, dtype=float)
    seeds = tuple(int(seed) for seed in seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('Need at least two distinct scramble seeds')
    if int(pilot_seed) in seeds and frozen_control is None:
        raise ValueError('Control pilot must be independent of production')
    started = time.perf_counter()
    control = (fit_gaussian_control(model, theta, power=pilot_power, seed=pilot_seed,
                    batch_size=batch_size, energy_mode=energy_mode)
               if frozen_control is None else dict(frozen_control))
    if control.get('energy_mode', energy_mode) != energy_mode:
        raise ValueError('Frozen control was fitted for a different energy insertion')
    known, dknown = gaussian_energy_mean(model, theta, derivatives=True,
                                        fd_step=fd_step, energy_mode=energy_mode)
    records, values, metric_second, metric_means, retained = [], [], [], [], []
    for seed in seeds:
        tick = time.perf_counter()
        z = model.samples(power, seed)
        arrays = evaluate_samples(model, theta, z, derivatives=True, observables=False,
                                  batch_size=batch_size, fd_step=fd_step, energy_mode=energy_mode)
        energy, gradient, probability, info = weighted_energy_gradient(
            arrays, known, dknown, control['coefficient'])
        values.append(np.r_[energy, gradient])
        if compute_metric:
            used = min(len(z), int(metric_max_samples))
            metric_arrays = {'dS': arrays['dS'][:used]}
            scores = fixed_auxiliary_fisher(model, theta, z[:used], batch_size=batch_size,
                                fd_step=fd_step, arrays=metric_arrays)['scores']
            metric_prob = probability[:used]/probability[:used].sum()
            score_mean = metric_prob@scores
            metric_means.append(score_mean)
            metric_second.append((scores*metric_prob[:, None]).T@scores)
            info['metric_samples'] = used
        if return_replicate_samples:
            retained.append(dict(z=z, arrays=arrays, probability=probability))
        info.update(seed=seed, samples=len(z), wall_seconds=time.perf_counter()-tick)
        records.append(info)
    values = np.asarray(values)
    mean = values.mean(axis=0)
    covariance = np.cov(values.T, ddof=1)/len(seeds)
    se = np.sqrt(np.maximum(np.diag(covariance), 0.))
    critical = float(student_t.ppf(.975, len(seeds)-1))
    result = dict(energy=float(mean[0]), energy_se=float(se[0]), gradient=mean[1:], gradient_se=se[1:],
                  energy_gradient_sampling_covariance=covariance,
                  gradient_sampling_covariance=covariance[1:, 1:],
                  energy_confidence_interval_95=[float(mean[0]-critical*se[0]), float(mean[0]+critical*se[0])],
                  gradient_confidence_intervals_95=np.stack([mean[1:]-critical*se[1:], mean[1:]+critical*se[1:]], axis=1),
                  independent_scrambles=len(seeds), seeds=seeds, power=int(power),
                  replicate_energy_gradients=values, replicate_diagnostics=records,
                  frozen_control=control, energy_mode=energy_mode,
                  gaussian_known_energy=known, gaussian_known_energy_gradient=dknown,
                  uncertainty_scope='Empirical Student-t across independent randomized Sobol scrambles; ratio bias and rare tails require power/replication checks.',
                  gradient_covariance_maximum_rank=len(seeds)-1,
                  wall_seconds=time.perf_counter()-started)
    if compute_metric:
        score_mean = np.mean(metric_means, axis=0)
        metric = np.mean(metric_second, axis=0)-np.outer(score_mean, score_mean)
        result.update(metric=metric, metric_eigenvalues=np.linalg.eigvalsh(metric),
                      metric_scope='Importance-weighted classical auxiliary-density Fisher at fixed unwhitened (t,d); optimizer preconditioner, not quantum SR.')
    if return_replicate_samples:
        result['replicate_samples'] = retained
    return result


estimate_qmc_gradient = qmc_gradient_batch


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def main():
    import argparse
    import json
    from pathlib import Path
    from general_auxiliary import FullControlSOS
    from general_response import ResponseOptimizedSOS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='results/general_full2_R15_L6_block.json')
    parser.add_argument('--key', default='model')
    parser.add_argument('--power', type=int, default=14)
    parser.add_argument('--replicates', type=int, default=4)
    parser.add_argument('--seed', type=int, default=520001)
    parser.add_argument('--pilot-seed', type=int, default=510019)
    parser.add_argument('--pilot-power', type=int, default=12)
    parser.add_argument('--metric-max-samples', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--energy-mode', choices=['raw', 'quartic_stein'], default='raw')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = json.loads(Path(args.input).read_text())
    record = source[args.key]
    klass = ResponseOptimizedSOS if record.get('model_class') == 'ResponseOptimizedSOS' else FullControlSOS
    model, theta = klass.from_record(record)
    result = qmc_gradient_batch(model, theta, power=args.power,
                seeds=[args.seed+1009*j for j in range(args.replicates)],
                pilot_power=args.pilot_power, pilot_seed=args.pilot_seed,
                metric_max_samples=args.metric_max_samples,
                batch_size=args.batch_size, energy_mode=args.energy_mode)
    result.update(input=str(Path(args.input).resolve()), source_key=args.key,
                  model=model.parameter_metadata(theta),
                  status='independent_scramble_gradient_refresh_completed')
    Path(args.output).write_text(json.dumps(_json_value(result), indent=2)+'\n')
    print(json.dumps(_json_value({key: result[key] for key in
                ['energy', 'energy_se', 'gradient', 'gradient_se', 'wall_seconds']})), flush=True)


if __name__ == '__main__':
    main()
