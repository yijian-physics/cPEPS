"""Direct-target physical-energy gradients with an exact quartic Stein estimator.

For whitened z, E=<e_theta>_p and p ∝ exp[-z²/2-S_theta(z)]. Therefore
g=<partial_theta e>-Cov(e,partial_theta S), including changes of the whitening
map. Cov(dS) is exposed as an auxiliary-coordinate diagnostic only; it is NOT
the physical quantum stochastic-reconfiguration metric.
"""
from __future__ import annotations

import time
import numpy as np
from optimizer_sampling import diagnostic


def _inner(model, theta):
    model.freeze_parameters(theta)
    if hasattr(type(model), 'split') and hasattr(model, 'inner'):
        return model.inner, np.asarray(model.split(theta)[0], dtype=float)
    return model, np.asarray(theta, dtype=float)


def _chunk_insertions(model, theta, z, derivatives=False, observables=False):
    inner, base = _inner(model, theta)
    a = inner.gaussian(base[0])
    coefficients = inner.action_coefficients(base).copy()
    coefficients[inner.ndirections:] = 0.
    t = np.einsum('nij,bjn->bin', a['chol'], z[:, 0])
    d = np.einsum('nij,bjn->bin', a['minus_chol'], z[:, 1])
    x, xp = (t+d)/np.sqrt(2), (t-d)/np.sqrt(2)
    Sf, Hf, Hpf = inner._features(x, xp, physical_responses=a['physical_responses'])
    Sf[:, inner.ndirections:] = 0.
    Hf[:, inner.ndirections:] = 0.
    Hpf[:, inner.ndirections:] = 0.
    S = Sf@coefficients
    h = np.einsum('ban,a->bn', Hf, coefficients)
    hp = np.einsum('ban,a->bn', Hpf, coefficients)
    m = np.sum(inner.gamma*t, axis=1)/(np.sqrt(2)*a['B'])
    v = (m*inner.F)@inner.Y
    v2 = v*v
    v2int, v4int = v2@inner.w, (v2*v2)@inner.w
    normal2 = v2int+inner.area*a['cs']
    normal4 = v4int+6*a['cs']*v2int+3*inner.area*a['cs']**2
    free = a['eg']+.5*np.sum(a['D']*(m*m-a['P']/(2*a['alpha']*a['B'])), axis=1)
    ebase = free+inner.p.r/2*normal2+inner.p.g/24*normal4
    kinetic_raw = .5*np.sum(inner.A*h*hp, axis=1)
    # This is the Gaussian auxiliary score contracted with the physical source.
    difference_source = np.sum(inner.gamma*d, axis=1)/np.sqrt(2)
    u = a['alpha']*m+difference_source
    up = a['alpha']*m-difference_source
    kinetic_stein = -.25*np.sum(inner.A*(hp*u+h*up), axis=1)
    out = dict(S=S, e_raw=ebase+kinetic_raw, e_quartic_stein=ebase+kinetic_stein,
               ebase=ebase,
               known_gaussian_quartic_stein=float(a['eg']+inner.area*(inner.p.r*a['dc']/2
                                                                    +inner.p.g*a['dc']**2/8)))
    if derivatives:
        jac = inner.action_parameter_jacobian(base)[:, :6]
        dS = Sf@jac
        de_raw = .5*np.einsum('n,ban,bn->ba', inner.A, Hf, hp)
        de_raw += .5*np.einsum('n,bn,ban->ba', inner.A, h, Hpf)
        de_stein = -.25*np.einsum('n,ban,bn->ba', inner.A, Hpf, u)
        de_stein -= .25*np.einsum('n,ban,bn->ba', inner.A, Hf, up)
        out.update(dS_quartic=dS, de_raw_quartic=de_raw@jac,
                   de_quartic_stein_quartic=de_stein@jac)
    if observables:
        var0, m0 = 1/(2*a['B'][0]), m[:, 0]
        out.update(m2=m0*m0+var0, m4=m0**4+6*var0*m0*m0+3*var0**2,
                   m0=m0, normal2=normal2, normal4=normal4)
    return out


def _gaussian_pathwise_data(model, theta, fd_step):
    """Differentiate only small Gaussian arrays; sphere fields are untouched."""
    inner, base = _inner(model, theta)
    names = ('chol', 'minus_chol', 'alpha', 'P', 'B', 'D', 'eg', 'dc', 'cs',
             'physical_responses')
    a = inner.gaussian(base[0])
    baseline = {name: np.asarray(a[name]).copy() for name in names}
    indices = [0, 1]+list(range(8, len(theta)))
    partials, steps = {name: [] for name in names}, {}
    try:
        for j in indices:
            step = fd_step*max(1., abs(theta[j]))
            for attempt in range(12):
                plus, minus = theta.copy(), theta.copy()
                plus[j] += step
                minus[j] -= step
                try:
                    ip, bp = _inner(model, plus)
                    positive = {name: np.asarray(ip.gaussian(bp[0])[name]).copy() for name in names}
                    im, bm = _inner(model, minus)
                    negative = {name: np.asarray(im.gaussian(bm[0])[name]).copy() for name in names}
                    break
                except (ValueError, np.linalg.LinAlgError):
                    step *= .5
            else:
                raise ValueError(f'No Gaussian-array derivative for parameter {j}')
            for name in names:
                partials[name].append((positive[name]-negative[name])/(2*step))
            steps[str(j)] = step
    finally:
        model.freeze_parameters(theta)
        model.gaussian(theta[0])
    return baseline, {name: np.asarray(value) for name, value in partials.items()}, indices, steps


def _chunk_pathwise(model, theta, z, data, observables=False):
    """Adjoint contraction of exact field derivatives with Gaussian tangents.

    Expensive sphere transforms depend on the two auxiliary fields and the two
    energy insertions, not on the eleven optimization coordinates. The final
    contraction with parameter tangents occurs in harmonic space.
    """
    inner, base = _inner(model, theta)
    a, da, indices, _ = data
    batch, tangents = len(z), len(indices)
    directions = inner.directions
    kappas = inner.action_coefficients(base)[:inner.ndirections]
    jac = inner.action_parameter_jacobian(base)[:inner.ndirections, :6]
    beta4 = inner.beta**4
    def transform(values, matrix):
        # A single BLAS matrix product is much faster than thousands of tiny
        # batched products with the same harmonic transform matrix.
        return (values.reshape(-1, values.shape[-1])@matrix).reshape(*values.shape[:-1], matrix.shape[-1])
    t = np.einsum('nij,bjn->bin', a['chol'], z[:, 0])
    d = np.einsum('nij,bjn->bin', a['minus_chol'], z[:, 1])
    dt = np.einsum('pnij,bjn->bpin', da['chol'], z[:, 0])
    dd = np.einsum('pnij,bjn->bpin', da['minus_chol'], z[:, 1])
    x, xp = (t+d)/np.sqrt(2), (t-d)/np.sqrt(2)
    dx, dxp = (dt+dd)/np.sqrt(2), (dt-dd)/np.sqrt(2)
    fields, fieldsp = transform(x, inner.Y), transform(xp, inner.Y)
    local_gradient, local_gradientp = np.zeros_like(fields), np.zeros_like(fieldsp)
    local_hessian = np.zeros((batch, inner.channels, inner.channels, fields.shape[-1]))
    local_hessianp = np.zeros_like(local_hessian)
    S, dS_quartic = np.zeros(batch), np.zeros((batch, 6))
    polynomials, polynomialsp = [], []
    for k, (direction, C) in enumerate(zip(directions, inner.direction_covariances)):
        y, yp = np.einsum('i,biq->bq', direction, fields), np.einsum('i,biq->bq', direction, fieldsp)
        y2, yp2 = y*y, yp*yp
        polynomial, polynomialp = (y*y2-3*C*y)/(6*beta4), (yp*yp2-3*C*yp)/(6*beta4)
        polynomials.append(polynomial)
        polynomialsp.append(polynomialp)
        feature = ((y2*y2+yp2*yp2-6*C*(y2+yp2))@inner.w)/(24*beta4)
        S += kappas[k]*feature
        dS_quartic += feature[:, None]*jac[k]
        local_gradient += kappas[k]*direction[None, :, None]*polynomial[:, None, :]
        local_gradientp += kappas[k]*direction[None, :, None]*polynomialp[:, None, :]
        outer = np.outer(direction, direction)
        local_hessian += kappas[k]*outer[None, :, :, None]*(y2-C)[:, None, None, :]/(2*beta4)
        local_hessianp += kappas[k]*outer[None, :, :, None]*(yp2-C)[:, None, None, :]/(2*beta4)
    harmonic_gradient = transform(local_gradient*inner.w, inner.Y.T)
    harmonic_gradientp = transform(local_gradientp*inner.w, inner.Y.T)
    h = np.einsum('in,bin->bn', a['physical_responses'], harmonic_gradient)
    hp = np.einsum('in,bin->bn', a['physical_responses'], harmonic_gradientp)
    dS_gaussian = np.einsum('bin,bpin->bp', harmonic_gradient, dx)
    dS_gaussian += np.einsum('bin,bpin->bp', harmonic_gradientp, dxp)
    m = np.einsum('in,bin->bn', inner.gamma, t)/(np.sqrt(2)*a['B'])
    dm = np.einsum('in,bpin->bpn', inner.gamma, dt)/(np.sqrt(2)*a['B'])-m[:, None, :]*da['B']/a['B']
    v = (m*inner.F)@inner.Y
    v2 = v*v
    I2, I4 = v2@inner.w, (v2*v2)@inner.w
    normal2 = I2+inner.area*a['cs']
    normal4 = I4+6*a['cs']*I2+3*inner.area*a['cs']**2
    variance = a['P']/(2*a['alpha']*a['B'])
    dvariance = da['P']/(2*a['alpha']*a['B'])-variance*(da['alpha']/a['alpha']+da['B']/a['B'])
    centered_m2 = m*m-variance
    free = a['eg']+.5*np.sum(a['D']*centered_m2, axis=1)
    ebase = free+inner.p.r/2*normal2+inner.p.g/24*normal4
    # Reverse derivative through the physical mean needs one transform only.
    potential_derivative = ((inner.p.r+inner.p.g*a['cs']/2)*v+inner.p.g/6*v*v2)
    mean_derivative = a['D']*m+(potential_derivative*inner.w)@inner.Y.T*inner.F
    debase = da['eg']+.5*np.sum(da['D']*centered_m2[:, None, :]-a['D']*dvariance, axis=2)
    debase += np.einsum('bn,bpn->bp', mean_derivative, dm)
    debase += (inner.p.r*inner.area/2+inner.p.g/4*(I2[:, None]+inner.area*a['cs']))*da['cs']
    difference = np.einsum('in,bin->bn', inner.gamma, d)/np.sqrt(2)
    ddifference = np.einsum('in,bpin->bpn', inner.gamma, dd)/np.sqrt(2)
    u, up = a['alpha']*m+difference, a['alpha']*m-difference
    du = da['alpha']*m[:, None, :]+a['alpha']*dm+ddifference
    dup = da['alpha']*m[:, None, :]+a['alpha']*dm-ddifference
    kinetic_raw = .5*np.sum(inner.A*h*hp, axis=1)
    kinetic_stein = -.25*np.sum(inner.A*(hp*u+h*up), axis=1)
    # Energy axis is [raw, quartic Stein]. h and h-prime have separate adjoints.
    adjoint_h = np.stack([.5*inner.A*hp, -.25*inner.A*up], axis=1)
    adjoint_hp = np.stack([.5*inner.A*h, -.25*inner.A*u], axis=1)
    local_adjoint = transform(adjoint_h[:, :, None, :]*a['physical_responses'], inner.Y)
    local_adjointp = transform(adjoint_hp[:, :, None, :]*a['physical_responses'], inner.Y)
    coordinate_adjoint = np.einsum('bijq,beiq->bejq', local_hessian, local_adjoint)
    coordinate_adjointp = np.einsum('bijq,beiq->bejq', local_hessianp, local_adjointp)
    harmonic_adjoint = transform(coordinate_adjoint*inner.w, inner.Y.T)
    harmonic_adjointp = transform(coordinate_adjointp*inner.w, inner.Y.T)
    dkinetic = np.einsum('bein,bpin->bep', harmonic_adjoint, dx)
    dkinetic += np.einsum('bein,bpin->bep', harmonic_adjointp, dxp)
    response_derivative = np.einsum('pin,bin->bpn', da['physical_responses'], harmonic_gradient)
    response_derivativep = np.einsum('pin,bin->bpn', da['physical_responses'], harmonic_gradientp)
    dkinetic += np.einsum('ben,bpn->bep', adjoint_h, response_derivative)
    dkinetic += np.einsum('ben,bpn->bep', adjoint_hp, response_derivativep)
    dkinetic[:, 1] -= .25*np.sum(inner.A*(hp[:, None, :]*du+h[:, None, :]*dup), axis=2)
    de_quartic = np.zeros((batch, 2, 6))
    for k, direction in enumerate(directions):
        direction_adjoint = np.einsum('i,beiq->beq', direction, local_adjoint)
        direction_adjointp = np.einsum('i,beiq->beq', direction, local_adjointp)
        derivative = (direction_adjoint*polynomials[k][:, None, :]
                       +direction_adjointp*polynomialsp[k][:, None, :])@inner.w
        de_quartic += derivative[:, :, None]*jac[k]
    dS, de_raw, de_stein = [np.zeros((batch, len(theta))) for _ in range(3)]
    dS[:, 2:8], dS[:, indices] = dS_quartic, dS_gaussian
    de_raw[:, 2:8], de_stein[:, 2:8] = de_quartic[:, 0], de_quartic[:, 1]
    de_raw[:, indices], de_stein[:, indices] = debase+dkinetic[:, 0], debase+dkinetic[:, 1]
    out = dict(S=S, e_raw=ebase+kinetic_raw, e_quartic_stein=ebase+kinetic_stein,
               ebase=ebase, dS=dS, de_raw=de_raw, de_quartic_stein=de_stein,
               known_gaussian_quartic_stein=float(a['eg']+inner.area*(inner.p.r*a['dc']/2+inner.p.g*a['dc']**2/8)))
    if observables:
        var0, m0 = 1/(2*a['B'][0]), m[:, 0]
        out.update(m2=m0*m0+var0, m4=m0**4+6*var0*m0*m0+3*var0**2,
                   m0=m0, normal2=normal2, normal4=normal4)
    return out


def evaluate_samples(model, theta, z, *, derivatives=True, energy_mode='raw',
                     batch_size=512, fd_step=1e-5, observables=True,
                     derivative_method='pathwise'):
    """Per-sample insertions and derivatives at fixed whitened coordinates.

    z may be flat [sample,2,field,harmonic] or [time,chain,2,field,harmonic].
    For core11, Gaussian/T derivatives use tiny Gaussian-array differences then
    analytic field tangents, and B derivatives are analytic. Response14 uses
    common-z insertion differences. derivative_method='finite_difference' keeps
    the slower independent comparison path. Both energy identities are returned.
    """
    if energy_mode not in ('raw', 'quartic_stein'):
        raise ValueError('energy_mode must be raw or quartic_stein')
    theta = np.asarray(theta, dtype=float)
    z = np.asarray(z, dtype=float)
    sample_shape = z.shape[:-3]
    flat = z.reshape(-1, *z.shape[-3:])
    n, count = len(flat), len(theta)
    started = time.perf_counter()
    if derivative_method not in ('pathwise', 'finite_difference'):
        raise ValueError('Unknown derivative method')

    def evaluate_at(point, with_derivatives=False, with_observables=False):
        collected = {}
        known = None
        for first in range(0, n, batch_size):
            block = _chunk_insertions(model, point, flat[first:first+batch_size],
                                      with_derivatives, with_observables)
            known = block.pop('known_gaussian_quartic_stein')
            for key, value in block.items():
                collected.setdefault(key, []).append(value)
        return {key: np.concatenate(value) for key, value in collected.items()}, known

    fast = derivatives and count == 11 and derivative_method == 'pathwise'
    if fast:
        data = _gaussian_pathwise_data(model, theta, fd_step)
        collected = {}
        known = None
        for first in range(0, n, batch_size):
            chunk = _chunk_pathwise(model, theta, flat[first:first+batch_size], data, observables)
            known = chunk.pop('known_gaussian_quartic_stein')
            for key, value in chunk.items():
                collected.setdefault(key, []).append(value)
        result = {key: np.concatenate(value) for key, value in collected.items()}
        steps = data[3]
        result['de'] = result['de_raw'] if energy_mode == 'raw' else result['de_quartic_stein']
    else:
        result, known = evaluate_at(theta, derivatives, observables)
        steps = {}
    if derivatives and not fast:
        dS, de_raw, de_stein = [np.zeros((n, count)) for _ in range(3)]
        dS[:, 2:8] = result.pop('dS_quartic')
        de_raw[:, 2:8] = result.pop('de_raw_quartic')
        de_stein[:, 2:8] = result.pop('de_quartic_stein_quartic')
        indices = [0, 1]+list(range(8, count))
        try:
            for index in indices:
                step = fd_step*max(1., abs(theta[index]))
                for attempt in range(12):
                    plus, minus = theta.copy(), theta.copy()
                    plus[index] += step
                    minus[index] -= step
                    try:
                        # Check the covariance domain before expensive arrays.
                        _inner(model, plus)[0].gaussian(plus[0])
                        _inner(model, minus)[0].gaussian(minus[0])
                        break
                    except (ValueError, np.linalg.LinAlgError):
                        step *= .5
                else:
                    raise ValueError(f'No two-sided finite difference for parameter {index}')
                positive, _ = evaluate_at(plus)
                negative, _ = evaluate_at(minus)
                dS[:, index] = (positive['S']-negative['S'])/(2*step)
                de_raw[:, index] = (positive['e_raw']-negative['e_raw'])/(2*step)
                de_stein[:, index] = (positive['e_quartic_stein']-negative['e_quartic_stein'])/(2*step)
                steps[str(index)] = step
        finally:
            model.freeze_parameters(theta)
            model.gaussian(theta[0])
        result.update(dS=dS, de_raw=de_raw, de_quartic_stein=de_stein,
                      de=de_raw if energy_mode == 'raw' else de_stein)
    result['e'] = result['e_raw'] if energy_mode == 'raw' else result['e_quartic_stein']
    result['stein_kinetic_difference'] = result['e_raw']-result['e_quartic_stein']
    if any(not np.all(np.isfinite(value)) for value in result.values()):
        raise FloatingPointError('Nonfinite physical insertion or derivative')
    result.update(sample_shape=sample_shape, energy_mode=energy_mode,
                  known_gaussian_quartic_stein=known,
                  finite_difference_steps=steps, wall_seconds=time.perf_counter()-started,
                  derivative_method='Gaussian-array finite differences plus analytic field tangents' if fast else 'analytic quartic plus paired insertion finite differences')
    return result


def _summary_from_sufficient(mean, parameters):
    e = mean[0]
    de = mean[1:1+parameters]
    score = mean[1+parameters:1+2*parameters]
    es = mean[1+2*parameters:1+3*parameters]
    return np.r_[e, de-es+e*score]


def estimate_from_arrays(arrays, *, block_size=32, energy_mode=None):
    """Block jackknife energy/gradient and covariance of gradient uncertainty.

    The leave-block-out statistic recomputes the covariance term, rather than
    treating the fitted sample mean of e as an exact constant. Chain/time blocks
    must be long compared with measured autocorrelation for these SEs to apply.
    """
    mode = arrays['energy_mode'] if energy_mode is None else energy_mode
    e = np.asarray(arrays['e_'+mode])
    de, score = np.asarray(arrays['de_'+mode]), np.asarray(arrays['dS'])
    n, parameters = de.shape
    shape = arrays['sample_shape']
    if len(shape) == 2:
        draws, chains = shape
    elif len(shape) == 1:
        draws, chains = shape[0], 1
    else:
        raise ValueError('Need [time,chain] or one sample dimension')
    sufficient = np.column_stack([e, de, score, e[:, None]*score])
    nblocks = draws//block_size
    if nblocks < 2:
        raise ValueError('Need at least two time blocks per chain')
    used = nblocks*block_size
    sufficient = sufficient.reshape(draws, chains, -1)[:used]
    blocks = sufficient.reshape(nblocks, block_size, chains, -1).mean(axis=1).reshape(nblocks*chains, -1)
    mean = blocks.mean(axis=0)
    value = _summary_from_sufficient(mean, parameters)
    m = len(blocks)
    jack = np.stack([_summary_from_sufficient((m*mean-row)/(m-1), parameters) for row in blocks])
    jack_mean = jack.mean(axis=0)
    centered = jack-jack_mean
    covariance = (m-1)/m*(centered.T@centered)
    correction = m*value-(m-1)*jack_mean
    influence = de-(e-e.mean())[:, None]*(score-score.mean(axis=0))
    gradient_series = influence.reshape(draws, chains, parameters)
    energy_series = e.reshape(draws, chains)
    metric_score = score-score.mean(axis=0)
    metric = metric_score.T@metric_score/n
    energy_diagnostic = diagnostic(energy_series)
    gradient_diagnostics = [diagnostic(gradient_series[:, :, j]) for j in range(parameters)]
    result = dict(energy=float(value[0]), energy_se=float(np.sqrt(max(covariance[0, 0], 0.))),
                  gradient=value[1:], gradient_se=np.sqrt(np.maximum(np.diag(covariance)[1:], 0.)),
                  energy_gradient_sampling_covariance=covariance,
                  gradient_sampling_covariance=covariance[1:, 1:],
                  jackknife_bias_corrected_energy=float(correction[0]),
                  jackknife_bias_corrected_gradient=correction[1:],
                  jackknife_energy_gradient_values=jack,
                  block_sufficient_means=blocks,
                  block_energy_gradient_pseudovalues=m*value-(m-1)*jack,
                  gradient_influence=influence,
                  score_mean=score.mean(axis=0), fixed_z_score_covariance=metric,
                  metric_scope='Auxiliary fixed-whitened-coordinate density Fisher; not physical quantum SR and not adequate alone for Gaussian directions.',
                  energy_diagnostic=energy_diagnostic,
                  gradient_diagnostics=gradient_diagnostics,
                  samples=n, used_samples=used*chains, chains=chains,
                  block_size=int(block_size), blocks=m, energy_mode=mode,
                  uncertainty_scope='Markov-chain block jackknife; autocorrelation and burn/mixing checks remain necessary.')
    if 'm2' in arrays:
        obs = np.column_stack([arrays['m2'], arrays['m4']]).reshape(draws, chains, 2)[:used]
        obsblocks = obs.reshape(nblocks, block_size, chains, 2).mean(axis=1).reshape(m, 2)
        om = obsblocks.mean(axis=0)
        obinder = 1-om[1]/(3*om[0]**2)
        leave = (m*om-obsblocks)/(m-1)
        jb = 1-leave[:, 1]/(3*leave[:, 0]**2)
        result['observables'] = dict(phi00_second=float(om[0]), phi00_fourth=float(om[1]),
             binder=float(obinder), binder_se=float(np.sqrt((m-1)*np.mean((jb-jb.mean())**2))))
        binder_influence = (2*om[1]/(3*om[0]**3)*(obs[:, :, 0]-om[0])
                            -(obs[:, :, 1]-om[1])/(3*om[0]**2))
        result['observable_diagnostics'] = dict(
            phi00_second=diagnostic(obs[:, :, 0]), phi00_fourth=diagnostic(obs[:, :, 1]),
            binder_linearized=diagnostic(binder_influence))
        if 'm0' in arrays:
            result['observable_diagnostics']['phi00_conditional_mean'] = diagnostic(
                np.asarray(arrays['m0']).reshape(draws, chains)[:used])
    return result


def estimate_batch(model, theta, z, *, block_size=32, energy_mode='raw',
                   batch_size=512, fd_step=1e-5, return_arrays=True):
    arrays = evaluate_samples(model, theta, z, derivatives=True, energy_mode=energy_mode,
                              batch_size=batch_size, fd_step=fd_step)
    result = estimate_from_arrays(arrays, block_size=block_size)
    result['evaluation_seconds'] = arrays['wall_seconds']
    result['finite_difference_steps'] = arrays['finite_difference_steps']
    if return_arrays:
        result['arrays'] = arrays
    return result


def fixed_auxiliary_fisher(model, theta, z, *, batch_size=512, fd_step=1e-5,
                           arrays=None, return_scores=True, derivative_method='pathwise'):
    """Classical auxiliary-density Fisher at fixed *unwhitened* (t,d).

    This is a useful coordinate-aware optimization preconditioner. It is not
    identified with the physical Fubini--Study metric. Its Gaussian directions
    remain nonzero when the quartic action vanishes, unlike Cov(dS|fixed z).

    Covariance removes the parameter-only covariance determinants and partition
    function score. Therefore it suffices to differentiate 0.5*z_theta²+S_theta
    after mapping the same unwhitened (t,d) into each perturbed whitening map.
    """
    if derivative_method not in ('pathwise', 'finite_difference'):
        raise ValueError('Unknown metric derivative method')
    theta = np.asarray(theta, dtype=float)
    z = np.asarray(z, dtype=float)
    flat = z.reshape(-1, *z.shape[-3:])
    n, parameters = len(flat), len(theta)
    started = time.perf_counter()
    inner, base = _inner(model, theta)
    gaussian = inner.gaussian(base[0])
    plus_chol, minus_chol = gaussian['chol'].copy(), gaussian['minus_chol'].copy()
    score = np.empty((n, parameters))
    if arrays is not None:
        score[:, 2:8] = arrays['dS'][:, 2:8]
    else:
        for first in range(0, n, batch_size):
            current = _chunk_insertions(model, theta, flat[first:first+batch_size], derivatives=True)
            score[first:first+batch_size, 2:8] = current['dS_quartic']
    steps = {}

    fast = parameters == 11 and derivative_method == 'pathwise'
    if fast:
        data = _gaussian_pathwise_data(model, theta, fd_step)
        baseline, partials, indices, steps = data
        # At fixed (t,d), the quartic potential has no dependence on Gaussian/T
        # coordinates. Only the Gaussian measure changes. Parameter-only log
        # determinant terms cancel from the centered score covariance.
        plus_transport = np.linalg.solve(baseline['chol'][None, ...], partials['chol'])
        minus_transport = np.linalg.solve(baseline['minus_chol'][None, ...], partials['minus_chol'])
        for first in range(0, n, batch_size):
            current = flat[first:first+batch_size]
            plus_change = np.einsum('pnij,bjn->bpin', plus_transport, current[:, 0])
            minus_change = np.einsum('pnij,bjn->bpin', minus_transport, current[:, 1])
            score[first:first+batch_size, indices] = -np.einsum('bin,bpin->bp', current[:, 0], plus_change)
            score[first:first+batch_size, indices] -= np.einsum('bin,bpin->bp', current[:, 1], minus_change)

    def negative_log_density_at(point):
        current, base_point = _inner(model, point)
        transformed = current.gaussian(base_point[0])
        result = np.empty(n)
        for first in range(0, n, batch_size):
            zb = flat[first:first+batch_size]
            t = np.einsum('nij,bjn->bin', plus_chol, zb[:, 0])
            d = np.einsum('nij,bjn->bin', minus_chol, zb[:, 1])
            zt = np.linalg.solve(transformed['chol'], t.transpose(2, 1, 0)).transpose(2, 1, 0)
            zd = np.linalg.solve(transformed['minus_chol'], d.transpose(2, 1, 0)).transpose(2, 1, 0)
            mapped = np.stack([zt, zd], axis=1)
            action = model.action_and_grad_z(mapped, point)[0]
            result[first:first+batch_size] = .5*np.sum(mapped*mapped, axis=(1, 2, 3))+action
        return result

    try:
        for index in ([] if fast else [0, 1]+list(range(8, parameters))):
            step = fd_step*max(1., abs(theta[index]))
            for attempt in range(12):
                plus, minus = theta.copy(), theta.copy()
                plus[index] += step
                minus[index] -= step
                try:
                    _inner(model, plus)[0].gaussian(plus[0])
                    _inner(model, minus)[0].gaussian(minus[0])
                    break
                except (ValueError, np.linalg.LinAlgError):
                    step *= .5
            else:
                raise ValueError(f'No two-sided Fisher difference for parameter {index}')
            score[:, index] = (negative_log_density_at(plus)-negative_log_density_at(minus))/(2*step)
            steps[str(index)] = step
    finally:
        model.freeze_parameters(theta)
        model.gaussian(theta[0])
    if not np.all(np.isfinite(score)):
        raise FloatingPointError('Nonfinite fixed-auxiliary score')
    centered = score-score.mean(axis=0)
    fisher = centered.T@centered/n
    result = dict(fisher=fisher, score_mean_omitting_parameter_constants=score.mean(axis=0),
                  eigenvalues=np.linalg.eigvalsh(fisher), finite_difference_steps=steps,
                  metric_scope='Classical auxiliary-density Fisher at fixed unwhitened (t,d); an optimizer preconditioner, not physical quantum SR.',
                  derivative_method='Gaussian quadratic scores with tiny-array derivatives' if fast else 'paired fixed-auxiliary-density finite differences',
                  wall_seconds=time.perf_counter()-started)
    if return_scores:
        result['scores'] = score
    return result


def fixed_coordinate_fisher(model, theta, z, **kwargs):
    """Driver-compatible spelling for the fixed-(t,d) auxiliary Fisher."""
    result = fixed_auxiliary_fisher(model, theta, z, **kwargs)
    result['metric'] = result['fisher']
    return result
