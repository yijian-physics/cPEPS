"""Persistent Metropolis-corrected HMC for the interacting auxiliary measure.

The target in whitened coordinates is exp(-z.z/2-S_theta(z)). Gaussian
rotations are exact; nonlinear kicks are Metropolis corrected. Parameters may
change between calls, never within a production call. No importance weights
or fitted Gaussian controls appear in this sampler.
"""
from __future__ import annotations

import time
import numpy as np
from general_aux_hmc import diagnostic as _diagnostic


def diagnostic(series):
    """The shared mixing diagnostic, with an explicit constant-series case."""
    series = np.asarray(series, dtype=float)
    if np.ptp(series) <= np.finfo(float).eps*max(1., float(np.max(np.abs(series)))):
        return dict(split_Rhat=1., integrated_autocorrelation_trajectories=1.,
                    effective_samples=int(series.size), acf_first_12=[1.]+[0.]*min(11, len(series)-1),
                    positive_pair_window_lag=0, constant_series=True,
                    diagnostic_scope='A constant observable cannot diagnose mixing.')
    return _diagnostic(series)


class PersistentHMC:
    def __init__(self, model, theta, *, chains=12, seed=41001,
                 step_size=.25, trajectory_steps=8, state=None):
        self.model = model
        self.chains = int(chains)
        self.seed = int(seed)
        self.step_size = float(step_size)
        self.trajectory_steps = int(trajectory_steps)
        seeds = np.random.SeedSequence(seed).spawn(self.chains+1)
        self.rngs = [np.random.default_rng(s) for s in seeds[:-1]]
        self.schedule_rng = np.random.default_rng(seeds[-1])
        shape = (2, model.channels, model.n)
        self.z = np.stack([rng.normal(size=shape) for rng in self.rngs])
        scales = np.linspace(.5, 2., self.chains)
        self.z[:, 0, :, 0] *= scales[:, None]
        self.theta = None
        self.total_trajectories = 0
        if state is not None:
            self.load_state(state)
        self.set_theta(theta)

    def set_theta(self, theta):
        """Set a fixed target and refresh its cached action/gradient.

        Reusing z is a warm start, not a proof of equilibrium under a new
        target. The caller must supply burn trajectories after a change.
        """
        theta = np.asarray(theta, dtype=float).copy()
        old = self.theta
        try:
            action, gradient = self.model.action_and_grad_z(self.z, theta)
            if not (np.all(np.isfinite(action)) and np.all(np.isfinite(gradient))):
                raise FloatingPointError('Nonfinite action/force at the proposed target')
        except Exception:
            if old is not None:
                self.model.freeze_parameters(old)
            raise
        self.theta = theta
        self.action = action
        self.gradient = gradient

    def trajectory(self, steps=None):
        if steps is None:
            steps = int(self.schedule_rng.integers(max(2, self.trajectory_steps-2),
                                                   self.trajectory_steps+3))
        q = self.z.copy()
        p = np.stack([rng.normal(size=q.shape[1:]) for rng in self.rngs])
        old_h = .5*np.sum(q*q+p*p, axis=(1, 2, 3))+self.action
        h = self.step_size
        p -= .5*h*self.gradient
        cosine, sine = np.cos(h), np.sin(h)
        with np.errstate(over='ignore', invalid='ignore'):
            for i in range(steps):
                oldq = q
                q = cosine*q+sine*p
                p = cosine*p-sine*oldq
                action, gradient = self.model.action_and_grad_z(q, self.theta)
                p -= h*(.5 if i == steps-1 else 1.)*gradient
            delta = .5*np.sum(q*q+p*p, axis=(1, 2, 3))+action-old_h
            probability = np.where(np.isfinite(delta),
                                   np.exp(np.minimum(0., -delta)), 0.)
        accepted = np.array([rng.random() for rng in self.rngs]) < probability
        mask = accepted[:, None, None, None]
        self.z = np.where(mask, q, self.z)
        self.gradient = np.where(mask, gradient, self.gradient)
        self.action = np.where(accepted, action, self.action)
        self.total_trajectories += 1
        return accepted, probability, delta

    def sample(self, theta=None, *, draws=1024, burn=0, adapt=0, thin=1,
               target_acceptance=.85, progress=None):
        """Return z[draw,chain,replica,field,harmonic] and mixing metadata."""
        if adapt < 0 or adapt > burn:
            raise ValueError('Step adaptation must be confined to burn trajectories')
        if draws < 4 or thin < 1:
            raise ValueError('Need at least four stored draws and positive thinning')
        changed = theta is not None and not np.array_equal(np.asarray(theta), self.theta)
        if theta is not None:
            self.set_theta(theta)
        started = time.perf_counter()
        history = []
        for i in range(burn):
            accepted, probability, delta = self.trajectory()
            if i < adapt:
                update = .5*(float(probability.mean())-target_acceptance)/np.sqrt(i+10)
                self.step_size = float(np.clip(self.step_size*np.exp(update), .005, .65))
            if i+1 in {adapt, burn}:
                history.append(dict(burn=i+1, step_size=self.step_size,
                                    acceptance_probability=float(probability.mean())))
        samples = np.empty((draws, *self.z.shape))
        actions = np.empty((draws, self.chains))
        radius2 = np.empty_like(actions)
        accept_count = np.zeros(self.chains)
        prob_sum = np.zeros(self.chains)
        nonfinite = 0
        max_delta = 0.
        for i in range(draws):
            for _ in range(thin):
                accepted, probability, delta = self.trajectory()
                accept_count += accepted
                prob_sum += probability
                nonfinite += int(np.count_nonzero(~np.isfinite(delta)))
                finite_delta = np.abs(delta[np.isfinite(delta)])
                if len(finite_delta):
                    max_delta = max(max_delta, float(finite_delta.max()))
            samples[i] = self.z
            actions[i] = self.action
            radius2[i] = np.sum(self.z*self.z, axis=(1, 2, 3))
            if progress is not None and ((i+1) % 128 == 0 or i+1 == draws):
                progress(dict(draws=i+1, seconds=time.perf_counter()-started,
                              mean_acceptance=float(accept_count.mean()/((i+1)*thin))))
        info = dict(target='exp[-z.z/2-S_theta(z)]', chains=self.chains,
                    seed=self.seed, draws_per_chain=int(draws), thinning=int(thin),
                    burn_trajectories=int(burn), adaptation_trajectories=int(adapt),
                    target_changed=bool(changed), final_step_size=self.step_size,
                    trajectory_steps_range=[max(2, self.trajectory_steps-2), self.trajectory_steps+2],
                    independent_momentum_random_streams=True,
                    shared_random_trajectory_length_schedule=True,
                    acceptance_by_chain=(accept_count/(draws*thin)).tolist(),
                    acceptance_probability_by_chain=(prob_sum/(draws*thin)).tolist(),
                    nonfinite_proposals_rejected=nonfinite,
                    maximum_finite_Hamiltonian_change=max_delta,
                    action_diagnostic=diagnostic(actions),
                    reference_radius_squared_diagnostic=diagnostic(radius2),
                    burn_history=history, wall_seconds=time.perf_counter()-started,
                    total_trajectories=self.total_trajectories)
        return dict(z=samples, diagnostics=info)

    def state_dict(self):
        return dict(z=self.z.copy(), theta=self.theta.copy() if self.theta is not None else None,
                    step_size=self.step_size, trajectory_steps=self.trajectory_steps,
                    total_trajectories=self.total_trajectories, chains=self.chains,
                    seed=self.seed, rng_states=[rng.bit_generator.state for rng in self.rngs],
                    schedule_rng_state=self.schedule_rng.bit_generator.state)

    def load_state(self, state):
        z = np.asarray(state['z'], dtype=float)
        expected = (self.chains, 2, self.model.channels, self.model.n)
        if z.shape != expected:
            raise ValueError(f'Warm-chain shape {z.shape} does not match {expected}')
        self.z = z.copy()
        self.step_size = float(state['step_size'])
        self.trajectory_steps = int(state['trajectory_steps'])
        self.total_trajectories = int(state.get('total_trajectories', 0))
        for rng, value in zip(self.rngs, state['rng_states']):
            rng.bit_generator.state = value
        self.schedule_rng.bit_generator.state = state['schedule_rng_state']
        if state.get('theta') is not None:
            self.set_theta(state['theta'])


InteractingSampler = PersistentHMC
