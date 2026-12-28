import copy
import math

import jax
import numpy as np
import jax.numpy as jnp
import jax.random as jr
import tensorflow_probability.substrates.jax.bijectors as tfb
import tensorflow_probability.substrates.jax.distributions as tfd

from enum import Enum
from functools import partial
from typing import Any, Callable, NamedTuple, Optional, Tuple, Union, cast

from jax import jit, lax
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, Int, PyTree
from dynamax.utils.utils import pytree_sum
from dynamax.hidden_markov_model.inference import *
from dynamax.hidden_markov_model.models.abstractions import (
    HMM,
    HMMEmissions,
    HMMTransitions,
    HMMParameterSet,
    HMMPropertySet,
)
from dynamax.hidden_markov_model.models.initial import (
    StandardHMMInitialState,
    ParamsStandardHMMInitialState,
)
from dynamax.hidden_markov_model.models.transitions import ParamsStandardHMMTransitions
from dynamax.parameters import ParameterProperties

PRNGKeyT = Array
Scalar = Union[float, Float[Array, ""]]
IntScalar = Union[int, Int[Array, ""]]


def _normalize(u: Array, axis=0, eps=1e-15):
    u = jnp.where(u == 0, 0, jnp.where(u < eps, eps, u))
    c = u.sum(axis=axis)
    c = jnp.where(c == 0, 1, c)
    return u / c, c


def _condition_on(probs, ll):
    ll_max = ll.max()
    new_probs = probs * jnp.exp(ll - ll_max)
    new_probs, norm = _normalize(new_probs)
    log_norm = jnp.log(norm) + ll_max
    return new_probs, log_norm


def _predict(
    probs: Float[Array, " num states"], A: Float[Array, "num states num states"]
) -> Float[Array, "num states"]:
    return A.T @ probs


@partial(jit, static_argnames=["transition_fn"])
def hmm_backward_filter(
    transition_matrix: Optional[
        Union[
            Float[Array, "num_states num_states"],
            Float[Array, "num_timesteps_minus_1 num_states num_states"],
        ]
    ],
    log_likelihoods: Float[Array, "num_timesteps num_states"],
    transition_fn: Optional[Callable[[int], Float[Array, "num_states num_states"]]] = None,
) -> Tuple[Scalar, Float[Array, "num_timesteps num_states"]]:
    num_timesteps, num_states = log_likelihoods.shape

    def _step(carry, t):
        """Backward filtering step."""
        log_normalizer, backward_pred_probs = carry
        A = get_trans_mat(transition_matrix, transition_fn, t - 1)
        ll = log_likelihoods[t]
        backward_filt_probs, log_norm = _condition_on(backward_pred_probs, ll)
        log_normalizer += log_norm
        next_backward_pred_probs = _predict(backward_filt_probs, A.T)
        return (log_normalizer, next_backward_pred_probs), backward_pred_probs

    (log_normalizer, _), backward_pred_probs = lax.scan(
        _step, (0.0, jnp.ones(num_states)), jnp.arange(num_timesteps), reverse=True
    )
    return log_normalizer, backward_pred_probs


@partial(jit, static_argnames=["transition_fn"])
def hmm_filter(
    initial_distribution: Float[Array, " num_states"],
    transition_matrix: Optional[
        Union[
            Float[Array, "num_states num_states"],
            Float[Array, "num_timesteps_minus_1 num_states num_states"],
        ]
    ],
    log_likelihoods: Float[Array, "num_timesteps num_states"],
    transition_fn: Optional[Callable[[IntScalar], Float[Array, "num_states num_states"]]] = None,
) -> HMMPosteriorFiltered:
    num_timesteps, num_states = log_likelihoods.shape

    def _step(carry, t):
        log_normalizer, predicted_probs = carry
        A = get_trans_mat(transition_matrix, transition_fn, t)
        ll = log_likelihoods[t]
        filtered_probs, log_norm = _condition_on(predicted_probs, ll)
        log_normalizer += log_norm
        predicted_probs_next = _predict(filtered_probs, A)
        return (log_normalizer, predicted_probs_next), (filtered_probs, predicted_probs)

    carry = (0.0, initial_distribution)
    (log_normalizer, _), (filtered_probs, predicted_probs) = lax.scan(
        _step, carry, jnp.arange(num_timesteps)
    )

    post = HMMPosteriorFiltered(
        marginal_loglik=log_normalizer,
        filtered_probs=filtered_probs,
        predicted_probs=predicted_probs,
    )
    return post


@partial(jit, static_argnames=["transition_fn"])
def hmm_two_filter_smoother(
    initial_distribution: Float[Array, " num_states"],
    transition_matrix: Optional[
        Union[
            Float[Array, "num_states num_states"],
            Float[Array, "num_timesteps_minus_1 num_states num_states"],
        ]
    ],
    log_likelihoods: Float[Array, "num_timesteps num_states"],
    transition_fn: Optional[Callable[[IntScalar], Float[Array, "num_states num_states"]]] = None,
    compute_trans_probs: bool = True,
) -> HMMPosterior:
    post = hmm_filter(
        initial_distribution, transition_matrix, log_likelihoods, transition_fn
    )
    ll = post.marginal_loglik
    filtered_probs, predicted_probs = post.filtered_probs, post.predicted_probs

    _, backward_pred_probs = hmm_backward_filter(
        transition_matrix, log_likelihoods, transition_fn
    )

    smoothed_probs = filtered_probs * backward_pred_probs
    norm = smoothed_probs.sum(axis=1, keepdims=True)
    smoothed_probs /= norm

    posterior = HMMPosterior(
        marginal_loglik=ll,
        filtered_probs=filtered_probs,
        predicted_probs=predicted_probs,
        smoothed_probs=smoothed_probs,
        initial_probs=smoothed_probs[0],
    )

    if compute_trans_probs:
        trans_probs = compute_transition_probs(transition_matrix, posterior, transition_fn)
        posterior = posterior._replace(trans_probs=trans_probs)

    return posterior


BC_EPS = 1e-9
HELLINGER_EPS = 1e-6


def gaussian_bhattacharyya_coefficient(mu1, Sigma1, mu2, Sigma2, eps=BC_EPS):
    return jnp.exp(-gaussian_bhattacharyya_distance(mu1, Sigma1, mu2, Sigma2, eps))


def gaussian_bhattacharyya_distance(mu1, Sigma1, mu2, Sigma2, eps=BC_EPS):
    d = mu1.shape[0]
    Sigma_avg = 0.5 * (Sigma1 + Sigma2) + eps * jnp.eye(d)
    diff = mu1 - mu2
    _, logdet1 = jnp.linalg.slogdet(Sigma1 + eps * jnp.eye(d))
    _, logdet2 = jnp.linalg.slogdet(Sigma2 + eps * jnp.eye(d))
    _, logdet_avg = jnp.linalg.slogdet(Sigma_avg)
    log_coef = 0.25 * logdet1 + 0.25 * logdet2 - 0.5 * logdet_avg
    quad = diff @ jnp.linalg.solve(Sigma_avg, diff)
    return 0.125 * quad - log_coef


GL_NODES = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
GL_WEIGHTS = np.array([5 / 9, 8 / 9, 5 / 9])


def ehd_grid(Y):
    Y = np.asarray(Y, dtype=float).reshape(len(Y), -1)
    d = Y.shape[1]
    k = max(2, int(round(len(Y) ** (1 / (d + 2)))))
    axes = []
    for j in range(d):
        e = np.unique(np.quantile(Y[:, j], np.linspace(0, 1, k + 1)))
        if len(e) < 2:
            e = np.array([e[0] - 0.5, e[0] + 0.5])
        half, mid = 0.5 * np.diff(e), 0.5 * (e[1:] + e[:-1])
        axes.append(((mid[:, None] + half[:, None] * GL_NODES).ravel(),
                     (half[:, None] * GL_WEIGHTS).ravel(),
                     np.repeat(np.arange(len(e) - 1), len(GL_NODES)), len(e) - 1))
    mesh = lambda i: np.stack(np.meshgrid(*[a[i] for a in axes], indexing="ij"), -1).reshape(-1, d)
    shape = [a[3] for a in axes]
    cell = np.ravel_multi_index(mesh(2).T, shape)
    return (jnp.asarray(mesh(0), jnp.float32), jnp.asarray(np.prod(mesh(1), axis=1), jnp.float32),
            jnp.asarray(cell)), int(np.prod(shape))


def gaussian_cell_masses(mu, Sigma, grid, n_cells):
    pts, w, cell = grid
    dens = jnp.exp(jax.scipy.stats.multivariate_normal.logpdf(pts, mu, Sigma))
    m = jax.ops.segment_sum(w * dens, cell, num_segments=n_cells)
    return m / (jnp.sum(m) + 1e-30)


def gaussian_histogram_bc(mu1, Sigma1, mu2, Sigma2, grid, n_cells):
    p = gaussian_cell_masses(mu1, Sigma1, grid, n_cells)
    q = gaussian_cell_masses(mu2, Sigma2, grid, n_cells)
    return jnp.sum(jnp.sqrt(p * q + 1e-20))


def emission_norm_str(params):
    means = params.emissions.means
    covs = params.emissions.covariances
    mn = jnp.linalg.norm(means.reshape(means.shape[0], -1), axis=1)
    cn = jnp.linalg.norm(covs.reshape(covs.shape[0], -1), axis=1)
    return f"Null |mean|={mn[0]:.4g} |cov|={cn[0]:.4g}, Outlier |mean|={mn[1]:.4g} |cov|={cn[1]:.4g}"


def gaussian_hellinger2(mu1, Sigma1, mu2, Sigma2):
    bc = gaussian_bhattacharyya_coefficient(mu1, Sigma1, mu2, Sigma2, HELLINGER_EPS)
    return jnp.maximum(1.0 - bc, 0.0)


class ParamsGMMHMMEmissions(NamedTuple):
    mixture_weights: Union[Float[Array, "num_states num_mixtures"], ParameterProperties]
    means: Union[Float[Array, "num_states num_mixtures emission_dim"], ParameterProperties]
    covariances: Union[Float[Array, "num_states num_mixtures emission_dim emission_dim"], ParameterProperties]


class PhlagGMMHMMEmissions(HMMEmissions):
    def __init__(
        self,
        num_states: int,
        emission_dim: int,
        num_mixtures: int,
        parameterization: Tuple[str, ...],
    ):
        self.num_states = num_states
        self.emission_dim = emission_dim
        self.num_mixtures = num_mixtures
        self.parameterization = parameterization

    @property
    def emission_shape(self) -> Tuple[int]:
        return (self.emission_dim,)

    def distribution(
        self, params: ParamsGMMHMMEmissions, state: IntScalar, inputs=None
    ) -> tfd.Distribution:
        weights = jnp.clip(params.mixture_weights[state], a_min=1e-6)
        weights = weights / weights.sum()
        means = params.means[state]  # [num_mixtures, emission_dim]
        covariances = params.covariances[state] + jnp.eye(self.emission_dim) * 1e-6

        mix = tfd.Categorical(probs=weights)
        comp = tfd.MultivariateNormalFullCovariance(loc=means, covariance_matrix=covariances)

        return tfd.MixtureSameFamily(mixture_distribution=mix, components_distribution=comp)

    def log_prior(self, params: ParamsGMMHMMEmissions) -> Scalar:
        return 0.0

    def initialize(
        self,
        key: PRNGKeyT = jr.PRNGKey(0),
        method: str = "prior",
        emission_probs: Optional[Float[Array, "num_states emission_dim 2"]] = None,
        initial_gmm_params: Optional[Tuple[Array, Array, Array]] = None,
    ) -> Tuple[ParamsGMMHMMEmissions, ParamsGMMHMMEmissions]:
        S = self.num_states
        D = self.emission_dim
        M = self.num_mixtures
        
        if initial_gmm_params is not None:
            mixture_weights, means, covariances = initial_gmm_params
            mixture_weights = jnp.array(mixture_weights, dtype=jnp.float32)
            means = jnp.array(means, dtype=jnp.float32)
            covariances = jnp.array(covariances, dtype=jnp.float32)
        else:
            if emission_probs is not None:
                state_means = emission_probs[..., 0]
                state_vars = emission_probs[..., 1]
            else:
                state_means = jnp.zeros((S, D))
                state_vars = jnp.ones((S, D))
            state_stds = jnp.sqrt(jnp.clip(state_vars, a_min=1e-5))

            state_cov = jnp.stack(
                [jnp.diag(state_vars[s]) for s in range(S)], axis=0
            )

            if M == 1:
                offsets = jnp.array([0.0])
            else:
                offsets = jnp.linspace(-1.0, 1.0, M)

            # means: [S, M, D], each mixture component offset along the diagonal spread
            means = state_means[:, None, :] + offsets[None, :, None] * state_stds[:, None, :] * 0.5
            covariances = jnp.stack([state_cov for _ in range(M)], axis=1)  # [S, M, D, D]
            mixture_weights = jnp.ones((S, M)) / M

        params = ParamsGMMHMMEmissions(mixture_weights=mixture_weights, means=means, covariances=covariances)
        props = ParamsGMMHMMEmissions(
            mixture_weights=ParameterProperties(constrainer=tfb.SoftmaxCentered()),
            means=ParameterProperties(),
            covariances=ParameterProperties()
        )
        return params, props

    def collect_suff_stats(
        self, params: ParamsGMMHMMEmissions, posterior: HMMPosterior, emissions: Array, inputs=None
    ) -> dict:
        T, D = emissions.shape

        sum_weights_list = []
        sum_x_list = []
        sum_xxT_list = []

        for s in range(self.num_states):
            means = params.means[s]  # [M, D]
            covariances = params.covariances[s] + jnp.eye(D) * 1e-6  # [M, D, D]
            log_weights = jnp.log(jnp.clip(params.mixture_weights[s], a_min=1e-12))  # [M]

            comp = tfd.MultivariateNormalFullCovariance(loc=means, covariance_matrix=covariances)
            log_lik_comp = comp.log_prob(emissions[:, None, :])  # [T, M]
            joint_log_lik = log_lik_comp + log_weights[None, :]

            comp_resp = jnp.exp(joint_log_lik - jax.scipy.special.logsumexp(joint_log_lik, axis=-1, keepdims=True))
            w_state = posterior.smoothed_probs[:, s]
            joint_weights = comp_resp * w_state[:, None]  # [T, M]

            sum_weights_list.append(jnp.sum(joint_weights, axis=0))  # [M]
            sum_x_list.append(jnp.einsum("tm,td->md", joint_weights, emissions))  # [M, D]
            sum_xxT_list.append(jnp.einsum("tm,ti,tj->mij", joint_weights, emissions, emissions))  # [M, D, D]

        return dict(
            sum_weights=jnp.stack(sum_weights_list, axis=0),
            sum_x=jnp.stack(sum_x_list, axis=0),
            sum_xxT=jnp.stack(sum_xxT_list, axis=0)
        )

    def initialize_m_step_state(
        self, params: ParamsGMMHMMEmissions, props: ParamsGMMHMMEmissions
    ) -> Any:
        return None

    def update_m_step_state(
        self, params: ParamsGMMHMMEmissions, props: ParamsGMMHMMEmissions
    ) -> Any:
        return None

    def state_divergence(self, params: ParamsGMMHMMEmissions) -> Float:
        overall_means = jnp.sum(params.mixture_weights[..., None] * params.means, axis=1)
        total_divergence = 0.0
        for i in range(self.num_states):
            for j in range(i + 1, self.num_states):
                total_divergence += jnp.sqrt(jnp.sum((overall_means[i] - overall_means[j]) ** 2))
        return total_divergence

    def m_step(
        self,
        params: ParamsGMMHMMEmissions,
        props: ParamsGMMHMMEmissions,
        batch_stats: dict,
        m_step_state: Any,
    ) -> Tuple[ParamsGMMHMMEmissions, Any]:
        stats = pytree_sum(batch_stats, axis=0)
        sum_weights = stats["sum_weights"]  # [S, M]
        sum_x = stats["sum_x"]  # [S, M, D]
        sum_xxT = stats["sum_xxT"]  # [S, M, D, D]

        total_weights = jnp.clip(sum_weights.sum(axis=-1, keepdims=True), a_min=1e-12)
        mixture_weights = sum_weights / total_weights

        denom = jnp.clip(sum_weights, a_min=1e-8)
        means = sum_x / denom[..., None]

        mean_outer = jnp.einsum("smi,smj->smij", means, means)
        covariances = sum_xxT / denom[..., None, None] - mean_outer
        covariances = covariances + jnp.eye(self.emission_dim) * 1e-6

        if hasattr(self, "mixture_masks"):
            mixture_weights = mixture_weights * self.mixture_masks
            mixture_weights = mixture_weights / jnp.clip(mixture_weights.sum(axis=-1, keepdims=True), a_min=1e-12)

        params = params._replace(
            mixture_weights=mixture_weights,
            means=means,
            covariances=covariances
        )
        return params, m_step_state


class PhlagHMMTransitions(HMMTransitions):
    def __init__(
        self,
        num_states: int,
        concentration: Union[Scalar, Float[Array, "num_states num_states"]] = 1.1,
        dirichlet_mean: bool = False,
    ):
        self.num_states = num_states
        self.concentration = concentration * jnp.ones((num_states, num_states))
        self.dirichlet_mean = dirichlet_mean

    def distribution(
        self, params: ParamsStandardHMMTransitions, state: IntScalar, inputs=None
    ) -> tfd.Distribution:
        return tfd.Categorical(probs=params.transition_matrix[state])

    def initialize(
        self,
        key: Optional[PRNGKeyT] = None,
        method: str = "prior",
        transition_matrix: Optional[Float[Array, "num_states num_states"]] = None,
    ) -> Tuple[ParamsStandardHMMTransitions, ParamsStandardHMMTransitions]:
        if transition_matrix is None:
            if method.lower() == "prior":
                if key is None:
                    raise ValueError("A key required if transition matrix not provided")
                # sample each cell, given the expected counts in each row
                tm_sample = tfd.Dirichlet(self.concentration).sample(seed=key)
                transition_matrix = cast(Float[Array, "num_states num_states"], tm_sample)
            else:
                raise Exception("Invalid initialization method: {}".format(method))
        else:
            assert transition_matrix.shape == (self.num_states, self.num_states)
        params = ParamsStandardHMMTransitions(transition_matrix=transition_matrix)
        props = ParamsStandardHMMTransitions(
            transition_matrix=ParameterProperties(constrainer=tfb.SoftmaxCentered())
        )
        return params, props

    def log_prior(self, params: ParamsStandardHMMTransitions) -> Scalar:
        if self.num_states == 1:
            return 0.0
        return tfd.Dirichlet(self.concentration).log_prob(params.transition_matrix).sum()

    def _compute_transition_matrices(
        self, params: ParamsStandardHMMTransitions, inputs=None
    ) -> Float[Array, "num_states num_states"]:
        return params.transition_matrix

    def collect_suff_stats(
        self, params: ParamsStandardHMMTransitions, posterior: HMMPosterior, inputs=None
    ):
        return posterior.trans_probs

    def initialize_m_step_state(
        self, params: ParamsStandardHMMTransitions, props: ParamsStandardHMMTransitions
    ) -> Any:
        return None

    def m_step(
        self,
        params: ParamsStandardHMMTransitions,
        props: ParamsStandardHMMTransitions,
        batch_stats: Float[Array, "batch num_states num_states"],
        m_step_state: Any,
    ) -> Tuple[ParamsStandardHMMTransitions, Any]:
        if props.transition_matrix.trainable:
            if self.num_states == 1:
                transition_matrix = jnp.array([[1.0]])
            else:
                # batch_stats: raw Baum-Welch expected transition counts, biased
                # toward self.concentration (sticky Dirichlet prior pseudocounts,
                # see PhlagHMM's rho/beta). Posterior is Dirichlet(concentration +
                # expected_trans_counts); using its mode (MAP) for now instead of
                # its mean, to match the Beta-mode formula p1 = (a-1)/(a+b-2) this
                # was checked against. Note the mean is always well-defined (any
                # nonnegative concentration), while the mode requires every entry
                # of concentration + expected_trans_counts > 1 -- not guaranteed in
                # general (e.g. arbitrary --beta; concentration=1, the --rho/--beta
                # omitted/no-prior case, satisfies this whenever counts >= 0 since
                # 1 + count >= 1, with PSI_EPS as the >1 floor), in which case TFP's
                # Dirichlet.mode() returns NaN and the NaN
                # fallback in Phlag.compute_output (retry Viterbi against the
                # pre-EM initial transition matrix) kicks in. Mean formula,
                # for reference:
                #   expected_trans_counts = batch_stats.sum(axis=0) + self.concentration
                #   transition_matrix = expected_trans_counts / (expected_trans_counts.sum(axis=-1, keepdims=True) + 1e-12)
                expected_trans_counts = batch_stats.sum(axis=0)
                if self.dirichlet_mean:
                    posterior = self.concentration + expected_trans_counts
                    transition_matrix = posterior / (posterior.sum(axis=-1, keepdims=True) + 1e-12)
                else:
                    transition_matrix = tfd.Dirichlet(self.concentration + expected_trans_counts).mode()
            params = params._replace(transition_matrix=transition_matrix)
        return params, m_step_state


class ParamsGaussianHMMEmissions(NamedTuple):
    means: Union[Float[Array, "num_states emission_dim"], ParameterProperties]
    covariances: Union[Float[Array, "num_states emission_dim emission_dim"], ParameterProperties]


COV_FLOOR = 1e-5
COV_FLOOR_FIX = 1e-7
SIGMA_MIN = 1e-2
EIG_FLOOR_REL = 1e-3
EMPTY_STATE_TOL = 1e-6


class EmissionParam(Enum):
    FREE = "free"
    REPULSION = "repulsion"
    NULL_ALT_ZERO = "null-alt-zero"
    NULL_ALT_EQUAL = "null-alt-equal"
    NULL_ALT_EQUAL_NUM = "null-alt-equal-num"
    NULL_ALT_NUM = "null-alt-num"
    BL_ANCHOR = "bl-anchor"


class PhlagHMMEmissions(HMMEmissions):
    def __init__(
        self,
        num_states: int,
        emission_dim: int,
        penalty_lambda: float,
        parameterization: Tuple[str, ...],
        lm_damping: float = 1.0,
        repulsion_optimizer: str = "lm",
        penalty_lambda_anneal: bool = False,
        anneal_boost: float = 2.0,
        schedule: Tuple[int, ...] = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50),
        sigma_min: float = SIGMA_MIN,
        anchor_dims: Tuple[int, ...] = (),
        anchor_value: float = 0.0,
        cov_floor: float = COV_FLOOR,
        no_floor: bool = False,
        ehd_grid=None,
        repulsion_eps: float = 1e-7,
        entropy_scale: bool = False,
        total_scale: bool = False,
        no_jitter: bool = False,
        jitter: float = 1e-6,
        jitter_objective: bool = False,
        own_init: bool = False,
        joint: bool = False,
        lm_best: bool = False,
        current_params: bool = False,
        bd_ll: bool = False,
        hd_ll: bool = False,
    ):
        self.num_states = num_states
        self.repulsion_eps = repulsion_eps
        self.entropy_scale = entropy_scale
        self.total_scale = total_scale
        self.no_jitter = no_jitter
        self.jitter = 0.0 if no_jitter else jitter
        self.jitter_objective = jitter_objective
        self.own_init = own_init
        self.joint = joint
        self.lm_best = lm_best
        self.current_params = current_params
        self.bd_ll = bd_ll
        self.hd_ll = hd_ll and not bd_ll
        self.ehd_grid, self.ehd_cells = ehd_grid if ehd_grid is not None else (None, 0)
        self.cov_floor = cov_floor
        self.end_floor = 0.0 if no_floor else cov_floor
        self.emission_dim = emission_dim
        self.penalty_lambda = penalty_lambda
        self.anchor_dims = tuple(anchor_dims)
        self.anchor_value = anchor_value
        self.parameterization = parameterization
        self.lm_damping = lm_damping
        self.repulsion_optimizer = repulsion_optimizer
        self.sigma_min = sigma_min
        self.penalty_lambda_anneal = penalty_lambda_anneal
        self.anneal_boost = anneal_boost
        # t (in exp(-t/anneal_tau), see m_step) is counted in actual inner EM
        # steps completed, not outer-loop iterations -- phlag.py's outer loop
        # runs schedule[i] inner steps at outer index i. tau is a third of
        # the total.
        total_inner_steps = sum(schedule)
        self.anneal_tau = max(1, 10 * total_inner_steps // 3)

        # "Budget mode": un-normalized, the schedule below (1 + boost*exp(-t/tau))
        # is always >= 1, so penalty_lambda * that is always >= penalty_lambda --
        # --lam would only ever be a floor the schedule decays toward, never
        # its average. Instead, precompute the schedule's own time-weighted
        # mean (weighted by how many inner EM steps run at each t, since t is
        # held fixed for a whole outer iteration's num_inner steps) and divide
        # it out, so effective_lambda's average over the whole run equals
        # exactly penalty_lambda -- --lam becomes a budget spent unevenly
        # across iterations (elevated early, reduced later) rather than a floor.
        # Pure Python/math here (not jnp): schedule/anneal_boost
        # are all known at construction time, no need to trace this.
        weighted_exp_sum = 0.0
        cumulative = 0
        for num_inner in schedule:
            weighted_exp_sum += math.exp(-cumulative / self.anneal_tau) * num_inner
            cumulative += num_inner
        mean_exp = weighted_exp_sum / total_inner_steps if total_inner_steps > 0 else 0.0
        mean_schedule = 1.0 + anneal_boost * mean_exp
        self.anneal_budget_scale = 1.0 / mean_schedule if mean_schedule > 0 else 1.0

    @property
    def emission_shape(self) -> Tuple[int]:
        return (self.emission_dim,)

    def distribution(
        self, params: ParamsGaussianHMMEmissions, state: IntScalar, inputs=None
    ) -> tfd.Distribution:
        mean = params.means[state]
        cov = params.covariances[state]
        cov = cov + jnp.eye(self.emission_dim) * self.jitter

        return tfd.MultivariateNormalFullCovariance(loc=mean, covariance_matrix=cov)

    def log_prior(self, params: ParamsGaussianHMMEmissions) -> Scalar:
        # Return 0 for now (flat prior on continuous emissions)
        return 0.0

    def initialize(
        self,
        key: Optional[PRNGKeyT] = jr.PRNGKey(0),
        method: str = "prior",
        emission_probs: Optional[Float[Array, "num_states emission_dim num_classes"]] = None,
    ) -> Tuple[ParamsGaussianHMMEmissions, ParamsGaussianHMMEmissions]:
        if emission_probs is None:
            raise ValueError("emission_probs must be provided")

        if emission_probs.ndim != 3:
            raise ValueError(
                "Unsupported emission_probs shape. Expected [num_states, emission_dim, 2] "
                "for mean/variance initialization, or [num_states, emission_dim, emission_dim + 1] "
                "for mean/full-covariance initialization."
            )

        num_states, emission_dim, num_classes = emission_probs.shape
        means = emission_probs[..., 0]

        if num_classes == 2:
            variances = emission_probs[..., 1]
            covariances = jnp.stack(
                [jnp.diag(variances[state]) for state in range(num_states)], axis=0
            )
        elif num_classes == emission_dim + 1:
            covariances = emission_probs[..., 1:]
        else:
            raise ValueError(
                "Unsupported emission_probs shape. Expected [num_states, emission_dim, 2] "
                "for mean/variance initialization, or [num_states, emission_dim, emission_dim + 1] "
                "for mean/full-covariance initialization."
            )

        params = ParamsGaussianHMMEmissions(means=means, covariances=covariances)

        props = ParamsGaussianHMMEmissions(
            means=ParameterProperties(),
            covariances=ParameterProperties()
        )
        return params, props
    
    def collect_suff_stats(self, params: ParamsGaussianHMMEmissions, posterior: Any, emissions: Array, inputs=None) -> dict:
        # posterior.smoothed_probs has shape (T, num_states)
        # emissions has shape (T, emission_dim)
        sum_weights = jnp.sum(posterior.smoothed_probs, axis=0)
        sum_x = jnp.einsum("tk,td->kd", posterior.smoothed_probs, emissions)
        sum_xxT = jnp.einsum("tk,ti,tj->kij", posterior.smoothed_probs, emissions, emissions)
        return dict(sum_weights=sum_weights, sum_x=sum_x, sum_xxT=sum_xxT)

    def initialize_m_step_state(
        self, params: ParamsGaussianHMMEmissions, props: ParamsGaussianHMMEmissions
    ) -> Any:
        # (annealing clock t, cumulative LM step-norm clip activations,
        # cumulative LM attempts taken) -- t is only read when
        # penalty_lambda_anneal is on, but the clip counters are always
        # tracked so fit_em can surface gradient-clip diagnostics regardless.
        return (jnp.array(0.0), jnp.array(0, dtype=jnp.int32), jnp.array(0, dtype=jnp.int32), jnp.array(0.0))

    def update_m_step_state(
        self, params: ParamsGaussianHMMEmissions, props: ParamsGaussianHMMEmissions
    ) -> Any:
        return None

    def _rep_term(self, mu_a, Sigma_a, mu_b, Sigma_b):
        if self.ehd_grid is not None:
            bc = gaussian_histogram_bc(mu_a, Sigma_a, mu_b, Sigma_b, self.ehd_grid, self.ehd_cells)
            if self.hd_ll:
                return -jnp.sqrt(jnp.maximum(1.0 - bc, 0.0) + 1e-12)
            return jnp.log(jnp.clip(bc, a_min=1e-300)) if self.bd_ll else bc
        if self.hd_ll:
            return -jnp.sqrt(gaussian_hellinger2(mu_a, Sigma_a, mu_b, Sigma_b) + 1e-12)
        if self.bd_ll:
            return -gaussian_bhattacharyya_distance(mu_a, Sigma_a, mu_b, Sigma_b)
        return gaussian_bhattacharyya_coefficient(mu_a, Sigma_a, mu_b, Sigma_b)

    def _weigh(self, penalty_lambda, count, S, rep):
        if S is None:
            return penalty_lambda * count * rep
        return penalty_lambda * count * ((S + rep) if (self.bd_ll or self.hd_ll) else S * rep)

    def map_estimate_repulsion(self, mu_target, Sigma_target, n, xbar, Sxx, penalty_lambda=None, Sigma_old=None, n_total=None):
        penalty_lambda = self.penalty_lambda if penalty_lambda is None else penalty_lambda
        d = xbar.shape[0]
        eps = self.repulsion_eps
        jo = (self.jitter if self.jitter_objective else 0.0) * jnp.eye(d)
        Sigma_target = Sigma_target + jo
        count = n_total if self.total_scale else n
        S = (-0.5 * d * jnp.log(2 * jnp.pi) - 0.5 * jnp.linalg.slogdet(Sigma_target)[1]) if self.entropy_scale else None
        weighted_scatter_about_xbar = Sxx - n * jnp.outer(xbar, xbar)

        def neg_objective(params):
            mu, L = params # joint update
            Sigma = L @ L.T + jo
            Sigma_inv = jnp.linalg.inv(Sigma)
            diff = xbar - mu
            weighted_scatter_about_mu = weighted_scatter_about_xbar + n * jnp.outer(diff, diff)

            ll = -0.5 * (
                n * jnp.linalg.slogdet(Sigma)[1]
                + jnp.trace(Sigma_inv @ weighted_scatter_about_mu)
            )
            return -(ll - self._weigh(penalty_lambda, count, S, self._rep_term(mu, Sigma, mu_target, Sigma_target)))

        def penalty(mu, Sigma):
            return self._weigh(penalty_lambda, count, S, self._rep_term(mu, Sigma + jo, mu_target, Sigma_target))

        mu0 = xbar
        Sigma0 = Sigma_target
        if self.own_init:
            Sigma0 = self._own_start(xbar, Sigma_old, n, xbar, Sxx)[1]
        L0 = jnp.linalg.cholesky(Sigma0)
        flat0, unravel = ravel_pytree((mu0, L0))

        def flat_obj(flat):
            return neg_objective(unravel(flat))

        sigma_min = self.sigma_min
        def clamp_L(L):
            # Eigendecompose Sigma (symmetric by construction) and floor its
            # eigenvalues at sigma_min before re-Choleskying, instead of only
            # relying on the +eps*I floor -- directly prevents the
            # near-singular-Sigma -> exploding-gradient cascade found earlier.
            Sigma = L @ L.T
            eigvals, eigvecs = jnp.linalg.eigh(Sigma)
            eigvals = jnp.clip(eigvals, a_min=sigma_min)
            Sigma_clamped = (eigvecs * eigvals) @ eigvecs.T
            return jnp.linalg.cholesky(Sigma_clamped)

        def project(flat):
            mu_i, L_i = unravel(flat)
            return ravel_pytree((mu_i, clamp_L(L_i)))[0]

        flat_final, clip_count, clip_attempts = self._minimize(flat_obj, flat0, project, self.repulsion_optimizer)
        mu, L = unravel(flat_final)

        Sigma = L @ L.T + eps * jnp.eye(d)
        return mu, Sigma, clip_count, clip_attempts, penalty(mu, Sigma)

    def _own_start(self, mu_old, Sigma_old, n, xbar, Sxx):
        S = Sxx / (n + 1e-12) - jnp.outer(xbar, xbar)
        S = 0.5 * (S + S.T)
        ok = jnp.linalg.eigvalsh(jnp.where(jnp.isfinite(S), S, 0.0))[0] >= self.sigma_min
        return jnp.where(ok, xbar, mu_old), jnp.where(ok, S, Sigma_old)

    def map_estimate_joint(self, old_means, old_covariances, n, xbar, Sxx, penalty_lambda):
        d = xbar.shape[1]
        jo = (self.jitter if self.jitter_objective else 0.0) * jnp.eye(d)
        n_total = jnp.sum(n)
        S = None
        if self.entropy_scale:
            mean = jnp.einsum("k,ki->i", n, xbar) / n_total
            pooled = jnp.sum(Sxx, axis=0) / n_total - jnp.outer(mean, mean)
            S = -0.5 * d * jnp.log(2 * jnp.pi) - 0.5 * jnp.linalg.slogdet(pooled)[1]
        scatter = Sxx - n[:, None, None] * jnp.einsum("ki,kj->kij", xbar, xbar)

        def cov(chol):
            return jnp.einsum("kij,klj->kil", chol, chol)

        def log_lik(mu, Sigma, n_s, xbar_s, scatter_s):
            diff = xbar_s - mu
            return -0.5 * (n_s * jnp.linalg.slogdet(Sigma)[1]
                           + jnp.trace(jnp.linalg.inv(Sigma) @ (scatter_s + n_s * jnp.outer(diff, diff))))

        mu0, Sigma0 = jax.vmap(self._own_start)(old_means, old_covariances, n, xbar, Sxx)
        flat0, unravel = ravel_pytree((mu0, jnp.linalg.cholesky(Sigma0)))

        bc_fn = self._rep_term

        target_Sigma0 = Sigma0 + jo

        def penalty(mu, Sigma):
            Sigma = Sigma + jo
            if self.current_params:
                bc = 0.5 * (bc_fn(mu[0], Sigma[0], mu0[1], target_Sigma0[1]) + bc_fn(mu[1], Sigma[1], mu0[0], target_Sigma0[0]))
            else:
                bc = bc_fn(mu[0], Sigma[0], mu[1], Sigma[1])
            return self._weigh(penalty_lambda, n_total, S, bc)

        def flat_obj(flat):
            mu, chol = unravel(flat)
            Sigma = cov(chol)
            return -(jnp.sum(jax.vmap(log_lik)(mu, Sigma + jo, n, xbar, scatter)) - penalty(mu, Sigma))

        def project(flat):
            mu, chol = unravel(flat)
            Sigma = jnp.einsum("kij,klj->kil", chol, chol)
            eigvals, eigvecs = jnp.linalg.eigh(Sigma)
            eigvals = jnp.clip(eigvals, a_min=self.sigma_min)
            return ravel_pytree((mu, jnp.linalg.cholesky((eigvecs * eigvals[:, None, :]) @ jnp.swapaxes(eigvecs, 1, 2))))[0]

        flat_final, clip_count, clip_attempts = self._minimize(flat_obj, flat0, project, self.repulsion_optimizer)
        mu, chol = unravel(flat_final)
        Sigma = cov(chol) + self.repulsion_eps * jnp.eye(d)
        return mu, Sigma, clip_count, clip_attempts, penalty(mu, Sigma)

    def _minimize(self, flat_obj, flat0, project, optimizer):
        grad_flat = jax.grad(flat_obj)
        dim = flat0.shape[0]
        if optimizer == "gd":
            # Plain fixed-step gradient descent -- a genuinely separate route
            # rather than a limiting case of the LM step below: damping=0
            # there is an undamped Newton step (uses the full Hessian), and
            # damping=inf is numerically degenerate in the (H + damping*I)
            # solve, so neither end of that dial reaches this. Still clamps
            # Sigma's eigenvalues each step like the LM path, since that floor
            # guards against the same near-singular-Sigma blowup regardless of
            # which optimizer is stepping.
            gd_lr = 0.05

            def gd_step(_, flat):
                flat = project(flat)
                g = grad_flat(flat)
                return flat - gd_lr * g

            # lax.fori_loop instead of a Python loop so the 100 steps don't
            # unroll into the jit trace of the outer EM step.
            flat_final = lax.fori_loop(0, 100, gd_step, flat0)
            # Plain GD has no step-norm clip -- the concept doesn't apply to
            # this path, so it contributes no clip activations or attempts.
            clip_count = jnp.array(0, dtype=jnp.int32)
            clip_attempts = jnp.array(0, dtype=jnp.int32)
        else:
            hess_flat = jax.hessian(flat_obj)

            # Levenberg-Marquardt (damped Newton): solves (H + damping*I)
            # delta = -g each step, retrying with damping *= 10 (falls back
            # toward a small gradient-descent-like step) until the step
            # doesn't make neg_objective worse/nan, and relaxing damping
            # (*= 0.5, floored) after an accepted step so it can speed back up
            # toward full Newton steps when the landscape allows it. Tuned/
            # verified against the same 10X/down/N109/40-60 leaf that reliably
            # diverged/NaN'd under the earlier plain-gradient-descent scheme
            # -- converges cleanly for both single- and both-state REPULSION.
            max_step_norm = 10.0
            max_lm_tries = 20
            damping0 = self.lm_damping

            def step(_, carry):
                flat, damping, clip_count, clip_attempts, best_flat, best_obj = carry
                g = grad_flat(flat)
                H = hess_flat(flat)
                obj0 = flat_obj(flat)

                def lm_try(damping):
                    A = H + damping * jnp.eye(dim)
                    delta = jnp.linalg.solve(A, -g)
                    # Clip the step norm directly -- bounds step *magnitude*, not
                    # just objective value, the same gap plain backtracking had.
                    delta_norm = jnp.linalg.norm(delta)
                    clip_scale = jnp.minimum(1.0, max_step_norm / (delta_norm + 1e-12))
                    clipped = (clip_scale < 1.0).astype(jnp.int32)
                    delta = delta * clip_scale
                    flat_new = flat + delta
                    obj_new = flat_obj(flat_new)
                    return flat_new, obj_new, clipped

                def cond_fn(state):
                    damping, n_tries, _, obj_new, _ = state
                    worse = jnp.logical_or(jnp.isnan(obj_new), obj_new > obj0)
                    return jnp.logical_and(worse, n_tries < max_lm_tries)

                def body_fn(state):
                    damping, n_tries, _, _, clip_acc = state
                    damping = damping * 10.0
                    flat_new, obj_new, clipped = lm_try(damping)
                    return (damping, n_tries + 1, flat_new, obj_new, clip_acc + clipped)

                flat_new0, obj_new0, clipped0 = lm_try(damping)
                damping_f, n_tries_f, flat_f, obj_f, clip_acc_f = lax.while_loop(
                    cond_fn, body_fn,
                    (damping, jnp.array(0, dtype=jnp.int32), flat_new0, obj_new0, clipped0),
                )
                damping_next = jnp.maximum(damping_f * 0.5, 1e-7)

                flat_clamped = project(flat_f)
                if self.lm_best:
                    damping_next = jnp.minimum(damping_next, 1e10)
                    failed = jnp.logical_or(jnp.isnan(obj_f), obj_f > obj0)
                    flat_clamped = jnp.where(failed, flat, flat_clamped)
                    obj_clamped = flat_obj(flat_clamped)
                    better = obj_clamped < best_obj
                    best_flat = jnp.where(better, flat_clamped, best_flat)
                    best_obj = jnp.where(better, obj_clamped, best_obj)
                # n_tries_f counts only the while_loop's retries -- +1 accounts
                # for the initial lm_try that seeded its carry before any
                # retry ran, so every step contributes at least one attempt.
                return (flat_clamped, damping_next, clip_count + clip_acc_f, clip_attempts + n_tries_f + 1, best_flat, best_obj)

            # lax.fori_loop instead of a Python loop so the 100 steps don't
            # unroll into the jit trace of the outer EM step.
            start = project(flat0) if self.lm_best else flat0
            start_obj = flat_obj(start)
            flat_last, _, clip_count, clip_attempts, best_flat, _ = lax.fori_loop(
                0, 100, step,
                (start, damping0, jnp.array(0, dtype=jnp.int32), jnp.array(0, dtype=jnp.int32),
                 start, jnp.where(jnp.isnan(start_obj), jnp.inf, start_obj)),
            ) # why fixed at 100?
            flat_final = best_flat if self.lm_best else flat_last
        return flat_final, clip_count, clip_attempts

    def _expand_null_alt_equal(self, mu_r, c_r):
        a, b = self.anchor_dims
        i = next(d for d in range(self.emission_dim) if d not in self.anchor_dims)
        mu = jnp.zeros(self.emission_dim).at[a].set(mu_r[0]).at[b].set(mu_r[0]).at[i].set(mu_r[1])
        Sigma = (jnp.zeros((self.emission_dim, self.emission_dim))
                 .at[a, a].set(c_r[0]).at[b, b].set(c_r[0])
                 .at[a, b].set(c_r[1]).at[b, a].set(c_r[1])
                 .at[a, i].set(c_r[2]).at[i, a].set(c_r[2]).at[b, i].set(c_r[2]).at[i, b].set(c_r[2])
                 .at[i, i].set(c_r[3]))
        return mu, Sigma

    def _reduce_null_alt_equal(self, mu, Sigma):
        a, b = self.anchor_dims
        i = next(d for d in range(self.emission_dim) if d not in self.anchor_dims)
        mu_r = jnp.array([(mu[a] + mu[b]) / 2, mu[i]])
        c_r = jnp.array([(Sigma[a, a] + Sigma[b, b]) / 2, (Sigma[a, b] + Sigma[b, a]) / 2,
                         (Sigma[a, i] + Sigma[i, a] + Sigma[b, i] + Sigma[i, b]) / 4, Sigma[i, i]])
        return mu_r, c_r

    def map_estimate_null_alt_equal(self, mu_init, Sigma_init, n, xbar, Sxx):
        Sxx_bar = Sxx / (n + 1e-12)
        flat0, unravel = ravel_pytree(self._reduce_null_alt_equal(mu_init, Sigma_init))

        def flat_obj(flat):
            mu, Sigma = self._expand_null_alt_equal(*unravel(flat))
            L = jnp.linalg.cholesky(Sigma)
            scatter = Sxx_bar - jnp.outer(xbar, mu) - jnp.outer(mu, xbar) + jnp.outer(mu, mu)
            logdet = 2 * jnp.sum(jnp.log(jnp.diag(L)))
            return 0.5 * (logdet + jnp.trace(jax.scipy.linalg.cho_solve((L, True), scatter)))

        def project(flat):
            mu, Sigma = self._expand_null_alt_equal(*unravel(flat))
            eigvals, eigvecs = jnp.linalg.eigh(Sigma)
            Sigma = (eigvecs * jnp.clip(eigvals, a_min=self.cov_floor)) @ eigvecs.T
            return ravel_pytree(self._reduce_null_alt_equal(mu, Sigma))[0]

        flat_final, clip_count, clip_attempts = self._minimize(flat_obj, project(flat0), project, "lm")
        mu, Sigma = self._expand_null_alt_equal(*unravel(flat_final))
        return mu, Sigma, clip_count, clip_attempts

    def m_step(self, params, props, batch_stats, m_step_state):
        t, clip_count, clip_attempts, _ = m_step_state
        penalties = jnp.zeros(self.num_states)
        joint_penalty = jnp.array(0.0)
        if props.means.trainable or props.covariances.trainable:
            stats = pytree_sum(batch_stats, axis=0)
            sum_weights, sum_x, sum_xxT = stats["sum_weights"], stats["sum_x"], stats["sum_xxT"]

            # null params repel from previous iteration's alt params, and vice versa
            old_means, old_covariances = params.means, params.covariances
            new_means, new_covariances = old_means, old_covariances

            if self.penalty_lambda_anneal:
                # t holds the cumulative inner-EM-step count completed before
                # this fit_em call (held fixed for this whole call's inner
                # loop -- see PhlagHMM.fit_em/phlag.py's outer loop, which passes
                # that cumulative count in as outer_iter despite the name).
                # Budget mode (see anneal_budget_scale in __init__): elevated
                # early, reduced later, so the run-long average lands on
                # penalty_lambda exactly -- see map_estimate_repulsion for what
                # this multiplies.
                penalty_lambda_t = self.penalty_lambda * self.anneal_budget_scale * (
                    1.0 + self.anneal_boost * jnp.exp(-t / self.anneal_tau)
                )
            else:
                penalty_lambda_t = self.penalty_lambda

            joint = self.joint and EmissionParam.REPULSION in [EmissionParam(p) for p in self.parameterization]
            if joint:
                new_means, new_covariances, clip_count_j, clip_attempts_j, joint_penalty = self.map_estimate_joint(
                    old_means, old_covariances, sum_weights, sum_x / (sum_weights[:, None] + 1e-12), sum_xxT, penalty_lambda_t,
                )
                clip_count = clip_count + clip_count_j
                clip_attempts = clip_attempts + clip_attempts_j

            for s in range(0 if joint else self.num_states):
                n_s = sum_weights[s]
                xbar_s = sum_x[s] / (n_s + 1e-12)
                Sxx_s = sum_xxT[s]
                mode = EmissionParam(self.parameterization[s])

                if mode is EmissionParam.NULL_ALT_NUM:
                    a, b = self.anchor_dims
                    i = next(d for d in range(self.emission_dim) if d not in self.anchor_dims)
                    out_shape = (jax.ShapeDtypeStruct(old_means[s].shape, jnp.float32),
                                 jax.ShapeDtypeStruct(old_covariances[s].shape, jnp.float32))
                    mu_s, Sigma_s = jax.pure_callback(
                        partial(slsqp_null_alt_equal, a=a, b=b, i=i, jitter=self.end_floor), out_shape,
                        old_means[s], old_covariances[s], xbar_s, Sxx_s / (n_s + 1e-12), n_s,
                    )
                elif mode is EmissionParam.NULL_ALT_EQUAL_NUM:
                    mu_s, Sigma_s, clip_count_s, clip_attempts_s = self.map_estimate_null_alt_equal(
                        old_means[s], old_covariances[s], n_s, xbar_s, Sxx_s,
                    )
                    clip_count = clip_count + clip_count_s
                    clip_attempts = clip_attempts + clip_attempts_s
                elif mode in (EmissionParam.FREE, EmissionParam.NULL_ALT_ZERO, EmissionParam.NULL_ALT_EQUAL,
                              EmissionParam.BL_ANCHOR):
                    mu_s = xbar_s
                    if mode in (EmissionParam.NULL_ALT_ZERO, EmissionParam.BL_ANCHOR):
                        free = jnp.ones(self.emission_dim, dtype=bool).at[jnp.array(self.anchor_dims)].set(False)
                        anchor = jnp.array(self.anchor_dims)
                        S_s = Sxx_s / (n_s + 1e-12) - jnp.outer(xbar_s, xbar_s)
                        S_aa = S_s[anchor][:, anchor] + 1e-12 * jnp.eye(len(self.anchor_dims))
                        shift = S_s[:, anchor] @ jnp.linalg.solve(S_aa, xbar_s[anchor] - self.anchor_value)
                        mu_s = jnp.where(free, xbar_s - shift, self.anchor_value)
                    elif mode is EmissionParam.NULL_ALT_EQUAL:
                        anchor = jnp.array(self.anchor_dims)
                        mu_s = xbar_s.at[anchor].set(jnp.mean(xbar_s[anchor]))
                    Sigma_s = (Sxx_s / (n_s + 1e-12) - jnp.outer(xbar_s, mu_s) - jnp.outer(mu_s, xbar_s)
                               + jnp.outer(mu_s, mu_s))
                    if mode is EmissionParam.NULL_ALT_EQUAL:
                        Sigma_s = swap_symmetrize(Sigma_s, self.anchor_dims)
                    if self.jitter_objective:
                        w, V = jnp.linalg.eigh(0.5 * (Sigma_s + Sigma_s.T))
                        Sigma_s = (V * jnp.clip(w - self.jitter, a_min=self.end_floor)) @ V.T
                    else:
                        Sigma_s = Sigma_s + self.end_floor * jnp.eye(self.emission_dim)
                elif mode is EmissionParam.REPULSION:
                    other = 1 - s # assumes 2 states
                    mu_t, Sigma_t = old_means[other], old_covariances[other]
                    if self.current_params:
                        n_o = sum_weights[other]
                        mu_t, Sigma_t = self._own_start(mu_t, Sigma_t, n_o, sum_x[other] / (n_o + 1e-12), sum_xxT[other])
                    mu_s, Sigma_s, clip_count_s, clip_attempts_s, penalty_s = self.map_estimate_repulsion(
                        mu_t, Sigma_t, n_s, xbar_s, Sxx_s,
                        penalty_lambda=penalty_lambda_t, Sigma_old=old_covariances[s], n_total=jnp.sum(sum_weights),
                    )
                    clip_count = clip_count + clip_count_s
                    clip_attempts = clip_attempts + clip_attempts_s
                    penalties = penalties.at[s].set(jnp.where(n_s <= EMPTY_STATE_TOL, 0.0, penalty_s))

                empty = n_s <= EMPTY_STATE_TOL
                new_means = new_means.at[s].set(jnp.where(empty, old_means[s], mu_s))
                new_covariances = new_covariances.at[s].set(jnp.where(empty, old_covariances[s], Sigma_s))

            params = params._replace(means=new_means, covariances=new_covariances)
        repulsion = jnp.sum(penalties) + joint_penalty
        m_step_state = (t, clip_count, clip_attempts, repulsion)
        return params, m_step_state

    def state_divergence(self, params: ParamsGaussianHMMEmissions) -> Float:
        """Mean L2 divergence between states (Euclidean distance between means)."""
        means = params.means
        total_divergence = 0
        for i in range(means.shape[0]):
            for j in range(i + 1, means.shape[0]):
                total_divergence += jnp.sqrt(jnp.sum((means[i] - means[j]) ** 2))
        return total_divergence

    def em_divergence(self, params: ParamsGaussianHMMEmissions) -> Float:
        """
        Squared Hellinger distance between states' fitted Gaussians, averaged
        over every unordered state pair -- bounded to [0, 1], where 0 means
        the two states are statistically identical and 1 means fully
        separated (higher is better separation). Unlike state_divergence
        (means only, the report's "State divergence" line), this folds both
        the mean AND the full covariance difference into a single number.
        The same Bhattacharyya coefficient map_estimate_repulsion optimizes
        against (Hellinger^2 = 1 - BC) -- squared rather than plain Hellinger
        (which would take a further sqrt) since sqrt compresses the spread
        near 1, bunching highly-separated cases together with little
        resolution between them.
        """
        means = params.means
        covariances = params.covariances
        num_states = means.shape[0]
        total_distance = 0.0
        num_pairs = 0
        for i in range(num_states):
            for j in range(i + 1, num_states):
                dist = gaussian_hellinger2(
                    means[i], covariances[i], means[j], covariances[j]
                )
                total_distance += dist
                num_pairs += 1
        return total_distance / num_pairs


class ParamsKDEHMMEmissions(NamedTuple):
    means: Union[Float[Array, "num_states emission_dim"], ParameterProperties]
    covariances: Union[Float[Array, "num_states emission_dim emission_dim"], ParameterProperties]
    weights: Union[Float[Array, "num_states num_timesteps"], ParameterProperties]
    bandwidths: Union[Float[Array, "num_states emission_dim emission_dim"], ParameterProperties]


def kde_bandwidth_factor(n_eff, dim, bw_scale=1.0, h=None):
    if h is not None:
        return h + 0.0 * n_eff
    return bw_scale * (n_eff * (dim + 2) / 4.0) ** (-1.0 / (dim + 4))


def kde_moments(data, weights, bw_scale=1.0, h=None):
    w = weights / jnp.clip(weights.sum(-1, keepdims=True), a_min=1e-30)
    means = w @ data
    c = data[None] - means[:, None]
    covs = jnp.einsum("st,sti,stj->sij", w, c, c)
    n_eff = 1.0 / jnp.clip(jnp.sum(w ** 2, -1), a_min=1e-30)
    factor = kde_bandwidth_factor(n_eff, data.shape[-1], bw_scale, h)
    return w, means, covs, factor[:, None, None] ** 2 * covs


class PhlagKDEHMMEmissions(HMMEmissions):
    def __init__(self, num_states: int, emission_dim: int, data: Array, cov_floor: float = COV_FLOOR, bw_scale: float = 1.0, h: Optional[float] = None, loo: bool = False):
        self.num_states = num_states
        self.loo = loo
        self.h = h
        self.bw_scale = bw_scale
        self.emission_dim = emission_dim
        self.data = jnp.asarray(data, dtype=jnp.float32)
        self.cov_floor = cov_floor

    @property
    def emission_shape(self) -> Tuple[int]:
        return (self.emission_dim,)

    def distribution(self, params: ParamsKDEHMMEmissions, state: IntScalar, inputs=None) -> tfd.Distribution:
        H = params.bandwidths[state] + self.cov_floor * jnp.eye(self.emission_dim)
        return tfd.MixtureSameFamily(
            mixture_distribution=tfd.Categorical(probs=params.weights[state]),
            components_distribution=tfd.MultivariateNormalTriL(loc=self.data, scale_tril=jnp.linalg.cholesky(H)),
        )

    def _compute_conditional_logliks(self, params: ParamsKDEHMMEmissions, emissions, inputs=None):
        if not self.loo:
            return super()._compute_conditional_logliks(params, emissions, inputs)
        n, d = self.data.shape
        if emissions.shape[0] != n:
            raise ValueError("leave-one-out KDE can only be evaluated on its own windows")
        spans = jnp.clip(jnp.ptp(self.data, axis=0), a_min=1e-12)
        log_floor = -jnp.log(n) - jnp.sum(jnp.log(spans))

        def state_lls(w, H):
            L = jnp.linalg.cholesky(H + self.cov_floor * jnp.eye(d))
            z = jax.scipy.linalg.solve_triangular(L, (self.data - self.data.mean(0)).T, lower=True).T
            log_norm = -0.5 * d * jnp.log(2 * jnp.pi) - jnp.sum(jnp.log(jnp.diagonal(L)))
            log_w = jnp.where(w > 0, jnp.log(jnp.where(w > 0, w, 1.0)), -jnp.inf)

            def one(t):
                others = jnp.arange(n) != t
                rest = jnp.sum(jnp.where(others, w, 0.0))
                lp = jnp.where(others, log_w - 0.5 * jnp.sum((z[t] - z) ** 2, -1), -jnp.inf)
                ll = jax.scipy.special.logsumexp(lp) + log_norm - jnp.log(jnp.clip(rest, a_min=1e-30))
                return jnp.maximum(ll, log_floor)

            return jax.vmap(one)(jnp.arange(n))

        return jax.vmap(state_lls)(params.weights, params.bandwidths).T

    def log_prior(self, params: ParamsKDEHMMEmissions) -> Scalar:
        return 0.0

    def params_from_posterior(self, smoothed_probs):
        w, means, covs, H = kde_moments(self.data, jnp.asarray(smoothed_probs, dtype=jnp.float32).T, self.bw_scale, self.h)
        covs = covs + self.cov_floor * jnp.eye(self.emission_dim)
        return ParamsKDEHMMEmissions(means=means, covariances=covs, weights=w, bandwidths=H)

    def default_props(self):
        return ParamsKDEHMMEmissions(means=ParameterProperties(), covariances=ParameterProperties(),
                                     weights=ParameterProperties(trainable=False), bandwidths=ParameterProperties(trainable=False))

    def initialize(self, key=None, method="prior", smoothed_probs=None):
        return self.params_from_posterior(smoothed_probs), self.default_props()

    def collect_suff_stats(self, params: ParamsKDEHMMEmissions, posterior: Any, emissions: Array, inputs=None) -> dict:
        return dict(smoothed_probs=posterior.smoothed_probs)

    def initialize_m_step_state(self, params, props) -> Any:
        return None

    def update_m_step_state(self, params, props) -> Any:
        return None

    def m_step(self, params, props, batch_stats, m_step_state):
        return self.params_from_posterior(batch_stats["smoothed_probs"].reshape(-1, self.num_states)), m_step_state

    def state_divergence(self, params: ParamsKDEHMMEmissions) -> Float:
        return PhlagHMMEmissions.state_divergence(self, params)

    def em_divergence(self, params: ParamsKDEHMMEmissions) -> Float:
        return PhlagHMMEmissions.em_divergence(self, params)


def slsqp_null_alt_equal(mu0, Sigma0, xbar, Sxx_bar, n, a, b, i, eps=1e-9, jitter=COV_FLOOR):
    from scipy.optimize import minimize
    mu0, Sigma0, xbar, Sxx_bar = (np.asarray(v, dtype=np.float64) for v in (mu0, Sigma0, xbar, Sxx_bar))
    d = mu0.shape[0]
    if not (float(n) > 1e-8 and np.all(np.isfinite(Sxx_bar)) and np.all(np.isfinite(xbar))):
        return mu0.astype(np.float32), Sigma0.astype(np.float32)
    tril = np.tril_indices(d)
    scatter_xbar = Sxx_bar - np.outer(xbar, xbar)

    def unpack(x):
        L = np.zeros((d, d))
        L[tril] = x[d:]
        return x[:d], L

    def sigma(L):
        return L @ L.T + eps * np.eye(d)

    def obj(x):
        mu, L = unpack(x)
        S = sigma(L)
        diff = xbar - mu
        scatter = scatter_xbar + np.outer(diff, diff)
        Sinv = np.linalg.inv(S)
        f = 0.5 * (np.linalg.slogdet(S)[1] + np.trace(Sinv @ scatter))
        G = 0.5 * (Sinv - Sinv @ scatter @ Sinv)
        return f, np.concatenate([-Sinv @ diff, (2 * G @ L)[tril]])

    def dsigma(L, j, k):
        M = np.zeros((d, d))
        M[j] += L[k]
        M[k] += L[j]
        return M[tril]

    def e_mu(j):
        return np.eye(d)[j]

    def eq_fun(x):
        mu, L = unpack(x)
        S = sigma(L)
        return np.array([mu[a] - mu[b], S[a, a] - S[b, b], S[a, i] - S[b, i]])

    def eq_jac(x):
        _, L = unpack(x)
        z_mu, z_L = np.zeros(d), np.zeros(len(tril[0]))
        return np.array([
            np.concatenate([e_mu(a) - e_mu(b), z_L]),
            np.concatenate([z_mu, dsigma(L, a, a) - dsigma(L, b, b)]),
            np.concatenate([z_mu, dsigma(L, a, i) - dsigma(L, b, i)]),
        ])

    def ineq_fun(x):
        return np.array([x[i] - x[a]])

    def ineq_jac(x):
        return np.concatenate([e_mu(i) - e_mu(a), np.zeros(len(tril[0]))])[None]

    w, V = np.linalg.eigh(0.5 * (Sigma0 + Sigma0.T))
    L0 = np.linalg.cholesky((V * np.clip(w - jitter, 1e-10, None)) @ V.T)
    x0 = np.concatenate([mu0, L0[tril]])
    res = minimize(
        obj, x0, jac=True, method="SLSQP",
        constraints=[{"type": "eq", "fun": eq_fun, "jac": eq_jac},
                     {"type": "ineq", "fun": ineq_fun, "jac": ineq_jac}],
        options={"maxiter": 200, "ftol": 1e-10},
    )
    x = res.x if np.all(np.isfinite(res.x)) else x0
    mu, L = unpack(x)
    return mu.astype(np.float32), (sigma(L) + jitter * np.eye(d)).astype(np.float32)


def swap_symmetrize(cov, dims):
    perm = list(range(cov.shape[-1]))
    perm[dims[0]], perm[dims[1]] = perm[dims[1]], perm[dims[0]]
    perm = jnp.array(perm)
    return 0.5 * (cov + cov[perm][:, perm])


def params_all_finite(params):
    return jnp.all(jnp.array([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(params)]))


_EM_STEPS = {}
_TRACED_EMISSION_ATTRS = ("penalty_lambda", "sigma_min")


class ParamsPhlagHMM(NamedTuple):
    initial: ParamsStandardHMMInitialState
    transitions: ParamsStandardHMMTransitions
    emissions: Any


class PhlagHMM(HMM):
    def __init__(
        self,
        num_states: int = 2,
        emission_dim: int = 1,
        emission_lambda: Scalar = 1,
        emission_parameterization: Tuple[str, ...] = None,
        initial_probs_concentration: Union[Scalar, Float[Array, "num_states"]] = 1.1,
        transition_concentration: Union[Scalar, Float[Array, "num_states num_states"]] = 1.1,
        model_design: str = "gaussian",
        transition_dirichlet_mean: bool = False,
        **kwargs,
    ):
        self.num_states = num_states
        self.emission_dim = emission_dim
        self.emission_lambda = emission_lambda
        if emission_parameterization is not None:
            self.emission_parameterization = emission_parameterization
        else:
            self.emission_parameterization = ("free",) * self.num_states

        self.initial_probs_concentration = initial_probs_concentration
        self.transition_concentration = transition_concentration

        self.initial_probs_m_step_state = None
        self.emissions_m_step_state = None
        self.transitions_m_step_state = None
        self._em_steps = {}

        self.initial_component = StandardHMMInitialState(
            num_states=self.num_states, initial_probs_concentration=self.initial_probs_concentration
        )
        self.transition_component = PhlagHMMTransitions(
            num_states=self.num_states, concentration=self.transition_concentration,
            dirichlet_mean=transition_dirichlet_mean,
        )
        if model_design == "kde":
            self.emission_component = PhlagKDEHMMEmissions(
                self.num_states, self.emission_dim, kwargs["kde_data"], cov_floor=kwargs.get("cov_floor", COV_FLOOR),
                bw_scale=kwargs.get("kde_bw_scale", 1.0), h=kwargs.get("kde_h"), loo=kwargs.get("kde_loo", False))
        elif model_design == "gmm":
            num_mixtures = kwargs.get("num_mixtures", 2)
            self.emission_component = PhlagGMMHMMEmissions(
                self.num_states,
                self.emission_dim,
                num_mixtures=num_mixtures,
                parameterization=self.emission_parameterization,
            )
        else:
            self.emission_component = PhlagHMMEmissions(
                self.num_states,
                self.emission_dim,
                penalty_lambda=self.emission_lambda,
                parameterization=self.emission_parameterization,
                lm_damping=kwargs.get("lm_damping", 1.0),
                repulsion_optimizer=kwargs.get("repulsion_optimizer", "lm"),
                penalty_lambda_anneal=kwargs.get("penalty_lambda_anneal", False),
                schedule=kwargs.get("schedule", (5, 10, 15, 20, 25, 30, 35, 40, 45, 50)),
                sigma_min=kwargs.get("sigma_min", SIGMA_MIN),
                anchor_dims=kwargs.get("anchor_dims", ()),
                anchor_value=kwargs.get("anchor_value", 0.0),
                cov_floor=kwargs.get("cov_floor", COV_FLOOR),
                no_floor=kwargs.get("no_floor", False),
                ehd_grid=kwargs.get("ehd_grid"),
                repulsion_eps=kwargs.get("repulsion_eps", 1e-7),
                entropy_scale=kwargs.get("entropy_scale", False),
                total_scale=kwargs.get("total_scale", False),
                no_jitter=kwargs.get("no_jitter", False),
                jitter=kwargs.get("jitter", 1e-6),
                jitter_objective=kwargs.get("jitter_objective", False),
                own_init=kwargs.get("own_init", False),
                joint=kwargs.get("joint", False),
                lm_best=kwargs.get("lm_best", False),
                current_params=kwargs.get("current_params", False),
                bd_ll=kwargs.get("bd_ll", False),
                hd_ll=kwargs.get("hd_ll", False),
            )
        super().__init__(
            num_states=self.num_states,
            initial_component=self.initial_component,
            transition_component=self.transition_component,
            emission_component=self.emission_component,
        )

    def initialize(
        self,
        key: PRNGKeyT = jr.PRNGKey(0),
        method: str = "prior",
        emission_probs: Optional[Float[Array, "num_states emission_dim num_classes"]] = None,
        initial_probs: Optional[Float[Array, "num_states"]] = None,
        transition_matrix: Optional[Float[Array, "num_states num_states"]] = None,
        initial_gmm_params: Optional[Tuple[Array, Array, Array]] = None,
    ) -> Tuple[ParamsPhlagHMM, ParamsPhlagHMM]:
        key1, key2, key3 = jr.split(key, 3)
        params, props = dict(), dict()
        params["initial"], props["initial"] = self.initial_component.initialize(
            key1, method=method, initial_probs=initial_probs
        )
        params["transitions"], props["transitions"] = self.transition_component.initialize(
            key2, method=method, transition_matrix=transition_matrix
        )
        if isinstance(self.emission_component, PhlagGMMHMMEmissions):
            params["emissions"], props["emissions"] = self.emission_component.initialize(
                key3, method=method, emission_probs=emission_probs, initial_gmm_params=initial_gmm_params
            )
        elif isinstance(self.emission_component, PhlagKDEHMMEmissions):
            params["emissions"], props["emissions"] = self.emission_component.initialize(
                key3, method=method, smoothed_probs=emission_probs
            )
        else:
            params["emissions"], props["emissions"] = self.emission_component.initialize(
                key3, method=method, emission_probs=emission_probs
            )
        return ParamsPhlagHMM(**params), ParamsPhlagHMM(**props)

    def initialize_m_step_state(
        self,
        params: HMMParameterSet,
        props: HMMPropertySet,
        initial_probs_m_step_state=None,
        transitions_m_step_state=None,
        emissions_m_step_state=None,
    ) -> Tuple[Any, Any, Any]:
        if initial_probs_m_step_state is not None:
            self.initial_probs_m_step_state = initial_probs_m_step_state
        if transitions_m_step_state is not None:
            self.transitions_m_step_state = transitions_m_step_state
        if emissions_m_step_state is not None:
            self.emissions_m_step_state = emissions_m_step_state

        if self.initial_probs_m_step_state is None:
            self.initial_probs_m_step_state = self.initial_component.initialize_m_step_state(
                params.initial, props.initial
            )
        if self.transitions_m_step_state is None:
            self.transitions_m_step_state = self.transition_component.initialize_m_step_state(
                params.transitions, props.transitions
            )
        if self.emissions_m_step_state is None:
            self.emissions_m_step_state = self.emission_component.initialize_m_step_state(
                params.emissions, props.emissions
            )
        return (
            self.initial_probs_m_step_state,
            self.transitions_m_step_state,
            self.emissions_m_step_state,
        )

    def log_prior(self, params: HMMParameterSet) -> Scalar:
        return self.transition_component.log_prior(params.transitions) + self.emission_component.log_prior(params.emissions)

    def state_emission_divergence(self, params: HMMParameterSet) -> Float[Array, "emission_dim"]:
        return self.emission_component.state_divergence(params.emissions)

    def em_divergence(self, params: HMMParameterSet) -> Float:
        """Squared Hellinger distance between states -- gaussian-only, since
        it depends on emission_component.em_divergence (see PhlagHMMEmissions)."""
        return self.emission_component.em_divergence(params.emissions)

    def m_step(
        self, params: HMMParameterSet, props: HMMPropertySet, batch_stats: PyTree, m_step_state: Any
    ) -> Tuple[HMMParameterSet, Any]:
        batch_initial_stats, batch_transition_stats, batch_emission_stats = batch_stats
        initial_probs_m_step_state, transitions_m_step_state, emissions_m_step_state = m_step_state

        initial_params, initial_probs_m_step_state = self.initial_component.m_step(
            params.initial, props.initial, batch_initial_stats, initial_probs_m_step_state
        )
        transition_params, transitions_m_step_state = self.transition_component.m_step(
            params.transitions, props.transitions, batch_transition_stats, transitions_m_step_state
        )
        emission_params, emissions_m_step_state = self.emission_component.m_step(
            params.emissions, props.emissions, batch_emission_stats, emissions_m_step_state
        )
        params = params._replace(
            initial=initial_params, transitions=transition_params, emissions=emission_params
        )
        m_step_state = (
            initial_probs_m_step_state,
            transitions_m_step_state,
            emissions_m_step_state,
        )
        return params, m_step_state

    def e_step(
        self,
        params: HMMParameterSet,
        emissions: Array,
        inputs: Optional[Float[Array, "num_timesteps input_dim"]] = None,
    ) -> Tuple[PyTree, Scalar]:
        args = self._inference_args(params, emissions, inputs)
        posterior = hmm_two_filter_smoother(*args)

        initial_stats = self.initial_component.collect_suff_stats(params.initial, posterior, inputs)
        transition_stats = self.transition_component.collect_suff_stats(
            params.transitions, posterior, inputs
        )
        emission_stats = self.emission_component.collect_suff_stats(
            params.emissions, posterior, emissions, inputs
        )
        return (initial_stats, transition_stats, emission_stats), posterior.marginal_loglik

    def _hypers(self):
        hypers = {
            "initial": self.initial_component.initial_probs_concentration,
            "transition": self.transition_component.concentration,
        }
        if isinstance(self.emission_component, PhlagHMMEmissions):
            for name in _TRACED_EMISSION_ATTRS:
                hypers[name] = jnp.asarray(getattr(self.emission_component, name), dtype=jnp.float32)
            if self.emission_component.ehd_grid is not None:
                hypers["ehd_grid"] = self.emission_component.ehd_grid
        return hypers

    def _with_hypers(self, hypers):
        model = copy.copy(self)
        model.initial_component = copy.copy(self.initial_component)
        model.initial_component.initial_probs_concentration = hypers["initial"]
        model.transition_component = copy.copy(self.transition_component)
        model.transition_component.concentration = hypers["transition"]
        model.emission_component = copy.copy(self.emission_component)
        for name in _TRACED_EMISSION_ATTRS:
            if name in hypers:
                setattr(model.emission_component, name, hypers[name])
        if "ehd_grid" in hypers:
            model.emission_component.ehd_grid = hypers["ehd_grid"]
        return model

    def _em_step_fn(self, props):
        emission = self.emission_component
        trainable = tuple(
            leaf.trainable for leaf in jax.tree_util.tree_leaves(
                props, is_leaf=lambda x: isinstance(x, ParameterProperties))
        )
        key = (self.num_states, self.transition_component.dirichlet_mean, trainable)
        if isinstance(emission, PhlagHMMEmissions):
            cache = _EM_STEPS
            key += tuple(sorted((k, v) for k, v in vars(emission).items() if k not in (*_TRACED_EMISSION_ATTRS, "ehd_grid")))
            key += (emission.ehd_grid is not None,)
        else:
            cache = self._em_steps
        if key not in cache:
            @jax.jit
            def em_step(hypers, params, m_step_state, batch_emissions, batch_inputs):
                model = self._with_hypers(hypers)
                batch_stats, lls = jax.vmap(partial(model.e_step, params))(batch_emissions, batch_inputs)
                lp = model.log_prior(params) + lls.sum()
                params, m_step_state = model.m_step(params, props, batch_stats, m_step_state)
                return params, m_step_state, lp, lls.sum(), model.expected_complete_ll(params, batch_stats)

            cache[key] = em_step
        return cache[key]

    def expected_complete_ll(self, params, batch_stats):
        init_stats, trans_stats, em_stats = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), batch_stats)
        xlogp = lambda c, p: jnp.sum(jnp.where(c > 0, c * jnp.log(jnp.where(c > 0, p, 1.0)), 0.0))
        q = xlogp(init_stats, params.initial.probs) + xlogp(trans_stats, params.transitions.transition_matrix)
        if isinstance(self.emission_component, PhlagKDEHMMEmissions):
            lls = self._inference_args(params, self.emission_component.data, None)[2]
            return q + jnp.sum(em_stats["smoothed_probs"] * lls)
        if not isinstance(self.emission_component, PhlagHMMEmissions):
            return jnp.nan
        em = self.emission_component
        d = self.emission_dim
        n, sx, sxx = em_stats["sum_weights"], em_stats["sum_x"], em_stats["sum_xxT"]
        mu = params.emissions.means
        Sigma = params.emissions.covariances + (em.jitter if em.jitter_objective else 0.0) * jnp.eye(d)
        scatter = sxx - jnp.einsum("ki,kj->kij", sx, mu) - jnp.einsum("ki,kj->kij", mu, sx) + n[:, None, None] * jnp.einsum("ki,kj->kij", mu, mu)
        logdet = jnp.linalg.slogdet(Sigma)[1]
        tr = jnp.trace(jnp.linalg.solve(Sigma, scatter), axis1=-2, axis2=-1)
        return q + jnp.sum(-0.5 * (n * (d * jnp.log(2 * jnp.pi) + logdet) + tr))

    def fit_em(
        self,
        params,
        props,
        emissions,
        inputs=None,
        num_iters=50,
        verbose=True,
        outer_iter=None,
        step_callback=None,
        ll_tol=None,
        prev_ll=None,
    ):
        from dynamax.utils.utils import ensure_array_has_batch_dim

        batch_emissions = ensure_array_has_batch_dim(emissions, self.emission_shape)
        batch_inputs = ensure_array_has_batch_dim(inputs, self.inputs_shape)

        em_step = self._em_step_fn(props)
        hypers = self._hypers()

        log_probs, trace = [], []
        if outer_iter is not None:
            # Clip counters always start fresh for this fit_em call (matches
            # the non-annealed branch below) -- only the annealing clock t is
            # explicitly seeded from outer_iter.
            m_step_state = self.initialize_m_step_state(
                params, props,
                emissions_m_step_state=(
                    jnp.array(float(outer_iter)),
                    jnp.array(0, dtype=jnp.int32),
                    jnp.array(0, dtype=jnp.int32),
                    jnp.array(0.0),
                ),
            )
        else:
            m_step_state = self.initialize_m_step_state(params, props)

        if verbose:
            tm_init = params.transitions.transition_matrix
            tm_init_str = ", ".join(f"[{', '.join(f'{x:.6f}' for x in row)}]" for row in tm_init.tolist())
            print(f"Initial Transition matrix: {tm_init_str}")

        last_finite_params, last_finite_lp = params, jnp.nan
        for step in range(num_iters):
            params, m_step_state, marginal_loglik, data_ll, m_ll = em_step(hypers, params, m_step_state, batch_emissions, batch_inputs)
            log_probs.append(marginal_loglik)
            emissions_state = m_step_state[2]
            trace.append((float(data_ll), float(emissions_state[3]) if isinstance(emissions_state, tuple) else 0.0, float(m_ll)))
            if step_callback is not None:
                step_callback(params)
            finite = params_all_finite(params)
            last_finite_params = jax.tree_util.tree_map(lambda new, old: jnp.where(finite, new, old), params, last_finite_params)
            last_finite_lp = jnp.where(jnp.isfinite(marginal_loglik), marginal_loglik, last_finite_lp)

            if ll_tol is not None:
                if prev_ll is not None and abs(trace[-1][2] - prev_ll) < ll_tol:
                    break
                prev_ll = trace[-1][2]

            if verbose:
                tm = params.transitions.transition_matrix
                tm_str = ", ".join(f"[{', '.join(f'{x:.6f}' for x in row)}]" for row in tm.tolist())
                print(f"EM iteration {step + 1}/{num_iters} - Transition matrix: {tm_str} - {emission_norm_str(params)}")

        # Gradient clip diagnostics only exist for gaussian/REPULSION fits --
        # PhlagGMMHMMEmissions.m_step passes emissions_m_step_state through
        # untouched (always None), so there's nothing to report for gmm.
        _, _, emissions_m_step_state = m_step_state
        if isinstance(self.emission_component, PhlagHMMEmissions):
            _, clip_count, clip_attempts, _ = emissions_m_step_state
            clip_count, clip_attempts = int(clip_count), int(clip_attempts)
        else:
            clip_count, clip_attempts = 0, 0

        return params, jnp.array(log_probs), clip_count, clip_attempts, last_finite_params, last_finite_lp, np.array(trace).reshape(-1, 3)
