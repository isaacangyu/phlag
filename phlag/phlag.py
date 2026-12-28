import sys
import pathlib
import os
import contextlib
import argparse
import math
import re
import textwrap

import jax
import numpy as np
import jax.numpy as jnp

jax.config.update("jax_compilation_cache_dir", os.environ.get("PHLAG_JAX_CACHE", str(pathlib.Path.home() / ".cache" / "phlag" / "jax")))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

from collections import defaultdict
from functools import partial
from tqdm import tqdm
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import hmm
from . import utils
from .caster import step_size_or_fraction, CasterPlotter, add_subdivision_xticks
from .utils import PHLAG_SEGMENT_DEFAULTS, parse_phlag_param_segment, KDE_MODES, kde_option, kde_h_option, kde_tol_option, rewrite_kde_h, normalize_kde_args

PSI_EPS = 1e-6
NUM_STATES = 2
KDE_EM_ITERS = 50
MLE_EPS = 1e-7
DEFAULT_WINDOW_SIZE = 10000
INITIAL_PROBS = jnp.array([1.0000, 0.0000], dtype=jnp.float32)
# Chosen independently of any observed run's data: clipping engaging on more
# than a quarter of all LM step attempts over a fit means the optimizer is
# being bottlenecked by the step-norm safety cap rather than occasionally
# catching a rare bad step.
GRADIENT_CLIP_UNSAFE_RATE_THRESHOLD = 0.25


def kde_bw_scale(option):
    return 1.0 if option is None or option in KDE_MODES else float(option)


def get_topology_names(dim):
    """Maps an emission dimension count to human-readable topology labels."""
    if dim == 3:
        return ["ABBA", "BABA", "AABB"]
    if dim == 2:
        return ["ILR1", "ILR2"]
    return [f"Coord {i+1}" for i in range(dim)]


def get_state_mu_sigma_pdf(params, model_design, state, dim, x_vals):
    """Extracts (mu, sigma, pdf_vals) for a given HMM state/dimension, branching on model_design."""
    if model_design == "gmm":
        w = np.array(params.emissions.mixture_weights[state])
        m_means = np.array(params.emissions.means[state, :, dim])
        m_vars = np.array(params.emissions.covariances[state, :, dim, dim])
        m_stds = np.sqrt(np.clip(m_vars, a_min=1e-6, a_max=None))
        pdf_vals = np.zeros_like(x_vals)
        for m in range(len(w)):
            pdf_vals += w[m] * stats.norm.pdf(x_vals, m_means[m], m_stds[m])
        mu = float(np.sum(w * m_means))
        var = float(np.sum(w * (m_stds ** 2 + m_means ** 2)) - mu ** 2)
        sigma = np.sqrt(max(1e-6, var))
    else:
        mu = float(params.emissions.means[state, dim])
        sigma = np.sqrt(np.clip(float(params.emissions.covariances[state, dim, dim]), a_min=1e-6, a_max=None))
        pdf_vals = stats.norm.pdf(x_vals, mu, sigma)
    return mu, sigma, pdf_vals


def format_report_value(value):
    """Formats a report table numeric value: up to 3 decimals, none if >=1000."""
    from .utils import format_number
    return format_number(value)


def is_finite_value(value):
    return value is not None and bool(np.isfinite(value))


def report_cell(value):
    return str(format_report_value(value)) if is_finite_value(value) else "-"


def hellinger2_1d(mu1, std1, mu2, std2):
    if std1 <= 0 or std2 <= 0:
        return float('nan')
    v = std1 ** 2 + std2 ** 2
    return max(1.0 - math.sqrt(2 * std1 * std2 / v) * math.exp(-(mu1 - mu2) ** 2 / (4 * v)), 0.0)


def count_trainable_params(params, props):
    """
    Total scalar element count across every leaf marked trainable=True in props,
    for a BIC parameter penalty. Counts declared array sizes (e.g. the 2x2
    transition matrix counts as 4), not row-stochastic-constrained degrees of
    freedom, so this is an upper bound on true DOF rather than an exact count.
    """
    from dynamax.parameters import ParameterProperties

    is_leaf = lambda node: isinstance(node, ParameterProperties)

    def _count(p, prop):
        return int(np.prod(p.shape)) if prop.trainable else 0

    counts = jax.tree_util.tree_map(_count, params, props, is_leaf=is_leaf)
    return int(sum(jax.tree_util.tree_leaves(counts)))


def _cluster_mean_cov(pts, D, eps=1e-4):
    """Mean vector and (jitter-regularized) full covariance matrix of a point cluster."""
    mu = np.mean(pts, axis=0)
    if len(pts) > 1:
        cov = np.atleast_2d(np.cov(pts, rowvar=False))
    else:
        cov = np.zeros((D, D))
    cov = cov + np.eye(D) * eps
    return mu, cov


def get_title_locus(caster_scores, output_file):
    from .utils import get_locus_description, all_null_title
    if caster_scores and (title := all_null_title(caster_scores)):
        return title
    if output_file:
        from .utils import get_out_relative_parts
        rel = get_out_relative_parts(pathlib.Path(output_file).resolve().parent.parts)
        if rel:
            return "/".join(rel)
    return get_locus_description(caster_scores)


def determine_optimal_mixtures(caster_scores_path, Y, pos_to_caster, silhouette_threshold, output_dir, n_clusters=2, topology_names=None):
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sorted_positions = sorted(pos_to_caster.keys())
    positions_kb = np.array(sorted_positions) / 1000.0

    D = Y.shape[-1]
    num_mixtures_matrix = np.zeros((NUM_STATES, D), dtype=int)
    dim_cluster_info = {}

    print("\n=== K-means Clustering & Silhouette Scores ===")

    topology_names = topology_names or get_topology_names(Y.shape[-1])

    # Topologies are always clustered together (shared multivariate mixture
    # components with full covariance across dims), never per-dimension.
    dims_to_iterate = [None]

    for d in dims_to_iterate:
        if d is None:
            y_d = Y
            topo_name = "All"
            y_plot = np.linalg.norm(Y, axis=1)
        else:
            y_d = np.array(Y[:, [d]])
            topo_name = topology_names[d]
            y_plot = y_d.ravel()

        kmeans_s2 = KMeans(n_clusters=2, random_state=42, n_init="auto")
        s_2 = silhouette_score(y_d, kmeans_s2.fit_predict(y_d))
        k_opt = n_clusters

        print(f"\nTopology / Dimension: {topo_name}")
        print(f"-k {n_clusters} given -- using k* = {n_clusters} directly (skipping k=2..10 search)")
        print(f"Global k=2 Score = {s_2:.6f}")
        print(f"Partitioning into Null and Alternative clusters (k* = {k_opt}):")

        kmeans_2 = KMeans(n_clusters=2, random_state=42, n_init="auto")
        labels_2 = kmeans_2.fit_predict(y_d)

        # Assign cluster labels to Null vs Alternative based on distance from global mean
        global_mean = np.mean(y_d, axis=0)
        mean_c0 = np.mean(y_d[labels_2 == 0], axis=0)
        mean_c1 = np.mean(y_d[labels_2 == 1], axis=0)

        dist_c0 = np.linalg.norm(mean_c0 - global_mean)
        dist_c1 = np.linalg.norm(mean_c1 - global_mean)

        if dist_c0 < dist_c1:
            null_lbl, alt_lbl = 0, 1
        else:
            null_lbl, alt_lbl = 1, 0

        y_sub_N = y_d[labels_2 == null_lbl]
        pos_sub_N = positions_kb[labels_2 == null_lbl]
        y_sub_A = y_d[labels_2 == alt_lbl]
        pos_sub_A = positions_kb[labels_2 == alt_lbl]

        n_N = len(y_sub_N)
        n_A = len(y_sub_A)

        # Search for best split kn + ka = k_opt minimizing total within-cluster sum of squares (inertia)
        best_kn = 1
        best_ka = k_opt - 1
        min_inertia = float('inf')

        print(f"\nEvaluating partitions (kn + ka = k* = {k_opt}):")
        print(f"{'Split':<12} | {'Null Inertia':<15} | {'Alt Inertia':<15} | {'Total Inertia':<15}")
        print("-" * 65)

        for kn in range(1, k_opt):
            ka = k_opt - kn
            if kn > n_N or ka > n_A:
                continue

            if kn == 1:
                w_n = float(np.sum((y_sub_N - np.mean(y_sub_N, axis=0)) ** 2))
            else:
                km_n = KMeans(n_clusters=kn, random_state=42, n_init="auto")
                km_n.fit(y_sub_N)
                w_n = float(km_n.inertia_)

            if ka == 1:
                w_a = float(np.sum((y_sub_A - np.mean(y_sub_A, axis=0)) ** 2))
            else:
                km_a = KMeans(n_clusters=ka, random_state=42, n_init="auto")
                km_a.fit(y_sub_A)
                w_a = float(km_a.inertia_)

            total_w = w_n + w_a
            marker = ""
            if total_w < min_inertia:
                min_inertia = total_w
                best_kn = kn
                best_ka = ka
                marker = " *"

            print(f"{kn:<2} + {ka:<2} = {k_opt:<2}  | {w_n:<15.6f} | {w_a:<15.6f} | {total_w:<15.6f}{marker}")

        print(f"Optimal split: Null count = {best_kn}, Alternative count = {best_ka} (Inertia: {min_inertia:.6f})")

        if d is None:
            num_mixtures_matrix[0, :] = best_kn
            num_mixtures_matrix[1, :] = best_ka
        else:
            num_mixtures_matrix[0, d] = best_kn
            num_mixtures_matrix[1, d] = best_ka

        if best_kn > 1:
            sub_kmeans = KMeans(n_clusters=best_kn, random_state=42, n_init="auto")
            sub_labels = sub_kmeans.fit_predict(y_sub_N)

            plt.figure(figsize=(10, 5))
            sns.set_theme(style="whitegrid")
            sns.scatterplot(x=pos_sub_N, y=y_plot[labels_2 == null_lbl], hue=sub_labels, palette="tab10", alpha=0.8, legend="full")
            plt.title(f"{topo_name} | Null Sub-cluster {best_kn}-means Clustering", fontsize=12, fontweight='bold')
            plt.xlabel("Position (kb)", fontsize=10)
            plt.ylabel("Normalized score", fontsize=10)
            plt.tight_layout()
            plot_path_sub_N = output_dir / f"kmeans_kstar_{topo_name}_null.png"
            plt.savefig(plot_path_sub_N, dpi=150)
            plt.close()
            print(f"Saved Null sub-cluster optimal plot to: {plot_path_sub_N}")

        if best_ka > 1:
            sub_kmeans = KMeans(n_clusters=best_ka, random_state=42, n_init="auto")
            sub_labels = sub_kmeans.fit_predict(y_sub_A)

            plt.figure(figsize=(10, 5))
            sns.set_theme(style="whitegrid")
            sns.scatterplot(x=pos_sub_A, y=y_plot[labels_2 == alt_lbl], hue=sub_labels, palette="tab10", alpha=0.8, legend="full")
            plt.title(f"{topo_name} | Alternative Sub-cluster {best_ka}-means Clustering", fontsize=12, fontweight='bold')
            plt.xlabel("Position (kb)", fontsize=10)
            plt.ylabel("Normalized score", fontsize=10)
            plt.tight_layout()
            plot_path_sub_A = output_dir / f"kmeans_kstar_{topo_name}_alternative.png"
            plt.savefig(plot_path_sub_A, dpi=150)
            plt.close()
            print(f"Saved Alternative sub-cluster optimal plot to: {plot_path_sub_A}")

        plt.figure(figsize=(10, 5))
        sns.set_theme(style="whitegrid")
        sns.scatterplot(x=positions_kb, y=y_plot, hue=labels_2, palette="tab10", alpha=0.8, legend="full")
        plt.title(f"{topo_name} | Optimal GMM Mixture Partitions (Null count={best_kn}, Alt count={best_ka})", fontsize=11, fontweight='bold')
        plt.xlabel("Position (kb)", fontsize=10)
        plt.ylabel("Normalized score", fontsize=10)
        plt.tight_layout()
        plot_path_opt = output_dir / f"kmeans_kstar_{topo_name}.png"
        plt.savefig(plot_path_opt, dpi=150)
        plt.close()
        print(f"Saved combined optimal plot to: {plot_path_opt}")

        null_params = []
        if best_kn == 1:
            mu_n, cov_n = _cluster_mean_cov(y_sub_N, D)
            null_params.append((1.0, mu_n, cov_n))
        else:
            km_n = KMeans(n_clusters=best_kn, random_state=42, n_init="auto")
            sub_labels_n = km_n.fit_predict(y_sub_N)
            for m in range(best_kn):
                pts = y_sub_N[sub_labels_n == m]
                if len(pts) > 0:
                    w = len(pts) / len(y_sub_N)
                    mu, cov = _cluster_mean_cov(pts, D)
                else:
                    w = 1.0 / best_kn
                    mu = km_n.cluster_centers_[m]
                    cov = np.eye(D) * 1e-4
                null_params.append((w, mu, cov))

        alt_params = []
        if best_ka == 1:
            mu_a, cov_a = _cluster_mean_cov(y_sub_A, D)
            alt_params.append((1.0, mu_a, cov_a))
        else:
            km_a = KMeans(n_clusters=best_ka, random_state=42, n_init="auto")
            sub_labels_a = km_a.fit_predict(y_sub_A)
            for m in range(best_ka):
                pts = y_sub_A[sub_labels_a == m]
                if len(pts) > 0:
                    w = len(pts) / len(y_sub_A)
                    mu, cov = _cluster_mean_cov(pts, D)
                else:
                    w = 1.0 / best_ka
                    mu = km_a.cluster_centers_[m]
                    cov = np.eye(D) * 1e-4
                alt_params.append((w, mu, cov))

        dim_cluster_info[d] = (null_params, alt_params)

    max_m = int(np.max(num_mixtures_matrix))
    init_means = np.zeros((NUM_STATES, max_m, D), dtype=np.float32)
    init_covariances = np.zeros((NUM_STATES, max_m, D, D), dtype=np.float32)
    init_weights = np.zeros((NUM_STATES, max_m), dtype=np.float32)

    null_params, alt_params = dim_cluster_info[None]
    for s_idx, state_params in enumerate([null_params, alt_params]):
        m_cnt = len(state_params)
        for m_idx, (w, mu, cov) in enumerate(state_params):
            init_weights[s_idx, m_idx] = w
            init_means[s_idx, m_idx, :] = mu
            init_covariances[s_idx, m_idx, :, :] = cov
        sum_w = np.sum(init_weights[s_idx, :m_cnt])
        if sum_w > 0:
            init_weights[s_idx, :m_cnt] /= sum_w

    gmm_init_params = (init_weights, init_means, init_covariances)
    return num_mixtures_matrix, gmm_init_params


_REPORTS_DIRS = {}
_HEADER_ARGS = {}
_HEADER_PARSER = []


def _report_header_args(report):
    key = (str(report), report.stat().st_mtime)
    if key not in _HEADER_ARGS:
        if not _HEADER_PARSER:
            _HEADER_PARSER.append(build_parser())
        with open(report) as f:
            tokens = rewrite_kde_h(strip_pareto_tokens(f.readline().split()[1:]))
        tokens = [t for i, t in enumerate(tokens) if t not in ("-L", "--n-iters") and (i == 0 or tokens[i - 1] not in ("-L", "--n-iters"))]
        try:
            with open(os.devnull, "w") as dn, contextlib.redirect_stderr(dn):
                _HEADER_ARGS[key] = _HEADER_PARSER[0].parse_known_args(tokens)[0]
            for dest in ("inner_iters", "kde_inner"):
                setattr(_HEADER_ARGS[key], dest, next((v[dest] for p in report.parts if dest in (v := parse_phlag_param_segment(p) or {})),
                                                      PHLAG_SEGMENT_DEFAULTS[dest]))
            if "--mle-eps" not in tokens and not any(p.startswith("mle-eps=") for p in report.parts):
                _HEADER_ARGS[key].mle_eps = None
            for flag, dest in (("own-init", "own_init"), ("current-params", "current_params"), ("bd-ll", "bd_ll"), ("hd-ll", "hd_ll")):
                if not {f"--{flag}", f"--no-{flag}"} & set(tokens) and flag not in report.parts:
                    setattr(_HEADER_ARGS[key], dest, False)
        except SystemExit:
            _HEADER_ARGS[key] = None
    return _HEADER_ARGS[key]


class Phlag:
    def __init__(self, args):
        self.args = args

        # Auto-extract model_design from filename if not explicitly passed
        self.extract_distribution_type_from_filename()

        self.validate_parameters()
        
        # Purely ingest CASTER scores instead of computing or reading QQS
        self.read_caster_scores(self.args.caster_scores)
        
        self.compute_emissions()
        if getattr(self.args, "model_design", "gaussian") == "gmm":
            self.determine_optimal_mixtures()
        self.initialize_hmm()
        self.initialize_output()

    def extract_distribution_type_from_filename(self):
        # If -d/--dist-type was explicitly passed, it wins outright.
        if getattr(self.args, "model_design", None) is not None:
            return

        # Otherwise infer from the input/output filename, falling back to
        # the "gaussian" default if neither filename carries a hint.
        filenames_to_check = []
        if hasattr(self.args, "caster_scores") and self.args.caster_scores:
            filenames_to_check.append(str(self.args.caster_scores))
        if hasattr(self.args, "output_file") and self.args.output_file:
            filenames_to_check.append(str(self.args.output_file))

        for fname in filenames_to_check:
            fname_lower = os.path.basename(fname).lower()
            if "gmm" in fname_lower:
                self.args.model_design = "gmm"
                break
            elif "gaussian" in fname_lower:
                self.args.model_design = "gaussian"
                break
        else:
            self.args.model_design = "gaussian"

    def validate_parameters(self):
        pass

    def read_caster_scores(self, path):
        """
        Reads CASTER scores file with guaranteed schema:
        pos  avg*ABBA  avg*BABA  avg*AABB  sliding_D* QuartetCnt
        Drops sliding_D* and QuartetCnt, mapping pos to the three topology scores.
        For --pair's chunk_scores.tsv (identified by the presence of q1/q2/q3,
        its normalized-proportion columns -- see CasterPlotter's own preference
        for the same columns), the raw c*ABBA/c*BABA/c*AABB sums are used
        (like dstar) rather than q1/q2/q3: q1/q2/q3 divide out almost all of
        the real signal (the three sums move nearly in lockstep, so their
        proportions cluster tightly around 1/3). `self.used_pair_scores` just
        records that q1/q2/q3 were present -- no rescaling happens here
        anymore; caster.py's own -z/--zscale flag (applied at write time,
        before this ever reads the file) is now the way to keep --pair's
        ~1e11-scale raw sums from causing float32 catastrophic cancellation
        in the Gaussian fit's covariance.
        Preserves the partial-based defaultdict structure for JAX consistency.
        Raises FileNotFoundError if the file path does not exist.
        """
        from .utils import resolve_input_file
        path_obj = pathlib.Path(path)
        resolved = resolve_input_file(path_obj, default_subdirs=["scores", "msa"], default_exts=[".tsv", ".txt"])
        if resolved and resolved.exists():
            path_obj = resolved

        path = str(path_obj)
        if hasattr(self, "args") and self.args:
            self.args.caster_scores = path_obj

        if not os.path.exists(path):
            raise FileNotFoundError(f"CASTER scores file not found at: {path}")

        import re
        self.source_fasta_path = None
        self.used_pair_scores = False
        self.used_signal_scores = False

        with open(path, "r") as f:
            header = f.readline()
            if not header:
                return

            header_parts = header.strip().split("\t") if "\t" in header else header.strip().split()
            lower_parts = [h.lower() for h in header_parts]
            is_file_header = bool(header_parts) and lower_parts[0] == "file"
            is_locus_header = bool(header_parts) and lower_parts[0] == "locus"
            has_q123 = all(q in lower_parts for q in ("q1", "q2", "q3"))

            abba_idx = next((i for i, n in enumerate(lower_parts) if 'abba' in n), None)
            baba_idx = next((i for i, n in enumerate(lower_parts) if 'baba' in n), None)
            aabb_idx = next((i for i, n in enumerate(lower_parts) if 'aabb' in n), None)

            ilr_idx_by_num = {}
            for i, n in enumerate(lower_parts):
                m = re.match(r'^c?\*?ilr(\d+)$', n)
                if m:
                    ilr_idx_by_num[int(m.group(1))] = i
            ilr_indices = [ilr_idx_by_num[k] for k in sorted(ilr_idx_by_num)] if ilr_idx_by_num else None

            signal_idx = lower_parts.index("signal") if "signal" in lower_parts else None
            if signal_idx is not None:
                score_indices = [signal_idx]
                self.used_signal_scores = True
            elif abba_idx is not None and baba_idx is not None and aabb_idx is not None:
                score_indices = [abba_idx, baba_idx, aabb_idx]
            elif ilr_indices:
                score_indices = ilr_indices
            elif has_q123:
                score_indices = [lower_parts.index("q1"), lower_parts.index("q2"), lower_parts.index("q3")]
            else:
                score_indices = [2, 3, 4] if (is_file_header or is_locus_header) else [1, 2, 3]

            self.topology_idx = list(range(len(score_indices)))
            self.topology_names = ["Signal"] if self.used_signal_scores else get_topology_names(len(score_indices))
            topologies = getattr(self.args, "topologies", None)
            if utils.signal_of_topologies(topologies):
                if not self.used_signal_scores:
                    sys.exit(f"Error: --topologies {topologies} needs a caster scores.tsv with a Signal column, not '{path}'")
            elif topologies:
                if score_indices == ilr_indices or len(score_indices) != 3:
                    sys.exit(f"Error: --topologies needs ABBA/BABA/AABB score columns, not '{path}'")
                self.topology_idx = [utils.TOPOLOGY_NAMES.index(t) for t in topologies.split(",")]
                self.topology_names = [utils.TOPOLOGY_NAMES[i] for i in self.topology_idx]
                score_indices = [score_indices[i] for i in self.topology_idx]

            self.pos_to_caster = defaultdict(partial(jnp.zeros, len(score_indices)))

            pos_idx = lower_parts.index("pos") if "pos" in lower_parts else (1 if (is_file_header or is_locus_header) else 0)

            pos_keys = []
            raw_scores = []
            for line in f:
                if not line.strip():
                    continue

                values = line.strip().split("\t") if "\t" in line else line.strip().split()

                try:
                    pos_key = int(values[pos_idx])
                    score_vec = [float(values[i]) for i in score_indices]
                except (ValueError, IndexError):
                    continue
                pos_keys.append(pos_key)
                raw_scores.append(score_vec)
                if self.source_fasta_path is None and is_file_header:
                    self.source_fasta_path = values[0]

        if len(pos_keys) == 0:
            sys.exit(f"Error: No valid window scores parsed from CASTER score file '{path}'. Please check that sequence headers in the FASTA match the species in the mapping file.")

        raw_scores = np.array(raw_scores, dtype=np.float64)
        if has_q123:
            self.used_pair_scores = True

        for pos_key, score_vec in zip(pos_keys, raw_scores):
            self.pos_to_caster[pos_key] = jnp.array(score_vec, dtype=jnp.float32)

    def compute_emissions(self):
        sorted_positions = sorted(self.pos_to_caster.keys())
        raw_caster_matrix = jnp.stack([self.pos_to_caster[pos] for pos in sorted_positions], axis=0)
        self.Y = raw_caster_matrix

    def get_default_out_dir(self):
        import re
        input_path = pathlib.Path(self.args.caster_scores)
        dist_type = getattr(self.args, "model_design", "gaussian")
        from .utils import parse_filename_to_dir_structure, get_repo_root, get_data_dir, get_phlag_output_base, get_short_sim_name, get_out_root
        parsed = parse_filename_to_dir_structure(input_path.stem)

        if not getattr(self.args, "bench", False):
            from .utils import SIM_CATEGORY_PAIRS, get_phlag_param_segments
            segments = pathlib.Path(*get_phlag_param_segments(self.args))
            parts = input_path.parts
            size_dir_idx = None
            for i, part in enumerate(parts[:-1]):
                if re.fullmatch(r'[cw]\d+[km]?_s\d+[km]?(_site)?(_z)?(_i)?(_n)?(_norm-eps)?', part, re.IGNORECASE):
                    size_dir_idx = i
                    break
            if size_dir_idx is not None and "caster" not in parts:
                variant_end = size_dir_idx + 1
                while variant_end < len(parts) - 1 and parts[variant_end] in ("site", "snr-max", "snr-avg", "signal-max", "signal-avg", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null"):
                    variant_end += 1
                if "out" in parts[:size_dir_idx]:
                    prefix_start = len(parts[:size_dir_idx]) - parts[:size_dir_idx][::-1].index("out")
                    if parts[prefix_start] == "msa":
                        prefix_start += 1
                elif size_dir_idx >= 4 and tuple(parts[size_dir_idx - 4:size_dir_idx - 2]) in SIM_CATEGORY_PAIRS:
                    prefix_start = size_dir_idx - 4
                else:
                    prefix_start = size_dir_idx - 1
                return (
                    get_out_root() / pathlib.Path(*(p for p in parts[prefix_start:variant_end] if p not in utils.SIGNAL_MODES))
                    / segments
                )
            if size_dir_idx is not None:
                variant_end = size_dir_idx + 1
                while variant_end < len(parts) - 1 and parts[variant_end] in ("site", "snr-max", "snr-avg", "signal-max", "signal-avg", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null"):
                    variant_end += 1
                locus = parts[variant_end:-1]
                if (len(locus) == 4 and tuple(locus[:2]) in SIM_CATEGORY_PAIRS) or (len(locus) == 3 and locus[0] == utils.NULL_SIM_CATEGORY):
                    return get_out_root() / pathlib.Path(*locus, *(p for p in parts[size_dir_idx:variant_end] if p not in utils.SIGNAL_MODES)) / segments
            if parsed:
                node_name = get_short_sim_name(parsed["alt"])
            elif "caster" in input_path.parts:
                from .utils import get_simulation_node_name
                node_name = get_simulation_node_name(input_path) or input_path.parent.name
            else:
                node_name = input_path.parent.name
            return get_out_root() / segments / node_name

        # --bench (set only by benchmark's own subprocess invocations) keeps
        # output in the shared canonical tree.
        # --output-base replaces the usual '<model-design>/w<W>_s<S>' prefix
        # wholesale -- it already carries whatever variant/window/step
        # structure the caller wants.
        output_base = getattr(self.args, "output_base", None)
        dist_prefix = pathlib.PurePosixPath(output_base) if output_base else pathlib.PurePosixPath(dist_type)

        conn_env = os.environ.get("CONNECTION_DIR")
        if conn_env:
            base_dir = pathlib.Path(conn_env)
        else:
            base_dir = get_data_dir()
            if base_dir == get_repo_root() / "caster":
                base_dir = get_repo_root() / "connection_dir"

        phlag_base = get_phlag_output_base(base_dir)

        if parsed:
            rel_dir = parsed["relative_dir"]
            out_dir = phlag_base / dist_prefix / rel_dir
        else:
            # scores.tsv lives under a canonical, --output-base/dist_type-
            # independent store/caster/w<W>_s<S>/... tree (see caster.py's own
            # output-path derivation) -- report.tsv's location is still
            # base-dependent, so all phlag needs from the input path is the
            # w<W>_s<S> segment (immediately after caster/) plus the
            # category/subcategory/sim_name/pattern segments that follow it,
            # re-rooted under phlag's own dist_prefix. Where caster/ itself
            # sat is otherwise irrelevant, EXCEPT: when there's no
            # --output-base, dist_prefix is dist_type alone (no window/step),
            # so the 'w<W>_s<S>' segment has to be pulled from the path
            # explicitly to keep report.tsv under the usual
            # '<dist_type>/w<W>_s<S>/...' tree instead of silently losing it.
            parts = input_path.parts
            caster_idx = None
            for i in range(len(parts) - 1, -1, -1):
                if parts[i] == "caster":
                    caster_idx = i
                    break
            if caster_idx is not None and caster_idx + 1 < len(parts) - 1:
                w_s_part = parts[caster_idx + 1]
                rel_parts = list(parts[caster_idx + 2:-1])
                # caster's tree nests site/ilr/normalize variant markers (plus
                # normalize's own nested 'norm-eps' segment when --norm-eps
                # was set, see get_expected_caster_sim_dir) right after the
                # size segment, but the report tree never carries that
                # nesting -- reports sit flat under
                # <category>/<subcategory>/<sim_name>/ regardless of variant,
                # so strip them instead of mirroring them into out_dir (which
                # otherwise doubled up with an --output-base that already
                # names the variant, e.g. .../ilr/rho.../reports). Any future
                # marker segment nested here needs adding to this strip set
                # too, or it leaks into out_dir the same way 'norm-eps'
                # would have (see phlag/caster.py's own naming-convention
                # note in _derive_output_path).
                while rel_parts and rel_parts[0] in ("site", "snr-max", "snr-avg", "signal-max", "signal-avg", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null"):
                    rel_parts.pop(0)
            else:
                w_s_part = None
                rel_parts = []
            if rel_parts:
                if not output_base and w_s_part is not None and re.match(r'w\w+_s\w+', w_s_part):
                    dist_prefix = pathlib.PurePosixPath(dist_type) / w_s_part
                sub_path = pathlib.Path(*rel_parts)
                out_dir = phlag_base / dist_prefix / sub_path
            else:
                from .utils import get_simulation_categories, get_short_sim_name
                cats = get_simulation_categories(input_path.stem)
                pattern_name = get_short_sim_name(input_path.stem)
                cat_prefix = pathlib.Path(*cats) if cats else pathlib.Path()
                out_dir = phlag_base / dist_prefix / cat_prefix / pattern_name
        return out_dir

    def determine_optimal_mixtures(self):
        if self.args.output_file:
            output_dir = pathlib.Path(self.args.output_file).parent
        else:
            output_dir = self.get_default_out_dir()

        output_dir.mkdir(parents=True, exist_ok=True)

        num_mixtures_matrix, self.gmm_init_params = determine_optimal_mixtures(
            self.args.caster_scores,
            self.Y,
            self.pos_to_caster,
            self.args.silhouette_threshold,
            output_dir,
            n_clusters=self.args.n_clusters,
            topology_names=self.topology_names,
        )

        self.num_mixtures = int(np.max(num_mixtures_matrix))
        self.mixture_masks = np.zeros((NUM_STATES, self.num_mixtures), dtype=np.float32)
        for s in range(NUM_STATES):
            m_count = num_mixtures_matrix[s, 0]
            self.mixture_masks[s, :m_count] = 1.0

        self.mixture_masks = jnp.array(self.mixture_masks)
        
        print(f"\nFinal configuration: num_mixtures = {self.num_mixtures}, mixture_masks = \n{self.mixture_masks}\n")

    def initialize_output(self):
        if getattr(self.args, "output_file", None):
            self.output_file = pathlib.Path(self.args.output_file)
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = self.get_default_out_dir()
            if getattr(self.args, "bench", False):
                # Flat '<pattern>.tsv' -- out_dir.name is always the pattern
                # (every get_default_out_dir branch ends with it as the last
                # segment) -- matching the existing benchmark reports/ archive
                # shape exactly, so no migration is needed for prior runs.
                out_dir.parent.mkdir(parents=True, exist_ok=True)
                self.output_file = out_dir.parent / f"{out_dir.name}.tsv"
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                self.output_file = out_dir / "report.tsv"

        headers = [f"{' '.join(sys.argv)}"]
        self.output_str = "\n".join(headers)

    def get_n_best_viterbi_paths(self, initial_probs, transition_matrix, log_likelihoods, n):
        T, K = log_likelihoods.shape
        log_V = np.full((T, K, n), -np.inf)
        BP = np.zeros((T, K, n, 2), dtype=int)
        
        log_pi = np.log(initial_probs + 1e-12)
        log_A = np.log(transition_matrix + 1e-12)
        
        for s in range(K):
            log_V[0, s, 0] = log_pi[s] + log_likelihoods[0, s]
            
        for t in range(1, T):
            for s in range(K):
                candidates = []
                for s_prev in range(K):
                    for k_prev in range(n):
                        score = log_V[t-1, s_prev, k_prev] + log_A[s_prev, s] + log_likelihoods[t, s]
                        if score > -np.inf:
                            candidates.append((score, s_prev, k_prev))
                if not candidates:
                    continue
                candidates.sort(key=lambda x: x[0], reverse=True)
                for i in range(min(n, len(candidates))):
                    log_V[t, s, i] = candidates[i][0]
                    BP[t, s, i] = [candidates[i][1], candidates[i][2]]
                    
        final_candidates = []
        for s in range(K):
            for k in range(n):
                score = log_V[T-1, s, k]
                if score > -np.inf:
                    final_candidates.append((score, s, k))
        final_candidates.sort(key=lambda x: x[0], reverse=True)
        
        paths = []
        path_likelihoods = []
        for rank in range(min(n, len(final_candidates))):
            score, s_last, k_last = final_candidates[rank]
            path = np.zeros(T, dtype=int)
            path[T-1] = s_last
            curr_k = k_last
            likelihoods = np.zeros(T)
            likelihoods[T-1] = score
            for t in range(T-2, -1, -1):
                s_next = path[t+1]
                bp = BP[t+1, s_next, curr_k]
                path[t] = bp[0]
                curr_k = bp[1]
                likelihoods[t] = log_V[t, path[t], curr_k]
            paths.append(path)
            path_likelihoods.append(likelihoods)
        return paths, path_likelihoods

    def compute_ground_truth(self):
        # Extract the required ground truth pattern from the input filename/path.
        # Format example: ...a1n5a2a3n8n1...
        # 'a' = anomaly locus block of 500Kb, 'n' = normal locus block of 500Kb
        # Each token (e.g., 'n1', 'n8', 'a1', 'n5') represents one 500Kb locus block.
        input_path_obj = pathlib.Path(self.args.caster_scores)

        sorted_positions = sorted(self.pos_to_caster.keys())
        y_true = np.zeros(len(sorted_positions), dtype=int)

        # 0. Explicit --locus-pattern override (needed once caster.py's flat
        # standalone output stopped encoding the pattern in scores.tsv's path).
        pattern_str = getattr(self.args, "locus_pattern", None)
        # 1. Try to find the pattern in the path parts (matches [an]\d+ blocks, range syntax, or start-end coords)
        pattern_full_match_regex = r'(?:[an]\d+)+(?:[_,]\d+-\d+(?:[_,]\d+-\d+)*)?|(?:[an]\d+(?:-[an]?\d+)?(?:[_,])?)+|\d+-\d+(?:[_,]\d+-\d+)*'
        if not pattern_str:
            for part in reversed(input_path_obj.parts):
                if re.fullmatch(pattern_full_match_regex, part):
                    pattern_str = part
                    break

        # 2. Try the file stem
        if not pattern_str:
            pattern_str_match = re.search(r'((?:[an]\d+)+(?:[_,]\d+-\d+(?:[_,]\d+-\d+)*)?|(?:[an]\d+(?:-[an]?\d+)?(?:[_,])?){2,}|\d+-\d+(?:[_,]\d+-\d+)*)', input_path_obj.stem)
            if pattern_str_match:
                pattern_str = pattern_str_match.group(1)

        # 3. Try the source FASTA path caster recorded in scores.tsv's own
        # 'file' column (read_caster_scores captures it as
        # self.source_fasta_path) -- still encodes the pattern even once
        # caster_scores' own path/filename stops doing so, e.g. the flat
        # standalone out/<node>/scores.tsv layout.
        if not pattern_str and getattr(self, "source_fasta_path", None):
            source_path_obj = pathlib.Path(self.source_fasta_path)
            for part in reversed(source_path_obj.parts):
                if re.fullmatch(pattern_full_match_regex, part):
                    pattern_str = part
                    break
            if not pattern_str:
                pattern_str_match = re.search(r'((?:[an]\d+)+(?:[_,]\d+-\d+(?:[_,]\d+-\d+)*)?|(?:[an]\d+(?:-[an]?\d+)?(?:[_,])?){2,}|\d+-\d+(?:[_,]\d+-\d+)*)', source_path_obj.stem)
                if pattern_str_match:
                    pattern_str = pattern_str_match.group(1)

        # No pattern found anywhere (and none given explicitly): evaluation
        # against ground truth isn't possible -- degrade gracefully (skip
        # metrics/ground-truth plots) instead of erroring, since standalone
        # runs on non-simulation data or flat-output paths legitimately have
        # no ground truth to compare against.
        all_null = utils.ALL_NULL_SEGMENT in input_path_obj.parts and not getattr(self.args, "locus_pattern", None)
        self.gt_pattern_label = (f"pattern {pattern_str} (all-null: anomaly windows removed, ground truth all Null)"
                                 if all_null else f"pattern {pattern_str}") if pattern_str or all_null else None
        self.all_null_junctions = []
        if all_null:
            if pattern_str and sorted_positions:
                span = sorted_positions[-1]
                _, ivs, _ = utils.parse_pattern_string(pattern_str, block_size_bp=500000, total_span=span)
                removed = sum(e - s for s, e in ivs)
                if ivs and 0 < removed < span:
                    _, ivs, _ = utils.parse_pattern_string(pattern_str, block_size_bp=500000, total_span=span * span / (span - removed))
                    shift = 0.0
                    for s, e in sorted(ivs):
                        self.all_null_junctions.append(s - shift)
                        shift += e - s
            pattern_str = utils.ALL_NULL_PATTERN
        self.has_ground_truth = False
        self.flipped_for_eval = False
        self.anomaly_intervals = None
        if not pattern_str:
            print(f"Warning: No ground truth locus pattern found for '{input_path_obj}' (and no --locus-pattern given) -- skipping evaluation metrics and ground-truth plots.")
        else:
            from .utils import parse_pattern_string
            total_span = sorted_positions[-1] if sorted_positions else None
            blocks, anomaly_intervals, _ = parse_pattern_string(pattern_str, block_size_bp=500000, total_span=total_span)
            if not blocks:
                print(f"Warning: Could not parse ground truth locus pattern '{pattern_str}' from '{input_path_obj}' -- skipping evaluation metrics and ground-truth plots.")
            else:
                self.has_ground_truth = True
                self.anomaly_intervals = anomaly_intervals
                for idx, pos in enumerate(sorted_positions):
                    for start_bp, end_bp in anomaly_intervals:
                        if start_bp <= pos <= end_bp:
                            y_true[idx] = 1
                            break
        return y_true

    def correct_transition_params(self):
        arg = self.args.correct_transition
        if arg.lower() != "auto":
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", arg)]
            if len(nums) == 2:
                p0, p1 = nums
                tm = np.array([[p0, 1.0 - p0], [1.0 - p1, p1]], dtype=np.float32)
            elif len(nums) == 4:
                tm = np.array(nums, dtype=np.float32).reshape(2, 2)
            else:
                print(f"Warning: Could not parse transition values from '{arg}'. Using auto ground-truth estimation.")
                arg = "auto"
            if arg != "auto":
                leave_null, leave_alt = 1.0 - tm[0, 0], 1.0 - tm[1, 1]
                stay_null = leave_alt / (leave_null + leave_alt) if (leave_null + leave_alt) > 0 else 0.5
                return tm, np.array([stay_null, 1.0 - stay_null], dtype=np.float32)
        y_true = self.compute_ground_truth()
        if not self.has_ground_truth:
            print("Warning: --correct-transition auto requested but no ground truth pattern is available -- skipping.")
            return None
        counts = np.array([[np.sum((y_true[:-1] == a) & (y_true[1:] == b)) for b in (0, 1)] for a in (0, 1)], dtype=float)
        rows = counts.sum(axis=1, keepdims=True)
        tm = np.where(rows > 0, counts / np.where(rows > 0, rows, 1), 0.5).astype(np.float32)
        n_alt = float(np.sum(y_true == 1))
        return tm, np.array([1.0 - n_alt / len(y_true), n_alt / len(y_true)], dtype=np.float32)

    def compute_output(self, plot_states=True):
        divergence = self.hmm.state_emission_divergence(self.params)
        try:
            emission_divergence_str = ", ".join(map(str, divergence.tolist()))
        except TypeError:
            emission_divergence_str = str(float(divergence))

        # Squared Hellinger distance between states -- gaussian-only (depends
        # on the full covariance matrix; beta/gmm emissions have no analog).
        em_hellinger2_distance = None
        if getattr(self.args, "model_design", "gaussian") == "gaussian":
            em_hellinger2_distance = float(self.hmm.em_divergence(self.params))
        self.em_hellinger2 = em_hellinger2_distance
        self.gt_hellinger2 = None
        self.viterbi_hd_value = None
        self.viterbi_ehd_value = None
        self.gt_ehd_value = None


        log_likelihoods = self.emission_lls()
        
        initial_probs_np = np.array(self.params.initial.probs)
        transition_matrix_np = np.array(self.params.transitions.transition_matrix)
        log_likelihoods_np = np.array(log_likelihoods)
        
        y_true = self.compute_ground_truth()

        # Store ground truth info and compute the ground-truth-split empirical fits
        # (Null vs Alt), shared by the report's relative-error stats and the dist.png top row
        self.y_true = y_true
        self.ground_truth_fits = {}
        Y_np = np.array(self.Y)
        for d in range(Y_np.shape[-1]):
            null_vals = Y_np[y_true == 0, d]
            alt_vals = Y_np[y_true == 1, d]
            if len(null_vals) > 1 and len(alt_vals) > 1:
                mu_null, std_null = stats.norm.fit(null_vals)
                mu_alt, std_alt = stats.norm.fit(alt_vals)
                self.ground_truth_fits[d] = (float(mu_null), float(std_null), float(mu_alt), float(std_alt))

        n_paths = getattr(self.args, "best_paths", 1)
        paths, path_likelihoods = self.get_n_best_viterbi_paths(
            initial_probs_np, transition_matrix_np, log_likelihoods_np, n_paths
        )

        # An EM run can diverge (transition matrix -> NaN, usually one state
        # starved of data during annealing/repulsion) -- log(NaN) is NaN, so
        # every Viterbi score compares false against -inf and get_n_best_
        # viterbi_paths returns no path at all rather than a bad one. Retry
        # once against the pre-EM initial transition matrix (always finite,
        # see fit_em) instead of crashing on paths[0]; the fitted emissions
        # are unaffected; note this fallback in the report so it's visible.
        # run() already rolls a diverged fit back to its last finite params,
        # so this only triggers for a .fit.pkl saved before that rollback.
        viterbi_fallback_used = False
        if not paths:
            print(
                "\nWarning: EM's fitted transition matrix diverged to NaN -- "
                "falling back to the initial transition matrix for Viterbi decoding.\n"
            )
            paths, path_likelihoods = self.get_n_best_viterbi_paths(
                initial_probs_np, self.initial_transition_matrix, log_likelihoods_np, n_paths
            )
            viterbi_fallback_used = True

        from .utils import format_number

        # Calculate metrics for primary Viterbi path (Path 1) -- only
        # meaningful with a real ground truth to compare against; without
        # one, skip evaluation entirely (flipping to "match" an all-null
        # y_true would silently relabel states based on nothing) rather than
        # report misleading numbers.
        flipped_for_eval = False
        tp = fp = fn = tn = 0

        if not paths:
            print("Warning: Viterbi decoding produced no valid path (even with the initial transition matrix) -- skipping evaluation metrics.")
            y_pred = None
            metrics_str = "N/A (Viterbi decoding failed -- no valid path found)"
        elif self.has_ground_truth:
            y_pred = np.array(paths[0])
            null_majority = self.args.null_majority
            if null_majority is None:
                null_majority = utils.null_majority_default(self.null_np)
            if null_majority and np.sum(y_pred == 1) > np.sum(y_pred == 0):
                y_pred = 1 - y_pred
                flipped_for_eval = True
            self.flipped_for_eval = flipped_for_eval

            # Per-window posterior P(Alt) from the same forward-backward smoother
            # fit_em's E-step already runs -- reused here (one extra pass on the
            # final params) to sweep a real ROC AUC instead of a hard-decision
            # proxy. Oriented the same way y_pred was flipped above, so state
            # index 1's posterior always means "Alt" for evaluation purposes.
            inference_args = self.hmm._inference_args(self.params, self.Y, None)
            posterior = hmm.hmm_two_filter_smoother(*inference_args)
            alt_scores = np.array(posterior.smoothed_probs[:, 1])
            if flipped_for_eval:
                alt_scores = 1.0 - alt_scores

            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))
            tn = int(np.sum((y_true == 0) & (y_pred == 0)))

            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
            f1 = (2 * precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0.0
            try:
                from sklearn.metrics import roc_auc_score
                auc = float(roc_auc_score(y_true, alt_scores))
            except ValueError:
                # y_true has only one class (all-Null or all-Alt window set) --
                # no ROC curve to sweep, fall back to the single-operating-point
                # estimate the hard Viterbi confusion matrix already gives.
                auc = (tpr + (1.0 - fpr)) / 2.0

            metrics_str = (
                f"TPR: {format_number(tpr)}, FPR: {format_number(fpr)}, "
                f"Precision: {format_number(precision)}, F1: {format_number(f1)}, "
                f"Accuracy: {format_number(accuracy)}, ROC-AUC: {format_number(auc)}"
            )
        else:
            metrics_str = "N/A (no ground truth pattern)"
        print(f"\n[Evaluation Metrics] {self.gt_pattern_label + ': ' if getattr(self, 'gt_pattern_label', None) else ''}{metrics_str}\n")

        # Build headers
        from .utils import get_simulation_clade, get_cu_branch_length_from_population_info, get_population_info
        _, clade_name, clade_number = get_simulation_clade(self.args.caster_scores)
        headers = []
        headers.append(f"Clade: {clade_name if clade_name else 'N/A'}")
        if clade_number:
            headers.append(f"Clade number: {clade_number}")

        pop_info = get_population_info(clade_name) if clade_name else None

        is_admixture = "admixture" in pathlib.Path(self.args.caster_scores).parts
        if is_admixture:
            # Admixture events reference an internal simulator node distinct from the
            # named donor clade, not a single tree edge -- no branch length to report.
            headers.append("Branch length (CU): N/A (not applicable for admixture)")
        elif clade_name:
            branch_len = get_cu_branch_length_from_population_info(clade_name, pop_info=pop_info)
            if branch_len is None:
                headers.append(f"Branch length (CU): N/A (no population-information.tsv row for clade '{clade_name}')")
            else:
                headers.append(f"Branch length (CU, node '{clade_name}'): {format_number(branch_len)}")
        else:
            headers.append("Branch length (CU): N/A")

        if pop_info:
            try:
                headers.append(f"Height (Ngen): {format_number(float(pop_info.get('HEIGHT_NGEN')))}")
            except (TypeError, ValueError):
                headers.append("Height (Ngen): N/A")
            try:
                headers.append(f"Clade size: {int(float(pop_info.get('CLADE_SIZE')))}")
            except (TypeError, ValueError):
                headers.append("Clade size: N/A")
        else:
            headers.append("Height (Ngen): N/A")
            headers.append("Clade size: N/A")

        # Self-describing ground-truth/evaluation summary. These lines let downstream
        # consumers (bench.cli.benchmark) read the anomaly fraction and the eval-time
        # label polarity straight out of the report, instead of re-deriving them from
        # the locus pattern -- the fraction in particular is not a pure function of
        # the pattern string, since it depends on where the actual window grid
        # (sorted_positions) falls inside the anomaly intervals.
        if self.has_ground_truth:
            n_windows = int(len(y_true))
            n_anomaly = int(np.sum(y_true == 1))
            anomaly_fraction = (n_anomaly / n_windows) if n_windows > 0 else 0.0
            headers.append(f"Anomaly fraction: {format_number(anomaly_fraction)} ({n_anomaly}/{n_windows} windows)")
            headers.append(f"Label polarity flipped for evaluation: {flipped_for_eval}")
        else:
            headers.append("Anomaly fraction: N/A (no ground truth pattern)")
            headers.append("Label polarity flipped for evaluation: N/A (no ground truth pattern)")

        # Source mtimes at report-generation time -- let bench.cli.benchmark's run_all()
        # detect a stale report (caster.py or phlag.py/hmm.py edited since this report
        # was written) and rerun just the stage whose source actually changed, instead
        # of relying purely on report.tsv/scores.tsv presence.
        _pkg_dir = pathlib.Path(__file__).parent
        _caster_mtime = (_pkg_dir / "caster.py").stat().st_mtime
        _phlag_mtime = max((_pkg_dir / f).stat().st_mtime for f in ("phlag.py", "hmm.py"))
        headers.append(f"Caster source mtime: {_caster_mtime:.6f}")
        headers.append(f"Phlag source mtime: {_phlag_mtime:.6f}")
        headers.append(
            "Window averaging: raw sum (--pair, no per-site normalization)"
            if getattr(self, "used_pair_scores", False)
            else "Window averaging: per-site (divided by informative-site count)"
        )

        headers.append("State divergence: " + emission_divergence_str)
        headers.append(f"Outer EM iterations: {self.n_iters}")
        headers.append(f"Inner EM iterations (total): {self.args.inner_iters}")
        def _empirical_transition_matrix(state_path, null_state, alt_state, pair_mask=None):
            # Row-normalized by each state's own count of "from" occurrences
            # (not total windows), same convention as the fitted transition
            # matrix so the two are directly comparable row-for-row.
            state_path = np.asarray(state_path)
            prev, nxt = state_path[:-1], state_path[1:]
            if pair_mask is not None:
                prev, nxt = prev[pair_mask], nxt[pair_mask]
            n_null = int(np.sum(prev == null_state))
            n_alt = int(np.sum(prev == alt_state))
            p_null_alt = float(np.sum((prev == null_state) & (nxt == alt_state)) / n_null) if n_null > 0 else float("nan")
            p_alt_null = float(np.sum((prev == alt_state) & (nxt == null_state)) / n_alt) if n_alt > 0 else float("nan")
            return [[1.0 - p_null_alt, p_null_alt], [p_alt_null, 1.0 - p_alt_null]]

        def _append_transition_rows(label, matrix):
            rows = ", ".join(f"[{', '.join(f'{float(x):.5g}' for x in row)}]" for row in matrix)
            headers.append(f"{label}: [{rows}]")

        if self.has_ground_truth:
            _append_transition_rows("Ground truth transition matrix", _empirical_transition_matrix(y_true, 0, 1))
        else:
            headers.append("Ground truth transition matrix: N/A (no ground truth pattern)")

        if paths:
            null_state, alt_state = (1, 0) if flipped_for_eval else (0, 1)
            _append_transition_rows("Viterbi path transition matrix (pooled)", _empirical_transition_matrix(paths[0], null_state, alt_state))
            if self.has_ground_truth:
                gt_arr = np.asarray(y_true)
                for region, region_state in (("Null", 0), ("Outlier", 1)):
                    pair_mask = (gt_arr[:-1] == region_state) & (gt_arr[1:] == region_state)
                    _append_transition_rows(
                        f"Viterbi path transition matrix ({region} region)",
                        _empirical_transition_matrix(paths[0], null_state, alt_state, pair_mask),
                    )
        else:
            headers.append("Viterbi path transition matrix: N/A (Viterbi decoding failed)")
        if hasattr(self, "initial_transition_matrix") and self.initial_transition_matrix is not None:
            _append_transition_rows("Initial transition matrix (before EM)", self.initial_transition_matrix.tolist())
        _append_transition_rows("Final transition matrix (after EM)", transition_matrix_np.tolist())
        div_at = getattr(self, "em_diverged_at", None)
        headers.append("Final transition matrix diverged: " + (f"True (NaN at outer iteration {div_at}/{self.n_iters}; last finite shown)" if div_at is not None else "False"))
        occ = self.state_occupancy()
        occ_null, occ_alt = (occ[1], occ[0]) if flipped_for_eval else (occ[0], occ[1])
        headers.append(f"State occupancy (posterior, windows): Null {occ_null:.1f}, Outlier {occ_alt:.1f}")
        if paths:
            v_hd, v_null = self.viterbi_point(paths[0])
            self.viterbi_hd_value = v_hd
            headers.append(f"Viterbi HD: {format_report_value(v_hd)}")
            headers.append(f"Viterbi Null fraction: {format_report_value(v_null)}")
            self.viterbi_ehd_value = self.viterbi_ehd(paths[0])
            headers.append(f"Viterbi eHD: {format_report_value(self.viterbi_ehd_value)}")
            headers.append(f"Viterbi transitions: {int(np.sum(np.diff(np.asarray(paths[0])) != 0))}")
        if self.has_ground_truth:
            self.gt_ehd_value = self.gt_ehd()
            headers.append(f"Ground truth eHD: {format_report_value(self.gt_ehd_value)}")
        if getattr(self, "em_diverged_at", None) is not None:
            headers.append(f"EM diverged to NaN: True (outer iteration {self.em_diverged_at}/{self.n_iters}; reporting the last finite parameters)")
        if viterbi_fallback_used:
            headers.append(
                "Viterbi decoding: EM's final transition matrix diverged to NaN -- "
                "decoded against the initial transition matrix instead"
            )
        if self.correct_transition is not None:
            headers.append("Corrected transition matrix applied: True (frozen during EM)")

        if hasattr(self, "final_em_log_prob"):
            headers.append(f"EM final joint log-likelihood: {format_number(self.final_em_log_prob)}")
        trace = (getattr(self, "fit_state", None) or {}).get("em_trace")
        if trace is not None:
            headers.append("EM trace log-likelihood: " + ",".join(f"{v:.6g}" for v in trace["ll"]))
            headers.append("EM trace repulsion: " + ",".join(f"{v:.6g}" for v in trace["repulsion"]))
            if "m_ll" in trace:
                headers.append("EM trace M-step log-likelihood: " + ",".join(f"{v:.6g}" for v in trace["m_ll"]))
        marginal_ll = float(self.hmm.marginal_log_prob(self.params, self.Y))
        k_params = count_trainable_params(self.params, self.props)
        if getattr(self, "anchor_dims", ()):
            k_params -= {"null-alt-equal": 4, "null-alt-equal-num": 4, "null-alt-num": 4}.get(self.null_np, len(self.anchor_dims))
        n_obs = int(self.Y.shape[0])
        bic = k_params * np.log(n_obs) - 2 * marginal_ll
        headers.append(
            f"BIC: {format_number(bic)} (log-likelihood={format_number(marginal_ll)}, "
            f"k={k_params} trainable params, n={n_obs} windows)"
        )
        if hasattr(self, "clip_activation_count") and self.clip_activation_attempts > 0:
            clip_rate = self.clip_activation_count / self.clip_activation_attempts
            clip_unsafe = clip_rate > GRADIENT_CLIP_UNSAFE_RATE_THRESHOLD
            headers.append(
                f"Gradient clip activations: {self.clip_activation_count} "
                f"(rate: {format_number(clip_rate)}, unsafe: {clip_unsafe})"
            )
        if self.args.model_design == "gaussian" and "repulsion" in self.emission_parameterization:
            headers.append(f"Repulsion eigenvalue floor: {self.sigma_min:.4g}")
        if self.args.model_design == "gaussian" and "repulsion" not in self.emission_parameterization:
            covs = np.asarray(self.params.emissions.covariances)
            is_kde = isinstance(self.params.emissions, hmm.ParamsKDEHMMEmissions)
            floor = self.kde_eps if is_kde else self.cov_floor
            end_floor = 0.0 if self.args.no_floor and not is_kde else floor
            below = [int(np.sum(np.diagonal(covs[s]) - end_floor < floor))
                     for s in ((1, 0) if flipped_for_eval else (0, 1))]
            headers.append(f"Covariance floor: {end_floor:g} (dims below floor: Null {below[0]}, "
                           f"Outlier {below[1]} of {covs.shape[-1]})")

        headers.append(f"{metrics_str}")
        relerr_rows = []
        if self.ground_truth_fits:
            topology_names = self.topology_names
            null_state, alt_state = (1, 0) if flipped_for_eval else (0, 1)
            table = [("Topology", "State", "FittedMean", "FittedStd", "GTMean", "GTStd", "HD", "GTHD")]
            for d in sorted(self.ground_truth_fits.keys()):
                mu_null_gt, std_null_gt, mu_alt_gt, std_alt_gt = self.ground_truth_fits[d]
                mu_null_fit, std_null_fit, _ = get_state_mu_sigma_pdf(self.params, self.args.model_design, null_state, d, np.array([0.0]))
                mu_alt_fit, std_alt_fit, _ = get_state_mu_sigma_pdf(self.params, self.args.model_design, alt_state, d, np.array([0.0]))
                topo_name = topology_names[d] if d < len(topology_names) else f"Coord {d+1}"
                fmt = lambda *vals: tuple(str(format_report_value(v)) for v in vals)
                table.append((topo_name, "Null", *fmt(mu_null_fit, std_null_fit, mu_null_gt, std_null_gt,
                                                    hellinger2_1d(mu_null_fit, std_null_fit, mu_alt_fit, std_alt_fit),
                                                    hellinger2_1d(mu_null_gt, std_null_gt, mu_alt_gt, std_alt_gt))))
                table.append((topo_name, "Outlier", *fmt(mu_alt_fit, std_alt_fit, mu_alt_gt, std_alt_gt), "", ""))
                relerr_rows.append((
                    topo_name,
                    (mu_null_fit - mu_null_gt) / mu_null_gt if mu_null_gt != 0 else float('nan'),
                    (std_null_fit - std_null_gt) / std_null_gt if std_null_gt != 0 else float('nan'),
                    (mu_alt_fit - mu_alt_gt) / mu_alt_gt if mu_alt_gt != 0 else float('nan'),
                    (std_alt_fit - std_alt_gt) / std_alt_gt if std_alt_gt != 0 else float('nan'),
                ))
            from .utils import read_gt_stats_file
            gt_stats_path = pathlib.Path(self.args.caster_scores).parent / "gt_stats.txt"
            gt_stats = read_gt_stats_file(gt_stats_path)

            have_gt_joint = False
            if "Null" in gt_stats and "Alt" in gt_stats and not self.used_signal_scores:
                idx = np.array(self.topology_idx)
                (mu_null_gt_joint, cov_null_gt_joint), (mu_alt_gt_joint, cov_alt_gt_joint) = [
                    (np.asarray(m)[idx], np.asarray(c)[np.ix_(idx, idx)])
                    for m, c in (gt_stats["Null"], gt_stats["Alt"])]
                have_gt_joint = True
            else:
                null_vals = Y_np[y_true == 0]
                alt_vals = Y_np[y_true == 1]
                if len(null_vals) > 1 and len(alt_vals) > 1:
                    emission_dim = Y_np.shape[-1]
                    mu_null_gt_joint = null_vals.mean(axis=0)
                    mu_alt_gt_joint = alt_vals.mean(axis=0)
                    cov_null_gt_joint = np.cov(null_vals, rowvar=False).reshape(emission_dim, emission_dim)
                    cov_alt_gt_joint = np.cov(alt_vals, rowvar=False).reshape(emission_dim, emission_dim)
                    have_gt_joint = True

            sliced = self.args.topologies is not None or self.used_signal_scores
            if "Hellinger2" in gt_stats and not sliced:
                self.gt_hellinger2 = float(gt_stats["Hellinger2"])
            elif have_gt_joint:
                self.gt_hellinger2 = float(hmm.gaussian_hellinger2(
                    jnp.array(mu_null_gt_joint), jnp.array(cov_null_gt_joint),
                    jnp.array(mu_alt_gt_joint), jnp.array(cov_alt_gt_joint)))

            table.append(("Joint", "-", "-", "-", "-", "-",
                          "-" if em_hellinger2_distance is None else str(format_report_value(em_hellinger2_distance)),
                          "-" if self.gt_hellinger2 is None else str(self.gt_hellinger2)))
            table.append(("Joint eHD", "-", "-", "-", "-", "-", report_cell(self.viterbi_ehd_value), report_cell(self.gt_ehd_value)))
            widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
            headers.extend("\t".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in table)

            # Ground-truth per-topology (ABBA/BABA/AABB) Fisher-Pearson
            # skewness (g1 = m3/m2^1.5), read straight from gt_stats.txt
            # (see caster.py's write_ground_truth_stats) rather than
            # recomputed here -- same "prefer caster's own file" convention
            # as the joint Hellinger2/mean/covariance above.
            for skew_label in ("Null", "Alt", "Overall"):
                skew_key = f"{skew_label}Skewness"
                if skew_key in gt_stats:
                    skew_vals = [format_number(v) for v in gt_stats[skew_key]]
                    headers.append(f"{utils.STATE_LABELS[skew_label]} skewness (ABBA, BABA, AABB): {skew_vals}")
                mardia_key = f"{skew_label}MardiaSkewness"
                if mardia_key in gt_stats:
                    headers.append(f"{utils.STATE_LABELS[skew_label]} Mardia skewness: {format_number(gt_stats[mardia_key])}")

            # Within-window mean/variance (raw per-site scores WITHIN each
            # window, averaged across windows), read straight from
            # gt_stats.txt same as skewness above. The "Overall" row is the
            # total stats computed by AVERAGING each window's own mean/
            # variance, distinct from the "Overall mean"/"Overall
            # covariance" lines elsewhere in this report, which POOL every
            # window's raw score into one mean/covariance directly -- the
            # two agree for the mean (averaging per-window means equals
            # pooling all sites and averaging, when windows are equal-
            # sized), but not for variance/covariance, whose pooled version
            # also includes the between-window spread (law of total
            # variance) that this within-window figure excludes by design.
            for within_label in ("Null", "Alt", "Overall"):
                within_mean_key, within_var_key = f"{within_label}WithinMean", f"{within_label}WithinVariance"
                if within_mean_key in gt_stats:
                    mean_vals = [format_number(v) for v in gt_stats[within_mean_key]]
                    headers.append(f"{utils.STATE_LABELS[within_label]} within-window mean (ABBA, BABA, AABB): {mean_vals}")
                if within_var_key in gt_stats:
                    var_vals = [format_number(v) for v in gt_stats[within_var_key]]
                    headers.append(f"{utils.STATE_LABELS[within_label]} within-window variance (ABBA, BABA, AABB): {var_vals}")

        elif em_hellinger2_distance is not None:
            headers.append("Topology\tState\tFittedMean\tFittedStd\tGTMean\tGTStd\tHD\tGTHD")
            headers.append(f"Joint\t-\t-\t-\t-\t-\t{format_report_value(em_hellinger2_distance)}\t-")
            headers.append(f"Joint eHD\t-\t-\t-\t-\t-\t{report_cell(self.viterbi_ehd_value)}\t{report_cell(self.gt_ehd_value)}")
        for idx, l in enumerate(path_likelihoods):
            headers.append(f"Path {idx + 1} final joint log-likelihood: {format_number(l[-1])}")

        if self.args.bootstrap is not None and paths:
            outlier_path = np.asarray((1 - paths[0]) if flipped_for_eval else paths[0])
            pvals = utils.bootstrap_substring_pvalues(Y_np, outlier_path, BOOTSTRAP_PROPORTIONS)
            for f, pv in pvals.items():
                headers.append(f"Bootstrap p (proportion {f:.2f}): {format_number(pv)}")
            finite = {f: pv for f, pv in pvals.items() if np.isfinite(pv)}
            if finite:
                best = min(finite, key=finite.get)
                headers.append(f"Bootstrap most significant: proportion {best:.2f}, p={format_number(finite[best])}, "
                               f"significant at {self.args.bootstrap}: {finite[best] < self.args.bootstrap}")

        headers.append("--- Bookkeeping ---")
        headers.append(f"Confusion: TP={tp} FP={fp} FN={fn} TN={tn}")

        self.output_str += "\n" + "\n".join(headers)

        for path in paths:
            effective_path = (1 - path) if flipped_for_eval else path
            self.output_str += "\n" + ",".join(map(str, effective_path.tolist()))

        if plot_states and not _IN_PARETO:
            try:
                self.plot_likelihood()
            except Exception as e:
                print(f"Warning: Could not generate likelihood plot: {e}")
        if plot_states and self.args.plot and "states" in self.args.plot:
            try:
                import matplotlib.pyplot as plt
                import seaborn as sns
                
                sns.set_theme(style="white")
                agg = getattr(self.args, "agg", None)
                if agg:
                    fig, (ax1, ax_hist) = plt.subplots(
                        2, 1, figsize=(12, 8), sharex=True,
                        gridspec_kw={"height_ratios": [3, 2], "hspace": 0.08},
                    )
                else:
                    fig, ax1 = plt.subplots(figsize=(12, 6))
                    ax_hist = None
                
                input_path = pathlib.Path(self.args.caster_scores)
                sorted_positions = sorted(self.pos_to_caster.keys())
                positions_kb = np.array(sorted_positions) / 1000.0  # in kb
                
                colors = sns.color_palette("tab10", len(paths))
                
                for idx in range(len(paths)):
                    path = paths[idx]
                    plot_path_data = (1 - path) if flipped_for_eval else path
                    color = colors[idx]
                    ax1.plot(positions_kb, plot_path_data, linestyle="none", marker="o", markersize=3, color=color, zorder=3)
                
                if self.has_ground_truth and self.anomaly_intervals:
                    for start_bp, end_bp in self.anomaly_intervals:
                        ax1.axvspan(start_bp / 1000.0, end_bp / 1000.0, color='#E05638', alpha=0.12, zorder=1)

                count_lines = []
                if self.has_ground_truth:
                    gt_arr = np.asarray(y_true)
                    count_lines.append(f"Ground truth: $N_o$ (Outlier) = {int((gt_arr == 1).sum())}, $N_b$ (Null) = {int((gt_arr == 0).sum())}")
                primary_counts = np.asarray((1 - paths[0]) if flipped_for_eval else paths[0])
                count_lines.append(f"Viterbi path 1: $N_o$ (Outlier) = {int((primary_counts == 1).sum())}, $N_b$ (Null) = {int((primary_counts == 0).sum())}")
                ax1.text(0.99, 0.5, "\n".join(count_lines), transform=ax1.transAxes, ha="right", va="center", fontsize=9,
                         linespacing=1.5, zorder=4, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.7"))

                if ax_hist is not None:
                    edges = list(range(0, len(positions_kb), agg))
                    centers = []
                    widths = []
                    flagged = []
                    truth_flagged = []
                    primary = (1 - paths[0]) if flipped_for_eval else paths[0]
                    primary = np.asarray(primary)
                    for start in edges:
                        end = min(start + agg, len(positions_kb))
                        lo = positions_kb[start]
                        hi = positions_kb[end - 1]
                        centers.append((lo + hi) / 2)
                        widths.append(max(hi - lo, positions_kb[min(start + 1, len(positions_kb) - 1)] - lo, 1e-9))
                        flagged.append(int(np.sum(primary[start:end] == 1)))
                        if self.has_ground_truth:
                            truth_flagged.append(int(np.sum(np.asarray(y_true)[start:end] == 1)))
                    ax_hist.bar(centers, flagged, width=widths, color=colors[0], alpha=0.7, label="Path 1 flagged")
                    if self.has_ground_truth:
                        ax_hist.step(centers, truth_flagged, where="mid", color="black", linestyle="--", linewidth=1.5, label="Ground Truth")
                    ax_hist.set_ylabel(f"Outlier windows per {agg}", fontsize=12, labelpad=10)
                    ax_hist.set_xlabel("Genomic Position (kb)", fontsize=12, labelpad=10)
                    ax_hist.legend(loc="upper left", framealpha=0.9)
                else:
                    ax1.set_xlabel("Genomic Position (kb)", fontsize=12, labelpad=10)
                ax1.set_ylabel("HMM State", fontsize=12, labelpad=10)
                ax1.set_ylim(-0.05, 1.05)
                ax1.set_yticks([0, 1])
                ax1.set_yticklabels(["Null", "Outlier"])
                locus_desc = get_title_locus(input_path, self.output_file)
                if locus_desc:
                    ax1.set_title(f"Genomic Profile: {locus_desc}\nTop {len(paths)} Viterbi Paths", fontsize=12, fontweight="bold", pad=12)
                else:
                    ax1.set_title(f"Genomic Profile: Top {len(paths)} Viterbi Paths", fontsize=14, fontweight="bold", pad=15)
                
                fig.tight_layout()
                for ax in ([ax1, ax_hist] if ax_hist is not None else [ax1]):
                    add_subdivision_xticks(ax)

                output_path = pathlib.Path(self.output_file)
                plot_path = output_path.with_name("states.png")
                plt.savefig(plot_path, dpi=300)
                plt.close()
                print(f"Saved visual HMM states plot to: {plot_path}")
            except Exception as e:
                print(f"Warning: Could not generate visual states plot: {e}")
            if paths:
                try:
                    self.plot_occupancy((1 - paths[0]) if flipped_for_eval else paths[0], flipped_for_eval, y_true)
                except Exception as e:
                    print(f"Warning: Could not generate occupancy plot: {e}")

        if self.args.plot and "relerr" in self.args.plot:
            if not relerr_rows:
                print("Warning: --plot relerr requested but no ground truth available -- skipping.")
            else:
                try:
                    import matplotlib.pyplot as plt
                    import seaborn as sns

                    sns.set_theme(style="white")
                    topo_labels = [row[0] for row in relerr_rows]
                    null_mean = [row[1] * 100 for row in relerr_rows]
                    null_std = [row[2] * 100 for row in relerr_rows]
                    alt_mean = [row[3] * 100 for row in relerr_rows]
                    alt_std = [row[4] * 100 for row in relerr_rows]

                    x = np.arange(len(topo_labels))
                    bar_width = 0.2
                    fig, ax = plt.subplots(figsize=(max(6, len(topo_labels) * 2), 6))
                    ax.bar(x - 1.5 * bar_width, null_mean, bar_width, label="Null mean", color="#4C72B0")
                    ax.bar(x - 0.5 * bar_width, null_std, bar_width, label="Null std", color="#8CA8D8")
                    ax.bar(x + 0.5 * bar_width, alt_mean, bar_width, label="Outlier mean", color="#C44E52")
                    ax.bar(x + 1.5 * bar_width, alt_std, bar_width, label="Outlier std", color="#DC8A8D")
                    ax.axhline(0, color="black", linewidth=1)
                    ax.set_xticks(x)
                    ax.set_xticklabels(topo_labels)
                    ax.set_ylabel("Relative Error (%)")
                    ax.set_title("Fitted vs Ground-Truth Relative Error")
                    ax.legend(framealpha=0.9)
                    fig.tight_layout()

                    output_path = pathlib.Path(self.output_file)
                    plot_path = output_path.with_name("relerr.png")
                    plt.savefig(plot_path, dpi=300)
                    plt.close()
                    print(f"Saved relative-error plot to: {plot_path}")
                except Exception as e:
                    print(f"Warning: Could not generate relerr plot: {e}")

    def plot_occupancy(self, path, flipped, y_true):
        import matplotlib.pyplot as plt
        import seaborn as sns

        sns.set_theme(style="white")
        path = np.asarray(path)
        post = np.asarray(hmm.hmm_two_filter_smoother(*self.hmm._inference_args(self.params, self.Y, None)).smoothed_probs[:, 1])
        if flipped:
            post = 1.0 - post
        x = np.array(sorted(self.pos_to_caster.keys())) / 1000.0
        Y = np.asarray(self.Y, dtype=float).reshape(len(path), -1)
        null = Y[path == 0]
        bounds = np.flatnonzero(np.diff(np.concatenate([[0], path, [0]])))
        segs = list(zip(bounds[::2], bounds[1::2]))

        fig, ax = plt.subplots(figsize=(12, 6))
        if self.has_ground_truth and self.anomaly_intervals:
            for s, e in self.anomaly_intervals:
                ax.axvspan(s / 1000.0, e / 1000.0, color="#E05638", alpha=0.12, zorder=1)
        for i, j in enumerate(getattr(self, "all_null_junctions", [])):
            ax.axvline(j / 1000.0, color="#E05638", ls=":", lw=1.5, zorder=4, label="Removed anomaly" if i == 0 else None)
        ax.plot(x, post, color="#4C72B0", lw=1, zorder=3, label="Posterior P(Outlier)")
        ax.plot(x, path, drawstyle="steps-mid", color="#55A868", lw=1, alpha=0.8, zorder=2, label="Viterbi state")
        if self.has_ground_truth:
            ax.plot(x, np.asarray(y_true), drawstyle="steps-mid", color="black", ls="--", lw=1.2, zorder=4, label="Ground truth")
        for i, (s, e) in enumerate(segs):
            ehd = utils.empirical_hellinger2(Y[s:e], null)
            lo, hi = x[s], x[e - 1]
            ax.hlines(1.04, lo, hi, color="#C44E52", lw=3, zorder=5)
            ax.text((lo + hi) / 2, 1.06 + 0.05 * (i % 2), "n/a" if np.isnan(ehd) else f"{ehd:.2f}",
                    ha="center", va="bottom", fontsize=7, color="#C44E52", zorder=5)
        total = utils.empirical_hellinger2(Y[path == 1], null)
        txt = f"Predicted Null fraction: {np.mean(path == 0):.3f}\nTotal eHD (all Outlier vs Null): {total:.3f}"
        ax.text(0.99, 0.5, txt,
                transform=ax.transAxes, ha="right", va="center", fontsize=9, zorder=6,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.7"))
        ax.set_ylim(-0.05, 1.2)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("P(Outlier) / State", fontsize=12, labelpad=10)
        ax.set_xlabel("Genomic Position (kb)", fontsize=12, labelpad=10)
        locus_desc = get_title_locus(pathlib.Path(self.args.caster_scores), self.output_file)
        ax.set_title(f"State Occupancy{': ' + locus_desc if locus_desc else ''}\nSegment labels: eHD(Outlier segment, all Null)",
                     fontsize=12, fontweight="bold", pad=12)
        ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
        fig.tight_layout()
        add_subdivision_xticks(ax)
        plot_path = pathlib.Path(self.output_file).with_name("occupancy.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved occupancy plot to: {plot_path}")

    def plot_likelihood(self):
        trace = (getattr(self, "fit_state", None) or {}).get("em_trace")
        if trace is None:
            return
        import matplotlib.pyplot as plt

        panels = [("ll", "Log-likelihood\nafter each EM step"), ("m_ll", "M-step expected complete-data\nlog-likelihood")]
        panels += [("repulsion", "repulsion term\nλ·scale·BC")]
        panels = [(k, l) for k, l in panels if k in trace and (k != "repulsion" or np.any(np.asarray(trace[k]) != 0))]
        fig, axs = plt.subplots(len(panels), 1, figsize=(10, 3.2 * len(panels)), sharex=True, squeeze=False)
        n = len(trace["ll"])
        switch = trace.get("switch_at")
        bounds = np.flatnonzero(np.diff(trace["outer"])) + 1 if "outer" in trace else []
        marker = dict(marker="o", ms=4 if n <= 60 else 2)
        for ax, (key, label) in zip(axs[:, 0], panels):
            y = np.asarray(trace[key], float)
            if key == "ll":
                x, y = np.arange(n + 1), np.r_[y, trace.get("final_ll", np.nan)]
            else:
                x = np.arange(1, n + 1)
            if switch is None:
                parts = [(x, y, "#4C72B0", None)]
            elif key == "ll":
                parts = [(x[:switch + 1], np.r_[y[:switch], trace["switch_ll"]], "#4C72B0", "Gaussian"), (x[switch:], y[switch:], "#DD8452", "KDE")]
            else:
                parts = [(x[:switch], y[:switch], "#4C72B0", "Gaussian"), (x[switch:], y[switch:], "#DD8452", "KDE")]
            for px, py, color, name in parts:
                if np.isfinite(py).any():
                    ax.plot(px, py, color=color, lw=1.2, label=name, **marker)
            for b in bounds:
                ax.axvline(b, color="0.8", lw=0.6, zorder=0)
            if switch is not None:
                ax.axvline(switch, color="0.3", lw=1, ls="--", zorder=0, label=f"KDE switch (step {switch + 1 if np.isfinite(trace['switch_ll']) else 0})")
                ax.legend(fontsize=8)
            ax.set_ylabel(label)
        axs[-1, 0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        axs[-1, 0].set_xlabel("EM step (total inner; 0 = initialization)")
        locus_desc = get_title_locus(pathlib.Path(self.args.caster_scores), self.output_file)
        title = f"EM likelihood{': ' + locus_desc if locus_desc else ''}".replace("/", "/ ")
        axs[0, 0].set_title(textwrap.fill(title, 95).replace("/ ", "/"), fontsize=10, fontweight="bold")
        fig.tight_layout()
        fig.savefig(pathlib.Path(self.output_file).with_name("likelihood.png"), dpi=200)
        plt.close(fig)

    def initialize_hmm(self):
        # Prior hyperparameters
        self.emission_lambda = self.args.emission_lambda
        self.nu = 1.1

        # Sticky Dirichlet prior on the transition matrix, parameterized directly
        # in pseudo-observation terms: rho is the expected fraction of windows
        # that are null (so rho*n_windows/(1-rho)*n_windows are the expected
        # null/alt window counts) and beta is the expected number of
        # state-to-state transitions each way (e.g. null->alt, alt->null) --
        # used as-is as the off-diagonal pseudocounts -- subtracted out of each
        # state's expected window count to give that state's diagonal
        # (self-transition, i.e. windows that don't transition out)
        # pseudocount. Floored by PSI_EPS. Omitting both --rho and --beta
        # disables the prior entirely: concentration 1 (not 0!) is the
        # no-prior case here, since Dirichlet.mode() is (alpha - 1) /
        # (sum(alpha) - k) -- that -1/-k is intrinsic to the mode formula, so
        # a uniform concentration of 1 exactly cancels it, making the mode
        # equal the EM's raw expected-count proportions with zero net
        # influence from the prior. Concentration 0 does NOT cancel that -1
        # and so is actually biased away from the raw proportions -- not a
        # neutral choice. parse_arguments fills in the default for whichever of
        # --rho/--beta is omitted alone, since alpha_0/alpha_1 need both.
        self.n_windows = self.Y.shape[0]
        self.rho = self.args.rho
        self.beta = self.args.beta
        if self.beta is None and getattr(self.args, "beta_prime", None) is not None:
            self.beta = self.args.beta_prime * self.n_windows
        if self.rho is None and self.beta is None:
            # neutral for Dirichlet mode (ones) / mean (zeros)
            self.psi = (jnp.zeros((2, 2)) if self.args.dirichlet_mean else jnp.ones((2, 2))) + PSI_EPS
        elif self.rho is None or self.beta is None:
            raise ValueError("--rho and --beta must both be set, or both omitted "
                              "(omitting both disables the transition prior)")
        else:
            self.alpha_0 = self.n_windows * self.rho - self.beta
            self.alpha_1 = self.n_windows * (1 - self.rho) - self.beta
            self.beta_0 = self.beta
            self.beta_1 = self.beta
            self.psi = jnp.array([[self.alpha_0, self.beta_0], [self.beta_1, self.alpha_1]]) + PSI_EPS

        self.null_np = self.args.null_emission_parameterization
        self.emission_parameterization = (
            self.null_np,
            self.args.alt_emission_parameterization,
        )

        self.anchor_dims = ()
        self.anchor_value = 0.0
        self.cov_floor = hmm.COV_FLOOR_FIX if self.args.floor_fix else hmm.COV_FLOOR
        self.sigma_min = (hmm.EIG_FLOOR_REL * float(np.mean(np.var(np.asarray(self.Y), axis=0)))
                          if self.args.eig_floor else hmm.SIGMA_MIN)
        if self.null_np in utils.ANCHORED_NP:
            if self.args.model_design != "gaussian" or self.Y.shape[-1] != 3:
                raise ValueError(f"--np {self.args.null_emission_parameterization} needs -d gaussian and all 3 topologies (no --topologies)")
            self.anchor_dims = (0, 1)
        if self.args.null_emission_parameterization == "bl-anchor":
            from .utils import get_simulation_clade, get_cu_branch_length_from_population_info
            _, clade_name, _ = get_simulation_clade(self.args.caster_scores)
            branch_len = get_cu_branch_length_from_population_info(clade_name) if clade_name else None
            if branch_len is None:
                raise ValueError(f"--np bl-anchor needs a CU branch length, none found for clade '{clade_name}' ({self.args.caster_scores})")
            self.anchor_value = float(np.exp(-branch_len) / 3)
            print(f"bl-anchor: null ABBA/BABA means fixed at exp(-{branch_len:.4g})/3 = {self.anchor_value:.4g} (node '{clade_name}')")

        self.hmm = hmm.PhlagHMM(
            NUM_STATES,
            self.Y.shape[-1],
            emission_lambda=self.emission_lambda,
            emission_parameterization=self.emission_parameterization,
            initial_probs_concentration=self.nu,
            transition_concentration=self.psi,
            transition_dirichlet_mean=self.args.dirichlet_mean,
            model_design=self.args.model_design,
            num_mixtures=getattr(self, "num_mixtures", 2),
            lm_damping=self.args.lm_damping,
            repulsion_optimizer=self.args.repulsion_optimizer,
            penalty_lambda_anneal=self.args.annealing,
            schedule=tuple(utils.em_schedule(self.args.inner_iters)),
            anchor_dims=self.anchor_dims,
            anchor_value=self.anchor_value,
            cov_floor=self.cov_floor,
            no_floor=self.args.no_floor,
            sigma_min=self.sigma_min,
            ehd_grid=hmm.ehd_grid(self.Y) if self.args.ehd else None,
            repulsion_eps=1e-7 if self.args.mle_eps is None else self.args.mle_eps,
            entropy_scale=self.args.entropy_scale,
            total_scale=self.args.total_scale,
            no_jitter=self.args.no_jitter,
            jitter=self.args.jitter,
            jitter_objective=self.args.jitter_objective,
            lm_best=self.args.lm_best,
            own_init=self.args.own_init,
            current_params=self.args.current_params,
            bd_ll=self.args.bd_ll,
            hd_ll=self.args.hd_ll,
            joint=self.args.joint,
        )
        if self.args.model_design == "gmm":
            self.hmm.emission_component.mixture_masks = self.mixture_masks
        self.gaussian_hmm = self.hmm

        # Compute empirical moments from CASTER data over genomic positions
        data_mean = jnp.mean(self.Y, axis=0)
        data_cov = jnp.atleast_2d(jnp.cov(self.Y, rowvar=False))
        data_var = jnp.diag(data_cov)
        null_mean = data_mean
        null_cov = data_cov
        if self.anchor_dims and self.null_np in ("null-alt-equal", "null-alt-equal-num", "null-alt-num"):
            null_mean = data_mean.at[jnp.array(self.anchor_dims)].set(jnp.mean(data_mean[jnp.array(self.anchor_dims)]))
            null_cov = hmm.swap_symmetrize(data_cov, self.anchor_dims)
        elif self.anchor_dims:
            null_mean = data_mean.at[jnp.array(self.anchor_dims)].set(self.anchor_value)

        alt_variance_mult = 2.0 if self.args.double_variance_init else 1.0
        initial_probs = INITIAL_PROBS
        if self.args.prior_init_probs and self.rho is not None:
            initial_probs = jnp.array([self.rho, 1 - self.rho], dtype=jnp.float32)
        if self.beta is None:
            p0 = p1 = 0.99
            initial_transition_matrix = jnp.array([[p0, 1-p0], [1-p1, p1]], dtype=jnp.float32)
        else:
            prior_mean = self.psi / self.psi.sum(axis=-1, keepdims=True)
            prior_mode = (self.psi - 1) / (self.psi.sum(axis=-1, keepdims=True) - NUM_STATES)
            if self.args.dirichlet_mean:
                initial_transition_matrix = prior_mean
            elif bool(jnp.all(self.psi - 1 > 2 * PSI_EPS)):
                initial_transition_matrix = prior_mode
            else:
                print(f"Warning: transition prior mode undefined (beta={self.beta} <= 1) -- initializing with its mean instead.")
                initial_transition_matrix = prior_mean
            initial_transition_matrix = initial_transition_matrix.astype(jnp.float32)

        self.correct_transition = None
        if self.args.correct_transition is not None:
            self.correct_transition = self.correct_transition_params()
        if self.correct_transition is not None:
            initial_transition_matrix = jnp.array(self.correct_transition[0])
            initial_probs = jnp.array(self.correct_transition[1])
            print(f"Correct transition matrix (frozen during EM): {self.correct_transition[0].tolist()}, initial probs {self.correct_transition[1].tolist()}")

        if self.args.model_design == "gmm":
            # Only used as a fallback seed if gmm_init_params wasn't computed
            # (determine_optimal_mixtures normally supplies it instead, full
            # covariance included) -- diagonal here is just a degenerate seed.
            state0_init = jnp.stack([data_mean, data_var], axis=-1)
            state1_init = jnp.stack([data_mean, alt_variance_mult * data_var], axis=-1)
            init_emissions = jnp.stack([state0_init, state1_init], axis=0)
            self.params, self.props = self.hmm.initialize(
                initial_probs=initial_probs,
                emission_probs=init_emissions,
                transition_matrix=initial_transition_matrix,
                initial_gmm_params=getattr(self, "gmm_init_params", None),
            )
        else:
            # Shape: [num_states, emission_dim, 2] where column 0 is the mean and
            # column 1 is the variance -- hmm.py's initialize() builds the actual
            # (diagonal) covariance matrix from this itself.
            state0_init = jnp.concatenate([null_mean[:, None], null_cov], axis=-1) # CHANGED FROM data_cov and data_mean[:,None]
            state1_init = jnp.concatenate([data_mean[:, None], alt_variance_mult * data_cov], axis=-1)
            init_emissions = jnp.stack([state0_init, state1_init], axis=0)
            self.params, self.props = self.hmm.initialize(
                initial_probs=initial_probs,
                emission_probs=init_emissions,
                transition_matrix=initial_transition_matrix,
            )
        self.initial_transition_matrix = np.array(self.params.transitions.transition_matrix)
        self.props.transitions.transition_matrix.trainable = self.correct_transition is None
        if self.args.model_design == "gmm":
            self.props.emissions.mixture_weights.trainable = True
            self.props.emissions.means.trainable = True
            self.props.emissions.covariances.trainable = True
        else:
            self.props.emissions.means.trainable = True
            self.props.emissions.covariances.trainable = True
        
        self.hmm.initialize_m_step_state(self.params, self.props)
        self.schedule = utils.em_schedule(self.args.inner_iters)
        self.n_iters = len(self.schedule)
        
    def run(self, decode=True):
        tm_init = self.params.transitions.transition_matrix
        tm_init_str = ", ".join(f"[{', '.join(f'{x:.6f}' for x in row)}]" for row in tm_init.tolist())
        tqdm.write(f"Initial Transition matrix: {tm_init_str}")

        cumulative_inner_steps = 0
        self.clip_activation_count = 0
        self.clip_activation_attempts = 0
        self.final_em_log_prob = float("nan")
        self.em_diverged_at = None
        n_history = max(utils.em_iters_counts(self.args.plot), default=0)
        self.em_iter_history = []
        em_trace = []
        kde_switch = utils.kde_switch_step(self.args)
        kde_inner = self.args.kde_inner or 0
        self.kde_switch_at, self.kde_switch_ll = None, float("nan")
        phases, start = [], 0
        for i, n in enumerate(self.schedule):
            if kde_switch is not None and start < kde_switch < start + n:
                phases += [(i, kde_switch - start, True), (i, start + n - kde_switch, False)]
            else:
                phases.append((i, n, start + n == kde_switch))
            start += n
        if kde_switch == 0:
            self.switch_to_kde(0, uniform=kde_inner == 0)
            tqdm.write(f"Switched to KDE emissions before EM ({'initial Gaussian posterior' if kde_inner else 'uniform 1/n weights'})")
        em_outer = []
        watch_ll = utils.kde_mode(self.args) == "likelihood"
        prev_ll = None
        for k, (i, num_inner, switch_after) in enumerate(tqdm(phases)):
            step_callback = None
            if i < n_history:
                if len(self.em_iter_history) <= i:
                    self.em_iter_history.append([])
                step_callback = self.em_iter_history[-1].append
            self.params, log_probs, clip_count, clip_attempts, last_finite_params, last_finite_lp, trace = self.hmm.fit_em(
                self.params,
                self.props,
                self.Y,
                num_iters=num_inner,
                verbose=False,
                # Annealing's decay clock runs on actual EM steps completed,
                # not outer-loop index -- since num_inner grows every outer
                # iteration (arithmetic sequence), an outer index of e.g. 3
                # doesn't mean the same "amount of training" regardless of
                # where it falls in the schedule.
                outer_iter=cumulative_inner_steps if self.args.annealing else None,
                step_callback=step_callback,
                ll_tol=self.args.kde_tol if watch_ll else None,
                prev_ll=prev_ll,
            )
            planned, num_inner = num_inner, len(trace)
            lls = trace[:, 2] if prev_ll is None else np.r_[prev_ll, trace[:, 2]]
            converged = watch_ll and len(lls) > 1 and abs(lls[-1] - lls[-2]) < self.args.kde_tol
            prev_ll = float(trace[-1, 2])
            cumulative_inner_steps += num_inner
            em_trace.append(trace)
            em_outer.append(i + 1)
            self.clip_activation_count += clip_count
            self.clip_activation_attempts += clip_attempts
            # log_probs is dynamax's own "joint log probability" trace for this fit_em call
            # (log_prior(params) + sum of per-step data log-likelihoods); its last finite
            # entry is the final joint log-likelihood EM converged to.
            if np.isfinite(last_finite_lp):
                self.final_em_log_prob = float(last_finite_lp)
            tm = self.params.transitions.transition_matrix
            tm_str = ", ".join(f"[{', '.join(f'{x:.6f}' for x in row)}]" for row in tm.tolist())
            occ = self.state_occupancy()
            tqdm.write(f"Outer EM iteration {i + 1}/{self.n_iters} ({num_inner} inner steps) - Transition matrix: {tm_str} - {hmm.emission_norm_str(self.params)} - Occupancy: Null {occ[0]:.1f}, Outlier {occ[1]:.1f}")
            # Once NaN, every later EM step stays NaN -- roll back to the last
            # finite params and stop, so decoding/metrics see a real fit.
            if not bool(hmm.params_all_finite(self.params)):
                self.params = last_finite_params
                self.em_diverged_at = i + 1
                tqdm.write(f"Warning: EM diverged to NaN in outer iteration {i + 1} -- keeping the last finite parameters.")
                break
            if switch_after:
                self.switch_to_kde(cumulative_inner_steps)
                tqdm.write(f"Switched to KDE emissions after EM step {cumulative_inner_steps} (outer iteration {i + 1})")
            if converged and cumulative_inner_steps < self.args.inner_iters:
                self.switch_to_kde(cumulative_inner_steps)
                watch_ll = False
                if num_inner < planned:
                    phases.insert(k + 1, (i, planned - num_inner, False))
                tqdm.write(f"Switched to KDE emissions after EM step {cumulative_inner_steps} (outer iteration {i + 1}): M-step log-likelihood change {abs(lls[-1] - lls[-2]):.3g} < {self.args.kde_tol:g}")
        if watch_ll and self.em_diverged_at is None:
            tqdm.write(f"M-step log-likelihood change never fell below {self.args.kde_tol:g} -- switching to KDE emissions after the last Gaussian EM step.")
        if utils.kde_mode(self.args) and kde_switch is None and (utils.kde_mode(self.args) != "likelihood" or watch_ll) and self.em_diverged_at is None:
            em_trace.append(self.run_kde(cumulative_inner_steps))
            em_outer.append(self.n_iters + 1)
        self.fit_state = {
            "params": jax.tree_util.tree_map(np.asarray, self.params),
            "final_em_log_prob": self.final_em_log_prob,
            "clip_activation_count": self.clip_activation_count,
            "clip_activation_attempts": self.clip_activation_attempts,
            "em_diverged_at": self.em_diverged_at,
            "em_trace": {"ll": np.concatenate(em_trace)[:, 0], "repulsion": np.concatenate(em_trace)[:, 1],
                         "m_ll": np.concatenate(em_trace)[:, 2],
                         "outer": np.repeat(em_outer, [len(t) for t in em_trace]),
                         "final_ll": self.data_ll() if self.em_diverged_at is None else float("nan"),
                         "switch_at": self.kde_switch_at, "switch_ll": self.kde_switch_ll},
        }
        if decode:
            self.compute_output()

    @property
    def kde_eps(self):
        return MLE_EPS if self.args.mle_eps is None else self.args.mle_eps

    def use_kde_hmm(self):
        self.hmm = hmm.PhlagHMM(
            NUM_STATES, self.Y.shape[-1], initial_probs_concentration=self.nu, transition_concentration=self.psi,
            transition_dirichlet_mean=self.args.dirichlet_mean, model_design="kde", kde_data=self.Y, cov_floor=self.kde_eps,
            kde_bw_scale=kde_bw_scale(utils.kde_mode(self.args)), kde_h=self.args.kde_h, kde_loo=bool(self.args.kde_loo),
        )
        self.props = self.props._replace(emissions=self.hmm.emission_component.default_props())

    def emission_lls(self):
        component = self.hmm.emission_component
        if getattr(component, "loo", False):
            return component._compute_conditional_logliks(self.params.emissions, self.Y)
        return jnp.stack([component.distribution(self.params.emissions, k).log_prob(self.Y) for k in range(self.hmm.num_states)], axis=-1)

    def data_ll(self):
        return float(hmm.hmm_filter(*self.hmm._inference_args(self.params, self.Y, None)).marginal_loglik)

    def switch_to_kde(self, at, uniform=False):
        self.kde_switch_at = at
        if uniform:
            gamma = jnp.full((len(self.Y), NUM_STATES), 1.0 / NUM_STATES)
        else:
            gamma = hmm.hmm_two_filter_smoother(*self.hmm._inference_args(self.params, self.Y, None)).smoothed_probs
            self.kde_switch_ll = self.data_ll()
        self.use_kde_hmm()
        kde_params, _ = self.hmm.initialize(emission_probs=gamma)
        self.params = self.params._replace(emissions=kde_params.emissions)
        self.hmm.initialize_m_step_state(self.params, self.props)

    def run_kde(self, at):
        self.switch_to_kde(at)
        if utils.kde_mode(self.args) not in ("post", "likelihood"):
            occ = self.state_occupancy()
            tqdm.write(f"KDE emissions (hmm, no EM, bandwidth {f'h={self.args.kde_h:g}' if self.args.kde_h is not None else f'x{kde_bw_scale(utils.kde_mode(self.args)):g}'}) - Occupancy: Null {occ[0]:.1f}, Outlier {occ[1]:.1f}")
            return np.empty((0, 3))
        params, _, _, _, last_finite_params, last_finite_lp, trace = self.hmm.fit_em(
            self.params, self.props, self.Y, num_iters=KDE_EM_ITERS, verbose=False)
        finite = bool(hmm.params_all_finite(params))
        self.params = params if finite else last_finite_params
        if np.isfinite(last_finite_lp):
            self.final_em_log_prob = float(last_finite_lp)
        if not finite:
            self.em_diverged_at = self.n_iters + 1
            tqdm.write("Warning: KDE EM diverged to NaN -- keeping the last finite parameters.")
        occ = self.state_occupancy()
        tqdm.write(f"KDE EM ({utils.kde_mode(self.args)}, {KDE_EM_ITERS} steps) - Occupancy: Null {occ[0]:.1f}, Outlier {occ[1]:.1f}")
        return trace

    def pareto_em_point(self):
        em_hd = float(self.hmm.em_divergence(self.params)) if getattr(self.args, "model_design", "gaussian") == "gaussian" else np.nan
        occ = self.state_occupancy()
        null_majority = self.args.null_majority
        if null_majority is None:
            null_majority = utils.null_majority_default(self.null_np)
        null, alt = (occ[1], occ[0]) if null_majority and occ[1] > occ[0] else (occ[0], occ[1])
        return em_hd, float(null / (null + alt))

    def viterbi_path(self):
        lls = np.asarray(self.emission_lls())
        init = np.array(self.params.initial.probs)
        paths, _ = self.get_n_best_viterbi_paths(init, np.array(self.params.transitions.transition_matrix), lls, 1)
        if not paths:
            paths, _ = self.get_n_best_viterbi_paths(init, self.initial_transition_matrix, lls, 1)
        return np.asarray(paths[0]) if paths else None

    def viterbi_transitions(self):
        path = self.viterbi_path()
        return int(np.sum(np.diff(path) != 0)) if path is not None else np.nan

    def pareto_hmm_point(self):
        path = self.viterbi_path()
        if path is None:
            return np.nan, np.nan
        return self.viterbi_ehd(path), self.viterbi_point(path)[1]

    def viterbi_ehd(self, path=None):
        path = self.viterbi_path() if path is None else np.asarray(path)
        if path is None:
            return np.nan
        Y = np.asarray(self.Y, dtype=float).reshape(len(path), -1)
        return utils.empirical_hellinger2(Y[path == 0], Y[path == 1])

    def gt_ehd(self):
        y_true = getattr(self, "y_true", None)
        if y_true is None or not self.has_ground_truth:
            return np.nan
        y_true = np.asarray(y_true)
        Y = np.asarray(self.Y, dtype=float).reshape(len(y_true), -1)
        return utils.empirical_hellinger2(Y[y_true == 0], Y[y_true == 1])

    def viterbi_point(self, path=None):
        path = self.viterbi_path() if path is None else np.asarray(path)
        if path is None:
            return np.nan, np.nan
        Y = np.asarray(self.Y, dtype=float).reshape(len(path), -1)
        a, b = Y[path == 0], Y[path == 1]
        hd = (utils.gaussian_hellinger2_nd(a.mean(0), np.cov(a, rowvar=False).reshape(Y.shape[1], -1),
                                           b.mean(0), np.cov(b, rowvar=False).reshape(Y.shape[1], -1))
              if len(a) >= 2 and len(b) >= 2 else np.nan)
        null_majority = self.args.null_majority
        if null_majority is None:
            null_majority = utils.null_majority_default(self.null_np)
        n_alt = len(b)
        if null_majority and n_alt > len(path) - n_alt:
            n_alt = len(path) - n_alt
        return hd, float(1 - n_alt / len(path))

    def state_occupancy(self):
        inference_args = self.hmm._inference_args(self.params, self.Y, None)
        return np.asarray(hmm.hmm_two_filter_smoother(*inference_args).smoothed_probs.sum(axis=0))

    def load_fit(self, fit_path, decode=True):
        import pickle
        with open(fit_path, "rb") as f:
            self.fit_state = pickle.load(f)
        self.params = jax.tree_util.tree_map(jnp.asarray, self.fit_state["params"])
        if isinstance(self.params.emissions, hmm.ParamsKDEHMMEmissions):
            self.use_kde_hmm()
        self.final_em_log_prob = self.fit_state["final_em_log_prob"]
        self.clip_activation_count = self.fit_state["clip_activation_count"]
        self.clip_activation_attempts = self.fit_state["clip_activation_attempts"]
        self.em_diverged_at = self.fit_state.get("em_diverged_at")
        if decode:
            self.compute_output()

    def save_fit(self, fit_path):
        import pickle
        tmp_path = fit_path.with_name(f".{fit_path.name}.tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump({**self.fit_state, "em_args": em_args_signature(self.args)}, f)
        os.replace(tmp_path, fit_path)

    def save_output(self):
        with open(self.output_file, "w") as f:
            f.write(self.output_str)
        self.save_fit(fit_path_for(self.output_file))
        if not getattr(self.args, "bench", False) and not _IN_PARETO:
            self.copy_caster_outputs()

    def copy_caster_outputs(self):
        import fnmatch
        import shutil
        from .caster import CasterPlotter, plot_is_current
        report_dir = self.output_file.parent
        parts = report_dir.parts
        size_idx = next((i for i in range(len(parts) - 1, -1, -1)
                         if re.fullmatch(r'[cw]\d+[km]?_s\d+[km]?(_site)?(_z)?(_i)?(_n)?(_norm-eps)?', parts[i], re.IGNORECASE)), None)
        if size_idx is None:
            out_dir = report_dir
        else:
            end = size_idx + 1
            while end < len(parts) and parts[end] in ("site", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null"):
                end += 1
            out_dir = pathlib.Path(*parts[:end])
        src_dir = pathlib.Path(self.args.caster_scores).resolve().parent
        if src_dir != out_dir.resolve() and out_dir.resolve() not in src_dir.parents:
            for src in src_dir.iterdir():
                dst = out_dir / src.name
                if (src.is_file() and not any(fnmatch.fnmatch(src.name, g) for g in PHLAG_OUTPUT_GLOBS)
                        and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime)):
                    shutil.copy2(src, dst)
        if plot_is_current(out_dir / "scatter.png"):
            return
        try:
            CasterPlotter(str(src_dir / "scores.tsv"), distribution=getattr(self.args, "model_design", "gaussian"),
                          data_dir=str(out_dir), **self._scatter_patterns(src_dir))
        except Exception as e:
            print(f"Warning: Could not plot scatter.png into '{out_dir}': {e}")

    def _scatter_patterns(self, src_dir):
        locus_pattern = getattr(self.args, "locus_pattern", None)
        if not locus_pattern and utils.ALL_NULL_SEGMENT in src_dir.parts:
            return {"locus_pattern": False}
        return {"locus_pattern": locus_pattern}

    def _store_scores_path(self):
        from .caster import parse_ws_from_path, recover_source_fasta, canonical_scores_path, signal_of_path
        from .utils import get_data_dir, get_repo_root
        src = pathlib.Path(self.args.caster_scores).resolve()
        caster_root = (get_data_dir() / "caster").resolve()
        if caster_root in src.parents:
            return src, caster_root
        ws = parse_ws_from_path(src)
        fasta = recover_source_fasta(src)
        if ws is None or fasta is None:
            return None, caster_root
        if not fasta.is_absolute():
            fasta = next((b / fasta for b in (pathlib.Path.cwd(), get_repo_root()) if (b / fasta).exists()), fasta)
        mode, val, step, is_site, is_zscale, is_ilr, is_normalize, norm_eps = ws
        ns = argparse.Namespace(
            fasta_file=fasta, window_size=val, step_size=step,
            pair=(mode == "c" and not is_site), site=is_site, chunk_size=(val if mode == "c" else None),
            zscale=is_zscale, norm_eps=norm_eps, exp_minus="exp-minus" in src.parts, signal=signal_of_path(src), left=0, right=None,
            all_null=utils.ALL_NULL_SEGMENT in src.parts, shuffle_null=utils.SHUFFLE_NULL_SEGMENT in src.parts,
            mapping=utils.null_sim_mapping(utils.get_simulation_node_name(src)) if utils.is_null_sim_fasta(fasta) else None,
        )
        return canonical_scores_path(ns, is_normalize, is_ilr).resolve(), caster_root

    def find_store_report(self, accept=None):
        import filecmp
        from .utils import get_data_dir, get_phlag_output_base
        store_scores, caster_root = self._store_scores_path()
        if store_scores is None or not store_scores.exists():
            return None
        src = pathlib.Path(self.args.caster_scores).resolve()
        if src != store_scores and not filecmp.cmp(src, store_scores, shallow=False):
            return None
        rel_parts = list(store_scores.relative_to(caster_root).parts[1:-1])
        while rel_parts and rel_parts[0] in ("site", "snr-max", "snr-avg", "signal-max", "signal-avg", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null"):
            rel_parts.pop(0)
        if not rel_parts:
            return None
        rel = pathlib.Path(*rel_parts[:-1], f"{rel_parts[-1]}.tsv")

        base = str(get_phlag_output_base(get_data_dir()))
        if base not in _REPORTS_DIRS:
            found = []
            for root, dirs, _ in os.walk(base):
                if pathlib.Path(root).name == "reports":
                    found.append(pathlib.Path(root))
                    dirs[:] = []
                else:
                    dirs[:] = [d for d in dirs if d != "source"]
            _REPORTS_DIRS[base] = found
        reports_dirs = _REPORTS_DIRS[base]

        want = em_args_signature(self.args)
        matches = []
        for reports_dir in reports_dirs:
            candidate = reports_dir / rel
            if not candidate.exists():
                continue
            recorded = _report_header_args(candidate)
            if recorded is None:
                continue
            if not recorded.caster_scores or pathlib.Path(recorded.caster_scores[0]).resolve() != store_scores:
                continue
            if em_args_signature(recorded) == want and (accept is None or accept(candidate)):
                matches.append(candidate)
        if not matches:
            return None
        return max(matches, key=lambda p: (fit_path_for(p).exists(), p.stat().st_mtime))

    def update_store_report(self, store_report):
        old = store_report.read_text()
        store_fit = fit_path_for(store_report)
        if not store_fit.exists():
            reproduced = all(
                report_numbers_close(report_line(old, key), report_line(self.output_str, key))
                for key in ("Final transition matrix (after EM)", "TPR", "EM final joint log-likelihood")
            )
            if not reproduced:
                print(f"Warning: rerun didn't reproduce '{store_report}' -- leaving it untouched.")
                return
            self.save_fit(store_fit)
            print(f"Saved fit alongside '{store_report}'.")
        merged, missing = merge_missing_report_lines(old, self.output_str)
        if missing:
            tmp_path = store_report.with_name(f".{store_report.name}.tmp")
            tmp_path.write_text(merged)
            os.replace(tmp_path, store_report)


class PhlagPlotter:
    """
    Object-oriented plotter for visualizing the probability distributions
    of standard multi-species coalescent (MSC) background (State 0, Null) vs.
    alternative/anomalous (State 1, Alternative) states.

    Row 0 shows empirical CDFs: ground-truth split (dashed, light) and HMM-assigned
    split (solid, dark). Row 1 shows QQ curves of each split against its own fit:
    ground-truth split vs ground-truth Null/Alt gaussian fits (or the GMM seed)
    dashed/light, HMM-assigned split vs EM-fitted emissions solid/dark.
    """
    def __init__(self, phlag):
        self.phlag = phlag

        self.extract_metadata()

        plots = self.phlag.args.plot
        if "dist" in plots:
            self.plot_distributions()
        if "correlations" in plots:
            self.plot_correlations()
        if "topologies_3d" in plots:
            self.plot_topologies_3d()
        for n in utils.em_iters_counts(plots):
            self.plot_em_iters(n)

    def extract_metadata(self):
        """Extracts genomic filename, dimension, and styles configuration."""
        self.input_path = pathlib.Path(self.phlag.args.caster_scores)
        self.emission_dim = self.phlag.Y.shape[-1]
        self.topology_names = self.phlag.topology_names

        self.colors = {
            0: {
                'line': '#2B4C7E',    # Deep Steel Blue
                'fill': '#2B4C7E',
                'kde': '#7CC4F2',     # Light Blue
                'label': 'Null'
            },
            1: {
                'line': '#E05A47',    # Warm Coral
                'fill': '#E05A47',
                'kde': '#FF9F1C',     # Orange
                'label': 'Outlier'
            }
        }

    def plot_distributions(self):
        """dist.png: fitted per-state CDFs vs ground-truth ECDFs; viterbi_dist.png: Viterbi-split vs ground-truth ECDFs."""
        sns.set_theme(style="whitegrid")
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
            'axes.edgecolor': '#cccccc',
            'grid.color': '#f0f0f0'
        })
        self.most_likely_states = np.array(self.phlag.hmm.most_likely_states(self.phlag.params, self.phlag.Y))
        for filename, title, row, qq in (("dist.png", "Fitted Distributions", self._plot_fit_row, True),
                                         ("viterbi_dist.png", "Viterbi Distributions", self._plot_ecdf_row, False)):
            fig, axes = plt.subplots(1 + qq, self.emission_dim, figsize=(5.5 * self.emission_dim, 9.5 if qq else 5.2), squeeze=False)
            row(axes[0])
            self._apply_log_scales(axes[0])
            if qq:
                self._plot_qq_row(axes[1])
                for ax in axes[1]:
                    self._separate_overlapping_lines(ax)
            legend = self._finalize_legend(fig, axes, ncol=2)
            locus_desc = get_title_locus(self.phlag.args.caster_scores, getattr(self.phlag, "output_file", None))
            if locus_desc:
                div_at = getattr(self.phlag, "em_diverged_at", None)
                div_str = f" | EM transition diverged (outer {div_at}/{self.phlag.n_iters})" if div_at is not None else " | EM transition converged"
                fig.suptitle(f"{title} | {locus_desc}{div_str}", fontsize=13, fontweight="bold", y=0.99)

            plt.tight_layout(rect=[0, 0, 1, 0.93 if qq else 0.88])
            self._annotate_state_counts(fig, legend, self._kde_bandwidth_label())
            self.save_plot(filename)

    def _kde_bandwidth_label(self):
        e = self.phlag.params.emissions
        if not isinstance(e, hmm.ParamsKDEHMMEmissions):
            return None
        param_states = (1, 0) if self.phlag.flipped_for_eval else (0, 1)
        scale = kde_bw_scale(utils.kde_mode(self.phlag.args))
        w = np.asarray(e.weights, dtype=np.float64)
        n_eff = 1.0 / np.sum(w ** 2, axis=-1)
        factor = hmm.kde_bandwidth_factor(n_eff, self.emission_dim, scale, self.phlag.args.kde_h)
        states = ", ".join(f"{self.colors[k]['label']} {factor[param_states[k]]:.3g}" for k in (0, 1))
        kde_iter = self.phlag.args.kde_iter
        kind = utils.kde_mode(self.phlag.args) if kde_iter is None else f"after outer iter {kde_iter}" if kde_iter else "from the start"
        if kde_iter is not None and (self.phlag.args.kde_inner or kde_iter == 0):
            kind += f", inner {self.phlag.args.kde_inner or 0}"
        if kind == "likelihood":
            kind += f", tol {self.phlag.args.kde_tol:g}"
        if self.phlag.args.kde_loo:
            kind += ", leave-one-out"
        return (f"KDE ({kind}) bandwidth = " + ("fixed" if self.phlag.args.kde_h is not None else "Silverman") + (f" \u00d7 {scale:g}" if scale != 1 else "")
                + f": h = {states} (kernel cov = h$^2\\Sigma_{{state}}$)")

    def _fitted_cdf(self, state, d, x):
        e = self.phlag.params.emissions
        if isinstance(e, hmm.ParamsKDEHMMEmissions):
            data = np.asarray(self.phlag.Y, dtype=np.float64)[:, d]
            h = np.sqrt(float(e.bandwidths[state, d, d]) + self.phlag.kde_eps)
            return stats.norm.cdf((x[:, None] - data[None]) / h) @ np.asarray(e.weights[state], dtype=np.float64)
        if self.phlag.args.model_design == "gmm":
            comps = self._mixture_components(e.mixture_weights, e.means, e.covariances, state, d)
            return sum(w * stats.norm.cdf(x, mu, sigma) for w, mu, sigma in comps)
        mu, sigma, _ = get_state_mu_sigma_pdf(self.phlag.params, "gaussian", state, d, x[:1])
        return stats.norm.cdf(x, mu, sigma)

    QQ_PROBS = np.linspace(0.005, 0.995, 199)

    def _plot_qq_row(self, row_axes):
        """QQ of each ground-truth split: under its own Gaussian fit (dashed, light) and under the
        fitted state distribution (solid, dark) -- z = Phi^-1(F(q)); y = x means the fit matches."""
        if not self.phlag.has_ground_truth:
            return
        Y_np = np.array(self.phlag.Y, dtype=np.float64)
        y_true = np.array(self.phlag.y_true)
        param_states = (1, 0) if self.phlag.flipped_for_eval else (0, 1)
        theo = stats.norm.ppf(self.QQ_PROBS)
        for d in range(self.emission_dim):
            ax = row_axes[d]
            ax.plot(theo, theo, color="black", linewidth=1, label="y = x", gid="qq_ref")
            for state in (0, 1):
                vals = Y_np[y_true == state, d]
                vals = vals[np.isfinite(vals)]
                if len(vals) < 2:
                    continue
                q = np.quantile(vals, self.QQ_PROBS)
                mu, sigma = stats.norm.fit(vals)
                if sigma > 0:
                    ax.plot(theo, (q - mu) / sigma, linewidth=2.2, label=f"{self.colors[state]['label']} GT QQ (own Gaussian)",
                            **self._line_style(state, True))
                cdf = np.clip(self._fitted_cdf(param_states[state], d, q), 1e-12, 1 - 1e-12)
                ax.plot(theo, stats.norm.ppf(cdf), linewidth=2.2, label=f"{self.colors[state]['label']} GT QQ (fitted)",
                        **self._line_style(state, False))
            self._style_axis(ax, "QQ", d, "Gaussian(0,1) quantile", "GT quantile under fit (z)")

    def _plot_fit_row(self, row_axes):
        """Ground-truth ECDFs (dashed, light) vs each state's fitted CDF (solid, dark)."""
        Y_np = np.array(self.phlag.Y, dtype=np.float64)
        param_states = (1, 0) if self.phlag.flipped_for_eval else (0, 1)
        kind = "KDE" if isinstance(self.phlag.params.emissions, hmm.ParamsKDEHMMEmissions) else (
            "GMM" if self.phlag.args.model_design == "gmm" else "Gaussian")
        for d in range(self.emission_dim):
            ax = row_axes[d]
            vals_d = Y_np[:, d]
            if self.phlag.has_ground_truth:
                y_true = np.array(self.phlag.y_true)
                for state in (0, 1):
                    x, y = utils.ecdf_points(vals_d[y_true == state])
                    if len(x):
                        ax.step(x, y, where='post', linewidth=1.8, label=f"{self.colors[state]['label']} GT ECDF",
                                **self._line_style(state, True))
            lo, hi = np.nanmin(vals_d), np.nanmax(vals_d)
            pad = 0.05 * (hi - lo)
            grid = np.linspace(lo - pad, hi + pad, 600)
            for state in (0, 1):
                ax.plot(grid, self._fitted_cdf(param_states[state], d, grid), linewidth=1.8,
                        label=f"{self.colors[state]['label']} fitted {kind} CDF", **self._line_style(state, False))
            self._style_axis(ax, "CDF", d, "Topology Score", "Proportion")
            if self.phlag.has_ground_truth:
                kl_lines = [f"{self.colors[s]['label']} = {self._binned_kl(param_states[s], d, vals_d[y_true == s]):.3f}" for s in (0, 1)]
                ax.text(0.98, 0.02, "KL(GT ‖ fitted)\n" + "\n".join(kl_lines), transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=9, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))

    def _binned_kl(self, state, d, vals):
        vals = vals[np.isfinite(vals)]
        if len(vals) < 2:
            return np.nan
        k = max(2, int(round(len(vals) ** (1 / 3))))
        inner = np.unique(np.quantile(vals, np.linspace(0, 1, k + 1)[1:-1]))
        p = np.bincount(np.searchsorted(inner, vals, side="right"), minlength=len(inner) + 1) / len(vals)
        q = np.diff(np.concatenate([[0.0], self._fitted_cdf(state, d, inner), [1.0]]))
        q = np.clip(q, 1e-12, None)
        m = p > 0
        return float(np.sum(p[m] * np.log(p[m] / q[m])))

    def plot_em_iters(self, n):
        """ECDFs of the HMM-assigned split after each inner EM step (light -> dark)
        for the first n outer iterations, plus a final-HMM row; no QQ row."""
        history = getattr(self.phlag, "em_iter_history", None) or []
        history = history[:n]
        if not history:
            print(f"Warning: no EM iteration history for em_iters_{n} -- skipping.")
            return
        sns.set_theme(style="whitegrid")
        Y_np = np.array(self.phlag.Y, dtype=np.float64)
        param_states = (1, 0) if self.phlag.flipped_for_eval else (0, 1)
        cmaps = {0: plt.get_cmap("Blues"), 1: plt.get_cmap("Reds")}
        y_true = np.array(self.phlag.y_true) if self.phlag.has_ground_truth else None

        rows = [(f"Outer {i + 1} ({len(steps)} inner)", steps, "EM ECDF") for i, steps in enumerate(history)]
        n_outer = self.phlag.em_diverged_at or self.phlag.n_iters
        rows.append((f"Final HMM ({n_outer} outer)", [self.phlag.params], "EM ECDF"))

        fig, axes = plt.subplots(len(rows), self.emission_dim, figsize=(5.5 * self.emission_dim, 3.6 * len(rows) + 1), squeeze=False)
        for i, (row_title, steps, last_label) in enumerate(rows):
            assigned = [np.array(self.phlag.hmm.most_likely_states(p, self.phlag.Y)) for p in steps]
            for d in range(self.emission_dim):
                ax = axes[i, d]
                vals_d = Y_np[:, d]
                if y_true is not None:
                    for state in (0, 1):
                        x, y = utils.ecdf_points(vals_d[y_true == state])
                        if len(x):
                            ax.step(x, y, where="post", linewidth=1.6, label=f"{self.colors[state]['label']} GT ECDF", **self._line_style(state, True))
                for k, a in enumerate(assigned):
                    shade = 0.3 + 0.7 * (k + 1) / len(assigned)
                    last = k == len(assigned) - 1
                    for state in (0, 1):
                        x, y = utils.ecdf_points(vals_d[a == param_states[state]])
                        if len(x):
                            ax.step(x, y, where="post", linewidth=1.8 if last else 1.0, color=cmaps[state](shade),
                                    label=f"{self.colors[state]['label']} {last_label}" if last else None)
                self._style_axis(ax, row_title, d, "Topology Score", "Proportion")
            self._apply_log_scales(axes[i])

        self._finalize_legend(fig, axes, ncol=2)
        locus_desc = get_title_locus(self.phlag.args.caster_scores, getattr(self.phlag, "output_file", None))
        title = "EM Inner-Step ECDFs (light \u2192 dark = inner step)"
        fig.suptitle(f"{title} | {locus_desc}" if locus_desc else title, fontsize=13, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 1 - 0.75 / fig.get_figheight()])
        self.save_plot(f"em_iters_{n}.png")

    def _annotate_state_counts(self, fig, legend, extra=None):
        """Writes the Outlier ($N_o$) and Null ($N_b$) window counts in the blank space
        left of the legend: ground-truth split (if available) and HMM-assigned split."""
        if legend is None:
            return
        param_states = (1, 0) if self.phlag.flipped_for_eval else (0, 1)
        vit = np.asarray(self.most_likely_states)
        lines = []
        if self.phlag.ground_truth_fits:
            y_true = np.array(self.phlag.y_true)
            lines.append(f"Ground truth: $N_o$ (Outlier) = {int((y_true == 1).sum())}, $N_b$ (Null) = {int((y_true == 0).sum())}")
        lines.append(f"Viterbi: $N_o$ (Outlier) = {int((vit == param_states[1]).sum())}, $N_b$ (Null) = {int((vit == param_states[0]).sum())}")
        if extra:
            lines.append(extra)
        fig.canvas.draw()
        box = legend.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(box.x0 - 0.01, box.y1, "\n".join(lines), ha="right", va="top", fontsize=9, linespacing=1.5)

    def _finalize_legend(self, fig, axes, ncol=1):
        """Collects de-duplicated handles/labels across every axis in the figure (both
        rows share the same Null/Alt labeling) and places a single legend
        in the figure's upper-right corner."""
        unique = {}
        for ax in np.array(axes).flat:
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                if label and label not in unique:
                    unique[label] = handle
        if unique:
            return fig.legend(
                unique.values(), unique.keys(),
                loc='upper right', bbox_to_anchor=(0.995, 0.97),
                fontsize=7.5, framealpha=0.9, ncol=ncol
            )
        return None

    def _style_axis(self, ax, title, d, xlabel, ylabel):
        ax.set_title(f"{title} | Topology: {self.topology_names[d]}", fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel(xlabel, fontsize=9, labelpad=4)
        ax.set_ylabel(ylabel if d == 0 else "", fontsize=9, labelpad=4)
        ax.tick_params(axis='both', which='major', labelsize=8)

    def _split_groups(self, vals):
        """Yields (state, ground_truth, values) for the ground-truth split (if available) then the HMM-assigned split."""
        if self.phlag.has_ground_truth:
            y_true = np.array(self.phlag.y_true)
            for state in [0, 1]:
                yield state, True, vals[y_true == state]
        param_states = (1, 0) if self.phlag.flipped_for_eval else (0, 1)
        for state in [0, 1]:
            yield state, False, vals[self.most_likely_states == param_states[state]]

    def _line_style(self, state, ground_truth):
        cfg = self.colors[state]
        return dict(color=cfg['kde'] if ground_truth else cfg['line'], linestyle='--' if ground_truth else '-')

    def _plot_ecdf_row(self, row_axes):
        """Plots empirical CDFs: ground-truth split (dashed, light) and HMM-assigned split (solid, dark)."""
        Y_np = np.array(self.phlag.Y, dtype=np.float64)

        for d in range(self.emission_dim):
            ax = row_axes[d]
            for state, ground_truth, vals in self._split_groups(Y_np[:, d]):
                x, y = utils.ecdf_points(vals)
                if len(x) == 0:
                    continue
                ax.step(
                    x, y, where='post', linewidth=1.8,
                    label=f"{self.colors[state]['label']} {'GT' if ground_truth else 'Viterbi'} ECDF",
                    **self._line_style(state, ground_truth)
                )
            self._style_axis(ax, "ECDF", d, "Topology Score", "Proportion")
            hd_lines = [
                f"{label} = {f'{gt:.3f} → ' if is_finite_value(gt) else ''}{f'{fit:.3f}' if is_finite_value(fit) else 'NaN'}"
                for label, gt, fit in (
                    ("$H_d^2$", getattr(self.phlag, "gt_hellinger2", None), getattr(self.phlag, "viterbi_hd_value", None)),
                    ("eHD", getattr(self.phlag, "gt_ehd_value", None), getattr(self.phlag, "viterbi_ehd_value", None)),
                ) if is_finite_value(gt) or is_finite_value(fit)
            ]
            if hd_lines and d == 0:
                ax.text(0.02, 0.98, "\n".join(hd_lines), transform=ax.transAxes, ha="left", va="top", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))

    def _mixture_components(self, weights, means, covariances, state, d):
        w = np.array(weights[state])
        m_means = np.array(means[state, :, d])
        m_stds = np.sqrt(np.clip(np.array(covariances[state, :, d, d]), 1e-6, None))
        return list(zip(w, m_means, m_stds))

    LOG_SCALE_RATIO_THRESHOLD = 1000.0
    X_LINTHRESH_PERCENTILE = 90

    def _apply_log_scales(self, row_axes):
        """Auto-detects log/symlog x scaling per ECDF panel, reusing
        CasterPlotter._needs_log_scale (same percentile-ratio heuristic as
        scatter.png/dist plots, just a 10x higher threshold). Symlog (not
        plain log) whenever negatives are present -- topology scores can be
        genuinely negative (raw c*ABBA/c*BABA sums, ILR coords).
        """
        Y_np = np.array(self.phlag.Y)
        for d in range(self.emission_dim):
            x_vals = Y_np[:, d]
            x_vals = x_vals[np.isfinite(x_vals)]
            if CasterPlotter._needs_log_scale(np.abs(x_vals), ratio_threshold=self.LOG_SCALE_RATIO_THRESHOLD):
                linthresh = 10 ** np.ceil(np.log10(max(float(np.percentile(np.abs(x_vals), self.X_LINTHRESH_PERCENTILE)), 1e-9)))
                scale, kwargs = ('symlog', {'linthresh': linthresh}) if (x_vals < 0).any() else ('log', {})
                row_axes[d].set_xscale(scale, **kwargs)

    def _separate_overlapping_lines(self, ax, decade_tol=1.0, rel_tol=1e-2, offset_frac=0.02):
        """When two curves on the same axis coincide almost exactly, the
        later-drawn one fully occludes the earlier one except at dash gaps,
        hiding its distinct color -- not just dashed-under-solid (GT hidden
        under an EM fit that converged right onto it), but also
        dashed-under-dashed (e.g. Null and Alt ground-truth fits landing on
        near-identical mu/sigma for a given topology, so Alt GT, drawn
        second, buries Null GT). Compares every pair of lines regardless of
        style and nudges the earlier (lower-zorder, hidden) one's y-data so
        both remain visible; only a cosmetic shift, the later line still
        carries the real values.

        Must run after the axis' final scale is set.
        "Coincide" is judged in the axis' own displayed units: on a log/
        symlog axis that means the two curves stay within `decade_tol`
        decades of each other everywhere, NOT within `rel_tol` in linear
        value -- two fitted Gaussians whose peaks differ by a couple percent
        in linear terms (way outside any sane rel_tol) can still render as
        one indistinguishable line once compressed onto 50+ decades of
        vertical range, which is exactly the case this was missing. The
        offset itself is likewise sized as a fraction of the axis' own
        visible y-span (decades for log/symlog, linear units otherwise), not
        of each line's own value, so a fixed percent-of-value shift doesn't
        end up sub-pixel on a wide-range panel or overshoot on a narrow one.
        """
        lines = [ln for ln in ax.get_lines() if len(ln.get_xdata()) > 1 and ln.get_gid() != "qq_ref"]
        if not lines:
            return
        is_log = ax.get_yscale() in ('log', 'symlog')
        all_y = np.concatenate([ln.get_ydata() for ln in lines])
        all_y = all_y[np.isfinite(all_y)]
        if is_log:
            pos = all_y[all_y > 0]
            lo, hi = (pos.min(), pos.max()) if len(pos) >= 2 else (1.0, 10.0)
            span_mult = 10 ** (offset_frac * (np.log10(hi) - np.log10(lo) if hi > lo else 1.0))
        else:
            lo, hi = (all_y.min(), all_y.max()) if len(all_y) >= 2 else (0.0, 1.0)
            span_add = offset_frac * ((hi - lo) or abs(hi) or 1.0)

        offset_applied = set()
        for i in range(len(lines)):
            if i in offset_applied:
                continue
            xi, yi = lines[i].get_xdata(), lines[i].get_ydata()
            for j in range(i + 1, len(lines)):
                if j in offset_applied:
                    continue
                xj, yj = lines[j].get_xdata(), lines[j].get_ydata()
                if len(xi) == len(xj) and np.allclose(xi, xj):
                    yi_cmp, yj_cmp = yi, yj
                else:
                    # ECDF curves each carry their own x grid (one point per
                    # window in the subset), so exact-grid lines (the QQ row) compare
                    # directly above, but here two lines must be resampled onto
                    # their shared x-overlap before their heights are comparable.
                    x_lo, x_hi = max(xi.min(), xj.min()), min(xi.max(), xj.max())
                    if x_hi <= x_lo:
                        continue
                    common_x = np.linspace(x_lo, x_hi, min(len(xi), len(xj)))
                    yi_cmp = np.interp(common_x, xi, yi)
                    yj_cmp = np.interp(common_x, xj, yj)
                if is_log:
                    posmask = (yi_cmp > 0) & (yj_cmp > 0)
                    if not posmask.any():
                        continue
                    coincide = np.max(np.abs(np.log10(yi_cmp[posmask]) - np.log10(yj_cmp[posmask]))) < decade_tol
                else:
                    scale = max(np.max(np.abs(yi_cmp)), np.max(np.abs(yj_cmp)), 1e-300)
                    coincide = np.max(np.abs(yi_cmp - yj_cmp)) / scale < rel_tol
                if coincide:
                    lines[i].set_ydata(yi * span_mult if is_log else yi + span_add)
                    offset_applied.add(i)
                    break

    def _covariance_ellipse(self, mean_xy, cov2x2, n_std=1.0, **kwargs):
        """Builds an n_std confidence-region Ellipse patch for a 2D Gaussian, via
        eigendecomposition of its 2x2 covariance submatrix (eigenvectors give the
        ellipse's orientation, sqrt(eigenvalues) its axis lengths)."""
        from matplotlib.patches import Ellipse

        eigenvalues, eigenvectors = np.linalg.eigh(np.array(cov2x2))
        order = eigenvalues.argsort()[::-1]
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        width, height = 2 * n_std * np.sqrt(np.clip(eigenvalues, a_min=0, a_max=None))
        return Ellipse(xy=mean_xy, width=width, height=height, angle=angle, **kwargs)

    def plot_correlations(self):
        if self.emission_dim < 2 or self.phlag.args.model_design != "gaussian":
            return

        import itertools

        pairs = list(itertools.combinations(range(self.emission_dim), 2))
        params = self.phlag.params
        Y_np = np.array(self.phlag.Y)
        most_likely_states = np.array(self.phlag.hmm.most_likely_states(params, self.phlag.Y))

        # Same underlying (Y_np) points in both rows -- only the Null/Alt label
        # assignment differs (ground truth vs EM-assigned), mirroring
        # plot_topologies_3d's Before/After EM split. "Before EM" needs a real
        # y_true to split on, so it's skipped (After EM only) without ground truth.
        stages = [("After EM", most_likely_states)]
        if self.phlag.has_ground_truth:
            stages.insert(0, ("Before EM", np.array(self.phlag.y_true)))

        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(
            len(stages), len(pairs), figsize=(5.5 * len(pairs), 5.5 * len(stages)), squeeze=False
        )

        for row_idx, (stage_label, state_labels) in enumerate(stages):
            for col_idx, (i, j) in enumerate(pairs):
                ax = axes[row_idx][col_idx]

                for state in [0, 1]:
                    color_config = self.colors[state]
                    mask = state_labels == state
                    ax.scatter(
                        Y_np[mask, i], Y_np[mask, j],
                        s=8, alpha=0.25, color=color_config['fill'], linewidths=0,
                        label=f"{color_config['label']} Windows",
                    )

                for state in [0, 1]:
                    color_config = self.colors[state]
                    if stage_label == "After EM":
                        mean_xy = np.array(params.emissions.means[state])[[i, j]]
                        cov2x2 = np.array(params.emissions.covariances[state])[np.ix_([i, j], [i, j])]
                    else:
                        mask = state_labels == state
                        if mask.sum() < 2:
                            continue
                        mean_xy = np.mean(Y_np[mask][:, [i, j]], axis=0)
                        cov2x2 = np.cov(Y_np[mask][:, [i, j]], rowvar=False)

                    for n_std, alpha, linestyle, sigma_label in [(1.0, 0.9, '-', '1σ'), (2.0, 0.5, '--', '2σ')]:
                        ellipse = self._covariance_ellipse(
                            mean_xy, cov2x2, n_std=n_std,
                            edgecolor=color_config['line'], facecolor='none',
                            linewidth=1.6, linestyle=linestyle, alpha=alpha,
                            label=f"{color_config['label']} {sigma_label}",
                        )
                        ax.add_patch(ellipse)
                    ax.plot(mean_xy[0], mean_xy[1], marker='x', color=color_config['line'], markersize=8, markeredgewidth=2)

                    denom = np.sqrt(cov2x2[0, 0] * cov2x2[1, 1])
                    corr = float(cov2x2[0, 1] / denom) if denom > 0 else 0.0
                    y_text = 0.95 if state == 0 else 0.88
                    ax.text(
                        0.03, y_text, f"$\\rho_{{{color_config['label'].lower()}}} = {corr:.3f}$",
                        transform=ax.transAxes, color=color_config['line'], fontsize=9,
                        fontweight='bold', va='top',
                        bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=1),
                    )

                title_prefix = f"{stage_label} | " if len(stages) > 1 else ""
                ax.set_title(f"{title_prefix}{self.topology_names[i]} vs {self.topology_names[j]}", fontsize=11, fontweight='bold', pad=8)
                ax.set_xlabel(f"{self.topology_names[i]} Score", fontsize=9, labelpad=4)
                ax.set_ylabel(f"{self.topology_names[j]} Score", fontsize=9, labelpad=4)
                ax.tick_params(axis='both', which='major', labelsize=8)

        self._finalize_legend(fig, axes)

        suptitle_stage = "" if len(stages) > 1 else " (After EM)"
        locus_desc = get_title_locus(self.phlag.args.caster_scores, getattr(self.phlag, "output_file", None))
        if locus_desc:
            fig.suptitle(f"Cross-Topology Correlation{suptitle_stage} | {locus_desc}", fontsize=13, fontweight="bold", y=0.99)
            plt.tight_layout(rect=[0, 0, 1, 0.88])
        else:
            plt.tight_layout(rect=[0, 0, 1, 0.92])

        self.save_plot("correlations.png")

    def _covariance_ellipsoid_surface(self, ax, mean, cov, color, n_std=1.0):
        eigenvalues, eigenvectors = np.linalg.eigh(np.array(cov))
        radii = n_std * np.sqrt(np.clip(eigenvalues, a_min=0, a_max=None))

        u = np.linspace(0, 2 * np.pi, 24)
        v = np.linspace(0, np.pi, 24)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones_like(u), np.cos(v))

        sphere = np.stack([x, y, z], axis=-1)
        transform = eigenvectors @ np.diag(radii)
        ellipsoid = sphere @ transform.T + np.array(mean)

        ax.plot_surface(
            ellipsoid[..., 0], ellipsoid[..., 1], ellipsoid[..., 2],
            color=color, alpha=0.15, linewidth=0, shade=True,
        )

    def plot_topologies_3d(self):
        if self.emission_dim != 3 or self.phlag.args.model_design != "gaussian":
            return

        params = self.phlag.params
        Y_np = np.array(self.phlag.Y)
        y_true = np.array(self.phlag.y_true)
        most_likely_states = np.array(self.phlag.hmm.most_likely_states(params, self.phlag.Y))

        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={"projection": "3d"})

        stages = [
            ("Before EM", y_true),
            ("After EM", most_likely_states),
        ]

        for col_idx, (stage_label, state_labels) in enumerate(stages):
            ax = axes[col_idx]

            for state in [0, 1]:
                color_config = self.colors[state]
                mask = state_labels == state

                ax.scatter(
                    Y_np[mask, 0], Y_np[mask, 1], Y_np[mask, 2],
                    s=8, alpha=0.25, color=color_config['fill'], linewidths=0,
                    label=color_config['label'],
                )

                if mask.sum() > 0:
                    if stage_label == "After EM":
                        mean = np.array(params.emissions.means[state])
                        cov = np.array(params.emissions.covariances[state])
                    else:
                        mean = np.mean(Y_np[mask], axis=0)
                        cov = np.cov(Y_np[mask], rowvar=False)

                    self._covariance_ellipsoid_surface(ax, mean, cov, color_config['line'])

            ax.set_title(stage_label, fontsize=11, fontweight='bold', pad=8)
            ax.set_xlabel(self.topology_names[0], fontsize=8, labelpad=4)
            ax.set_ylabel(self.topology_names[1], fontsize=8, labelpad=4)
            ax.set_zlabel(self.topology_names[2], fontsize=8, labelpad=4)
            ax.tick_params(axis='both', which='major', labelsize=7)
            ax.legend(fontsize=8, loc='upper right')

        locus_desc = get_title_locus(self.phlag.args.caster_scores, getattr(self.phlag, "output_file", None))
        if locus_desc:
            fig.suptitle(f"Topology Score Space (3D) | {locus_desc}", fontsize=13, fontweight="bold", y=0.99)
            plt.tight_layout(rect=[0, 0, 1, 0.93])
        else:
            plt.tight_layout(rect=[0, 0, 1, 0.95])

        self.save_plot("topologies_3d.png")

    def save_plot(self, filename="dist.png"):
        """Saves the currently active matplotlib figure as PNG."""
        output_dir = getattr(self.phlag, "output_file", None)
        if output_dir:
            output_dir = output_dir.parent
        else:
            if self.phlag.args.output_file:
                output_dir = pathlib.Path(self.phlag.args.output_file).parent
            else:
                output_dir = pathlib.Path.cwd() / "test" / self.input_path.stem
                output_dir.mkdir(parents=True, exist_ok=True)

        plot_file = output_dir / filename

        plt.savefig(plot_file, dpi=300, bbox_inches="tight")
        plt.close()
        if filename != "correlations.png":
            print(f"Saved plot to: {plot_file}")


def int_or_abbrev(val_str):
    val_str = str(val_str).strip().lower()
    if val_str.endswith('k'):
        return int(float(val_str[:-1]) * 1000)
    elif val_str.endswith('m'):
        return int(float(val_str[:-1]) * 1000000)
    return int(val_str)

BOOTSTRAP_PROPORTIONS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Phlag: Detecting genomic regions with unexplained phylogenetic heterogeneity using CASTER",
        epilog="-b <flag> <value>: run both without and with that flag (e.g. "
               "'-b --np null-alt-zero'; flags after the value are not toggled). "
               "-b <on/off flag>...: every on/off combination of those flags.",
    )
    parser.add_argument(
        "-d",
        "--dist-type",
        dest="model_design",
        default=None,
        choices=["gaussian", "gmm"],
        help="HMM emission distribution type (default: inferred from the "
             "caster_scores/-o filename via "
             "Phlag.extract_distribution_type_from_filename, falling back to "
             "gaussian if neither filename carries a hint). Passing this "
             "flag explicitly overrides filename inference."
    )

    parser.add_argument(
        "caster_scores",
        nargs="*",
        type=pathlib.Path,
        default=None,
        help="Path(s) to CASTER scores TSV(s) or locus specs (e.g. "
             "10X/down/N109/37-62). Multiple values run phlag once per value "
             "with the same flags. A <category>/<sub>/<node> spec expands to "
             "all its patterns; a bare node (e.g. N228) to every experiment "
             "on that focal branch, <node>/<pattern> to that pattern in every "
             "category, skipping ones without scores."
    )
    parser.add_argument(
        "-r",
        "--recent",
        dest="recent",
        action="store_true",
        help="Use the most recently created score file in model parameter directories"
    )

    parser.add_argument(
        "-o", dest="output_file", type=pathlib.Path, required=False, default=None, help="Path to save the output"
    )
    parser.add_argument(
        "--skip-existing",
        dest="skip_existing",
        action="store_true",
        help="If report.tsv and its .fit.pkl already exist at the output path with "
             "matching EM args, skip EM and only draw --plot entries whose PNG is missing.",
    )
    parser.add_argument(
        "--plot",
        nargs="*",
        type=utils.phlag_plot_choice,
        default=None,
        help="List of plots to generate (choices: dist, states, relerr, "
             "correlations, topologies_3d, pareto, em_iters_<N>. Default: dist, states and "
             "correlations (dist and states with --bench); dist saves dist.png -- fitted per-state CDFs "
             "(Gaussian/GMM/KDE) vs ground-truth ECDFs -- and viterbi_dist.png -- Viterbi-split vs ground-truth ECDFs, per topology; relerr is "
             "opt-in, saving relerr.png -- fitted-vs-ground-truth relative error "
             "per topology/state/statistic, requires ground truth; "
             "topologies_3d is opt-in too; pareto (opt-in, needs -b/multi-value flags) runs every config (every flag after -b toggled; --rho/--beta/--beta-prime toggle together, multi-values split), then saves pareto.png/pareto.tsv (Viterbi-window HD vs Viterbi Null fraction, frontier maximizes both; --lam configs kept only with repulsion and vice versa) in the reports' common directory and prints frontier metrics -- not part of bare --plot; em_iters_<N> saves em_iters_<N>.png, "
             "ECDFs of the HMM-assigned split after every inner EM step of the "
             "first N outer iterations (one row per outer iteration; always reruns EM). "
             "Passing --plot with no choices explicitly requests all but em_iters).",
    )
    parser.add_argument(
        "-l",
        "--inner-iters",
        dest="inner_iters",
        type=utils.inner_iters_option,
        default=275,
        metavar="N",
        help="Total number of inner EM steps (default: 275), run as outer iterations of 5, 10, 15, ... steps with the last one cut short.",
    )
    parser.add_argument("-L", "--n-iters", dest="removed_iters", action=utils.RemovedItersAction, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument(
        "-w",
        dest="window_size",
        type=int_or_abbrev,
        nargs="+",
        required=False,
        default=None,
        help="Window size(s) to substitute into caster_scores' 'w<...>_s<...>'/"
             "'c<...>_s<...>' path segment (see caster.py's own -w), locating a "
             "sibling scores.tsv for the same node/pattern instead of the one "
             "given (default: 10000 / 10k, overriding caster_scores' own window; "
             "inputs without such a segment are used as given). Multiple space-separated values run one phlag run per "
             "value (cartesian product with -s if it also has multiple values); "
             "omitted -s defaults each -w value's step to itself (ratio 1.0, "
             "non-overlapping -- see -s). Errors if caster_scores has no such "
             "path segment, or if a substituted path doesn't exist."
    )
    parser.add_argument(
        "-s",
        "--step-size",
        dest="step_size",
        type=step_size_or_fraction,
        nargs="+",
        required=False,
        default=None,
        help="Genomic step size (in rows/positions), matching caster.py's own "
             "-s (default: 1.0, step == -w). Used, like -w, "
             "to substitute into caster_scores' path segment when explicitly "
             "passed. A value with a decimal point (e.g. 1.0) is a ratio of "
             "each combo's -w value, resolved per-combo like caster.py's own "
             "-s (1.0 -> that window's own non-overlapping step); a whole "
             "value (e.g. 1000, 1k) is a literal step. Multiple space-separated "
             "values run one phlag run per value (cartesian product with -w "
             "if it also has multiple values)."
    )

    parser.add_argument(
        "--bootstrap",
        dest="bootstrap",
        nargs="?",
        type=float,
        const=0.05,
        default=None,
        help="Bootstrap p (report.tsv) per Outlier proportion 2/5/10/15/20/25%%: mean Hellinger between 100*n random contiguous "
             "substrings' caster scores and the Viterbi Outlier's. Value = significance level (0.05).",
    )

    parser.add_argument(
        "--pareto",
        dest="pareto",
        nargs="?",
        const=True,
        default=False,
        choices=PARETO_MODES,
        help="Bare (= 'ext-avg'): fit EM for every config of the full rho x beta x lam grid, score each (Viterbi eHD + "
             "1 - |Viterbi null_frac - rho|), decode/report the best, and write pareto.png/.tsv (Viterbi eHD vs Viterbi "
             "null_frac); one rho/beta/lam triple per distinct point, sized by the average over that point's configs, and no "
             "triples when there are more than 20 points. With more than 20 configs, also rho/beta/lam.png. "
             "'hmm': the same over the small preset (baseline, rho/beta grid, repulsion lam; prior x repulsion crossed only at "
             "rho 0.9 beta 4 lam 1), config labels. 'ext': full grid, one symbol triple per config. "
             f"'em-hmm': shorthand for '--plot pareto {' '.join(PARETO_PRESET)}' (every config's report kept). "
             "'oracle': full grid like ext-avg (reuses its sweeps), but reports the config with the best F1 (all-null: F1 of the "
             "same config on the anomaly sweep, see --pareto-anomaly). "
             "'knee': full grid like ext-avg (reuses its sweeps); reports the knee = point farthest from the secant between the "
             "sweep's lower-left and upper-right extremes, toward high null_frac / low eHD, and writes knee.tsv/.png = the "
             "solutions in the knee's k-means cluster (k by elbow) with every rho/beta/lam within 1/2 std (over the sweep; log "
             "scale for beta/lam) of the knee's. 'likelihood': full grid like ext-avg (reuses its sweeps); reports the non-NaN config "
             "with the highest Viterbi path joint log-likelihood. 'cluster-hd': ext-avg (reuses its sweeps, same reported config) + single-linkage dendrogram of the "
             "Hamming distances between all configs' Viterbi paths below pareto.png (leaf = distinct path, numbered on the points; "
             "hd_leaf column of pareto.tsv). 'em': like hmm but EM em_hd and posterior null_frac. 'transition': Pareto frontier of (em_hd, -|posterior "
             "null_frac - rho|), report the frontier config with the fewest Viterbi transitions. Non-em-hmm reports go to -o "
             "if given, else '<default dir>/pareto-<mode>/' (bare: pareto-ext-avg/). "
             "'-b --all-null' runs the chosen mode twice, on the data as given and all-null, with separate plots (with -o, the "
             "all-null one goes to an 'all-null/' subfolder). '--pareto [mode] X Y' does a normal phlag run of the non-NaN config "
             "nearest plot point (X, Y), reusing that mode's saved pareto.tsv when it matches.",
    )
    parser.add_argument(
        "--pareto-refit",
        action="store_true",
        help="Refit every pareto config instead of reusing a saved pareto.tsv (own or store).",
    )
    parser.add_argument(
        "--add-pareto",
        dest="add_pareto",
        nargs=argparse.REMAINDER,
        default=None,
        help="Must be last: every token after it defines extra pareto configs (multi-values crossed) added to the "
             "pareto run/png, e.g. '--add-pareto --rho 0.9 0.5 --lam 1e-8 1e-4 1' adds 6. --lam without --ap adds "
             "'--ap repulsion'; --rho without --beta/--beta-prime adds '--beta 4'.",
    )

    hidden = argparse.SUPPRESS
    parser.add_argument("--pair", dest="pair", action="store_true", help=hidden)
    parser.add_argument("--site", dest="site", action=argparse.BooleanOptionalAction, default=None, help=hidden)
    parser.add_argument("-z", "--zscale", dest="zscale", action="store_true", help=hidden)
    parser.add_argument("-n", dest="normalize", action="store_true", help=hidden)
    parser.add_argument("--norm-eps", dest="norm_eps", action="store_true", help=hidden)
    parser.add_argument("-i", "--ilr", dest="ilr", action="store_true", help=hidden)
    parser.add_argument("--exp-minus", dest="exp_minus", action="store_true", help=hidden)
    parser.add_argument("--all-null", dest="all_null", action="store_true", help=hidden)
    parser.add_argument("--shuffle-null", dest="shuffle_null", action=argparse.BooleanOptionalAction, default=None, help=hidden)

    parser.add_argument(
        "--agg",
        dest="agg",
        type=int_or_abbrev,
        default=None,
        help="Pool flagged (Alt-state) windows into buckets of this many "
             "consecutive windows and draw the counts as a histogram panel "
             "under the states plot in states.png (requires --plot states; "
             "omitted = no histogram; unrelated to -s/--step-size)."
    )

    hmm_group = parser.add_argument_group("HMM parameters")
    hmm_group.add_argument(
        "--np",
        dest="null_emission_parameterization",
        type=str.lower,
        default="free",
        choices=["free", "repulsion", "null-alt-zero", "null-alt-equal", "null-alt-equal-num", "null-alt-num", "bl-anchor"],
        help="""Parameterization of the null (background) state's emission distribution
                    (default: free): free (unconstrained MLE), repulsion (pushed away
                    from the alt state's currently fitted distribution),
                    null-alt-zero (free, but the alternative topologies' (ABBA, BABA)
                    means fixed at 0), null-alt-equal (ABBA and BABA share one mean,
                    one variance and one covariance with AABB; closed-form M-step), null-alt-equal-num (null-alt-equal
                    fit by LM over the 2 mean + 4 covariance parameters), null-alt-num (null-alt-equal fit by
                    scipy SLSQP over the full mean + Cholesky factor, ties as equality constraints and
                    null AABB mean >= null ABBA/BABA mean as an inequality),
                    or bl-anchor (like null-alt-zero, but fixed at exp(-t)/3, t = the
                    clade's branch length in coalescent units; admixture uses the
                    first node in the simulation name).""",
    )
    hmm_group.add_argument(
        "--ap",
        dest="alt_emission_parameterization",
        type=str.lower,
        default="free",
        choices=["free", "repulsion"],
        help="""Parameterization of the alt (anomalous) state's emission distribution
                    (default: free): free (unconstrained MLE) or repulsion (pushed
                    away from the null state's currently fitted distribution).""",
    ) 
    hmm_group.add_argument(
        "--lam",
        dest="emission_lambda",
        type=float,
        default=1.0,
        help="Emission penalty regularizer parameter lambda (default: 1.0)",
    )
    hmm_group.add_argument(
        "--null-majority",
        dest="null_majority",
        action=argparse.BooleanOptionalAction,
        help="Evaluate with the Viterbi-majority state as Null instead of state 0 "
             "(default: on for free/repulsion --np, off for anchored --np).",
    )
    hmm_group.add_argument(
        "--floor-fix",
        dest="floor_fix",
        action=argparse.BooleanOptionalAction,
        help="Gaussian M-step covariance floor 1e-7 instead of 1e-5 (default: on).",
    )
    hmm_group.add_argument(
        "--eig-floor",
        dest="eig_floor",
        action=argparse.BooleanOptionalAction,
        help="Repulsion only: floor the repulsion M-step's covariance eigenvalues at 1e-3 x the mean "
             "per-topology emission variance instead of an absolute 1e-2 (default: on).",
    )
    hmm_group.add_argument(
        "--ehd",
        dest="ehd",
        action="store_true",
        help="Repulsion only: penalize the histogram Bhattacharyya coefficient (1 - eHD; Gaussian cell masses "
             "on eHD's quantile grid, 3-point Gauss-Legendre per cell) instead of the closed-form Gaussian BC.",
    )
    hmm_group.add_argument(
        "--mle-eps",
        dest="mle_eps",
        type=float,
        help="Repulsion: the eps in the repulsion/joint M-step's Sigma = L L^T + eps*I (default: 1e-7). "
             "With --kde (any --np/--ap): also the eps*I added to the KDE's kernel and state covariances.",
    )
    hmm_group.add_argument(
        "--entropy-scale",
        dest="entropy_scale",
        action="store_true",
        help="Repulsion only: penalty weight n*log(1/((2pi)^(d/2) sqrt|Sigma_target|)) (n = the state's "
             "posterior occupancy, Sigma_target = other state's Sigma at M-step start) instead of n.",
    )
    hmm_group.add_argument(
        "--total-scale",
        dest="total_scale",
        action="store_true",
        help="Repulsion only: penalty weight uses the total occupancy of both states (N = windows) instead of the "
             "state's own n; multiplies with --entropy-scale. --joint already uses N.",
    )
    hmm_group.add_argument(
        "--own-init",
        dest="own_init",
        action=argparse.BooleanOptionalAction,
        help="Repulsion only: start the repulsion M-step at the state's own weighted covariance (its old Sigma if "
             "that is below the eigenvalue floor) instead of the other state's Sigma. --joint always starts this way (default: on).",
    )
    hmm_group.add_argument(
        "--current-params",
        dest="current_params",
        action=argparse.BooleanOptionalAction,
        help="Repulsion only: the BC target is the other state's closed-form MLE from the current E-step stats "
             "(its old params if below the eigenvalue floor), fixed for the whole M-step, instead of its previous "
             "params. With --joint: mean of BC(state, other's MLE) over both states instead of BC(state 0, state 1) (default: on).",
    )
    hmm_group.add_argument(
        "--bd-ll",
        dest="bd_ll",
        action=argparse.BooleanOptionalAction,
        help="Repulsion only: add lam*n*D_B (Bhattacharyya distance) to the M-step log-likelihood instead of "
             "subtracting lam*n*BC; with --entropy-scale the penalty is lam*n*(S - D_B). Overrides --hd-ll (default: off).",
    )
    hmm_group.add_argument(
        "--hd-ll",
        dest="hd_ll",
        action=argparse.BooleanOptionalAction,
        help="Repulsion only: add lam*n*H (Hellinger distance sqrt(1 - BC)) to the M-step log-likelihood instead of "
             "subtracting lam*n*BC; with --entropy-scale the penalty is lam*n*(S - H) (default: off).",
    )
    hmm_group.add_argument(
        "--joint",
        dest="joint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Repulsion only: update both states in one M-step, maximizing ll0 + ll1 - lam*N*BC(0,1) (N = n0 + n1; "
             "with --entropy-scale, N*log(1/((2pi)^(d/2) sqrt|Sigma_pooled|))). Repels both states, even if only one "
             "is set to repulsion (default: on with --pareto, else off).",
    )
    hmm_group.add_argument(
        "--lm-best",
        dest="lm_best",
        action="store_true",
        help="LM fits only (repulsion with --repulsion-optimizer lm, --np null-alt-equal-num): return the iterate with "
             "the best objective instead of the last one, and don't move on a step that fails every damping retry.",
    )
    hmm_group.add_argument(
        "--no-jitter",
        dest="no_jitter",
        action="store_true",
        help="Gaussian only: evaluate emission densities (E-step, Viterbi) with the fitted covariance, "
             "without adding 1e-6*I on top of it.",
    )
    hmm_group.add_argument(
        "--jitter",
        dest="jitter",
        type=float,
        default=1e-6,
        help="Gaussian only: the c in the +c*I added to every covariance when evaluating emission densities (E-step, Viterbi).",
    )
    hmm_group.add_argument(
        "--jitter-objective",
        dest="jitter_objective",
        action="store_true",
        help="Gaussian only: M-step maximizes the same jittered density the E-step scores (Sigma+c*I). Closed-form "
             "states: Sigma = eig-clip(S - c*I, floor); repulsion/joint: log-lik and BC use Sigma+c*I.",
    )
    hmm_group.add_argument(
        "--kde",
        dest="kde",
        action=utils.KdeAction,
        nargs="?",
        const="post",
        default=None,
        type=kde_option,
        help="Gaussian only: after the Gaussian EM, switch to KDE emissions (Silverman bandwidth, full-covariance kernel), "
             "each state's KDE weighting every window by its posterior. post (default): continue EM with KDE emissions; "
             "hmm: no further EM -- the KDE from the Gaussian fit's posterior is the decoding HMM's emissions; "
             "first: Gaussian EM for the first outer iteration, KDE EM for the rest; "
             "likelihood: Gaussian EM until the M-step log-likelihood changes by less than --kde-tol between EM steps, KDE EM for "
             "the remaining steps (never reached: same as post); "
             "a number X: hmm with the bandwidth scaled by X (kernel std; 0.5 = half the Silverman bandwidth).",
    )
    hmm_group.add_argument(
        "--kde-loo",
        dest="kde_loo",
        action=utils.KdeAction,
        nargs="?",
        const="post",
        default=None,
        type=kde_option,
        help="Used instead of --kde, same modes and options (-Lk/-lk/-h/--kde-tol): leave-one-out KDE -- each window's density under "
             "each state is evaluated without that window's own kernel (EM and decoding), rescaled by 1/(1 - its weight) and floored at "
             "1/(n * data bounding-box volume). Bandwidth unchanged. If both are given, the last one wins.",
    )
    hmm_group.add_argument(
        "-Lk",
        "--kde-iter",
        dest="kde_iter",
        type=int,
        default=None,
        metavar="K",
        help="With bare --kde: Gaussian EM for outer iterations 1..K (5, 10, 15, ... steps), KDE EM for the rest of -l, no extra KDE steps after "
             "(K=0: KDE EM from the start, see -lk; K=1 is --kde first; switching at step -l decodes with the KDE but runs no KDE EM). Ignored without --kde.",
    )
    hmm_group.add_argument(
        "-lk",
        "--kde-inner",
        dest="kde_inner",
        type=int,
        default=0,
        metavar="N",
        help="With -Lk K: switch at inner step N of outer iteration K+1, i.e. N-1 more Gaussian EM steps, then the "
             "N-th E-step's posterior weights the KDEs. 0 (default): K=0 gives every window weight 1/n in both states; "
             "K>=1 uses the posterior after outer iteration K (same as N=1).",
    )
    hmm_group.add_argument(
        "--kde-tol",
        dest="kde_tol",
        type=kde_tol_option,
        default=1e-3,
        metavar="TOL",
        help="With --kde likelihood: switch once the M-step expected complete-data log-likelihood changes by less than TOL (absolute, in nats, summed over windows) between consecutive EM steps "
             "(default: 0.001). Ignored otherwise.",
    )
    hmm_group.add_argument(
        "--kde-h",
        dest="kde_h",
        type=kde_h_option,
        default=None,
        metavar="H",
        help="KDE bandwidth, replacing Silverman's: kernel covariance = H^2 * the state's weighted covariance, same H for "
             "both states. Written '-h H' when --kde is given (-h is help otherwise). Ignored without --kde.",
    )
    hmm_group.add_argument(
        "--no-floor",
        dest="no_floor",
        action="store_true",
        help="Don't add the covariance floor to the Gaussian M-step result (closed form, null-alt-num).",
    )
    hmm_group.add_argument(
        "--double-variance-init",
        dest="double_variance_init",
        action="store_true",
        help="Seed the alt state's initial variance at 2x the null state's (default: same variance as null).",
    )
    hmm_group.add_argument(
        "--repulsion-optimizer",
        dest="repulsion_optimizer",
        type=str.lower,
        default="lm",
        choices=["lm", "gd"],
        help="""Optimizer the REPULSION emission parameterization's joint MAP fit
                    uses (default: lm): lm (Levenberg-Marquardt/damped Newton, see
                    --mu) or gd (plain fixed-step gradient descent).""",
    )
    hmm_group.add_argument(
        "--annealing",
        dest="annealing",
        action="store_true",
        help="""Anneal the REPULSION emission parameterization's penalty lambda across
                    outer EM iterations, "budget mode": the schedule
                    penalty_lambda * (1 + 2*exp(-t/tau)) starts elevated and decays as t
                    grows (t = inner EM steps completed so far, not the outer iteration
                    index -- inner steps per outer iteration grow as an arithmetic
                    sequence, so this tracks actual training progress; tau is a third of
                    the run's total inner steps), then the whole schedule is rescaled so
                    its time-weighted average across the run equals exactly the base
                    --lam value -- --lam is a budget spent unevenly (more early, less
                    late), not a floor the schedule decays toward (default: off, fixed
                    --lam throughout).""",
    )
    hmm_group.add_argument(
        "--mu",
        dest="lm_damping",
        type=float,
        default=1.0,
        help="""Initial damping for the --repulsion-optimizer lm path's joint MAP
                    optimizer (default: 1.0; ignored under gd). Per-step damping
                    still adapts (relaxes toward 0 on accepted steps, grows on
                    rejected ones) starting from this value -- 0 starts at an
                    undamped Newton step, not gradient descent.""",
    )
    hmm_group.add_argument(
        "--output-base",
        dest="output_base",
        default=None,
        help="Override the '<model-design>/w<W>_s<S>' output-path prefix with an "
             "arbitrary relative path (e.g. 'gaussian/repulsion/w50k_s1k'), for "
             "writing into a relocated/variant-specific output tree instead of "
             "the default one",
    )
    hmm_group.add_argument(
        "--locus-pattern",
        dest="locus_pattern",
        default=None,
        help="Explicit ground-truth locus pattern (e.g. '37-62' or 'n1a1n5...') "
             "to evaluate against, for when the score file's path/filename doesn't "
             "encode one (e.g. caster.py's flat standalone output). Falls back to "
             "parsing one out of the score file's path/filename when not given; if "
             "neither succeeds, evaluation metrics and ground-truth plots are "
             "skipped instead of erroring.",
    )
    hmm_group.add_argument(
        "--bench",
        dest="bench",
        action="store_true",
        default=False,
        help="Set by benchmark's run_all() for its own subprocess invocations -- "
             "not meant to be passed by hand. When set, report.tsv is written as a "
             "flat '<output-base>/<pattern>.tsv' file instead of the default "
             "'<pattern>/report.tsv', and the output root is the shared canonical "
             "tree (default: off, writes report.tsv + plots to <repo_root>/store/out/msa/"
             "<category>/<subcategory>/<node_name>/<pattern>/w<W>_s<S>[/variant]/<dist_type>"
             "[/rho..._beta.../var2x/repulsion/annealing/lam...]/ instead of the "
             "shared tree, for standalone use).",
    )
    hmm_group.add_argument(
        "-t",
        "--silhouette-threshold",
        dest="silhouette_threshold",
        type=float,
        default=0.5,
        help="Silhouette score threshold to determine optimal GMM mixture counts (default: 0.5)",
    )
    hmm_group.add_argument(
        "-k",
        "--n-clusters",
        dest="n_clusters",
        type=int,
        default=2,
        help="""Total number of mixture components (null + alt combined) to use
                    for GMM initialization -- skips the automatic silhouette-based
                    search over k=2..10 candidate values and uses this value
                    directly as k* (default: 2, i.e. one component per state).""",
    )
    hmm_group.add_argument(
        "-p",
        "--best-paths",
        dest="best_paths",
        type=int,
        default=1,
        help="Number of best Viterbi paths to calculate and plot (default: 1)",
    )
    hmm_group.add_argument(
        "--rho",
        dest="rho",
        type=float,
        nargs="+",
        default=None,
        help="""Expected fraction of windows that are null, for the transition
                    matrix's sticky Dirichlet prior -- scaled by the run's window
                    count and combined with --beta into per-row pseudocounts added
                    to the EM M-step's expected transition counts. Default:
                    0.9 if only --beta/--beta-prime is given, or if no prior flag, --no-prior or --pareto is. Multiple
                    space-separated values run one phlag run per value
                    (cartesian product with --beta/--beta-prime and -w/-s).""",
    )
    hmm_group.add_argument(
        "--beta",
        dest="beta",
        type=float,
        nargs="+",
        default=None,
        help="""Expected number of state-to-state transitions each way (e.g.
                    null->alt, alt->null) -- used directly as the off-diagonal
                    pseudocounts of the transition matrix's sticky Dirichlet prior,
                    see --rho (default: 4, also when only --rho is given).
                    Accepts multiple values, see --rho.""",
    )
    hmm_group.add_argument(
        "--no-prior",
        dest="no_prior",
        action="store_true",
        help="No sticky Dirichlet transition prior (overrides the default --rho 0.9 --beta 4).",
    )
    hmm_group.add_argument(
        "--beta-prime",
        dest="beta_prime",
        type=float,
        nargs="+",
        default=None,
        help="""Per-window rate for --beta: sets beta to beta_prime * the run's
                    window count. Ignored if --beta is passed; --rho
                    defaults to 0.9 (default: unset). Accepts multiple
                    values, see --rho.""",
    )
    hmm_group.add_argument(
        "--dirichlet-mean",
        dest="dirichlet_mean",
        action="store_true",
        help="Transition M-step uses the Dirichlet posterior mean instead of its mode "
             "(defined for any --beta >= 0; default: mode).",
    )
    hmm_group.add_argument(
        "--prior-init-probs",
        dest="prior_init_probs",
        action="store_true",
        help="Initial state probs = (rho, 1-rho) when --rho is set (default: start in null, [1, 0]).",
    )
    hmm_group.add_argument(
        "--topologies",
        dest="topologies",
        nargs="+",
        action=utils.TopologiesAction,
        default=None,
        help=utils.TOPOLOGIES_HELP,
    )
    hmm_group.add_argument(
        "--correct-transition",
        dest="correct_transition",
        nargs="?",
        const="auto",
        default=None,
        help="Fix the transition matrix to ground truth (or explicit p0,p1) and freeze it during EM",
    )
    parser.set_defaults(**{**PHLAG_SEGMENT_DEFAULTS, "floor_fix": True, "eig_floor": True, "mle_eps": 1e-7, "own_init": True, "current_params": True}, signal=None)
    return parser


_TARGET_DIRS_CACHE = {}


def parse_arguments(argv=None):
    parser = build_parser()
    argv = rewrite_kde_h(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if isinstance(args.caster_scores, list):
        if len(args.caster_scores) > 1:
            parser.error("parse_arguments takes a single caster_scores; use main() for multiple")
        args.caster_scores = args.caster_scores[0] if args.caster_scores else None
    if args.pair and args.site:
        parser.error("--pair and --site are mutually exclusive")
    if args.no_prior and (args.rho or args.beta or args.beta_prime):
        parser.error("--no-prior excludes --rho/--beta/--beta-prime")
    utils.fill_prior(args, multi=True)
    if args.joint:
        toks = sys.argv[1:] if argv is None else argv
        for flag, dest in (("--np", "null_emission_parameterization"), ("--ap", "alt_emission_parameterization")):
            if not any(t == flag or t.startswith(flag + "=") for t in toks):
                setattr(args, dest, "repulsion")
    if "repulsion" not in (args.null_emission_parameterization, args.alt_emission_parameterization):
        args.eig_floor = False
        args.ehd = False
        if not utils.kde_mode(args) or args.mle_eps == MLE_EPS:
            args.mle_eps = None
        args.entropy_scale = False
        args.total_scale = False
        args.own_init = False
        args.current_params = False
        args.bd_ll = False
        args.hd_ll = False
        args.joint = False
    if args.bd_ll:
        args.hd_ll = False
    if utils.kde_mode(args) and args.model_design == "gmm":
        parser.error("--kde/--kde-loo needs -d gaussian")
    normalize_kde_args(args, parser)
    if args.joint and (args.model_design == "gmm" or args.null_emission_parameterization not in ("free", "repulsion")):
        parser.error("--joint needs -d gaussian and --np free or repulsion")
    if args.joint:
        args.own_init = False
        args.total_scale = False
    if not utils.uses_lm(args.null_emission_parameterization, args.alt_emission_parameterization, args.repulsion_optimizer):
        args.lm_best = False
    if args.ilr and args.zscale:
        parser.error("-i/--ilr and -z/--zscale are mutually exclusive")
    if args.norm_eps and not args.normalize:
        parser.error("--norm-eps requires -n")
    variant_dests = ("pair", "site", "zscale", "ilr", "normalize", "norm_eps", "exp_minus", "signal", "all_null")
    explicit_variant = args.site is not None or args.shuffle_null is not None or any(getattr(args, d) for d in variant_dests)
    if args.site is None:
        args.site = not args.pair
    variant = {d: getattr(args, d) if d == "signal" else bool(getattr(args, d)) for d in variant_dests} if explicit_variant else None
    default_variant = {d: None if d == "signal" else d == "site" for d in variant_dests}
    default_variant["shuffle_null"] = True
    if variant is not None:
        variant["shuffle_null"] = args.shuffle_null
    if variant and variant["ilr"]:
        variant["normalize"] = variant["norm_eps"] = False

    report_arg = args.caster_scores
    if (report_arg is not None and not report_arg.is_absolute()
            and report_arg.name == "report.tsv" and report_arg.exists()):
        # A relative path to an existing report.tsv, not a scores file --
        # its out/ path already encodes the run's config: the sibling
        # scores.tsv sits right above the <dist> segment, and the segments
        # after it are get_phlag_param_segments' own
        # [/rho<X>_beta<Y>][/var2x][/repulsion][/annealing][/lam<X>][/<flag>[=<value>]], so
        # rebuild the invocation from those. This run's own flags still win:
        # recovered tokens go first and this invocation's own tokens (with
        # the report.tsv positional stripped out) go after, relying on
        # argparse's left-to-right store semantics.
        parts = report_arg.parts[:-1]
        dist_idx = next((i for i in range(len(parts) - 1, -1, -1) if parts[i] in ("gaussian", "gmm")), None)
        if dist_idx is None:
            parser.error(f"'{report_arg}' has no gaussian/gmm segment to recover its config from")
        scores_path = pathlib.Path(*parts[:dist_idx]) / "scores.tsv"
        out_idx = next((i for i in range(dist_idx - 1, -1, -1) if parts[i] == "out"), None)
        ws_idx = next((i for i in range(dist_idx - 1, -1, -1)
                       if re.match(r'^[wc]\d+[km]?_s\d+[km]?', parts[i], re.IGNORECASE)), None)
        if out_idx is not None and ws_idx is not None and out_idx + 2 <= ws_idx:
            canonical = pathlib.Path(*parts[:out_idx], "caster", *parts[ws_idx:dist_idx],
                                     *parts[out_idx + 2:ws_idx], "scores.tsv")
            if canonical.exists() or not scores_path.exists():
                scores_path = canonical
        recovered_tokens = [str(scores_path), "-d", parts[dist_idx]]
        actions = {a.dest: a for a in parser._actions if a.option_strings}
        recovered = {"floor_fix": False, "eig_floor": False, "own_init": False, "current_params": False, "bd_ll": False, "hd_ll": False}
        for seg in parts[dist_idx + 1:]:
            parsed = parse_phlag_param_segment(seg)
            if parsed is None:
                parser.error(f"'{report_arg}': unrecognized config segment '{seg}'")
            recovered.update(parsed)
        for dest, value in recovered.items():
            a = actions[dest]
            if isinstance(a, argparse.BooleanOptionalAction):
                recovered_tokens += [a.option_strings[0] if value else a.option_strings[1]]
            else:
                recovered_tokens += [a.option_strings[-1]] if value is True else [a.option_strings[-1], str(value)]
        raw_argv = list(argv) if argv is not None else sys.argv[1:]
        override_tokens = list(raw_argv)
        try:
            override_tokens.remove(str(report_arg))
        except ValueError:
            pass
        print(f"'{report_arg}' is a report.tsv -- rerunning with config from "
              f"its path ({' '.join(recovered_tokens)}) with this run's own "
              f"flags taking precedence.")
        return parse_arguments(recovered_tokens + override_tokens)

    if args.plot is None:
        args.plot = ["dist", "states"] + ([] if args.bench else ["correlations"])
    if args.plot == []:
        # Bare "--plot" (no choices given): plot everything, same as
        # caster.py's own --plot (see phlag/caster.py's main()).
        args.plot = list(utils.PHLAG_PLOT_CHOICES)
    args.plot = [p for p in args.plot if p not in ("none", "pareto")]

    from .utils import get_data_dir, get_repo_root, resolve_input_file, get_most_recent_file
    repo_root = get_repo_root()
    data_dir = get_data_dir()

    def resolve_model_scores(target_name=None, return_all=False):
        # Canonical bases (--bench's shared tree) key scores.tsv under a
        # 'caster' ancestor directory, so candidates there are filtered on
        # that. scores.tsv lives in its own store/caster/w<W>_s<S>/... tree
        # (dist_type-independent, not nested under phlag_base at all -- see
        # caster.py). The flat 'out/' base is caster.py's standalone scratch
        # tree (see caster.py) -- everything under it is ours, no 'caster'
        # ancestor to filter on.
        canonical_bases = list(dict.fromkeys(b.resolve() for b in (
            data_dir / "caster",
            repo_root / "store" / "caster",
        )))
        from .utils import get_out_root
        flat_bases = [get_out_root()]

        # flat_candidates (out/) and canonical_candidates are kept in
        # separate pools rather than merged-then-sorted-by-mtime: out/ is the
        # standalone scratch tree a single interactive `phlag -r` session
        # writes into, while the canonical bases are shared with every
        # concurrently-running --bench sweep, whose scores.tsv files get
        # touched far more often -- a raw mtime merge would almost always
        # pick a canonical file that has nothing to do with what -r's user
        # just ran standalone. out/ wins whenever it has anything at all.
        flat_candidates = []
        canonical_candidates = []
        seen = set()

        def add(pool, sfile):
            if sfile.resolve() not in seen:
                seen.add(sfile.resolve())
                pool.append(sfile)

        def is_score_candidate(sfile):
            return sfile.name not in ("report.tsv", "quartet_counts.tsv") and "pareto" not in sfile.name and not any(
                sfile.name.startswith(p) for p in ["report_", "em_", "states_"]
            )

        for b in canonical_bases:
            if not b.exists():
                continue
            if target_name:
                # Look for target_name subdirectory anywhere under b -- under
                # the canonical caster/ layout that's always somewhere below
                # a caster/ ancestor, not a sibling/child of one, so there's
                # no separate '**/caster'-anchored search needed any more.
                if (b, target_name) not in _TARGET_DIRS_CACHE:
                    _TARGET_DIRS_CACHE[(b, target_name)] = [td for td in b.glob(f"**/{target_name}") if td.is_dir()]
                target_dirs = _TARGET_DIRS_CACHE[(b, target_name)]
                for td in target_dirs:
                    for sfile in td.rglob("scores.tsv"):
                        if "caster" in sfile.parts:
                            add(canonical_candidates, sfile)
                    for sfile in td.rglob("*.tsv"):
                        if "caster" in sfile.parts and is_score_candidate(sfile):
                            add(canonical_candidates, sfile)
            else:
                for sfile in b.rglob("scores.tsv"):
                    if "caster" in sfile.parts:
                        add(canonical_candidates, sfile)

        for b in flat_bases:
            if not b.exists():
                continue
            if target_name:
                for td in b.glob(f"**/{target_name}"):
                    if td.is_dir():
                        for sfile in td.rglob("*.tsv"):
                            if is_score_candidate(sfile):
                                add(flat_candidates, sfile)
            else:
                for sfile in b.rglob("*.tsv"):
                    if is_score_candidate(sfile):
                        add(flat_candidates, sfile)

        # return_all: every candidate (flat pool first, newest-first within
        # each pool), for resolve_sibling_scores below to verify by content
        # (recover_source_fasta) rather than trust the newest mtime blindly.
        all_matches = []
        for candidates in (flat_candidates, canonical_candidates):
            if candidates:
                candidates.sort(key=lambda f: f.stat().st_mtime, reverse=True)
                if return_all:
                    all_matches.extend(candidates)
                else:
                    return candidates[0].resolve()
        return all_matches if return_all else None

    def resolve_sibling_scores(fasta_path, variant=None, null_node=None):
        """
        Given a raw source FASTA (not caster's own scores.tsv/chunk_scores.tsv
        output), locates the scores.tsv caster.py already produced from it --
        so phlag can be pointed at the same FASTA path caster.py itself
        takes, instead of requiring the caller to separately locate caster's
        output first. Derives the same node-name directory caster.py's
        standalone out/ tree and the canonical store/caster/ tree key
        scores.tsv under (get_default_out_dir above resolves the reverse
        direction the same way), searches under it via resolve_model_scores,
        then cross-checks each candidate's own recorded source FASTA
        (recover_source_fasta, the 'file' column's first data row) against
        fasta_path -- multiple patterns/window-step combos can share one
        node directory, so matching the directory alone isn't proof it's
        the same source file. Returns the most recently modified verified
        match (mirrors -r's own convention), or None if caster hasn't been
        run on this FASTA yet.
        """
        from .utils import parse_filename_to_dir_structure, get_short_sim_name, get_simulation_node_name
        from .caster import recover_source_fasta

        parsed = parse_filename_to_dir_structure(fasta_path.stem)
        if null_node:
            node_name = f"{utils.NULL_SIM_CATEGORY}/{null_node}"
        elif parsed:
            node_name = get_short_sim_name(parsed["alt"])
        else:
            node_name = get_simulation_node_name(fasta_path) or fasta_path.stem

        def matches_fasta(sfile):
            try:
                src = recover_source_fasta(sfile)
            except (OSError, UnicodeDecodeError):
                return False
            return src is not None and src.resolve() in fasta_names

        if variant is not None:
            fasta_path, shuffled = utils.shuffle_null_fasta(fasta_path, variant["shuffle_null"])
            variant = {**variant, "shuffle_null": shuffled}
        base_fasta = utils.shuffle_null_fasta(fasta_path, True)[0]
        fasta_names = {fasta_path.resolve()} | ({base_fasta.resolve()} if variant is not None and not variant["shuffle_null"] else set())
        candidates = resolve_model_scores(target_name=node_name, return_all=True)
        return pick_scores(candidates, variant, matches_fasta)

    def pick_scores(candidates, variant, accept):
        from .caster import parse_ws_from_path, variant_of_path

        def is_variant(sfile):
            ws = parse_ws_from_path(sfile)
            return (ws is None or any(ws[3:])
                    or bool({"site", "snr-max", "snr-avg", "signal-max", "signal-avg", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null"} & set(sfile.parts)))

        def ws_config(sfile):
            ws = parse_ws_from_path(sfile)
            return ws[:3] if ws else None

        if variant is not None:
            candidates = [c for c in candidates if variant_of_path(c) == variant]
        elif args.window_size is not None or args.step_size is not None:
            candidates = sorted(candidates, key=lambda c: any((variant_of_path(c) or {"": True}).values()))
        steps = args.step_size if isinstance(args.step_size, list) else [1.0 if args.step_size is None else args.step_size]
        wanted = {(w, s if isinstance(s, int) else max(1, round(s * w))) for w in (args.window_size or [DEFAULT_WINDOW_SIZE]) for s in steps}
        candidates = sorted(candidates, key=lambda c: tuple((parse_ws_from_path(c) or (None,) * 3)[1:3]) not in wanted)
        newest = next((c for c in candidates if accept(c)), None)
        if newest is None:
            return None
        config = ws_config(newest)
        same_config = sorted((c for c in candidates if ws_config(c) == config), key=is_variant)
        return next((c.resolve() for c in same_config if accept(c)), newest.resolve())

    def resolve_spec_scores(spec, variant):
        spec = pathlib.PurePath(spec)
        candidates = [c for c in resolve_model_scores(target_name=str(spec), return_all=True)
                      if c.name == "scores.tsv" and spec.name in c.parts]
        if variant is not None:
            variant = {**variant, "shuffle_null": True if variant["shuffle_null"] is None else variant["shuffle_null"]}
        return pick_scores(candidates, variant, lambda c: True)

    if args.recent or args.caster_scores == pathlib.Path("-r") or args.caster_scores is None:
        recent_file = resolve_model_scores()
        if recent_file is None:
            recent_file = get_most_recent_file(
                default_subdirs=["store/phlag", "phlag"],
                default_exts=[".tsv", ".txt"],
                exclude_prefixes=["report_", "em_", "walkthrough", "implementation_plan"],
                target_dir_name="caster"
            )
        if recent_file is None or not recent_file.exists():
            sys.exit("Error: No score file found in store/phlag or candidate data directories.")
        print(f"[phlag] Using most recent score file: {recent_file}")
        args.caster_scores = recent_file
    else:
        from .utils import resolve_locus_spec
        spec_fasta = resolve_locus_spec(args.caster_scores) if not pathlib.Path(args.caster_scores).exists() else None
        spec_parts = pathlib.PurePath(args.caster_scores).parts
        null_node = spec_parts[1] if spec_fasta is not None and spec_parts[0] == utils.NULL_SIM_CATEGORY else None
        if spec_fasta is not None:
            print(f"[phlag] Resolved locus spec '{args.caster_scores}' -> '{spec_fasta}'")
            args.caster_scores = spec_fasta
        elif not pathlib.Path(args.caster_scores).exists() and len(spec_parts) in (3, 4):
            spec_scores = resolve_spec_scores(args.caster_scores, variant or default_variant)
            if spec_scores is not None:
                print(f"[phlag] Locus spec '{args.caster_scores}' has no FASTA; using stored caster scores: {spec_scores}")
                args.caster_scores = spec_scores
        resolved = resolve_input_file(args.caster_scores, default_subdirs=["scores", "msa", "store/scores", "store/phlag"], default_exts=[".tsv", ".txt"])
        if resolved.exists() and resolved.is_file() and resolved.suffix.lower() in (".fa", ".fasta", ".fna"):
            # A raw source FASTA (what caster.py itself takes) rather than
            # caster's own scores.tsv output -- locate the sibling scores.tsv
            # it already produced (see resolve_sibling_scores) instead of
            # erroring out later at -w/-s substitution (which needs an
            # existing 'w<...>_s<...>' path segment a raw FASTA never has).
            sibling = resolve_sibling_scores(resolved, variant or default_variant, null_node)
            if sibling is None and variant is not None and variant["all_null"]:
                raw = resolve_sibling_scores(resolved, {**variant, "all_null": False}, null_node)
                if raw is not None:
                    from .caster import substitute_variant_in_path, variant_of_path
                    sibling = ensure_all_null_scores(substitute_variant_in_path(raw, {**variant_of_path(raw), "all_null": True}))
            if sibling is None:
                which = f" matching {[d for d, v in (variant or default_variant).items() if v]}"
                sys.exit(f"Error: '{resolved}' is a FASTA file with no caster-produced scores.tsv{which} found for it yet -- run caster.py on it first.")
            print(f"[phlag] '{resolved}' is a FASTA; using caster scores already computed from it: {sibling}")
            args.caster_scores = sibling
        elif resolved.exists() and resolved.is_file():
            args.caster_scores = resolved
            if variant is not None:
                from .caster import substitute_variant_in_path
                if variant["shuffle_null"] is None:
                    variant["shuffle_null"] = utils.SHUFFLE_NULL_SEGMENT in resolved.parts
                swapped = substitute_variant_in_path(resolved, variant)
                if swapped is None:
                    sys.exit(f"Error: caster variant flags need a 'w<...>_s<...>'/'c<...>_s<...>' segment in '{resolved}'.")
                if not swapped.exists() and not (variant["all_null"] and ensure_all_null_scores(swapped)):
                    sys.exit(f"Error: no scores file at '{swapped}' for the given caster variant flags.")
                args.caster_scores = swapped
        else:
            sys.exit(f"Error: Score file not found for '{args.caster_scores}' under model output directories or relative paths.")

    return args


def ensure_all_null_scores(target):
    from .caster import strip_all_null, main as caster_main
    target = pathlib.Path(target)
    if target.exists():
        return target
    raw = strip_all_null(target)
    if not raw.exists():
        return None
    print(f"[phlag] --all-null: dropping anomaly windows via caster from '{raw}'", flush=True)
    caster_main([str(raw), "--all-null", "--plot", "none"])
    return target if target.exists() else None


EM_ARG_DESTS = ("model_design", *(d for d in PHLAG_SEGMENT_DEFAULTS if d != "null_majority"), "rho", "beta", "beta_prime")


def em_args_signature(args):
    sig = {}
    for dest in EM_ARG_DESTS:
        val = getattr(args, dest, None)
        if isinstance(val, list):
            val = val[0] if len(val) == 1 else tuple(val)
        sig[dest] = val
    sig["topologies"] = utils.normalize_topologies(getattr(args, "topologies", None))
    sig["model_design"] = sig["model_design"] or "gaussian"
    kde = sig["kde"] or sig["kde_loo"]
    if sig["beta"] is not None:
        sig["beta_prime"] = None
    if "repulsion" not in (sig["null_emission_parameterization"], sig["alt_emission_parameterization"]):
        if not kde or sig["mle_eps"] == MLE_EPS:
            sig["mle_eps"] = None
        sig["eig_floor"] = sig["ehd"] = sig["entropy_scale"] = sig["total_scale"] = sig["own_init"] = sig["current_params"] = sig["bd_ll"] = sig["hd_ll"] = sig["joint"] = False
    if sig["bd_ll"]:
        sig["hd_ll"] = False
    if sig["joint"]:
        sig["own_init"] = sig["total_scale"] = False
    if not utils.uses_lm(sig["null_emission_parameterization"], sig["alt_emission_parameterization"], sig["repulsion_optimizer"]):
        sig["lm_best"] = False
    if not kde:
        sig["kde_h"] = sig["kde_iter"] = None
        sig["kde_inner"] = 0
    if kde != "likelihood" or sig["kde_tol"] is None:
        sig["kde_tol"] = PHLAG_SEGMENT_DEFAULTS["kde_tol"]
    sig["kde_init"] = "uniform" if sig["kde_iter"] == 0 and not sig["kde_inner"] else None
    sig["kde_bw"] = "silverman-mle-eps" if kde else None
    return sig


REPORT_METADATA_PREFIXES = ("Clade", "Branch length", "Height", "Caster source mtime", "Phlag source mtime")


def fit_path_for(report_path):
    return pathlib.Path(report_path).with_suffix(".fit.pkl")


def fit_matches_args(fit_path, args):
    import pickle
    if not fit_path.exists():
        return False
    with open(fit_path, "rb") as f:
        stored = pickle.load(f).get("em_args") or {}
    if "n_iters" in stored:
        stored = {**stored, "inner_iters": utils.legacy_inner_iters(stored["n_iters"])}
        del stored["n_iters"]
    stored = {**stored, "kde_loo": stored.get("kde_loo") or None}
    want = em_args_signature(args)
    return {**{k: PHLAG_SEGMENT_DEFAULTS.get(k) for k in want if k not in stored}, **stored} == want


def fit_has_trace(fit_path):
    import pickle
    with open(fit_path, "rb") as f:
        fit = pickle.load(f)
    trace = fit.get("em_trace") or {}
    return "m_ll" in trace and ("switch_at" in trace or not any((fit.get("em_args") or {}).get(k) for k in ("kde", "kde_loo")))


def report_line(report, key):
    return next((l for l in report.splitlines() if l.startswith(f"{key}: ")), None)


def report_numbers_close(old_line, new_line):
    if old_line is None or new_line is None:
        return False
    num = r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan"
    old_vals = [float(x) for x in re.findall(num, old_line.split(": ", 1)[1])]
    new_vals = [float(x) for x in re.findall(num, new_line.split(": ", 1)[1])]
    return len(old_vals) == len(new_vals) and np.allclose(old_vals, new_vals, rtol=1e-2, atol=1e-3, equal_nan=True)


def merge_missing_report_lines(old, new):
    old_lines = old.splitlines()
    keys = {l.split(": ", 1)[0] for l in old_lines if ": " in l}
    missing = [
        l for l in new.splitlines()[1:]
        if ": " in l and l.split(": ", 1)[0] not in keys and not l.startswith(REPORT_METADATA_PREFIXES)
    ]
    if "--- Bookkeeping ---" in old_lines:
        idx = old_lines.index("--- Bookkeeping ---")
    else:
        idx = next((i for i, l in enumerate(old_lines) if re.fullmatch(r"[01](,[01])*", l)), len(old_lines))
    merged = "\n".join(old_lines[:idx] + missing + old_lines[idx:]) + ("\n" if old.endswith("\n") else "")
    return merged, missing


def needs_plotter(plots):
    return bool(plots) and bool({"dist", "correlations", "topologies_3d"} & set(plots) or utils.em_iters_counts(plots))


def _run_single(args):
    if not args.bench:
        flags_str = " ".join(f"{k}={v}" for k, v in vars(args).items())
        print(f"[phlag] Effective flags: {flags_str}")

    phlag = Phlag(args)
    if _PARETO_LOCATE is not None:
        _PARETO_LOCATE.append(phlag)
        return None

    reuse_fit = args.correct_transition is None
    own_fit = fit_path_for(phlag.output_file)
    collect = _PARETO_EM_FITS is not None
    if not collect and reuse_fit and args.skip_existing and phlag.output_file.exists() and fit_matches_args(own_fit, args):
        args.plot = [p for p in args.plot if not phlag.output_file.with_name(f"{p}.png").exists()]
        if not args.plot:
            print(f"Found existing report '{phlag.output_file}' with matching fit -- skipping, no plots missing.")
            return phlag.output_file
        if not utils.em_iters_counts(args.plot):
            print(f"Found existing report '{phlag.output_file}' with matching fit -- skipping EM, drawing missing plots {args.plot}.")
            phlag.load_fit(own_fit)
            if needs_plotter(args.plot):
                PhlagPlotter(phlag)
            return phlag.output_file
        print(f"Found existing report '{phlag.output_file}' with matching fit -- rerunning EM for {args.plot}.")

    out_fit = None
    if reuse_fit and not args.bench and not utils.em_iters_counts(args.plot):
        out_fit = fit_path_for(phlag.get_default_out_dir() / "report.tsv")
        if not fit_matches_args(out_fit, args) or not fit_has_trace(out_fit):
            out_fit = None
    store_report = None if args.bench or not reuse_fit or out_fit else phlag.find_store_report()
    if store_report is not None and fit_path_for(store_report).exists() and not fit_has_trace(fit_path_for(store_report)):
        print(f"Benchmarked fit for '{store_report}' has no EM trace -- rerunning EM (store left untouched).")
        store_report = None
    if collect and reuse_fit and _PARETO_EM_REUSE is not None and fit_matches_args(_PARETO_EM_REUSE, args):
        print(f"Found pareto fit '{_PARETO_EM_REUSE}' -- skipping EM.")
        phlag.load_fit(_PARETO_EM_REUSE, decode=False)
    elif _IN_PARETO and reuse_fit and not utils.em_iters_counts(args.plot) and fit_matches_args(own_fit, args):
        print(f"Found pareto fit '{own_fit}' -- skipping EM.")
        phlag.load_fit(own_fit)
    elif out_fit is not None:
        print(f"Found fit '{out_fit}' -- skipping EM.")
        phlag.load_fit(out_fit, decode=not collect)
    elif store_report is not None and fit_path_for(store_report).exists() and not utils.em_iters_counts(args.plot):
        print(f"Found benchmarked fit for '{store_report}' -- skipping EM.")
        phlag.load_fit(fit_path_for(store_report), decode=not collect)
    else:
        if store_report is not None and not collect:
            print(f"Found benchmarked report '{store_report}' without a saved fit -- rerunning EM to backfill it.")
        phlag.run(decode=not collect)
    if collect:
        _PARETO_EM_FITS.append(phlag)
        return None
    phlag.save_output()
    if store_report is not None:
        phlag.update_store_report(store_report)

    if needs_plotter(args.plot):
        PhlagPlotter(phlag)

    return phlag.output_file


TOGGLE_FLAG = "-b"


def accepts_extra_value(act, tok):
    try:
        value = act.type(tok) if act.type else tok
    except (ValueError, TypeError, argparse.ArgumentTypeError):
        return False
    if act.choices is not None:
        return value in act.choices
    if act.type is not None and not isinstance(act.type, type):
        return True
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def take_values(argv, j, act, options):
    vals = []
    while j < len(argv) and argv[j] not in options and argv[j] != TOGGLE_FLAG:
        if act.nargs in (None, "?") and vals and not accepts_extra_value(act, argv[j]):
            break
        vals.append(argv[j])
        j += 1
    return vals, j


PRIOR_DESTS = {"rho", "beta", "beta_prime"}


def is_chain_toggle(parser, act):
    group = next((g for g in parser._action_groups if g.title == "HMM parameters"), None)
    return group is not None and act in group._group_actions and act.dest not in ("output_base", "locus_pattern", "bench")


def split_toggles(raw_argv, parser, chain=False):
    options = parser._option_string_actions
    rest, toggles = [], []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] != TOGGLE_FLAG:
            rest.append(raw_argv[i])
            i += 1
            continue
        i += 1
        start = len(toggles)
        while i < len(raw_argv):
            tok = raw_argv[i]
            opt = tok if tok.startswith("-") else f"--{tok}"
            act = options.get(opt)
            if act is None:
                break
            if act.nargs == 0:
                toggles.append([[opt]])
                i += 1
                continue
            if (len(toggles) > start and not (chain and is_chain_toggle(parser, act))) or tok != opt:
                break
            vals, i = take_values(raw_argv, i + 1, act, options)
            if not vals and act.nargs != "?":
                parser.error(f"{TOGGLE_FLAG} {tok}: missing value")
            if act.nargs in (None, "?") and vals:
                toggles.append([[opt, v] for v in vals])
            else:
                toggles.append([[opt, *vals]])
            while act.dest in PRIOR_DESTS and i < len(raw_argv) and getattr(options.get(raw_argv[i]), "dest", None) in PRIOR_DESTS:
                nxt = raw_argv[i]
                more, i = take_values(raw_argv, i + 1, options[nxt], options)
                for alt in toggles[-1]:
                    alt += [nxt, *more]
            if not chain:
                break
        if len(toggles) == start:
            parser.error(f"{TOGGLE_FLAG} must be followed by the flag(s) to run both with and without")
    return rest, toggles


def split_multi(raw_argv, parser):
    options = parser._option_string_actions
    out, multis = [], []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        out.append(tok)
        i += 1
        act = options.get(tok)
        if act is None or act.nargs is not None or i >= len(raw_argv):
            continue
        vals, i = take_values(raw_argv, i, act, options)
        out.append(vals[0] if vals else raw_argv[i])
        if len(vals) > 1:
            multis.append((len(out) - 1, tok, vals))
    return out, multis


def toggle_out_path(run_argv, on):
    if on and "-o" in run_argv[:-1]:
        o_idx = run_argv.index("-o") + 1
        out = pathlib.Path(run_argv[o_idx])
        run_argv[o_idx] = str(out.parent / "_".join(tok.lstrip("-") for tok in on) / out.name)
    return run_argv


def expand_toggles_and_multi(raw_argv, parser, prog, chain=False, labeled=False):
    import itertools
    rest, toggles = split_toggles(raw_argv, parser, chain)
    runs = []
    if toggles:
        for choice in itertools.product(*[[[]] + alts for alts in toggles]):
            on = [tok for alt in choice for tok in alt]
            print(f"[{prog}] {TOGGLE_FLAG} -- queued {' '.join(on) or 'baseline'}")
            runs.append((" ".join(on) or "baseline", toggle_out_path(list(rest), on) + on))
    else:
        base, multis = split_multi(raw_argv, parser)
        if not multis:
            return None
        for combo in itertools.product(*[vals for _, _, vals in multis]):
            run_argv = list(base)
            on = []
            for (idx, flag, _), v in zip(multis, combo):
                run_argv[idx] = v
                on += [flag, v]
            print(f"[{prog}] multi-value -- queued {' '.join(on)}")
            runs.append((" ".join(on), toggle_out_path(run_argv, on)))
    return runs if labeled else [argv for _, argv in runs]


def pinned_ws_args(scores_path):
    from .caster import parse_ws_from_path
    ws = parse_ws_from_path(pathlib.Path(scores_path))
    return ["-w", str(ws[1]), "-s", str(ws[2])] if ws else []


def _last_args_path():
    return utils.get_out_root().parent / ".phlag_last_args.json"


def _split_positionals(argv):
    try:
        parser = build_parser()
        args = split_add_pareto(split_pareto_flag(split_pareto_jobs(list(argv))[0])[1])[0]
        specs = parser.parse_args(split_toggles(args, parser, chain=True)[0]).caster_scores or []
    except SystemExit:
        return list(argv), []
    spec_paths = {pathlib.Path(s) for s in specs}
    flags = [t for t in argv if t not in ("-r", "--recent") and pathlib.Path(t) not in spec_paths]
    return flags, [t for t in argv if pathlib.Path(t) in spec_paths]


def with_last_args(argv):
    import json
    flags, positionals = _split_positionals(argv)
    path = _last_args_path()
    if any(t in ("-r", "--recent") for t in argv) and path.exists():
        prev = json.loads(path.read_text())
        while "--pareto" in flags and "--pareto" in prev:
            i = j = prev.index("--pareto")
            j += 1 + (j + 1 < len(prev) and prev[j + 1] in PARETO_MODES)
            while j < len(prev) and j < i + 4 and _is_number(prev[j]):
                j += 1
            prev = prev[:i] + prev[j:]
        argv = prev + flags + (positionals or ["-r"])
        print(f"[phlag] -r: reusing last run's flags ({' '.join(prev)})", flush=True)
        flags = prev + flags
    try:
        path.write_text(json.dumps(flags))
    except OSError:
        pass
    return argv


DEFAULT_PRIOR = ["--rho", "0.9", "--beta", "4"]


def default_prior(argv):
    argv = list(argv)
    if {"--rho", "--beta", "--beta-prime", "--no-prior", "--pareto", "-h", "--help"} & set(argv) or strip_pareto_plot(argv)[1]:
        return argv
    i = argv.index(TOGGLE_FLAG) if TOGGLE_FLAG in argv else len(argv)
    return argv[:i] + DEFAULT_PRIOR + argv[i:]


def default_joint(argv):
    argv = list(argv)
    vals = {t: argv[i + 1] for i, t in enumerate(argv[:-1]) if t in ("--np", "--ap", "-d", "--dist-type")}
    if "--pareto" not in argv or {"--joint", "--no-joint", "-h", "--help"} & set(argv) or "gmm" in (vals.get("-d"), vals.get("--dist-type")) \
            or any(vals.get(f, "free") not in ("free", "repulsion") for f in ("--np", "--ap")):
        return argv
    i = min(argv.index(f) for f in (TOGGLE_FLAG, "--add-pareto", "--pareto") if f in argv)
    return argv[:i] + ["--joint"] + argv[i:]


def main(argv=None):
    if argv is None and sys.argv[1:2] == ["--locate-pareto"]:
        loc = sys.argv[2:] if "--pareto" in sys.argv[2:] else sys.argv[2:] + ["--pareto"]
        return main(loc) if locate_pareto_pngs(default_joint(loc)) else None
    if argv is None:
        argv = with_last_args(rewrite_kde_h(sys.argv[1:]))
    argv = default_joint(default_prior(rewrite_kde_h(argv)))
    print(f"[phlag] running phlag: {' '.join(map(str, argv))}", flush=True)
    run(argv)


def _flatten_reports(result):
    if isinstance(result, list):
        return [p for r in result for p in _flatten_reports(r)]
    return [] if result is None else [pathlib.Path(result)]


PARETO_MODES = ("em", "transition", "em-hmm", "hmm", "ext", "ext-avg", "oracle", "knee", "likelihood", "cluster-hd")
PARETO_EXT_MODES = ("pareto-ext", "pareto-ext-avg", "pareto-oracle", "pareto-knee", "pareto-likelihood", "pareto-cluster-hd")
PARETO_SYMBOLS = {"pareto-ext": True, "pareto-ext-avg": "avg", "pareto-oracle": "avg", "pareto-knee": "avg", "pareto-likelihood": "avg", "pareto-cluster-hd": "avg"}
PARETO_PRESET = ["-b", "--rho", "0.9", "0.7", "0.5", "--beta", "2", "4", "--ap", "repulsion",
                 "--lam", "1e-4", "1e-3", "1e-2", "0.1", "1", "10"]
PARETO_EXT_PRESET = ["-b", "--rho", "0.95", "0.9", "0.8", "0.7", "0.6", "0.5", "--beta", "0.1", "0.5", "2", "4", "8",
                     "--ap", "repulsion", "--lam", "1e-4", "1e-3", "1e-2", "0.1", "0.2", "0.4", "0.6", "0.8", "1", "10"]
PARETO_CROSS = {"--rho": "0.9", "--beta": "4", "--lam": "1"}


def add_pareto_preset(argv, preset=PARETO_PRESET):
    return argv + preset


def keep_pareto_preset(label):
    toks = label.split()
    vals = {t: toks[i + 1] for i, t in enumerate(toks[:-1]) if t in PARETO_CROSS}
    if not ("--lam" in vals and "--rho" in vals):
        return True
    return all(vals.get(f) == v for f, v in PARETO_CROSS.items())


def _is_number(token):
    try:
        float(token)
    except ValueError:
        return False
    return True


def strip_pareto_tokens(tokens):
    tokens = split_pareto_anomaly(split_pareto_jobs(list(tokens))[0])[0]
    if "--add-pareto" in tokens:
        tokens = tokens[:tokens.index("--add-pareto")]
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] == "--pareto":
            i += 2 if i + 1 < len(tokens) and not tokens[i + 1].startswith("-") and not tokens[i + 1].endswith(".tsv") else 1
            for _ in range(2):
                i += i < len(tokens) and _is_number(tokens[i])
            continue
        out.append(tokens[i])
        i += 1
    return out


def split_pareto_flag(argv):
    if "--pareto" not in argv:
        return False, argv
    i = argv.index("--pareto")
    if "--pareto" in argv[i + 1:]:
        sys.exit("[phlag] --pareto given more than once")
    mode = argv[i + 1] if i + 1 < len(argv) and argv[i + 1] in PARETO_MODES else None
    j = i + (2 if mode else 1)
    point = []
    while j < len(argv) and len(point) < 2 and _is_number(argv[j]):
        point.append(float(argv[j]))
        j += 1
    if len(point) == 1:
        sys.exit("[phlag] --pareto point needs both x and y")
    return mode or True, argv[:i] + argv[j:]


def pareto_point(argv):
    if "--pareto" not in argv:
        return None
    i = argv.index("--pareto") + 1
    i += i < len(argv) and argv[i] in PARETO_MODES
    vals = argv[i:i + 2]
    return tuple(map(float, vals)) if len(vals) == 2 and all(map(_is_number, vals)) else None


def split_all_null_toggle(argv):
    parser = build_parser()
    if not any(alt == ["--all-null"] for alts in split_toggles(argv, parser, chain=True)[1] for alt in alts):
        return None
    i = next(k for k, t in enumerate(argv) if t in ("--all-null", "all-null") and TOGGLE_FLAG in argv[:k])
    off = argv[:i] + argv[i + 1:]
    if off[i - 1] == TOGGLE_FLAG:
        nxt = off[i] if i < len(off) else ""
        act = parser._option_string_actions.get(nxt if nxt.startswith("-") else f"--{nxt}")
        if act is None or not (act.nargs == 0 or is_chain_toggle(parser, act)):
            del off[i - 1]
    return off, ["--all-null"] + toggle_out_path(list(off), ["--all-null"])


def expand_pareto_flag(argv):
    argv = [t for t in argv if t != "--pareto"]
    if "--plot" in argv:
        argv.insert(argv.index("--plot") + 1, "pareto")
    else:
        argv = argv + ["--plot", "pareto"]
    return add_pareto_preset(argv)


PARETO_METRICS = ("TPR", "FPR", "Precision", "F1", "Accuracy", "ROC-AUC")


def read_pareto_point(report):
    point = {"diverged": False, "em_hd": np.nan, "null_frac": np.nan, "viterbi_hd": np.nan, "viterbi_null_frac": np.nan, "viterbi_ehd": np.nan,
             "viterbi_transitions": np.nan, "viterbi_ll": np.nan, "gt_hd": np.nan, "gt_ehd": np.nan, "gt_null_frac": np.nan, **{m: np.nan for m in PARETO_METRICS}}
    hd_col, gt_col = 6, 7
    text = report.read_text() if isinstance(report, pathlib.Path) else report
    pooled, n_win = None, None
    for line in text.splitlines():
        if line.startswith("--- Bookkeeping"):
            break
        cells = [c.strip() for c in line.split("\t")]
        if line.startswith("em_hd:"):
            point["em_hd"] = float(line.split(":", 1)[1])
        elif cells[0] == "Topology" and "HD" in cells:
            hd_col = cells.index("HD")
            gt_col = cells.index("GTHD") if "GTHD" in cells else None
        elif cells[0] == "Joint":
            if len(cells) > hd_col and cells[hd_col] not in ("", "-"):
                point["em_hd"] = float(cells[hd_col])
            if gt_col is not None and len(cells) > gt_col and cells[gt_col] not in ("", "-"):
                point["gt_hd"] = float(cells[gt_col])
        elif line.startswith("EM diverged to NaN: True"):
            point["diverged"] = True
        elif line.startswith("Viterbi HD:"):
            point["viterbi_hd"] = float(line.split(":", 1)[1])
        elif line.startswith("Viterbi Null fraction:"):
            point["viterbi_null_frac"] = float(line.split(":", 1)[1])
        elif line.startswith("Viterbi eHD:"):
            point["viterbi_ehd"] = float(line.split(":", 1)[1])
        elif line.startswith("Viterbi transitions:"):
            point["viterbi_transitions"] = float(line.split(":", 1)[1])
        elif line.startswith("Path 1 final joint log-likelihood:"):
            point["viterbi_ll"] = float(line.split(":", 1)[1])
        elif line.startswith("Viterbi path transition matrix (pooled):"):
            pooled = [float(v) for v in re.findall(r"[-\w.+]+", line.split(":", 1)[1])]
        elif m := re.search(r"\bn=(\d+) windows", line):
            n_win = int(m.group(1))
        elif line.startswith("Ground truth eHD:"):
            point["gt_ehd"] = float(line.split(":", 1)[1])
        elif m := re.match(r"Anomaly fraction: [^(]*\((\d+)/(\d+) windows\)", line):
            point["gt_null_frac"] = 1 - int(m.group(1)) / int(m.group(2))
        elif m := re.match(r"State occupancy \(posterior, windows\): Null ([\d.eE+-]+), Outlier ([\d.eE+-]+)", line):
            null, alt = float(m.group(1)), float(m.group(2))
            point["null_frac"] = null / (null + alt)
        elif line.startswith("TPR:"):
            for part in line.split(","):
                key, _, val = part.partition(":")
                if key.strip() in PARETO_METRICS:
                    point[key.strip()] = float(val) if val.strip() not in ("", "-", "N/A") else np.nan
    if np.isnan(point["viterbi_transitions"]) and pooled is not None and len(pooled) == 4 and n_win and np.isfinite(point["viterbi_null_frac"]):
        n0 = point["viterbi_null_frac"] * (n_win - 1)
        point["viterbi_transitions"] = float(sum(round(p * c) for p, c in ((pooled[1], n0), (pooled[2], n_win - 1 - n0)) if np.isfinite(p)))
    return point


def pareto_mask(xs, ys):
    pts = np.column_stack([xs, ys])
    ok = np.isfinite(pts).all(axis=1)
    return np.array([ok[i] and not any(ok[j] and (pts[j] >= pts[i]).all() and (pts[j] > pts[i]).any()
                                       for j in range(len(pts))) for i in range(len(pts))])


def spread_labels(wants, gap):
    n = len(wants)
    wants = [min(max(w, (n - 1 - k) * gap), 1 - k * gap) for k, w in enumerate(wants)]
    blocks = []
    for w in wants:
        blocks.append([w, 1])
        while len(blocks) > 1:
            (c1, n1), (c2, n2) = blocks[-2], blocks[-1]
            if (c1 - (n1 - 1) * gap / 2) - (c2 + (n2 - 1) * gap / 2) >= gap:
                break
            blocks[-2:] = [[(c1 * n1 + c2 * n2) / (n1 + n2), n1 + n2]]
    ys = [c + (n - 1) * gap / 2 - k * gap for c, n in blocks for k in range(n)]
    if ys and ys[0] > 1:
        ys = [y - (ys[0] - 1) for y in ys]
    if ys and ys[-1] < 0:
        ys = [y - ys[-1] for y in ys]
    return ys


def strip_pareto_plot(argv):
    if "--plot" not in argv:
        return argv, False
    i = argv.index("--plot")
    j = i + 1
    while j < len(argv) and not argv[j].startswith("-"):
        j += 1
    vals = argv[i + 1:j]
    kept = [v for v in vals if v != "pareto"]
    return argv[:i + 1] + (kept if kept or not vals else ["none"]) + argv[j:], "pareto" in vals


PARETO_TARGET_NULL_FRAC = 0.9


def pareto_score(em_hd, null_frac, rho):
    if null_frac >= 1 - 1e-2:
        return np.nan
    target = PARETO_TARGET_NULL_FRAC if rho is None or not np.isfinite(rho) else rho
    return em_hd + 1 - abs(null_frac - target)


def write_pareto(labels, reports, rhos=None):
    import os
    import pandas as pd

    rhos = rhos or [None] * len(labels)
    df = pd.DataFrame([{"config": lab, **read_pareto_point(rep), "rho": rho, "report": str(rep)}
                       for lab, rep, rho in zip(labels, reports, rhos)])
    df["score"] = [pareto_score(h, n, r) for h, n, r in zip(df["viterbi_ehd"], df["viterbi_null_frac"], df["rho"].astype(float))]
    out_dir = pathlib.Path(os.path.commonpath([str(r.parent) for r in reports]))
    stem = reports[0].stem
    return save_pareto(df, out_dir, "" if stem == "report" else f"{stem}_", pareto_title(reports[0]), cmetric=pareto_color_metric(reports[0]))


def pareto_color_metric(report):
    from .utils import ALL_NULL_SEGMENT
    return "Accuracy" if ALL_NULL_SEGMENT in pathlib.Path(report).parts else "F1"


def pareto_title(report):
    import re
    path = pathlib.Path(report)
    parts = path.parent.parts + (path.stem,)
    from .utils import ALL_NULL_SEGMENT, SHUFFLE_NULL_SEGMENT, SIGNAL_MODES
    anchors = [i for i, p in enumerate(parts) if p in ("out", "reports", "caster")]
    start = anchors[-1] + 1 if anchors else 0
    if parts[start:start + 1] == ("msa",):
        start += 1
    skip = {"site", *SIGNAL_MODES, "ilr", "normalize", "norm-eps", "exp-minus", ALL_NULL_SEGMENT, SHUFFLE_NULL_SEGMENT}
    while start < len(parts) - 1 and (parts[start] in skip or parts[start].startswith("topologies=") or re.fullmatch(r"[cw]\d+[km]?_s\d+[km]?\w*", parts[start])):
        start += 1
    end = next((i for i in range(start, len(parts)) if re.match(r"^\d+-\d+(?:[;_,]\d+-\d+)*$", parts[i])), None)
    if end is None:
        from .utils import get_locus_description
        return get_locus_description(report)
    return "/".join(parts[start:end + (ALL_NULL_SEGMENT not in parts)])


def save_pareto(df, out_dir, prefix, name="", x="viterbi_null_frac", y="viterbi_ehd",
                xlabel="Viterbi null fraction", ylabel="Viterbi eHD", cmetric="F1", symbols=False, plot=True, anomaly=None, cluster_hd=False):
    import pandas as pd
    tree = None
    if cluster_hd:
        df["hd_leaf"], tree = cluster_viterbi_paths(df["report"])
    if cmetric == "Accuracy" and anomaly:
        df["anomaly_F1"] = df["config"].map(anomaly[1]).astype(float)
    div = df["diverged"].fillna(False).astype(bool).to_numpy() if "diverged" in df else np.zeros(len(df), bool)
    df["pareto"] = pareto_mask(*(np.where(div, np.nan, df[c].to_numpy(dtype=float)) for c in (y, x)))
    df = df.sort_values("score", ascending=False, na_position="last", kind="stable").reset_index(drop=True)
    df.to_csv(out_dir / f"{prefix}pareto.tsv", sep="\t", index=False)
    if not plot:
        print(f"[phlag] pareto -- saved {out_dir / f'{prefix}pareto.tsv'}")
        return df
    return draw_pareto_pngs(df, out_dir, prefix, name, x, y, xlabel, ylabel, cmetric, symbols, anomaly, tree)


def draw_pareto_pngs(df, out_dir, prefix, name="", x="viterbi_null_frac", y="viterbi_ehd",
                     xlabel="Viterbi null fraction", ylabel="Viterbi eHD", cmetric="F1", symbols=False, anomaly=None, tree=None):
    import pandas as pd
    div = df["diverged"].fillna(False).astype(bool).to_numpy() if "diverged" in df else np.zeros(len(df), bool)
    gt = df.reindex(columns=["gt_null_frac", "gt_ehd"]).dropna()
    finite = df[[x, y]].notna().all(axis=1).to_numpy()
    caption = (f"{len(df)} configs, {int(div.sum())} hit NaN in EM ({int((div & finite).sum())} "
               "didn't collapse in HMM using last finite params)")
    if cmetric == "Accuracy" and anomaly:
        label = f"F1 on anomaly {anomaly[0]}"
        draw_pareto(df.assign(**{label: df["anomaly_F1"]}), gt, out_dir / f"{prefix}pareto.png", x, y, xlabel, ylabel, name, label, symbols,
                    caption=caption, all_null=True, tree=tree)
    elif cmetric == "Accuracy":
        lam = df.assign(**{"\u03bb": [_config_params(c).get("lam", np.nan) for c in df["config"]]})
        draw_pareto(lam, gt, out_dir / f"{prefix}pareto.png", x, y, xlabel, ylabel, name, cmetric, symbols, color="\u03bb", caption=caption,
                    unused="black", tree=tree)
    else:
        draw_pareto(df, gt, out_dir / f"{prefix}pareto.png", x, y, xlabel, ylabel, name, cmetric, symbols, caption=caption, tree=tree)
    extra = ""
    if div.any():
        flabel = f"F1 on anomaly {anomaly[0]}" if cmetric == "Accuracy" and anomaly else cmetric
        draw_em_nan(df.assign(**{flabel: df["anomaly_F1"]}) if flabel != cmetric else df, out_dir / f"{prefix}em_nan.png", x, y, xlabel, ylabel,
                    name, flabel)
        extra = " (+ em_nan.png)"
    missing = [c for c in ("viterbi_transitions", "viterbi_ll") if c not in df]
    if missing and "report" in df:
        pts = [read_pareto_point(pathlib.Path(rp)) if isinstance(rp, str) and pathlib.Path(rp).is_file() else {} for rp in df["report"]]
        for c in missing:
            df[c] = [pt.get(c, np.nan) for pt in pts]
    for col, label, stem in (("viterbi_transitions", PARETO_TRANS, "transitions"), ("viterbi_ll", PARETO_LL, "viterbi_ll")):
        if col in df and df[col].notna().sum() > 1:
            draw_pareto(df.assign(**{label: df[col]}), gt, out_dir / f"{prefix}{stem}.png", x, y, xlabel, ylabel,
                        name, cmetric, symbols, color=label, caption=caption)
            extra += f" (+ {stem}.png)"
    if len(df.dropna(subset=[x, y])) > PARETO_PARAM_PLOTS_MIN:
        for key, sym in (("rho", "\u03c1"), ("beta", "\u03b2"), ("lam", "\u03bb")):
            vals = df.assign(v=[_config_params(c).get(key, np.nan) for c in df["config"]]).dropna(subset=[x, y])
            if key in ("beta", "lam"):
                vals["v"] = np.log(vals["v"])
            pts = vals.groupby([x, y], as_index=False).agg(v=("v", "mean"), pareto=("pareto", "max"), config=("config", "first"),
                                                            n=("config", "size"), unused=("v", lambda v: v.isna().mean()))
            pts[sym] = np.exp(pts["v"]) if key in ("beta", "lam") else pts["v"]
            pts["diverged"] = False
            hid = df[df["diverged"].fillna(False).astype(bool) & df[[x, y]].isna().any(axis=1)] if "diverged" in df else df.iloc[:0]
            if len(hid):
                pts = pd.concat([pts, hid[["config"]].assign(**{x: np.nan, y: np.nan, "pareto": False, "n": 1, "diverged": True, sym: np.nan})],
                                ignore_index=True)
            draw_pareto(pts, gt, out_dir / f"{prefix}{key}.png", x, y, xlabel, ylabel, name, cmetric, "none", color=sym, caption=caption)
        extra += " (+ rho/beta/lam.png)"
        f1 = ("anomaly_F1", f"F1 on anomaly {anomaly[0]}") if cmetric == "Accuracy" and anomaly else \
            (None, None) if cmetric == "Accuracy" else ("F1", "F1")
        if draw_pareto_heatmaps(df, out_dir / f"{prefix}heatmap.png", name, *f1):
            extra += " (+ heatmap.png)"

    if cmetric == "Accuracy" and len(df):
        row = df[df["chosen"]].iloc[0] if "chosen" in df and df["chosen"].any() else df.iloc[0]
        print(f"[phlag] pareto -- Accuracy {row['Accuracy']:.3f} ({pareto_display_label(row['config'])})")
    print(f"[phlag] pareto -- saved {out_dir / f'{prefix}pareto.png'}{extra}")
    return df


def pareto_display_label(config):
    return " ".join(config.replace("--ap repulsion", "").split()) or config


PARETO_RED = "#d00000"
PARETO_TRANS = "Viterbi transitions"
PARETO_LL = "Viterbi log-likelihood"
PARETO_LOG_COLORS = ("\u03b2", "\u03bb")
PARETO_FLAG_SYMBOLS = {"--rho": "\u03c1", "--beta": "\u03b2", "--lam": "\u03bb"}


def pareto_symbol_label(config):
    toks, out, i = pareto_display_label(config).split(), [], 0
    while i < len(toks):
        if toks[i] in PARETO_FLAG_SYMBOLS and i + 1 < len(toks):
            out.append(f"{PARETO_FLAG_SYMBOLS[toks[i]]}={toks[i + 1]}")
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def pareto_nan_color(frac):
    import matplotlib.colors as mc
    light, full = (np.array(mc.to_rgb(c)) for c in ("#f7b4b4", PARETO_RED))
    return tuple(light + (full - light) * frac) if frac > 0 else "#52514e"


def _config_params(config):
    toks = config.split()
    return {k: float(toks[i + 1]) for i, t in enumerate(toks[:-1])
            for k, f in (("rho", "--rho"), ("beta", "--beta"), ("lam", "--lam")) if t == f}


def pareto_default_tag(config):
    pr = _config_params(config)
    dflt = {k.lstrip("-"): float(v) for k, v in PARETO_CROSS.items()}
    if any(not np.isclose(v, dflt[k]) for k, v in pr.items()):
        return None
    tex = {"rho": r"\rho", "beta": r"\beta", "lam": r"\lambda"}
    used = [tex[k] for k in ("rho", "beta", "lam") if k in pr]
    if ("rho" in pr) != ("beta" in pr):
        return None
    return f"$D_{{{','.join(used)}}}$" if used else "$D$"


def pareto_default_legend():
    d = {k.lstrip("-"): v for k, v in PARETO_CROSS.items()}
    return f"$D_{{\\mathrm{{params}}}}$: only those params set, \u03c1={d['rho']} \u03b2={d['beta']} \u03bb={d['lam']}; $D$: baseline"


def draw_param_symbols(ax, df, x, y, base=8.0, avg=False, reserved=()):
    to_axes = ax.transData + ax.transAxes.inverted()
    groups = {}
    for c, d, px, py in zip(df["config"], df["diverged"].fillna(False) if "diverged" in df else [False] * len(df), df[x], df[y]):
        if (tag := pareto_default_tag(c)) is not None:
            groups.setdefault((px, py), []).append((tag, base, base * (0.9 + 0.55 * tag.count(",") + (0.55 if "_" in tag else 0)), bool(d)))
    clusters = [{"pos": to_axes.transform(xy), "xy": xy, "members": [{"_toks": sorted(ts, key=lambda t: len(t[0]))}]}
                for xy, ts in groups.items()]
    line, pad = base * 1.6, 6.0
    ext = ax.get_window_extent()
    w_pt, h_pt = ext.width * 72 / ax.figure.dpi, ext.height * 72 / ax.figure.dpi
    pts = np.array([to_axes.transform((px, py)) for px, py in zip(df[x], df[y])]) * [w_pt, h_pt]
    placed = [(b[0][0] * w_pt, b[0][1] * h_pt, b[1][0] * w_pt, b[1][1] * h_pt) for b in reserved]
    def cost(box):
        x0, y0, x1, y1 = box
        out = max(0, -x0) + max(0, -y0) + max(0, y1 - h_pt)
        boxes = sum(max(0, min(x1, b[2]) - max(x0, b[0])) * max(0, min(y1, b[3]) - max(y0, b[1])) for b in placed)
        hits = np.sum((pts[:, 0] > x0 - 7) & (pts[:, 0] < x1 + 7) & (pts[:, 1] > y0 - 7) & (pts[:, 1] < y1 + 7))
        return 10 * out + 5 * boxes / line + 20 * hits
    for c in clusters:
        toks = c["members"][0]["_toks"]
        gw, gh = sum(t[2] for t in toks), line
        ax_pt = c["pos"] * [w_pt, h_pt]
        origins = [(pad, -gh / 2), (-pad - gw, -gh / 2), (-gw / 2, pad), (-gw / 2, -pad - gh)]
        origins += [(ox + sx, oy + sy) for sy in (gh / 2 + pad, -gh / 2 - pad, gh + 2 * pad) for sx in (0, gw / 2, -gw / 2)
                    for ox, oy in origins[:2]]
        ox, oy = min(origins, key=lambda o: cost((ax_pt[0] + o[0], ax_pt[1] + o[1], ax_pt[0] + o[0] + gw, ax_pt[1] + o[1] + gh))
                     + 0.05 * np.hypot(o[0] + gw / 2, o[1] + gh / 2))
        placed.append((ax_pt[0] + ox, ax_pt[1] + oy, ax_pt[0] + ox + gw, ax_pt[1] + oy + gh))
        dx, dy = ox, oy + gh / 2
        ax.annotate("", c["xy"], xytext=(min(max(0, ox), ox + gw), min(max(0, oy), oy + gh)), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="#52514e", linewidth=0.8, linestyle=(0, (2, 1.5)), shrinkA=1, shrinkB=5), zorder=5)
        for sym, fs, w, div in toks:
            ax.annotate(sym, c["xy"], xytext=(dx, dy), textcoords="offset points", va="center", ha="left",
                        fontsize=fs, color=PARETO_RED if div else "#0b0b0b", zorder=5)
            dx += w


PARETO_PARAM_PLOTS_MIN = 20


def pareto_diameter(n, n_max):
    return 9.5 + 6.0 * (n - 1) / (n_max - 1) if n_max > 1 else 9.5


def draw_pareto_heatmaps(df, png_path, name, f1_col, f1_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pr = [_config_params(c) for c in df["config"]]
    beta = float(PARETO_CROSS["--beta"])
    d = df.assign(rho=[p.get("rho", np.nan) for p in pr], lam=[p.get("lam", np.nan) for p in pr],
                  beta=[p.get("beta", np.nan) for p in pr])
    d = d[d["beta"].isna() | np.isclose(d["beta"], beta)]
    rhos, lams = sorted(d["rho"].dropna().unique()), sorted(d["lam"].dropna().unique())
    if len(rhos) < 2 or len(lams) < 2:
        return False
    panels = [(f1_col, f1_label, "Blues", False)] if f1_col in d else []
    no_gt = "gt_null_frac" in d and (d["gt_null_frac"] == 1).all() and d["gt_ehd"].isna().all()
    if no_gt:
        d["gt_ehd"] = 0.0
    panels += [(("viterbi_null_frac", "gt_null_frac"), "Viterbi \u2212 GT null fraction", "RdBu_r", True),
               (("viterbi_ehd", "gt_ehd"), "Viterbi \u2212 GT eHD" + (" (GT eHD = 0, all Null)" if no_gt else ""), "RdBu_r", True)]
    rows, cols = [np.nan] + rhos, [np.nan] + lams
    rlab = ["none"] + [f"{v:g}" for v in rhos]
    clab = ["none"] + [f"{v:g}" for v in lams]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels) + 1, 0.42 * len(rows) + 2.2), squeeze=False)
    for ax, (col, title, cmap, div) in zip(axes[0], panels):
        v = d[col[0]] - d[col[1]] if isinstance(col, tuple) else d[col]
        v = v.astype(float).where(d[["viterbi_null_frac", "viterbi_ehd"]].notna().all(axis=1))
        grid = np.full((len(rows), len(cols)), np.nan)
        for i, r in enumerate(rows):
            for j, l in enumerate(cols):
                m = (d["rho"] == r if np.isfinite(r) else d["rho"].isna()) & (d["lam"] == l if np.isfinite(l) else d["lam"].isna())
                if np.isfinite(v[m]).any():
                    grid[i, j] = np.nanmean(v[m])
        fin = grid[np.isfinite(grid)]
        if div:
            lim = max(np.abs(fin).max(), 1e-9) if fin.size else 1
            norm = matplotlib.colors.TwoSlopeNorm(0, -lim, lim)
        else:
            norm = matplotlib.colors.Normalize(*(np.nanmin(fin), np.nanmax(fin)) if fin.size else (0, 1))
        cm = matplotlib.colormaps[cmap].with_extremes(bad="#d9d8d4")
        im = ax.imshow(np.ma.masked_invalid(grid), cmap=cm, norm=norm, aspect="auto", origin="lower")
        ax.set_xticks(range(len(cols)), clab, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(rows)), rlab)
        ax.grid(False)
        ax.set_xlabel("\u03bb")
        ax.set_ylabel("\u03c1")
        ax.set_title(title, fontsize=10)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.outline.set_visible(False)
        cb.set_label(title, fontsize=9)
    sub = f"\u03b2={beta:g}, HMM-collapsed configs excluded"
    fig.suptitle(f"{name} | {sub}" if name else sub, fontsize=10)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return True


def draw_em_nan(df, png_path, x, y, xlabel, ylabel, name, cmetric):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    div = df["diverged"].fillna(False).astype(bool)
    fin = df[[x, y]].notna().all(axis=1)
    pts, crashed = df[div & fin], df[div & ~fin]
    fig, ax = plt.subplots(figsize=(12, 6))
    vals = pts[cmetric].to_numpy(dtype=float)
    hi = min(np.nanmax(vals), 1.0) if np.isfinite(vals).any() else 1.0
    lo = np.nanmin(vals) if np.isfinite(vals).any() else 0.0
    norm = matplotlib.colors.Normalize(max(0.0, min(lo, hi - 0.05)), max(hi, 0.05))
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="#a3a29c")
    order = lambda cs: sorted(cs, key=lambda c: tuple(_config_params(c).get(k, -np.inf) for k in ("rho", "beta", "lam")))
    marks = pts.groupby([x, y], as_index=False).agg(c=(cmetric, "mean"), labels=("config", lambda c: [pareto_symbol_label(v) for v in order(c)]))
    fills = [cmap(norm(v)) if np.isfinite(v) else cmap.get_bad() for v in marks["c"].astype(float)]
    ax.scatter(marks[x], marks[y], s=64, c=fills, edgecolors=fills, linewidths=0, zorder=3)
    for _, row in marks.iterrows():
        labs, dx = row["labels"], 7
        for k in range(0, len(labs), 10):
            col = labs[k:k + 10]
            ax.annotate("\n".join(col), (row[x], row[y]), xytext=(dx, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=6, color="#0b0b0b", zorder=5)
            dx += max(map(len, col)) * 3.6 + 8
    ax.margins(x=0.25, y=0.15)
    cax = ax.inset_axes([0.03, 0.95, 0.3, 0.025])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(np.linspace(norm.vmin, norm.vmax, 3))
    cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    cax.tick_params(labelsize=7)
    cax.set_title(cmetric, fontsize=8, loc="left")
    if len(crashed):
        fmt = lambda c, k: f"{v:g}" if np.isfinite(v := _config_params(c).get(k, np.nan)) else "\u2013"
        rows = [[fmt(c, k) for k in ("rho", "beta", "lam")] for c in order(crashed["config"])]
        h = 0.03 * (len(rows) + 1)
        ax.text(1.02, 1.0, f"EM NaN + HMM collapsed ({len(rows)})", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color="#52514e")
        tab = ax.table(cellText=rows, colLabels=["\u03c1", "\u03b2", "\u03bb"], cellLoc="center", bbox=[1.02, 1 - h, 0.2, h], zorder=6)
        tab.auto_set_font_size(False)
        tab.set_fontsize(7)
        for cell in tab.get_celld().values():
            cell.set_edgecolor("#c3c2b7")
            cell.set_facecolor((1, 1, 1, 0.85))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    title = f"EM hit NaN, HMM didn't collapse ({len(pts)})"
    ax.set_title(f"{name}\n{title}" if name else title, fontsize=10, pad=16)
    ax.grid(color="#e8e7e3", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def draw_pareto(df, gt, png_path, x, y, xlabel, ylabel, name="", cmetric="F1", symbols=False, color=None, caption="", unused="red", all_null=None, tree=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    div_mask = df["diverged"].fillna(False).astype(bool) if "diverged" in df else pd.Series(False, index=df.index)
    line_pt = 11
    n_lines = 0 if symbols else len(df.dropna(subset=[x, y]))
    n_marks = len(df.dropna(subset=[x, y]).drop_duplicates([x, y])) if symbols == "avg" else len(df.dropna(subset=[x, y]))
    if symbols == "avg" and n_marks > PARETO_PARAM_PLOTS_MIN:
        symbols = "plain"
    scale = max(1.0, np.sqrt(n_marks / 49)) if symbols in (True, "avg") else 1.0
    all_null = cmetric == "Accuracy" if all_null is None else all_null
    fig_h = max(4.8 * scale, n_lines * line_pt / 72 + 1.3)
    fig, ax = plt.subplots(figsize=(9 * scale, fig_h))
    fig.subplots_adjust(left=0.12, right=0.85 if symbols else 0.6, top=1 - (1.15 if name else 0.95) / fig_h, bottom=0.6 / fig_h)
    colored = True
    ccol = color or cmetric
    auc = df[ccol].to_numpy(dtype=float)
    log_c = color in PARETO_LOG_COLORS
    ring = "unused" in df
    marks = df.dropna(subset=[x, y]).assign(_n=lambda d: d["n"] if "n" in d else 1,
                                            _u=lambda d: d["unused"] * d["_n"] if ring else 0.0,
                                            _k=div_mask.astype(int),
                                            _c=lambda d: np.log(d[ccol].astype(float)) if log_c else d[ccol]).groupby(
        [x, y], as_index=False).agg(pareto=("pareto", "max"), _c=("_c", "mean"), _n=("_n", "sum"), _u=("_u", "sum"), _k=("_k", "sum"))
    marks["_u"] /= marks["_n"]
    if log_c:
        marks["_c"] = np.exp(marks["_c"])
    if color is not None:
        vals = marks["_c"].to_numpy(dtype=float)
        vals = np.unique(vals[np.isfinite(vals)])
        lo, hi = (vals[0], vals[-1]) if len(vals) else (1.0, 1.0)
        if hi == lo:
            lo, hi = (lo / 2, hi * 2) if log_c else (lo - 0.5, hi + 0.5)
        norm = (matplotlib.colors.LogNorm if log_c else matplotlib.colors.Normalize)(lo, hi)
    else:
        hi = min(np.nanmax(auc), 1.0) if np.isfinite(auc).any() else 1.0
        lo = np.nanmin(auc) if np.isfinite(auc).any() else 0.0
        norm = matplotlib.colors.Normalize(max(0.0, min(lo, hi - 0.05)), max(hi, 0.05))
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad=(PARETO_RED if unused == "red" else "#0b0b0b") if color is not None else "#a3a29c")
    n_max = int(marks["_n"].max()) if len(marks) else 1
    diam = lambda n: pareto_diameter(n, n_max)
    for flag in (False, True):
        sub = marks[marks["pareto"] == flag]
        fills = [cmap(norm(v)) if np.isfinite(v) else cmap.get_bad() for v in sub["_c"].astype(float)] if colored else ["#a3a29c"] * len(sub)
        d = np.array([diam(n) for n in sub["_n"]])
        lws = d / 2 * sub["_u"].to_numpy(dtype=float) if ring else np.zeros(len(sub))
        ax.scatter(sub[x], sub[y], s=(d - lws) ** 2, marker="o", c=fills, edgecolors=[PARETO_RED] * len(sub) if ring else fills,
                   linewidths=lws, zorder=3 + flag)
    k_max = int(marks["_k"].max()) if len(marks) else 0
    nan_lw = lambda k: min(2.5, 0.5 * k)
    nan_marks = marks[marks["_k"] > 0]
    if len(nan_marks):
        lw = np.array([nan_lw(k) for k in nan_marks["_k"]])
        ax.scatter(nan_marks[x], nan_marks[y], s=(np.array([diam(n) for n in nan_marks["_n"]]) + lw) ** 2, marker="o", facecolor="none",
                   edgecolors=PARETO_RED, linewidths=lw, zorder=5)
    above = lambda pt: pt / 72 / (ax.get_window_extent().height / fig.dpi)
    if colored:
        cax = ax.inset_axes([0, 1 + above(18), 0.3, above(5)])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        if color is not None:
            cb.set_ticks(np.geomspace(norm.vmin, norm.vmax, 5) if log_c else np.linspace(norm.vmin, norm.vmax, 3))
            cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, c=color: f"{v:.0f}" if c in (PARETO_TRANS, PARETO_LL) else f"{v:.2g}"))
            cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            cb.set_ticks(np.linspace(norm.vmin, norm.vmax, 3))
            cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        cax.tick_params(labelsize=7)
        cax.set_title(f"mean {color} at point" if color in (PARETO_TRANS, PARETO_LL) else
                      f"{'geometric ' if log_c else ''}mean {color} at point"
                      + (" (red ring: fraction not using it)" if ring else f" ({unused}: not used)") if color is not None else cmetric,
                      fontsize=8, loc="left")
    points = [] if symbols else [(pareto_symbol_label(row["config"]) if div_mask[i] else pareto_display_label(row["config"]), row[x], row[y],
                                  "#0b0b0b" if row["pareto"] else PARETO_RED if div_mask[i] else "#52514e")
                                 for i, row in df.dropna(subset=[x, y]).iterrows()]

    if not gt.empty:
        gx, gy = gt.iloc[0]
        ax.scatter([gx], [gy], s=260, marker="*", facecolor="none", edgecolor="#0b0b0b", linewidth=1.2, zorder=4)
        ax.annotate("Ground truth", (gx, gy), xytext=(0, -11), textcoords="offset points", ha="center", va="top", fontsize=7, color="#0b0b0b", zorder=5)
    ax.margins(x=0.1, y=0.12)
    if all_null:
        lo_x, hi_x = ax.get_xlim()
        ax.set_xlim(right=max(hi_x, 1 + 0.03 * (hi_x - lo_x)))
        ax.axvline(1, color="#0b0b0b", linewidth=1.6, zorder=1)
    sym_df = df.dropna(subset=[x, y])
    from matplotlib.lines import Line2D
    handles = []
    if len(nan_marks):
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=9, markerfacecolor="none", markeredgecolor=PARETO_RED,
                              markeredgewidth=nan_lw(k_max), label="Thickness = configs where EM hit NaN, but last finite params didn't collapse in HMM"))
    if n_max > 1:
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=diam(n_max), markerfacecolor="#a3a29c", markeredgewidth=0,
                              label=f"Size = configs at point (1\u2013{n_max})"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_ax = ax.transAxes.inverted()
    reserved = [to_ax.transform(cax.get_tightbbox(renderer).get_points())] if colored else []
    leg_x = reserved[0][1][0] + 0.04 if reserved else 0
    leg = ax.legend(handles=handles, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(leg_x, 1 + above(20.5)), borderaxespad=0,
                    borderpad=0)
    fig.canvas.draw()
    if handles:
        reserved.append(to_ax.transform(leg.get_window_extent(renderer).get_points()))
    head_top = max([b[1][1] for b in reserved], default=1)
    top, left = 0.98, 0.03
    if symbols in (True, "avg", "plain") and any(pareto_default_tag(c) for c in df["config"]):
        note = ax.text(left, top, pareto_default_legend(), transform=ax.transAxes, ha="left", va="top", fontsize=8)
        fig.canvas.draw()
        reserved.append(to_ax.transform(note.get_window_extent(renderer).get_points()))
    if symbols in (True, "avg", "plain"):
        draw_param_symbols(ax, sym_df, x, y, avg=symbols == "avg", reserved=reserved)
    to_axes = ax.transData + ax.transAxes.inverted()
    gap = line_pt / (ax.get_window_extent().height * 72 / fig.dpi)
    clusters = []
    for label, px, py, color in sorted(points, key=lambda p: -to_axes.transform((p[1], p[2]))[1]):
        pos = to_axes.transform((px, py))
        hit = next((c for c in clusters if np.hypot(*(c["pos"] - pos)) < 0.015), None)
        if hit is None:
            clusters.append({"pos": pos, "xy": (px, py), "labels": [(label, color)]})
        else:
            hit["labels"].append((label, color))
    lines = [(ci, lab, col) for ci, c in enumerate(clusters) for lab, col in c["labels"]]
    ys = spread_labels([clusters[ci]["pos"][1] for ci, _, _ in lines], gap)
    for ci, c in enumerate(clusters):
        cy = [ly for (cj, _, _), ly in zip(lines, ys) if cj == ci]
        mid = (cy[0] + cy[-1]) / 2
        ax.annotate("", c["xy"], xytext=(1.02, mid), textcoords="axes fraction", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#c3c2b7", linewidth=0.8, shrinkA=0, shrinkB=5))
        if len(cy) > 1:
            ax.plot([1.02, 1.02], [cy[-1], cy[0]], transform=ax.transAxes, clip_on=False, color="#c3c2b7", linewidth=0.8)
    for (_, label, color), ly in zip(lines, ys):
        ax.text(1.03, ly, label, transform=ax.transAxes, va="center", ha="left", fontsize=8, color=color,
                fontweight="bold" if color == PARETO_RED else "normal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if name:
        ax.set_title(name, fontsize=10, pad=max(6, (head_top - 1) / above(1) + 6))
    ax.grid(color="#e8e7e3", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if caption:
        ax.text(1, -0.6 / ax.get_window_extent().height * fig.dpi, caption, transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#52514e")
    if tree is not None:
        fill = lambda v: cmap(norm(v)) if np.isfinite(v) else cmap.get_bad()
        draw_hd_tree(fig, ax, df, tree, x, y, ccol, fill)
    fig.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def read_viterbi_path(report):
    if not isinstance(report, str) or not pathlib.Path(report).is_file():
        return None
    lines = pathlib.Path(report).read_text().partition("--- Bookkeeping ---")[2].splitlines()
    return next((l for l in lines if re.fullmatch(r"[01](,[01])*", l)), None)


def cluster_viterbi_paths(reports):
    from scipy.cluster.hierarchy import leaves_list, linkage
    paths = [read_viterbi_path(r) for r in reports]
    distinct = list(dict.fromkeys(p for p in paths if p is not None))
    if not distinct:
        sys.exit("[phlag] --pareto cluster-hd: no config has a saved Viterbi path")
    mat = np.array([np.array(p.split(","), dtype=int) for p in distinct])
    Z = linkage(mat, method="single", metric="hamming") if len(mat) > 1 else np.empty((0, 4))
    Z[:, 2] = np.rint(Z[:, 2] * mat.shape[1])
    order = leaves_list(Z) if len(mat) > 1 else np.array([0])
    rank = {distinct[k]: i + 1 for i, k in enumerate(order)}
    print(f"[phlag] pareto -- {len(distinct)} distinct Viterbi paths over {len(paths)} configs"
          + (f" ({paths.count(None)} without a path left out)" if None in paths else ""))
    return [rank.get(p, 0) for p in paths], (Z, order, mat.shape[1])


def hd_leaf_label(configs):
    if len(configs) == 1:
        return pareto_symbol_label(configs[0])
    out = []
    params = [_config_params(c) for c in configs]
    for key, sym in (("rho", "\u03c1"), ("beta", "\u03b2"), ("lam", "\u03bb")):
        vals = sorted({p[key] for p in params if key in p})
        if vals:
            span = f"{vals[0]:g}" if len(vals) == 1 else f"{vals[0]:g}\u2013{vals[-1]:g}"
            out.append(f"{sym}={span}" + ("/none" if any(key not in p for p in params) else ""))
    return f"{' '.join(out)} (\u00d7{len(configs)})"


def draw_hd_tree(fig, ax, df, tree, x, y, ccol, fill):
    from matplotlib.ticker import FuncFormatter, NullLocator
    Z, order, n_win = tree
    ink = lambda rgba: "#0b0b0b" if np.dot(rgba[:3], [0.299, 0.587, 0.114]) > 0.55 else "white"
    shown = df[df["hd_leaf"] > 0]
    vals = lambda d: d[ccol].astype(float)
    mean_color = lambda d: fill(np.exp(np.log(vals(d)).mean()) if ccol in PARETO_LOG_COLORS else vals(d).mean())
    for (px, py), d in shown.dropna(subset=[x, y]).groupby([x, y]):
        ax.annotate(",".join(map(str, sorted(d["hd_leaf"].unique()))), (px, py), ha="center", va="center", fontsize=5.5,
                    color=ink(mean_color(d)), zorder=6)
    n = len(order)
    fig_w, fig_h = fig.get_size_inches()
    pos = ax.get_position()
    height = max(0.6, 0.17 * n)
    tax = fig.add_axes([pos.x0, pos.y0 - (1.15 + height) / fig_h, pos.width, height / fig_h])
    ys = {int(k): i + 1.0 for i, k in enumerate(order)}
    hs = dict.fromkeys(ys, 0.5)
    parent = {int(c): h for a, b, h, _ in Z for c in (a, b)}
    for i, (a, b, h, _) in enumerate(Z):
        a, b, node = int(a), int(b), n + i
        tax.plot([hs[a], h, h, hs[b]], [ys[a], ys[a], ys[b], ys[b]], color="#52514e", linewidth=0.9, zorder=2)
        ys[node], hs[node] = (ys[a] + ys[b]) / 2, h
        if parent.get(node) != h:
            tax.annotate(f"{h:.0f}", (h, ys[node]), xytext=(-2, 1), textcoords="offset points", ha="right", va="bottom", fontsize=6.5,
                         color="#0b0b0b", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.8))
    for leaf, d in shown.groupby("hd_leaf"):
        c = mean_color(d)
        tax.scatter([0.5], [leaf], s=90, color=[c], linewidths=0, clip_on=False, zorder=5)
        tax.annotate(str(leaf), (0.5, leaf), ha="center", va="center", fontsize=5.5, color=ink(c), annotation_clip=False, zorder=6)
        hidden = d[[x, y]].isna().any(axis=1).all()
        tax.annotate(hd_leaf_label(list(d["config"])) + (" \u2013 no point, eHD undefined" if hidden else ""), (0.5, leaf), xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                     fontsize=7, color="#0b0b0b", annotation_clip=False)
    top = max(Z[:, 2].max(), 1) if len(Z) else 1
    tax.set_xscale("log")
    tax.set_xlim(top * 1.35, 0.5)
    tax.set_ylim(n + 0.7, 0.3)
    tax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if t <= top * 1.35])
    tax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    tax.xaxis.set_minor_locator(NullLocator())
    tax.set_yticks([])
    tax.grid(axis="x", color="#e8e7e3", linewidth=0.8)
    tax.set_axisbelow(True)
    tax.set_xlabel(f"Hamming distance between Viterbi paths (windows differing, of {n_win}; log scale)")
    tax.set_title(f"Single linkage: {n} distinct Viterbi path{'s' if n > 1 else ''} (numbers match points above; \u00d7 = configs sharing the path)",
                  fontsize=8, loc="left")
    for side in ("top", "right", "left"):
        tax.spines[side].set_visible(False)


def _pop_prior_flags(tokens):
    flags = ("--rho", "--beta", "--beta-prime")
    rest, vals, i = [], {}, 0
    while i < len(tokens):
        if tokens[i] in flags:
            j = i + 1
            while j < len(tokens) and (not tokens[j].startswith("-") or _is_number(tokens[j])):
                j += 1
            vals[tokens[i]] = tokens[i + 1:j]
            i = j
        else:
            rest.append(tokens[i])
            i += 1
    return rest, vals


def split_prior_values(label, argv):
    import itertools
    rest, vals = _pop_prior_flags(argv)
    if "--beta" in vals:
        vals.pop("--beta-prime", None)
    if all(len(v) <= 1 for v in vals.values()):
        return [(label, argv)]
    base = [t for t in _pop_prior_flags(label.split())[0] if t != "baseline"]
    out = []
    for combo in itertools.product(*vals.values()):
        pairs = [tok for f, v in zip(vals, combo) for tok in (f, v)]
        out.append((" ".join(pairs + base), rest + pairs))
    return out


_IN_PARETO = False
PHLAG_OUTPUT_GLOBS = ("report*", "*.fit.pkl", "em*.png", "states.png", "likelihood.png", "relerr.png", "dist.png", "viterbi_dist.png", "correlations.png", "topologies_3d.png", "kmeans_kstar_*", "*pareto*", "*_bootstrap*", "*transitions.png", "*viterbi_ll.png", "*rho.png", "*beta.png", "*lam.png", "*heatmap.png", "*em_nan.png", "*knee.tsv", "*knee.png")
_PARETO_EM_FITS = None
_PARETO_EM_REUSE = None
_PARETO_LOCATE = None


@contextlib.contextmanager
def _silenced():
    import contextlib
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        yield


def _quiet_configs(runs, desc, fn):
    import contextlib
    results = []
    bar = tqdm(runs, desc=f"[phlag] {desc}", unit="config", file=sys.stderr, dynamic_ncols=True)
    for lab, run_argv in bar:
        bar.set_postfix_str(lab)
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
            results.append(fn(lab, run_argv))
    bar.close()
    return results


def split_add_pareto(argv):
    if "--add-pareto" not in argv:
        return argv, []
    i = argv.index("--add-pareto")
    if i + 1 == len(argv):
        sys.exit("[phlag] --add-pareto needs flags after it")
    return argv[:i], argv[i + 1:]


def add_pareto_configs(raw_argv, extra, parser):
    import itertools
    base = split_multi(split_toggles(raw_argv, parser, chain=True)[0], parser)[0]
    toks = set(base + extra)
    auto = (["--ap", "repulsion"] if "--lam" in extra and "--ap" not in toks else []) + \
           (["--beta", PARETO_CROSS["--beta"]] if "--rho" in extra and not {"--beta", "--beta-prime"} & toks else [])
    flat, multis = split_multi(extra, parser)
    runs = []
    for combo in itertools.product(*[vals for _, _, vals in multis]):
        cfg = list(flat)
        for (idx, _, _), v in zip(multis, combo):
            cfg[idx] = v
        runs += split_prior_values(" ".join(cfg), base + cfg + auto)
    return runs


def pareto_run_argv(lab, argv):
    if "--joint" not in argv or "--lam" in lab.split():
        return argv
    out, i = [], 0
    while i < len(argv):
        if argv[i] == "--joint":
            i += 1
        elif argv[i] in ("--np", "--ap") and i + 1 < len(argv) and argv[i + 1] == "repulsion":
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def pareto_configs(raw_argv, extra=(), full=False):
    runs = expand_toggles_and_multi(raw_argv, build_parser(), "phlag", chain=True, labeled=True)
    runs = [r for lab, argv in runs or [] for r in split_prior_values(lab, argv)]
    parser = build_parser()
    runs = [(lab, argv) for lab, argv in runs
            if not ("--lam" in lab.split() and parser.parse_known_args(argv)[0].alt_emission_parameterization != "repulsion")
            and not ("repulsion" in lab.split() and "--lam" not in lab.split())
            and ("--rho" in lab.split()) == bool({"--beta", "--beta-prime"} & set(lab.split()))]
    if not full and raw_argv[-len(PARETO_PRESET) + 1:] == PARETO_PRESET[1:]:
        runs = [(lab, argv) for lab, argv in runs if keep_pareto_preset(lab)]
    if extra:
        added = add_pareto_configs(raw_argv, list(extra), parser)
        print(f"[phlag] --add-pareto -- {len(added)} extra configs: {', '.join(lab for lab, _ in added)}")
        runs += added
    runs = [(lab, argv + ["--dirichlet-mean"] if _config_params(lab).get("beta", 1) < 1 and "--dirichlet-mean" not in argv else argv)
            for lab, argv in runs]
    if len(runs) < 2:
        sys.exit("[phlag] pareto needs multiple configs (-b toggles or multi-value flags)")
    return runs


PARETO_TITLES = {"pareto-em": "Pareto-EM", "pareto-transition": "Pareto-transition", "pareto-hmm": "Pareto-HMM",
                 "pareto-ext": "Pareto-ext", "pareto-ext-avg": "Pareto-ext-avg",
                 "pareto-oracle": "Pareto-oracle", "pareto-knee": "Pareto-knee",
                 "pareto-likelihood": "Pareto-likelihood", "pareto-cluster-hd": "Pareto-cluster-hd"}


def pareto_final(ehd, null_frac, score, diverged):
    return ehd - null_frac if np.isfinite(score) and not diverged else np.nan


def pareto_likelihood(ll, diverged):
    ll = np.where(np.asarray(diverged, dtype=bool), np.nan, np.asarray(ll, dtype=float))
    if not np.isfinite(ll).any():
        sys.exit("[phlag] --pareto likelihood: no config has a finite Viterbi log-likelihood")
    best_i = int(np.nanargmax(ll))
    return best_i, f"Viterbi log-likelihood {ll[best_i]:.3f}, "


def oracle_f1(labels, f1, argv, mode, extra, scores):
    if pareto_color_metric(scores) == "Accuracy":
        anomaly = anomaly_pareto_f1(argv, mode, extra, scores)
        if anomaly is None:
            sys.exit("[phlag] --pareto oracle on all-null needs a saved anomaly sweep for F1")
        f1 = [anomaly[1].get(lab, np.nan) for lab in labels]
    f1 = np.asarray(f1, dtype=float)
    if not np.isfinite(f1).any():
        sys.exit("[phlag] --pareto oracle: no config has a finite F1")
    return f1


KNEE_STD = 0.5
KNEE_MAX_K = 10


def secant_distance(x, y):
    pts = np.column_stack([x, y]).astype(float)
    span = np.ptp(pts, axis=0)
    pts = (pts - pts.min(axis=0)) / np.where(span > 0, span, 1.0)
    a, b = pts[np.argmin(pts.sum(axis=1))], pts[np.argmax(pts.sum(axis=1))]
    d = b - a
    norm = np.hypot(*d)
    return pts, (d[1] * (pts[:, 0] - a[0]) - d[0] * (pts[:, 1] - a[1])) / (norm if norm > 0 else 1.0)


def elbow_clusters(pts):
    from threadpoolctl import threadpool_limits
    k_max = min(KNEE_MAX_K, len(np.unique(pts, axis=0)))
    with threadpool_limits(1):
        fits = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(pts) for k in range(1, k_max + 1)]
    if k_max < 3:
        return fits[-1].labels_
    ks, inertia = np.arange(k_max), np.array([f.inertia_ for f in fits])
    drop = inertia[0] - inertia
    return fits[int(np.argmax(drop / drop[-1] - ks / ks[-1]))].labels_


def pareto_knee(labels, null_frac, ehd, scores, diverged):
    import pandas as pd
    x, y = (np.round(np.asarray(v, dtype=float), 3) for v in (null_frac, ehd))
    ok = np.flatnonzero(np.isfinite(x) & np.isfinite(y) & ~np.asarray(diverged, dtype=bool))
    if not len(ok):
        sys.exit("[phlag] --pareto knee: every config hit NaN")
    pts, dist = secant_distance(x[ok], y[ok])
    clusters = elbow_clusters(pts)
    cfg = [_config_params(labels[i]) for i in ok]
    log = lambda v: np.log10(v) if v > 0 else np.nan
    params = np.array([[c.get("rho", np.nan), log(c.get("beta", np.nan)), log(c.get("lam", np.nan))] for c in cfg])
    tol = np.array([KNEE_STD * np.std(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0 for v in params.T])
    at_knee = np.flatnonzero(np.isclose(dist, dist.max()))

    def within(k):
        unused = np.isnan(params)
        near = np.abs(params - params[k]) <= tol + 1e-9
        return (clusters == clusters[k]) & (near | (unused & unused[k])).all(axis=1)

    sc = np.nan_to_num(np.asarray(scores, dtype=float)[ok], nan=-np.inf)
    knee = max(at_knee, key=lambda k: (within(k).sum(), sc[k]))
    cols = pd.DataFrame({"knee_dist": np.nan, "knee_cluster": -1, "knee": False, "knee_solution": False}, index=list(labels))
    for c, v in (("knee_dist", dist), ("knee_cluster", clusters), ("knee", np.arange(len(ok)) == knee), ("knee_solution", within(knee))):
        cols.iloc[ok, cols.columns.get_loc(c)] = v
    return int(ok[knee]), cols, tol


def add_knee(df, cols):
    return df.drop(columns=[c for c in cols if c in df]).join(cols, on="config")


def save_knee(df, out_dir, prefix, name, tol):
    sols = df[df["knee_solution"]].sort_values(["knee", "knee_dist"], ascending=False)
    path = out_dir / f"{prefix}knee.tsv"
    sols.to_csv(path, sep="\t", index=False)
    draw_knee(df, out_dir / f"{prefix}knee.png", name)
    knee = sols.iloc[0]
    n_cluster = int((df["knee_cluster"] == knee["knee_cluster"]).sum())
    print(f"[phlag] pareto -- knee ({knee['viterbi_null_frac']:g}, {knee['viterbi_ehd']:g}): {len(sols)} solutions of {n_cluster} in cluster "
          f"({df.loc[df['knee_cluster'] >= 0, 'knee_cluster'].nunique()} clusters; tolerance rho {tol[0]:.3g}, beta x{10 ** tol[1]:.3g}, lam x{10 ** tol[2]:.3g})")
    for _, r in sols.iterrows():
        print(f"  {'*' if r['knee'] else ' '} {pareto_display_label(r['config'])}  null_frac {r['viterbi_null_frac']:g}, eHD {r['viterbi_ehd']:g}")
    if "F1" in sols and sols["F1"].notna().any():
        print(f"[phlag] pareto -- mean F1 over solutions {sols['F1'].mean():.3f} (knee config {knee['F1']:.3f})")
    print(f"[phlag] pareto -- saved {path} (+ knee.png)")


def draw_knee(df, png_path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y = "viterbi_null_frac", "viterbi_ehd"
    d = df[df["knee_cluster"] >= 0]
    knee = d[d["knee"]].iloc[0]
    pts, _ = secant_distance(d[x], d[y])
    ends = d.iloc[[int(np.argmin(pts.sum(axis=1))), int(np.argmax(pts.sum(axis=1)))]]
    cluster, sols = d[d["knee_cluster"] == knee["knee_cluster"]], d[d["knee_solution"]]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(ends[x], ends[y], color="#52514e", linewidth=1, linestyle="--", label="Extremal secant", zorder=2)
    ax.scatter(d[x], d[y], s=26, color="#c3c2b7", linewidths=0, label=f"Other configs ({len(d) - len(cluster)})", zorder=3)
    ax.scatter(cluster[x], cluster[y], s=32, color="#8bb8ea", linewidths=0, label=f"Knee cluster, outside \u00bd std ({len(cluster) - len(sols)})", zorder=4)
    ax.scatter(sols[x], sols[y], s=40, color="#1c5cab", linewidths=0, label=f"Solutions ({len(sols)})", zorder=5)
    ax.scatter([knee[x]], [knee[y]], s=150, facecolor="none", edgecolor=PARETO_RED, linewidth=1.8,
               label=f"Knee: {pareto_symbol_label(knee['config'])}", zorder=6)
    gt = df.reindex(columns=["gt_null_frac", "gt_ehd"]).dropna()
    if len(gt):
        ax.scatter([gt.iloc[0, 0]], [gt.iloc[0, 1]], s=220, marker="*", facecolor="none", edgecolor="#0b0b0b", linewidth=1.2, label="Ground truth", zorder=6)
    ax.set_xlabel("Viterbi null fraction")
    ax.set_ylabel("Viterbi eHD")
    if name:
        ax.set_title(name, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(color="#e8e7e3", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def pareto_slug(label):
    return "_".join(t.lstrip("-") for t in label.split())


PARETO_VARIANT_FLAGS = (("--ehd", "ehd"), ("--no-eig-floor", "no-eig-floor"),
                        ("--entropy-scale", "entropy-scale"), ("--total-scale", "total-scale"), ("--no-jitter", "no-jitter"), ("--lm-best", "lm-best"),
                        ("--no-own-init", "own-init"), ("--no-current-params", "current-params"), ("--bd-ll", "bd-ll"), ("--hd-ll", "hd-ll"), ("--joint", "joint"))
PARETO_DEFAULT_ON = {"--no-own-init", "--no-current-params"}


def _mle_eps_segment(argv):
    return f"mle-eps={float(argv[argv.index('--mle-eps') + 1]) if '--mle-eps' in argv[:-1] else 1e-7}"


def pareto_variant_segments(argv):
    segs = [seg for flag, seg in PARETO_VARIANT_FLAGS if (flag in argv) != (flag in PARETO_DEFAULT_ON) and not (seg == "own-init" and "--joint" in argv) and not (seg == "hd-ll" and "--bd-ll" in argv)]
    k = sum(s in ("ehd", "no-eig-floor") for s in segs)
    return segs[:k] + [_mle_eps_segment(argv)] + segs[k:]


def pareto_out_path(base, mode, argv):
    return base.parent.joinpath(*pareto_variant_segments(argv), mode, base.name)


def locate_pareto_pngs(argv):
    argv = split_add_pareto(split_pareto_anomaly(split_pareto_jobs(list(argv))[0])[0])[0]
    mode, rest = split_pareto_flag(argv)
    name = "pareto-ext-avg" if mode in (True, False) else f"pareto-{mode}"
    rest = strip_pareto_plot(rest)[0]
    if "-o" in rest[:-1]:
        dirs = [pathlib.Path(rest[rest.index("-o") + 1]).parent]
    else:
        with _as_argv(rest):
            dirs = [p.output_file.parent if mode == "em-hmm" else pareto_out_path(p.output_file, name, rest).parent
                    for p in _pareto_locate(rest)]
    missing = False
    for d in dict.fromkeys(dirs):
        d = d.absolute()
        pngs = sorted(d.glob("*.png"), key=lambda f: (f.name != "pareto.png", "pareto" not in f.name, f.name))
        if not (d / "pareto.png").exists():
            print(f"not found: {d / 'pareto.png'}")
            missing = True
        for f in pngs:
            print(f)
    if missing and mode not in ("em", "transition", "hmm", "em-hmm") and "-o" not in rest[:-1]:
        with _silenced():
            runs = pareto_configs(add_pareto_preset(rest, PARETO_EXT_PRESET), full=True)
            df = store_pareto(runs, "pareto-ext-avg")
        if df is not None:
            print("[phlag] pareto -- drawing it from the saved sweep")
            return True
        print("[phlag] pareto -- no saved sweep covers it; run phlag ... --pareto to sweep")
    return False


def store_variant_ok(path, argv):
    parts = pathlib.Path(path).parts
    return (("ehd" in parts) == ("--ehd" in argv) and ("eig-floor" in parts) == ("--no-eig-floor" not in argv)
            and _mle_eps_segment(argv) in parts
            and ("entropy-scale" in parts) == ("--entropy-scale" in argv)
            and ("total-scale" in parts) == ("--total-scale" in argv)
            and ("no-jitter" in parts) == ("--no-jitter" in argv) and ("lm-best" in parts) == ("--lm-best" in argv)
            and ("own-init" in parts) == ("--no-own-init" not in argv and "--joint" not in argv)
            and ("current-params" in parts) == ("--no-current-params" not in argv)
            and ("bd-ll" in parts) == ("--bd-ll" in argv)
            and ("hd-ll" in parts) == ("--hd-ll" in argv and "--bd-ll" not in argv)
            and ("joint" in parts) == ("--joint" in argv))


def _pareto_locate(argv, raw=False):
    global _PARETO_LOCATE
    _PARETO_LOCATE = []
    try:
        with _silenced():
            run(list(argv) if raw else pareto_run_argv("baseline", list(argv)))
        return _PARETO_LOCATE
    finally:
        _PARETO_LOCATE = None


def _store_sweep_finder(found, argv):
    if "--joint" not in argv:
        return found[0]
    joint = _pareto_locate(argv, raw=True)
    return joint[0] if len(joint) == 1 else found[0]


def store_pareto(runs, mode, o_path=None):
    import pandas as pd
    found = _pareto_locate(runs[0][1])
    if len(found) != 1:
        return None
    labels = {lab for lab, _ in runs}
    def accept(report):
        tsv = pareto_tsv_path(report)
        if not tsv.exists():
            return False
        df = pd.read_csv(tsv, sep="\t")
        return labels <= set(df["config"]) and pareto_tsv_full(df[df["config"].isin(labels)])
    def load(tsv):
        df = pd.read_csv(tsv, sep="\t")
        return df[df["config"].isin(labels)].reset_index(drop=True)
    base = found[0].output_file
    own = o_path or pareto_out_path(base, mode, runs[0][1])
    scores = pathlib.Path(found[0].args.caster_scores)
    if accept(own) and (not scores.exists() or pareto_tsv_path(own).stat().st_mtime >= scores.stat().st_mtime):
        print(f"[phlag] pareto -- using previous sweep {pareto_tsv_path(own)}")
        return load(pareto_tsv_path(own))
    if mode in ("pareto-oracle", "pareto-knee", "pareto-likelihood", "pareto-cluster-hd"):
        argv = runs[0][1]
        if "-o" in argv[:-1]:
            i = argv.index("-o")
            located = _pareto_locate(argv[:i] + argv[i + 2:])
            base = located[0].output_file if len(located) == 1 else None
        sibling = base and pareto_out_path(base, "pareto-ext-avg", argv)
        if sibling and accept(sibling) and (not scores.exists() or pareto_tsv_path(sibling).stat().st_mtime >= scores.stat().st_mtime):
            print(f"[phlag] pareto -- using ext-avg sweep {pareto_tsv_path(sibling)}")
            return load(pareto_tsv_path(sibling))
    with _silenced():
        report = _store_sweep_finder(found, runs[0][1]).find_store_report(accept=lambda r: store_variant_ok(r, runs[0][1]) and accept(r))
    if report is None:
        return None
    tsv = pareto_tsv_path(report)
    print(f"[phlag] pareto -- using benchmarked sweep {tsv}")
    return load(tsv)


def partial_pareto_reuse(runs, mode, o_path=None):
    import pandas as pd
    labels = {lab for lab, _ in runs}
    def fits(tsv):
        if not tsv or not tsv.exists():
            return {}
        df = pd.read_csv(tsv, sep="\t")
        if "report" not in df:
            return {}
        out = {}
        for lab, rep in df[["config", "report"]].fillna("").itertuples(index=False):
            if lab in labels and rep and fit_path_for(pathlib.Path(rep)).exists():
                out[lab] = fit_path_for(pathlib.Path(rep))
        return out
    tsvs = [pareto_tsv_path(o_path)] if o_path else []
    with _silenced():
        found = _pareto_locate(runs[0][1])
    if len(found) == 1:
        base = found[0].output_file
        tsvs += [pareto_tsv_path(pareto_out_path(base, m, runs[0][1])) for m in dict.fromkeys((mode, "pareto-ext-avg"))]
        with _silenced():
            report = _store_sweep_finder(found, runs[0][1]).find_store_report(accept=lambda r: store_variant_ok(r, runs[0][1]) and bool(fits(pareto_tsv_path(r))))
        if report is not None:
            tsvs.append(pareto_tsv_path(report))
    reuse = {}
    for tsv in tsvs:
        for lab, fit in fits(tsv).items():
            reuse.setdefault(lab, fit)
    if reuse:
        print(f"[phlag] pareto -- reusing {len(reuse)}/{len(labels)} saved fits, fitting {len(labels - set(reuse))}")
    return reuse


def _write_pareto_best(best, mode, label, score, point, note=""):
    viterbi_mode = mode == "pareto-hmm" or mode in PARETO_EXT_MODES
    best.output_file.parent.mkdir(parents=True, exist_ok=True)
    bench = getattr(best.args, "bench", False)
    with _silenced():
        best.compute_output(plot_states=not bench)
    best.output_str, _ = merge_missing_report_lines(
        best.output_str, f"\n{PARETO_TITLES[mode]} config: {label} ({note}score {score:.3f}, {'viterbi_ehd' if viterbi_mode else 'em_hd'} {point[0]:.3f}, null_frac {point[1]:.3f})")
    with _silenced():
        best.save_output()
        if needs_plotter(best.args.plot) and not bench:
            PhlagPlotter(best)


def run_pareto_from_store(df, runs, mode, argv, o_path):
    global _PARETO_EM_FITS, _PARETO_EM_REUSE
    scores = df["score"].to_numpy(dtype=float)
    note = ""
    if mode == "pareto-oracle":
        caster = build_parser().parse_known_args(runs[0][1])[0].caster_scores
        f1 = oracle_f1(list(df["config"]), df["F1"], argv, mode, (), caster[0] if isinstance(caster, list) else caster)
        best_i = int(np.nanargmax(f1))
        note = f"oracle F1 {f1[best_i]:.3f}, "
    elif mode == "pareto-knee":
        best_i, knee_cols, tol = pareto_knee(list(df["config"]), df["viterbi_null_frac"], df["viterbi_ehd"], scores, df["diverged"].fillna(False))
        df = add_knee(df, knee_cols)
        note = f"knee distance {df['knee_dist'].iloc[best_i]:.3f}, "
    elif mode == "pareto-likelihood":
        best_i, note = pareto_likelihood(df["viterbi_ll"], df["diverged"].fillna(False))
    else:
        best_i = int(np.nanargmax(scores)) if np.isfinite(scores).any() else 0
    row = df.iloc[best_i]
    lab = row["config"]
    stored = row["report"] if isinstance(row["report"], str) and row["report"] else None
    try:
        _PARETO_EM_FITS, _PARETO_EM_REUSE = [], fit_path_for(stored) if stored else None
        _quiet_configs([(lab, dict(runs)[lab])], mode, lambda _, run_argv: run(pareto_run_argv(lab, run_argv)))
        best = _PARETO_EM_FITS[0]
    finally:
        _PARETO_EM_FITS = _PARETO_EM_REUSE = None
    found = [] if o_path else _pareto_locate(runs[0][1])
    best.output_file = o_path or (pareto_out_path(found[0].output_file, mode, runs[0][1]) if len(found) == 1
                                  else pareto_out_path(best.output_file, mode, runs[0][1]))
    _write_pareto_best(best, mode, lab, scores[best_i], (row["viterbi_ehd"], row["viterbi_null_frac"]), note)
    bench = "--bench" in argv
    df = df.assign(chosen=df["config"] == lab, report=np.where(df["config"] == lab, str(best.output_file), df["report"].fillna("")))
    out = best.output_file
    save_pareto(df, out.parent, "" if out.stem == "report" else f"{out.stem}_", pareto_title(best.args.caster_scores),
                cmetric=pareto_color_metric(best.args.caster_scores), symbols=PARETO_SYMBOLS.get(mode, False), plot=not bench,
                anomaly=None if bench else anomaly_pareto_f1(argv, mode, (), best.args.caster_scores),
                cluster_hd=mode == "pareto-cluster-hd" and not bench)
    if mode == "pareto-knee" and not bench:
        save_knee(df, out.parent, "" if out.stem == "report" else f"{out.stem}_", pareto_title(best.args.caster_scores), tol)
    return [best.output_file]


def run_pareto_bench_from_tsv(df, runs, mode, o_path, reuse):
    argvs = dict(runs)
    def fit(lab, out):
        global _PARETO_EM_FITS, _PARETO_EM_REUSE
        try:
            _PARETO_EM_FITS, _PARETO_EM_REUSE = [], reuse.get(lab)
            _quiet_configs([(lab, argvs[lab])], mode, lambda _, run_argv: run(run_argv))
            p = _PARETO_EM_FITS[0]
        finally:
            _PARETO_EM_FITS = _PARETO_EM_REUSE = None
        p.output_file = out
        return p
    finals = df["final"].to_numpy(dtype=float)
    best_i = int(np.nanargmax(finals)) if np.isfinite(finals).any() else 0
    row = df.iloc[best_i]
    lab = row["config"]
    best_out = o_path if lab == "baseline" else o_path.parent / pareto_slug(lab) / o_path.name
    best = fit(lab, best_out)
    _write_pareto_best(best, mode, lab, row["score"], (row["viterbi_ehd"], row["viterbi_null_frac"]),
                       f"eHD - null_frac {finals[best_i]:.3f}, ")
    if lab != "baseline":
        base = fit("baseline", o_path)
        with _silenced():
            base.compute_output(plot_states=False)
            base.save_output()
    report = np.where(df["config"] == lab, str(best_out), np.where(df["config"] == "baseline", str(o_path), df["report"].fillna("")))
    df = df.assign(chosen=df["config"] == lab, report=report)
    save_pareto(df, o_path.parent, "" if o_path.stem == "report" else f"{o_path.stem}_", pareto_title(best.args.caster_scores),
                cmetric=pareto_color_metric(best.args.caster_scores), symbols=PARETO_SYMBOLS.get(mode, False), plot=False)
    return [best_out]


_PARETO_JOBS = 1
_PARETO_REFIT = False
SINGLE_THREAD_ENV = {"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


_PARETO_ANOMALY = None


def split_pareto_anomaly(argv):
    if "--pareto-anomaly" not in argv[:-1]:
        return argv, None
    i = argv.index("--pareto-anomaly")
    return argv[:i] + argv[i + 2:], argv[i + 1]


def anomaly_pareto_f1(argv, mode, extra, scores):
    from .utils import ALL_NULL_SEGMENT, locus_dir
    if pareto_color_metric(scores) != "Accuracy":
        return None
    own = locus_dir(pathlib.Path(scores).parent).name
    pattern = _PARETO_ANOMALY or own
    regular, i = [], 0
    argv = [t for t in argv if t != "--all-null"]
    while i < len(argv):
        t = argv[i]
        if t == "-o" and i + 1 < len(argv):
            o = pathlib.Path(argv[i + 1])
            if o.parent.name == ALL_NULL_SEGMENT and pattern == own:
                regular += ["-o", str(o.parent.parent / o.name)]
            i += 2
            continue
        parts = pathlib.Path(t).parts
        if "/" in t and (ALL_NULL_SEGMENT in parts or own in parts):
            t = str(pathlib.Path(*[pattern if q == own else q for q in parts if q != ALL_NULL_SEGMENT]))
        regular.append(t)
        i += 1
    full = mode in PARETO_EXT_MODES
    try:
        with _silenced():
            runs = dict(pareto_configs(add_pareto_preset(strip_pareto_plot(regular)[0], PARETO_EXT_PRESET if full else PARETO_PRESET), extra,
                                       full=full))
            df = saved_pareto(pareto_sweep_report(regular, mode, next(iter(runs.values()))), regular, runs)
            if df is None and full and not extra:
                df = store_pareto(list(runs.items()), mode)
    except SystemExit:
        df = None
    if df is None:
        print(f"[phlag] pareto -- no saved {mode} sweep on anomaly {pattern}; all-null pareto colored by lambda")
        return None
    print(f"[phlag] pareto -- all-null pareto colored by F1 on anomaly {pattern}")
    return pattern, dict(zip(df["config"], df["F1"]))


def split_pareto_jobs(argv):
    argv = [a for a in argv if a != "--pareto-refit"]
    if "--pareto-jobs" not in argv[:-1]:
        return argv, None
    i = argv.index("--pareto-jobs")
    return argv[:i] + argv[i + 2:], max(1, int(argv[i + 1]))


class _ParetoResult:
    def __init__(self, d):
        self.__dict__.update(d)

    def pareto_hmm_point(self):
        return self.point

    pareto_em_point = pareto_hmm_point

    def compute_output(self, plot_states=True):
        pass

    def save_output(self):
        import shutil
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        self.output_file.write_text(self.output_str)
        shutil.copyfile(self.fit, fit_path_for(self.output_file))


def _pareto_worker(run_argv, reuse_fit, viterbi_mode, fit_stem, argv0):
    global _PARETO_EM_FITS, _PARETO_EM_REUSE
    sys.argv = argv0
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
        _PARETO_EM_FITS, _PARETO_EM_REUSE = [], reuse_fit
        run(run_argv)
        out = []
        for k, p in enumerate(_PARETO_EM_FITS):
            point = p.pareto_hmm_point() if viterbi_mode else p.pareto_em_point()
            p.compute_output(plot_states=False)
            fit = pathlib.Path(f"{fit_stem}_{k}.fit.pkl")
            p.save_fit(fit)
            out.append({"point": point, "output_str": p.output_str, "output_file": p.output_file, "fit": str(fit),
                        "args": argparse.Namespace(rho=p.args.rho, caster_scores=p.args.caster_scores),
                        "em_diverged_at": p.em_diverged_at})
        _PARETO_EM_FITS = _PARETO_EM_REUSE = None
    return out


def _parallel_configs(runs, desc, reuse, viterbi_mode, jobs, fit_dir):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    saved = {k: os.environ.get(k) for k in SINGLE_THREAD_ENV}
    os.environ.update(SINGLE_THREAD_ENV)
    try:
        with ProcessPoolExecutor(max_workers=min(jobs, len(runs)), mp_context=multiprocessing.get_context("spawn")) as pool:
            futs = [pool.submit(_pareto_worker, pareto_run_argv(lab, run_argv), reuse.get(lab), viterbi_mode, str(pathlib.Path(fit_dir) / str(i)), list(sys.argv))
                    for i, (lab, run_argv) in enumerate(runs)]
            for _ in tqdm(futs, desc=f"[phlag] {desc} x{jobs}", unit="config", file=sys.stderr, dynamic_ncols=True):
                pass
            per_config = [[_ParetoResult(d) for d in f.result()] for f in futs]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return per_config


def run_pareto_em(raw_argv, mode="pareto-em", extra=()):
    global _PARETO_EM_FITS, _PARETO_EM_REUSE
    argv, plot_pareto = strip_pareto_plot(raw_argv)
    bench = "--bench" in argv
    reuse, src_df = {}, None
    if "--pareto-fits" in argv[:-1]:
        i = argv.index("--pareto-fits")
        src = pathlib.Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
        if src.exists():
            import pandas as pd
            src_df = pd.read_csv(src, sep="\t")
            reuse = {c: fit_path_for(r) for c, r in src_df[["config", "report"]].fillna("").itertuples(index=False) if r}
    with _silenced():
        full = mode in PARETO_EXT_MODES
        runs = pareto_configs(add_pareto_preset(argv, PARETO_EXT_PRESET if full else PARETO_PRESET), extra, full=full)
    explicit_o = "-o" in argv[:-1]
    o_path = pathlib.Path(argv[argv.index("-o") + 1]) if explicit_o else None
    if explicit_o:
        for _, run_argv in runs:
            run_argv[run_argv.index("-o") + 1] = str(o_path)
    if (mode in ("pareto-oracle", "pareto-knee", "pareto-likelihood") and src_df is not None
            and ("F1" in src_df or mode == "pareto-likelihood") and pareto_tsv_covers(src_df, {lab for lab, _ in runs})):
        print(f"[phlag] pareto -- {mode.removeprefix('pareto-')} pick from {src}")
        return run_pareto_from_store(src_df[src_df["config"].isin([lab for lab, _ in runs])].reset_index(drop=True), runs, mode, argv, o_path)
    split_baseline = bench and full and explicit_o and mode not in ("pareto-oracle", "pareto-knee", "pareto-likelihood")
    if split_baseline and fit_path_for(o_path).exists():
        reuse.setdefault("baseline", fit_path_for(o_path))
    if split_baseline and src_df is not None and "final" in src_df and {lab for lab, _ in runs} <= set(src_df["config"]):
        print(f"[phlag] pareto -- pick from {src}")
        sub = src_df[src_df["config"].isin([lab for lab, _ in runs])].reset_index(drop=True)
        return run_pareto_bench_from_tsv(sub, runs, mode, o_path, reuse)
    if full and not bench and not extra and not _PARETO_REFIT:
        df = store_pareto(runs, mode, o_path)
        if df is not None:
            return run_pareto_from_store(df, runs, mode, argv, o_path)
    if full and not extra and not _PARETO_REFIT:
        for lab, fit in partial_pareto_reuse(runs, mode, o_path).items():
            reuse.setdefault(lab, fit)
    def fit_config(lab, run_argv):
        global _PARETO_EM_FITS, _PARETO_EM_REUSE
        _PARETO_EM_FITS, _PARETO_EM_REUSE = [], reuse.get(lab)
        run(pareto_run_argv(lab, run_argv))
        return _PARETO_EM_FITS
    viterbi_mode = mode == "pareto-hmm" or mode in PARETO_EXT_MODES
    parallel = _PARETO_JOBS > 1 and mode != "pareto-transition"
    import tempfile
    fit_dir = tempfile.TemporaryDirectory(prefix="phlag_pareto_")
    try:
        per_config = (_parallel_configs(runs, mode, reuse, viterbi_mode, _PARETO_JOBS, fit_dir.name) if parallel
                      else _quiet_configs(runs, mode, fit_config))
    finally:
        _PARETO_EM_FITS = _PARETO_EM_REUSE = None
    if len({len(f) for f in per_config}) != 1:
        sys.exit(f"[phlag] {mode}: configs produced different numbers of fits; can't pair them up")
    if parallel and len(per_config[0]) != 1:
        sys.exit("[phlag] --pareto-jobs needs a single input")
    labels = [lab for lab, _ in runs]
    if o_path is not None:
        for d in {p.output_file.parent for fits in per_config for p in fits}:
            while d != o_path.parent and d.is_dir() and not any(d.iterdir()):
                d.rmdir()
                d = d.parent
    results = []
    for fits in zip(*per_config):
        points = [p.pareto_hmm_point() if viterbi_mode else p.pareto_em_point() for p in fits]
        scores = np.array([pareto_score(h, n, p.args.rho) for (h, n), p in zip(points, fits)], dtype=float)
        finals = np.array([pareto_final(h, n, sc, p.em_diverged_at is not None) for (h, n), sc, p in zip(points, scores, fits)], dtype=float)
        note = ""
        if mode == "pareto-transition":
            em_hd = np.array([h for h, _ in points], dtype=float)
            closeness = np.array([-abs(n - (PARETO_TARGET_NULL_FRAC if p.args.rho is None else p.args.rho))
                                  for (_, n), p in zip(points, fits)], dtype=float)
            closeness[~np.isfinite(scores)] = np.nan
            front = pareto_mask(em_hd, closeness)
            trans = np.full(len(fits), np.nan)
            for i in np.flatnonzero(front):
                trans[i] = fits[i].viterbi_transitions()
            key = np.where(np.isfinite(trans), trans, np.inf)
            best_i = min(range(len(fits)), key=lambda i: (key[i], -np.nan_to_num(scores[i], nan=-np.inf))) if front.any() else 0
            note = f"transitions {trans[best_i]:.0f}, "
        elif mode == "pareto-oracle":
            if not parallel:
                with _silenced():
                    for p in fits:
                        p.compute_output(plot_states=False)
            f1 = oracle_f1(labels, [read_pareto_point(p.output_str)["F1"] for p in fits], argv, mode, extra, fits[0].args.caster_scores)
            best_i = int(np.nanargmax(f1))
            note = f"oracle F1 {f1[best_i]:.3f}, "
        elif mode == "pareto-knee":
            best_i, knee_cols, tol = pareto_knee(labels, [n for _, n in points], [h for h, _ in points], scores,
                                                 [p.em_diverged_at is not None for p in fits])
            note = f"knee distance {knee_cols['knee_dist'].iloc[best_i]:.3f}, "
        elif mode == "pareto-likelihood":
            if not parallel:
                with _silenced():
                    for p in fits:
                        p.compute_output(plot_states=False)
            best_i, note = pareto_likelihood([read_pareto_point(p.output_str)["viterbi_ll"] for p in fits],
                                             [p.em_diverged_at is not None for p in fits])
        elif bench and full:
            best_i = int(np.nanargmax(finals)) if np.isfinite(finals).any() else 0
            note = f"eHD - null_frac {finals[best_i]:.3f}, "
        else:
            best_i = int(np.nanargmax(scores)) if np.isfinite(scores).any() else 0
        best, base_out = fits[best_i], fits[0].output_file
        if parallel:
            reuse[labels[best_i]] = pathlib.Path(best.fit)
            with _silenced():
                best = fit_config(*runs[best_i])[0]
            _PARETO_EM_FITS = _PARETO_EM_REUSE = None
        if split_baseline and len(per_config[0]) == 1:
            best.output_file = o_path if labels[best_i] == "baseline" else o_path.parent / pareto_slug(labels[best_i]) / o_path.name
        else:
            best.output_file = (o_path if len(per_config[0]) == 1 else base_out) if explicit_o else pareto_out_path(base_out, mode, runs[0][1])
        _write_pareto_best(best, mode, labels[best_i], scores[best_i], points[best_i], note)
        if plot_pareto or viterbi_mode:
            import pandas as pd
            rows = []
            for i, (lab, p, sc, fin) in enumerate(zip(labels, fits, scores, finals)):
                if i != best_i:
                    with _silenced():
                        p.compute_output(plot_states=False)
                report = str(best.output_file) if i == best_i else ""
                if i != best_i:
                    home = o_path if split_baseline else best.output_file
                    out = o_path if split_baseline and lab == "baseline" else home.parent / pareto_slug(lab) / home.name
                    save_config_report(p, out)
                    report = str(out)
                rows.append({"config": lab, **read_pareto_point(p.output_str), "rho": p.args.rho, "score": sc, "final": fin,
                             "report": report, "chosen": i == best_i, "diverged": p.em_diverged_at is not None})
            df = pd.DataFrame(rows)
            if mode == "pareto-knee":
                df = add_knee(df, knee_cols)
            out = o_path if split_baseline else best.output_file
            save_pareto(df, out.parent, "" if out.stem == "report" else f"{out.stem}_", pareto_title(best.args.caster_scores),
                        cmetric=pareto_color_metric(best.args.caster_scores), symbols=PARETO_SYMBOLS.get(mode, False), plot=not bench,
                        anomaly=None if bench else anomaly_pareto_f1(argv, mode, extra, best.args.caster_scores),
                        cluster_hd=mode == "pareto-cluster-hd" and not bench)
            if mode == "pareto-knee" and not bench:
                save_knee(df, out.parent, "" if out.stem == "report" else f"{out.stem}_", pareto_title(best.args.caster_scores), tol)
        elif bench:
            for i, (lab, p) in enumerate(zip(labels, fits)):
                if i != best_i:
                    if not parallel:
                        with _silenced():
                            p.compute_output(plot_states=False)
                    save_config_report(p, best.output_file.parent / pareto_slug(lab) / best.output_file.name)
        results.append(best.output_file)
    fit_dir.cleanup()
    if split_baseline and mode == "pareto-ext-avg" and len(results) == 1:
        refresh_out_pareto(argv, mode, pareto_tsv_path(o_path))
    return results


def save_config_report(p, path):
    import shutil
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(p.output_str)
    if isinstance(p, _ParetoResult):
        shutil.copyfile(p.fit, fit_path_for(path))
    else:
        p.save_fit(fit_path_for(path))


def pareto_tsv_full(df):
    return "viterbi_ll" in df and "report" in df and df["report"].fillna("").astype(str).ne("").all()


def pareto_tsv_covers(df, labels):
    return labels <= set(df["config"]) and pareto_tsv_full(df[df["config"].isin(labels)])


def refresh_out_pareto(argv, mode, tsv):
    import pandas as pd
    rest = [t for t in argv if t != "--bench"]
    for flag in ("-o", "--output-base", "--pareto-fits"):
        while flag in rest[:-1]:
            i = rest.index(flag)
            del rest[i:i + 2]
    found = _pareto_locate(rest)
    if len(found) != 1:
        return
    d = pareto_out_path(found[0].output_file, mode, rest).parent
    if not (d / "pareto.tsv").exists():
        return
    with _silenced():
        runs = pareto_configs(add_pareto_preset(rest, PARETO_EXT_PRESET), full=True)
    df = pd.read_csv(tsv, sep="\t")
    df = df[df["config"].isin([lab for lab, _ in runs])].reset_index(drop=True)
    print(f"[phlag] pareto -- redrawing {d} from {tsv}")
    run_pareto_from_store(df, runs, mode, rest, None)


def run_pareto(raw_argv, extra=()):
    global _IN_PARETO
    with _silenced():
        runs = pareto_configs(raw_argv, extra)
    if "-o" in raw_argv[:-1]:
        out = pathlib.Path(raw_argv[raw_argv.index("-o") + 1])
        for lab, argv in runs:
            if lab != "baseline":
                argv[argv.index("-o") + 1] = str(out.parent / "_".join(t.lstrip("-") for t in lab.split()) / out.name)
    labels = [lab for lab, _ in runs]
    _IN_PARETO = True
    try:
        per_config = _quiet_configs(runs, "pareto", lambda lab, run_argv: _flatten_reports(run(pareto_run_argv(lab, run_argv))))
    finally:
        _IN_PARETO = False
    if len({len(r) for r in per_config}) != 1:
        sys.exit("[phlag] pareto: configs produced different numbers of reports; can't pair them up")
    rhos = [float(v[0]) if (v := _pop_prior_flags(argv)[1].get("--rho")) else None for _, argv in runs]
    return [write_pareto(labels, list(reports), rhos) for reports in zip(*per_config)]


@contextlib.contextmanager
def _as_argv(argv):
    argv0 = sys.argv
    sys.argv = [argv0[0]] + list(argv)
    try:
        yield
    finally:
        sys.argv = argv0


def pareto_tsv_path(report):
    return report.with_name(("" if report.stem == "report" else f"{report.stem}_") + "pareto.tsv")


def pareto_sweep_report(rest, name, first_argv):
    found = _pareto_locate(first_argv)
    if len(found) != 1:
        sys.exit("[phlag] --pareto x y needs a single input")
    if "-o" in rest[:-1]:
        return pathlib.Path(rest[rest.index("-o") + 1])
    return pareto_out_path(found[0].output_file, name, first_argv)


def saved_pareto(report, rest, labels):
    import pandas as pd
    tsv = pareto_tsv_path(report)
    if not (tsv.exists() and report.exists()):
        return None
    with open(report) as f:
        header = f.readline().split()[1:]
    if strip_pareto_tokens(header) != strip_pareto_tokens(rest):
        return None
    df = pd.read_csv(tsv, sep="\t")
    if set(df["config"]) != set(labels):
        return None
    print(f"[phlag] pareto -- using {tsv}")
    return df


def pick_pareto_config(df, x, y):
    px, py = (df[c].to_numpy(dtype=float) for c in ("viterbi_null_frac", "viterbi_ehd"))
    finite = np.isfinite(px) & np.isfinite(py)
    ok = finite & ~df["diverged"].fillna(False).astype(bool).to_numpy()
    if not ok.any():
        sys.exit("[phlag] --pareto x y: every config hit NaN")
    sx, sy = (np.ptp(v[finite]) or 1.0 for v in (px, py))
    dist = np.where(ok, np.hypot((px - x) / sx, (py - y) / sy), np.inf)
    best = int(np.argmin(dist))
    return df[ok & np.isclose(px, px[best]) & np.isclose(py, py[best])]


def describe_pareto_config(config, argv):
    used = _config_params(config)
    rho_beta = f"rho={used['rho']:g}, beta={used['beta']:g}" if "rho" in used else "rho/beta: none (no transition prior)"
    if "--dirichlet-mean" in argv:
        rho_beta += " (Dirichlet mean)"
    lam = f"lambda={used['lam']:g} (repulsion)" if "lam" in used else "lambda: none (no repulsion)"
    return f"{rho_beta}, {lam}"


def choose_pareto_config(cands, runs):
    rows = [r for _, r in cands.iterrows()]
    for k, r in enumerate(rows, 1):
        print(f"  [{k}] {describe_pareto_config(r['config'], runs[r['config']])}")
    if len(rows) == 1 or not sys.stdin.isatty():
        return rows[0]
    while True:
        ans = input(f"[phlag] pareto -- pick a config [1-{len(rows)}, default 1]: ").strip() or "1"
        if ans.isdigit() and 1 <= int(ans) <= len(rows):
            return rows[int(ans) - 1]


def run_pareto_point(rest, mode, point, extra, also=()):
    import pandas as pd
    name = "pareto-ext-avg" if mode is True else f"pareto-{mode}"
    preset = PARETO_EXT_PRESET if name in PARETO_EXT_MODES else PARETO_PRESET
    base = strip_pareto_plot(rest)[0]
    with _silenced():
        runs = dict(pareto_configs(add_pareto_preset(base, preset), extra, full=name in PARETO_EXT_MODES))
    report = pareto_sweep_report(rest, name, next(iter(runs.values())))
    flag = ["--pareto"] + ([] if mode is True else [mode])
    df = None if mode == "em-hmm" else saved_pareto(report, rest, runs)
    if df is None and name in PARETO_EXT_MODES and not extra:
        df = store_pareto(list(runs.items()), name)
    if df is None and mode != "em-hmm" and "--all-null" in rest:
        regular = [t for t in rest if t != "--all-null"]
        with _silenced():
            regular_runs = dict(pareto_configs(add_pareto_preset(strip_pareto_plot(regular)[0], preset), extra, full=name in PARETO_EXT_MODES))
        df = saved_pareto(pareto_sweep_report(regular, name, next(iter(regular_runs.values()))), regular, regular_runs)
        if df is not None:
            print("[phlag] pareto -- no saved all-null sweep, picking from the regular plot")
    if df is None and mode == "em-hmm":
        with _as_argv(rest + flag):
            df = run_pareto(strip_pareto_plot(expand_pareto_flag(rest))[0], extra)[0]
    elif df is None:
        sweep = expand_pareto_flag(rest)[:-len(PARETO_PRESET)] if mode in ("em", "transition") else rest
        with _as_argv(rest + flag):
            df = pd.read_csv(pareto_tsv_path(run_pareto_em(sweep, name, extra)[0]), sep="\t")
    cands = pick_pareto_config(df, *point)
    first = cands.iloc[0]
    print(f"[phlag] pareto -- point ({point[0]:g}, {point[1]:g}) -> nearest non-NaN point "
          f"({first['viterbi_null_frac']:g}, {first['viterbi_ehd']:g}), {len(cands)} config(s):")
    row = choose_pareto_config(cands, runs)
    print(f"[phlag] pareto -- using {describe_pareto_config(row['config'], runs[row['config']])}")
    results = []
    for target in [rest, *also]:
        if target is not rest:
            with _silenced():
                runs = dict(pareto_configs(add_pareto_preset(strip_pareto_plot(target)[0], preset), extra, full=name in PARETO_EXT_MODES))
            print(f"[phlag] pareto -- running the same config on: {' '.join(t for t in target if t.startswith('--all-null')) or 'as given'}")
        run_argv = strip_pareto_plot(runs[row["config"]])[0]
        if "-o" in run_argv[:-1]:
            o = pathlib.Path(target[target.index("-o") + 1])
            run_argv[run_argv.index("-o") + 1] = str(o.parent / "_".join(t.lstrip("-") for t in row["config"].split()) / o.name)
        with _as_argv(run_argv):
            results += _flatten_reports(run(run_argv))
    return results


def run(argv=None):
    global _PARETO_JOBS, _PARETO_ANOMALY, _PARETO_REFIT
    raw_argv = rewrite_kde_h(argv if argv is not None else sys.argv[1:])
    _PARETO_REFIT = _PARETO_REFIT or "--pareto-refit" in raw_argv
    raw_argv, jobs = split_pareto_jobs(raw_argv)
    if jobs is not None:
        _PARETO_JOBS = jobs
    raw_argv, anomaly = split_pareto_anomaly(raw_argv)
    if anomaly is not None:
        _PARETO_ANOMALY = anomaly
    raw_argv, extra = split_add_pareto(raw_argv)
    mode, rest = split_pareto_flag(raw_argv)
    point = pareto_point(raw_argv)
    if point and (variants := split_all_null_toggle(rest)):
        return run_pareto_point(variants[0], mode, point, extra, also=variants[1:])
    if mode and (variants := split_all_null_toggle(rest)):
        flag = ["--pareto"] + ([] if mode is True else [mode])
        tail = ["--add-pareto", *extra] if extra else []
        results = []
        for v in variants:
            with _as_argv(v + flag + tail):
                results += _flatten_reports(run(v + flag + tail))
        return results
    if point:
        return run_pareto_point(rest, mode, point, extra)
    if mode == "em-hmm":
        raw_argv = expand_pareto_flag(rest)
    elif mode:
        return run_pareto_em(rest, "pareto-ext-avg" if mode is True else f"pareto-{mode}", extra)
    stripped, pareto = strip_pareto_plot(raw_argv)
    if pareto:
        return run_pareto(stripped, extra)
    if extra:
        sys.exit("[phlag] --add-pareto needs --pareto or --plot pareto")
    runs = expand_toggles_and_multi(raw_argv, build_parser(), "phlag")
    if runs is not None:
        return [run(run_argv) for run_argv in runs]

    from .utils import expand_node_specs
    raw_specs = build_parser().parse_args(raw_argv).caster_scores or []
    specs = expand_node_specs(raw_specs)
    if len(specs) > 1 or [str(s) for s in raw_specs] != specs:
        spec_paths = {pathlib.Path(spec) for spec in raw_specs}
        rest = [t for t in raw_argv if pathlib.Path(t) not in spec_paths]
        results, skipped = [], []
        for spec in specs:
            print(f"[phlag] multi-input -- running {spec}...")
            try:
                results.append(run([str(spec)] + rest))
            except SystemExit as e:
                if not isinstance(e.code, str):
                    raise
                print(f"[phlag] multi-input -- skipped {spec}: {e.code}")
                skipped.append(spec)
        if skipped:
            print(f"[phlag] multi-input -- skipped {len(skipped)}/{len(specs)}: {' '.join(skipped)}")
        return results

    args = parse_arguments(raw_argv)

    import copy
    import itertools

    from .caster import parse_ws_from_path, substitute_ws_in_path

    explicit_w = args.window_size is not None
    window_sizes = args.window_size or [DEFAULT_WINDOW_SIZE]
    step_sizes = args.step_size if isinstance(args.step_size, list) else [1.0]

    ws_combos = [None]
    base_path = pathlib.Path(args.caster_scores)
    if parse_ws_from_path(base_path) is not None:
        ws_combos = []
        for w, s in itertools.product(window_sizes, step_sizes):
            step = s if isinstance(s, int) else max(1, round(s * w))
            new_path = substitute_ws_in_path(base_path, w, step)
            if not new_path.exists() and not (utils.ALL_NULL_SEGMENT in new_path.parts and ensure_all_null_scores(new_path)):
                seg_dir = next(pathlib.Path(*base_path.parts[:i]) for i in range(len(base_path.parts), 0, -1) if parse_ws_from_path(pathlib.Path(*base_path.parts[:i])) is None)
                have = sorted(d.name for d in seg_dir.iterdir() if d.is_dir() and parse_ws_from_path(d)) if seg_dir.is_dir() else []
                sys.exit(f"[phlag] Error: caster has not been run at window {w} / step {step} for this locus.\n"
                         f"  expected: {new_path}\n"
                         f"  windows that exist: {', '.join(have) or 'none'}\n"
                         f"  fix: run caster with -w {w} -s {s} first, or pass phlag a -w that exists"
                         + ("" if explicit_w else f" (-w defaults to {DEFAULT_WINDOW_SIZE})") + ".")
            ws_combos.append((w, step, new_path))
    elif explicit_w or isinstance(args.step_size, list):
        sys.exit(f"Error: -w/-s requires a 'w<...>_s<...>'/'c<...>_s<...>' "
                  f"path segment in '{base_path}' to substitute into, none found.")

    if len(ws_combos) == 1 and ws_combos[0] is not None and (args.output_file is None or not (explicit_w or isinstance(args.step_size, list))):
        args.window_size, args.step_size, args.caster_scores = ws_combos[0]
        ws_combos = [None]

    # --beta overrides --beta-prime, so crossing both would just repeat runs.
    beta_primes = [None] if args.beta else (args.beta_prime or [None])
    prior_combos = list(itertools.product(args.rho or [None], args.beta or [None], beta_primes))

    if ws_combos == [None] and len(prior_combos) == 1:
        args.rho, args.beta, args.beta_prime = prior_combos[0]
        return _run_single(args)

    from .utils import get_phlag_param_segments

    results = []
    for ws_combo, (rho, beta, beta_prime) in itertools.product(ws_combos, prior_combos):
        run_args = copy.copy(args)
        run_args.rho, run_args.beta, run_args.beta_prime = rho, beta, beta_prime
        label = f"rho={rho} beta={beta} beta_prime={beta_prime}"
        out_segments = [seg for seg in get_phlag_param_segments(run_args) if seg.startswith("rho")]
        if ws_combo is not None:
            w, step, new_path = ws_combo
            run_args.caster_scores = new_path
            run_args.window_size = w
            run_args.step_size = step
            label = f"w={w} s={step} {label} ({new_path})"
            out_segments.insert(0, next(p for p in new_path.parts if parse_ws_from_path(pathlib.Path(p))))
        # -o names a single output file, so each batch combo gets its own
        # subdirectory next to it rather than overwriting the same path.
        if args.output_file and out_segments:
            run_args.output_file = args.output_file.parent.joinpath(*out_segments, args.output_file.name)
        print(f"[phlag] batch -- running {label}...")
        results.append(_run_single(run_args))
    return results


if __name__ == "__main__":
    main()