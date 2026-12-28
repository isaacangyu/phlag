import argparse
import math
import re


def format_number(value):
    """
    Formats a number for report/table display: up to 3 decimal places,
    trailing zeros trimmed. A value whose magnitude is >= 1000 is rounded to
    a plain integer instead -- decimal precision doesn't add useful
    information at that scale for phlag's metrics/likelihoods/BIC/etc.
    A nonzero value that would otherwise round to "0" at 3 decimals (e.g.
    6.36e-07) is written in exponential form instead, so it stays
    distinguishable from an actual zero.
    None/NaN/Inf/non-numeric values pass through unchanged (as their
    original type, not stringified) so callers can still distinguish a
    missing value from a formatted one.
    """
    if value is None or isinstance(value, bool):
        return value
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    if math.isnan(f) or math.isinf(f):
        return value
    if abs(f) >= 1000:
        return f"{f:.0f}"
    s = f"{f:.3f}".rstrip("0").rstrip(".")
    if s in ("", "-", "-0", "0") and f != 0:
        return f"{f:.3e}"
    return s if s not in ("", "-", "-0") else "0"


def format_adaptive(value, *others, min_decimals=2, max_decimals=8):
    """
    Formats `value` at `min_decimals` places, adding more (up to
    `max_decimals`) only as needed to keep it distinguishable from zero (when
    the true value is nonzero) and from each of `others` at the same
    precision -- so a small-but-nonzero value doesn't render as "0.00", and
    two close-but-different values (e.g. Null vs Alt fitted means) don't
    render identically on a plot.
    """
    f = float(value)
    other_vals = [float(o) for o in others if o is not None]
    for decimals in range(min_decimals, max_decimals + 1):
        s = f"{f:.{decimals}f}"
        if f != 0 and float(s) == 0:
            continue
        if any(f"{ov:.{decimals}f}" == s for ov in other_vals):
            continue
        return s
    return f"{f:.{max_decimals}f}"


def parse_pattern_string(pattern_str, block_size_bp=500000, total_span=None):
    """
    Parses pattern strings representing locus blocks, percentage intervals, or coordinate intervals.
    
    Supported formats:
      1. Standard token sequence: e.g., 'n1n2n3n4n5n6n8a1a2a3n10n11' (12-chunk pattern)
      2. Range-token sequence: e.g., 'n1-n6,a1-a3,n10-n11' or 'n1-n6_a1-a3_n10-n11'
      3. Percentage interval lists: e.g. '37-62,80-85' or '47-52' (marked as state 1 / anomaly)
      4. Prepended locus pattern + interval suffix: e.g., 'n4n6n3n8n9a3a1a2n1n10n12n2_45-55'
      5. Coordinate intervals: e.g. '0-3000000,3000000-4500000,4500000-6000000'

    Returns:
      (blocks, anomaly_intervals, total_length_bp)
    """
    import re
    blocks = []
    anomaly_intervals = []
    curr_pos = 0

    # 0. Check if there is a trailing/standalone explicit interval range suffix (e.g. '_45-55', ';45-55', '_37-62,80-85', '37-62;80-85')
    range_suffix_match = re.search(r'(?:^|[;_,])(\d+-\d+(?:[;_,]\d+-\d+)*)$', pattern_str)
    if range_suffix_match:
        suffix_str = range_suffix_match.group(1)
        coord_matches = re.findall(r'(\d+)-(\d+)', suffix_str)
        if coord_matches:
            all_vals = [int(v) for pair in coord_matches for v in pair]
            max_val = max(all_vals) if all_vals else 0
            first_start = int(coord_matches[0][0])
            
            # Case A: Percentage intervals (0-100) (e.g. 45-55 or 37-62,80-85)
            if max_val == 100 or (first_start >= 15 and max_val <= 100):
                span = total_span if total_span is not None and total_span > 0 else 6000000
                for s_str, e_str in coord_matches:
                    s_pct, e_pct = int(s_str) / 100.0, int(e_str) / 100.0
                    start_bp = s_pct * span
                    end_bp = e_pct * span
                    anomaly_intervals.append((start_bp, end_bp))
                    blocks.append(('a', f"{s_str}%-{e_str}%", end_bp - start_bp))
                return blocks, anomaly_intervals, span

            # Case B: Contiguous base-pair coordinate partition starting at 0
            elif coord_matches[0][0] == '0' and max_val > 100:
                for idx, (s_str, e_str) in enumerate(coord_matches):
                    s_bp, e_bp = int(s_str), int(e_str)
                    b_type = 'a' if (len(coord_matches) == 3 and idx == 1) or (len(coord_matches) > 3 and 0.25 <= (idx / len(coord_matches)) <= 0.75) else ('n' if idx % 2 == 0 else 'a')
                    length_bp = max(0, e_bp - s_bp)
                    blocks.append((b_type, f"{s_bp}-{e_bp}", length_bp))
                    if b_type == 'a':
                        anomaly_intervals.append((s_bp, e_bp))
                    curr_pos = max(curr_pos, e_bp)
                return blocks, anomaly_intervals, curr_pos

    # 1. Try range tokens with explicit 'n' or 'a' prefixes (e.g. n1-n6,a1-a3 or n1n2n3a1a2...)
    if re.search(r'[an]\d+', pattern_str, re.IGNORECASE):
        range_matches = re.findall(r'([an])(\d+)-(?:([an])?(\d+))', pattern_str, re.IGNORECASE)
        if range_matches:
            for b_type, start_str, _, end_str in range_matches:
                b_type = b_type.lower()
                start_id = int(start_str)
                end_id = int(end_str)
                
                if end_id >= start_id and (end_id - start_id) < 1000:
                    for chunk_id in range(start_id, end_id + 1):
                        blocks.append((b_type, str(chunk_id), block_size_bp))
                        if b_type == 'a':
                            anomaly_intervals.append((curr_pos, curr_pos + block_size_bp))
                        curr_pos += block_size_bp
                else:
                    length_bp = max(0, end_id - start_id)
                    blocks.append((b_type, f"{start_id}-{end_id}", length_bp))
                    if b_type == 'a':
                        anomaly_intervals.append((start_id, end_id))
                    curr_pos = max(curr_pos, end_id)
        else:
            # Fallback to individual chunk tokens like n1n2n3a1a2...
            token_matches = re.findall(r'([an])(\d+)', pattern_str, re.IGNORECASE)
            for b_type, b_id in token_matches:
                b_type = b_type.lower()
                blocks.append((b_type, b_id, block_size_bp))
                if b_type == 'a':
                    anomaly_intervals.append((curr_pos, curr_pos + block_size_bp))
                curr_pos += block_size_bp

    # 2. Chunk index ranges without 'a'/'n' prefix (e.g. 1-6,7-9,10-12)
    if not blocks:
        coord_matches = re.findall(r'(\d+)-(\d+)', pattern_str)
        if coord_matches:
            for idx, (s_str, e_str) in enumerate(coord_matches):
                s_val, e_val = int(s_str), int(e_str)
                b_type = 'a' if (len(coord_matches) == 3 and idx == 1) or (len(coord_matches) > 3 and 0.25 <= (idx / len(coord_matches)) <= 0.75) else ('n' if idx % 2 == 0 else 'a')
                for chunk_id in range(s_val, e_val + 1):
                    blocks.append((b_type, str(chunk_id), block_size_bp))
                    if b_type == 'a':
                        anomaly_intervals.append((curr_pos, curr_pos + block_size_bp))
                    curr_pos += block_size_bp

    return blocks, anomaly_intervals, curr_pos

GT_STATS_FILENAME = "gt_stats.txt"
NULL_ORDER_FILENAME = "null_order.txt"
STATE_LABELS = {"Null": "Null", "Alt": "Outlier", "Overall": "Overall"}
_GT_STATS_KEYS = {"Outlier": "Alt"}

PHLAG_PLOT_CHOICES = ["dist", "states", "relerr", "correlations", "topologies_3d", "pareto"]
EM_ITERS_RE = re.compile(r"em_iters_([1-9]\d*)")


def is_phlag_plot(p):
    return p in PHLAG_PLOT_CHOICES or EM_ITERS_RE.fullmatch(p) is not None


def phlag_plot_choice(p):
    if p == "none" or is_phlag_plot(p):
        return p
    raise argparse.ArgumentTypeError(f"invalid plot '{p}' (choose from {', '.join(PHLAG_PLOT_CHOICES)}, em_iters_<N>, none)")


def em_iters_counts(plots):
    return [int(m[1]) for p in plots or () if (m := EM_ITERS_RE.fullmatch(p))]


ECDF_MAX_POINTS = 2000
ECDF_MAX_SORT = 1_000_000

def ecdf_points(vals, max_points=ECDF_MAX_POINTS, max_sort=ECDF_MAX_SORT):
    import numpy as np
    vals = vals[np.isfinite(vals)]
    if len(vals) > max_sort:
        vals = np.random.default_rng(0).choice(vals, max_sort, replace=False)
    vals = np.sort(vals)
    idx = np.unique(np.linspace(0, len(vals) - 1, min(len(vals), max_points)).astype(int))
    return vals[idx], (idx + 1) / max(len(vals), 1)

def gaussian_hellinger2_nd(mu1, Sigma1, mu2, Sigma2, eps=1e-6):
    """
    General-N Gaussian squared Hellinger distance (numpy), matching
    hmm.gaussian_hellinger2 -- kept here (rather than importing jax into
    caster.py/utils.py) so write_gt_stats_file's ground-truth Hellinger
    distance can be computed once at write time instead of every phlag run
    recomputing it from Null/Alt mean+covariance.
    """
    import numpy as np
    mu1 = np.asarray(mu1, dtype=float)
    mu2 = np.asarray(mu2, dtype=float)
    Sigma1 = np.asarray(Sigma1, dtype=float)
    Sigma2 = np.asarray(Sigma2, dtype=float)
    d = mu1.shape[0]
    Sigma_avg = 0.5 * (Sigma1 + Sigma2) + eps * np.eye(d)
    diff = mu1 - mu2
    _, logdet1 = np.linalg.slogdet(Sigma1 + eps * np.eye(d))
    _, logdet2 = np.linalg.slogdet(Sigma2 + eps * np.eye(d))
    _, logdet_avg = np.linalg.slogdet(Sigma_avg)
    log_coef = 0.25 * logdet1 + 0.25 * logdet2 - 0.5 * logdet_avg
    quad = diff @ np.linalg.solve(Sigma_avg, diff)
    bc = np.exp(log_coef - 0.125 * quad)
    return float(max(1.0 - bc, 0.0))

def gaussian_hellinger2_batch(mu1, Sigma1, mu2, Sigma2, eps=1e-6):
    import numpy as np
    d = mu1.shape[-1]
    I = eps * np.eye(d)
    Sigma_avg = 0.5 * (Sigma1 + Sigma2) + I
    diff = mu1 - mu2
    _, logdet1 = np.linalg.slogdet(Sigma1 + I)
    _, logdet2 = np.linalg.slogdet(Sigma2 + I)
    _, logdet_avg = np.linalg.slogdet(Sigma_avg)
    quad = np.einsum("...i,...i->...", diff, np.linalg.solve(Sigma_avg, diff[..., None])[..., 0])
    bc = np.exp(0.25 * logdet1 + 0.25 * logdet2 - 0.5 * logdet_avg - 0.125 * quad)
    return np.clip(1.0 - bc, 0.0, None)


def empirical_hellinger2(a, b):
    import numpy as np
    if len(a) < 2 or len(b) < 2:
        return np.nan
    a = np.asarray(a, dtype=float).reshape(len(a), -1)
    b = np.asarray(b, dtype=float).reshape(len(b), -1)
    pooled = np.vstack([a, b])
    d = pooled.shape[1]
    k = max(2, int(round(len(pooled) ** (1 / (d + 2)))))
    edges = [np.unique(np.quantile(pooled[:, j], np.linspace(0, 1, k + 1))) for j in range(d)]
    def cells(x):
        idx = [np.clip(np.searchsorted(e, x[:, j], side="right") - 1, 0, max(len(e) - 2, 0)) for j, e in enumerate(edges)]
        return np.ravel_multi_index(idx, [max(len(e) - 1, 1) for e in edges])
    size = int(np.prod([max(len(e) - 1, 1) for e in edges]))
    p = np.bincount(cells(a), minlength=size) / len(a)
    q = np.bincount(cells(b), minlength=size) / len(b)
    return float(max(1.0 - np.sum(np.sqrt(p * q)), 0.0))


def bootstrap_substring_pvalues(Y, labels, proportions, reps_per_window=100, seed=0, chunk=200_000):
    import numpy as np
    Y = np.asarray(Y, dtype=np.float64)
    out = Y[np.asarray(labels) == 1]
    n, d = Y.shape
    if len(out) < 2:
        return {f: np.nan for f in proportions}
    mu_o, cov_o = out.mean(0), np.cov(out, rowvar=False).reshape(d, d)
    S1 = np.concatenate([np.zeros((1, d)), np.cumsum(Y, axis=0)])
    S2 = np.concatenate([np.zeros((1, d, d)), np.cumsum(Y[:, :, None] * Y[:, None, :], axis=0)])
    rng = np.random.default_rng(seed)
    n_reps = reps_per_window * n
    pvals = {}
    for f in proportions:
        L = int(round(f * n))
        if L < 2 or L > n:
            pvals[f] = np.nan
            continue
        total = 0.0
        for lo in range(0, n_reps, chunk):
            starts = rng.integers(0, n - L + 1, size=min(chunk, n_reps - lo))
            mu = (S1[starts + L] - S1[starts]) / L
            cov = (S2[starts + L] - S2[starts] - L * mu[:, :, None] * mu[:, None, :]) / (L - 1)
            total += float(np.sum(gaussian_hellinger2_batch(mu, cov, mu_o, cov_o)))
        pvals[f] = total / n_reps
    return pvals

def mardia_skewness(X):
    import numpy as np
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    Xc = X - X.mean(axis=0)
    S = (Xc.T @ Xc) / n
    w, V = np.linalg.eigh(S)
    keep = w > 1e-12 * max(w.max(), 1e-300)
    if not keep.any():
        return float("nan")
    Z = Xc @ (V[:, keep] / np.sqrt(w[keep]))
    M3 = np.einsum("ia,ib,ic->abc", Z, Z, Z, optimize=True) / n
    return float(np.sum(M3 ** 2))

def exponential_hellinger2_nd(rates1, rates2, eps=1e-12):
    """
    Squared Hellinger distance between two independent-per-dimension
    Exponential distributions, given per-dimension rate vectors. Used in
    place of gaussian_hellinger2_nd wherever dist_type="exp" --
    covers both the 1D per-topology dist-plot case (pass 1-element arrays)
    and the 3D joint gt_stats case (ABBA/BABA/AABB rates).

    Per-dimension Bhattacharyya coefficient BC_d = 2*sqrt(r1_d*r2_d)/(r1_d+r2_d);
    assuming independence across dimensions, the joint coefficient is the
    product BC = prod_d BC_d, and squared Hellinger is H^2 = 1 - BC.
    Non-positive rates (undefined for an Exponential) return NaN. eps here
    is only a numerical floor against exact zero/negative rates -- unlike
    gaussian_hellinger2_nd's eps (added to a covariance diagonal, so scaled
    to that matrix), a rate is 1/mean of shifted, un-normalized topology
    counts and can legitimately be as small as ~1e-6 or smaller, so this
    guard must stay far below that rather than reusing 1e-6 itself.
    """
    import numpy as np
    r1 = np.asarray(rates1, dtype=float)
    r2 = np.asarray(rates2, dtype=float)
    if np.any(r1 <= eps) or np.any(r2 <= eps):
        return float("nan")
    bc_d = 2.0 * np.sqrt(r1 * r2) / (r1 + r2)
    bc = float(np.prod(bc_d))
    return float(max(1.0 - bc, 0.0))

def laplace_hellinger2_nd(loc1, scale1, loc2, scale2, eps=1e-12):
    """
    Squared Hellinger distance between two independent-per-dimension
    Laplace (double-exponential) distributions, given per-dimension
    loc/scale vectors. Used in place of gaussian_hellinger2_nd/
    exponential_hellinger2_nd wherever dist_type="dexp" -- the two-sided,
    peaked-at-the-median counterpart to "exp"'s one-sided fit, for data
    (like raw CASTER scoreCnt() topology sums) whose empirical histogram
    is peaked and decays on both sides rather than being cut off at a
    left edge.

    Per-dimension Bhattacharyya coefficient, closed-form (derived by
    direct integration of sqrt(f1*f2), verified against scipy.integrate.quad
    to ~1e-11 or better away from a1≈a2):
        a_d = 1/scale1_d, c_d = 1/scale2_d, delta_d = |loc1_d - loc2_d|
        p_d = exp(-0.5*a_d*delta_d), q_d = exp(-0.5*c_d*delta_d)
        BC_d = sqrt(a_d*c_d)/2 * I_d, where
          I_d = q_d*(2/a_d + delta_d)                          if a_d == c_d
          I_d = 2/(a_d+c_d)*(p_d+q_d) + 2/(a_d-c_d)*(q_d-p_d)   otherwise
    (I_d is the same-location Bhattacharyya integral 2*sqrt(scale1*scale2)/
    (scale1+scale2) when delta_d=0, matching exponential_hellinger2_nd's
    form in terms of rate.) Joint coefficient is the product over
    dimensions (independence assumption), H^2 = 1 - BC. Non-positive
    scales (undefined for a Laplace) return NaN; eps is a numerical floor
    against exact zero/negative scales, same role as exponential_hellinger2_nd's.
    """
    import numpy as np
    loc1 = np.asarray(loc1, dtype=float)
    loc2 = np.asarray(loc2, dtype=float)
    scale1 = np.asarray(scale1, dtype=float)
    scale2 = np.asarray(scale2, dtype=float)
    if np.any(scale1 <= eps) or np.any(scale2 <= eps):
        return float("nan")
    a = 1.0 / scale1
    c = 1.0 / scale2
    delta = np.abs(loc1 - loc2)
    p = np.exp(-0.5 * a * delta)
    q = np.exp(-0.5 * c * delta)
    same_scale = np.abs(a - c) < 1e-9 * np.maximum(a, c)
    safe_diff = np.where(same_scale, 1.0, a - c)  # dummy nonzero denom where unused
    i_diff_case = 2.0 / (a + c) * (p + q) + 2.0 / safe_diff * (q - p)
    i_same_case = q * (2.0 / a + delta)
    i_val = np.where(same_scale, i_same_case, i_diff_case)
    bc_d = np.sqrt(a * c) / 2.0 * i_val
    bc = float(np.prod(bc_d))
    return float(max(1.0 - bc, 0.0))

def write_gt_stats_file(path, stats):
    """
    Writes stats (a dict with any subset of keys "Null", "Alt", "Overall",
    each an array-like (mean, covariance) pair over the 3 topology
    dimensions, plus an optional "Hellinger2" float and an optional
    "TransitionMatrix" 2x2 array-like -- the ground-truth Null/Alt
    transition matrix, row-normalized by each state's own count of "from"
    occurrences, same convention as phlag.py's fitted transition matrix)
    as a small ast.literal_eval-parseable text file, mirroring phlag.py's
    old "Null/Alt fitted mean/covariance" bookkeeping convention so
    read_gt_stats_file can recover it exactly. Also writes a "<label>
    mean norm" line (L2 norm of the mean vector) and a "<label>
    covariance norm" line (Frobenius norm, matching bench/cli/benchmark.py's
    np.linalg.norm(cov_arr) computation) per label for quick eyeballing --
    read_gt_stats_file doesn't parse either back since they're derivable
    from the mean/covariance themselves. An optional "<label>Skewness"
    key (per-topology Fisher-Pearson skewness, ABBA/BABA/AABB order) is
    written as a "<label> skewness" line right after that label's
    covariance norm, for whichever labels have it. Optional "<label>
    WithinMean"/"<label>WithinVariance" keys (per-topology mean/variance
    of the raw per-site scores WITHIN each window, averaged across that
    label's windows -- distinct from the BETWEEN-window mean/covariance
    above) are written as "<label> within mean"/"<label> within variance"
    lines. Writes nothing if stats is empty.
    """
    import pathlib as _pathlib
    lines = []
    if "TransitionMatrix" in stats:
        tm_rows = [list(float(x) for x in row) for row in stats["TransitionMatrix"]]
        lines.append(f"TransitionMatrix: {tm_rows}")
    for label in ("Null", "Alt", "Overall"):
        if label not in stats:
            continue
        mean, cov = stats[label]
        name = STATE_LABELS[label]
        mean_vals = [float(x) for x in mean]
        lines.append(f"{name} mean: {mean_vals}")
        mean_norm = sum(x * x for x in mean_vals) ** 0.5
        lines.append(f"{name} mean norm: {mean_norm}")
        cov_rows = [list(float(x) for x in row) for row in cov]
        lines.append(f"{name} covariance: {cov_rows}")
        cov_norm = sum(x * x for row in cov_rows for x in row) ** 0.5
        lines.append(f"{name} covariance norm: {cov_norm}")
        skew_key = f"{label}Skewness"
        if skew_key in stats:
            skew_vals = [float(x) for x in stats[skew_key]]
            lines.append(f"{name} skewness: {skew_vals}")
        kurt_key = f"{label}Kurtosis"
        if kurt_key in stats:
            lines.append(f"{name} kurtosis: {[float(x) for x in stats[kurt_key]]}")
        if f"{label}MardiaSkewness" in stats:
            lines.append(f"{name} Mardia skewness: {float(stats[f'{label}MardiaSkewness'])}")
        within_mean_key, within_var_key = f"{label}WithinMean", f"{label}WithinVariance"
        if within_mean_key in stats:
            lines.append(f"{name} within mean: {[float(x) for x in stats[within_mean_key]]}")
        if within_var_key in stats:
            lines.append(f"{name} within variance: {[float(x) for x in stats[within_var_key]]}")
    if "Hellinger2" in stats:
        lines.append(f"Hellinger2: {float(stats['Hellinger2'])}")
    if lines:
        _pathlib.Path(path).write_text("\n".join(lines) + "\n")

def read_gt_stats_file(path):
    """
    Reads back a gt_stats.txt written by write_gt_stats_file. Returns
    {"Null": (mean, cov), "Alt": (mean, cov), "Overall": (mean, cov),
    "Hellinger2": float, "TransitionMatrix": [[float, float], [float, float]],
    "NullSkewness"/"AltSkewness"/"OverallSkewness": [float, float, float],
    "<label>WithinMean"/"<label>WithinVariance": [float, float, float]}
    for whichever sections are present (each mean/cov a plain nested list),
    or {} if the file doesn't exist or has no parseable sections.
    """
    import re
    import ast
    import pathlib as _pathlib
    p = _pathlib.Path(path)
    if not p.exists():
        return {}
    means, covs, skews, mardias, kurts = {}, {}, {}, {}, {}
    within_means, within_vars = {}, {}
    hellinger2 = None
    transition_matrix = None
    for line in p.read_text().splitlines():
        m = re.match(r'^TransitionMatrix:\s*(\[\[.+\]\])\s*$', line)
        if m:
            # A cell can be the literal token "nan" (a state with no "from"
            # occurrences), which ast.literal_eval can't parse -- pull the 4
            # numbers out with a tolerant regex instead.
            nums = re.findall(r'-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan', m.group(1))
            if len(nums) == 4:
                try:
                    vals = [float(x) for x in nums]
                    transition_matrix = [[vals[0], vals[1]], [vals[2], vals[3]]]
                except ValueError:
                    pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) mean:\s*(\[.+\])\s*$', line)
        if m:
            try:
                means[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) covariance:\s*(\[\[.+\]\])\s*$', line)
        if m:
            try:
                covs[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) skewness:\s*(\[.+\])\s*$', line)
        if m:
            try:
                skews[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) kurtosis:\s*(\[.+\])\s*$', line)
        if m:
            try:
                kurts[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) within mean:\s*(\[.+\])\s*$', line)
        if m:
            try:
                within_means[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) within variance:\s*(\[.+\])\s*$', line)
        if m:
            try:
                within_vars[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
            continue
        m = re.match(r'^(Null|Alt|Outlier|Overall) Mardia skewness:\s*(\S+)\s*$', line)
        if m:
            try:
                mardias[_GT_STATS_KEYS.get(m.group(1), m.group(1))] = float(m.group(2))
            except ValueError:
                pass
            continue
        m = re.match(r'^Hellinger2:\s*([-\d.eE+]+)\s*$', line)
        if m:
            try:
                hellinger2 = float(m.group(1))
            except ValueError:
                pass
    result = {label: (means[label], covs[label]) for label in ("Null", "Alt", "Overall") if label in means and label in covs}
    for label in ("Null", "Alt", "Overall"):
        if label in skews:
            result[f"{label}Skewness"] = skews[label]
        if label in kurts:
            result[f"{label}Kurtosis"] = kurts[label]
        if label in mardias:
            result[f"{label}MardiaSkewness"] = mardias[label]
        if label in within_means:
            result[f"{label}WithinMean"] = within_means[label]
        if label in within_vars:
            result[f"{label}WithinVariance"] = within_vars[label]
    if hellinger2 is not None:
        result["Hellinger2"] = hellinger2
    if transition_matrix is not None:
        result["TransitionMatrix"] = transition_matrix
    return result

def collect_gt_stats(root_dir, variant_markers=("site", "ilr", "normalize")):
    """
    Walks root_dir for every gt_stats.txt written by caster.py's
    write_ground_truth_stats (skipping variant_markers subtrees, e.g. the
    nested site/ilr/normalize dirs under store/caster/), and returns one
    row per file with every stat it records: per-topology (ABBA/BABA/AABB)
    Null/Alt/Overall means, covariances, Fisher-Pearson skewness
    (as "<region>_skew_<topo>"), and within-window mean/variance (as
    "<region>_within_mean_<topo>"/"<region>_within_var_<topo>"), plus the ground-truth
    Hellinger2 as "gt_hd" -- the same value phlag.py's gt_hd header
    line prefers (see read_gt_stats_file). This is the single place
    callers like bench/caster.ipynb should read caster-side ground-truth
    stats from, rather than recomputing them or reading them back out of
    report.tsv/runs.tsv, which can lag behind a caster-side gt_stats.txt
    backfill until the corresponding phlag run is redone.

    Expects root_dir's own canonical <category>/<subcategory>/<sim>/
    <pattern>/gt_stats.txt layout; a gt_stats.txt shallower than that is
    skipped. Returns an empty DataFrame if nothing matches.
    """
    import pandas as pd
    import pathlib as _pathlib
    root_dir = _pathlib.Path(root_dir)
    rows = []
    for f in sorted(root_dir.rglob(GT_STATS_FILENAME)):
        rel_parts = f.relative_to(root_dir).parts
        if any(p in variant_markers for p in rel_parts[:-1]):
            continue
        if len(rel_parts) < 4:
            continue
        category, subcategory, sim, pattern = rel_parts[:4]
        stats = read_gt_stats_file(f)
        if not stats:
            continue
        row = {
            "path": str(f),
            "category": category,
            "subcategory": subcategory,
            "sim": sim,
            "changes": pattern,
        }
        for region in ("Null", "Alt", "Overall"):
            if region in stats:
                mean, cov = stats[region]
                for topo, m in zip(("ABBA", "BABA", "AABB"), mean):
                    row[f"{region.lower()}_mean_{topo}"] = m
                row[f"{region.lower()}_cov"] = cov
            if f"{region}Skewness" in stats:
                for topo, s in zip(("ABBA", "BABA", "AABB"), stats[f"{region}Skewness"]):
                    row[f"{region.lower()}_skew_{topo}"] = s
            if f"{region}Kurtosis" in stats:
                for topo, k in zip(("ABBA", "BABA", "AABB"), stats[f"{region}Kurtosis"]):
                    row[f"{region.lower()}_kurt_{topo}"] = k
            if f"{region}MardiaSkewness" in stats:
                row[f"{region.lower()}_mardia_skew"] = stats[f"{region}MardiaSkewness"]
            if f"{region}WithinMean" in stats:
                for topo, m in zip(("ABBA", "BABA", "AABB"), stats[f"{region}WithinMean"]):
                    row[f"{region.lower()}_within_mean_{topo}"] = m
            if f"{region}WithinVariance" in stats:
                for topo, v in zip(("ABBA", "BABA", "AABB"), stats[f"{region}WithinVariance"]):
                    row[f"{region.lower()}_within_var_{topo}"] = v
        if "Hellinger2" in stats:
            row["gt_hd"] = stats["Hellinger2"]
        rows.append(row)
    return pd.DataFrame(rows)

def clean_locus_name(locus_str):
    """
    Cleans locus strings by stripping 'concat' patterns, prefixes, and file extension tokens.
    e.g. 'neoaves_N482_N477_rate090-time2599554_a200k-a700k_10M_concat' -> 'N482_N477_rate090-time2599554_a200k-a700k'
         'n1n2n3n4n5n6a1a2a3n8n10n11_10M_concat' -> 'n1n2n3n4n5n6a1a2a3n8n10n11'
         'Strigiformes_N297_rate090-time7099554_concat' -> 'Strigiformes_N297_rate090-time7099554'
    """
    import re
    if not locus_str:
        return ""
    s = str(locus_str).strip()
    s = re.sub(r'_(?:10m_|10m|10M_|10M_)?concat(?:_\w+)?$', '', s, flags=re.IGNORECASE)
    s = re.sub(r'_concat$', '', s, flags=re.IGNORECASE)
    s = re.sub(r'^(?:neoaves_|avian_)', '', s, flags=re.IGNORECASE)
    s = re.sub(r'_inc$', '', s)
    return s

def get_short_sim_name(sim_name):
    """
    Strips redundant category suffixes/infixes from simulation names to match shortened folder names on disk.
    e.g. 'Nyctibiidae_10X_up' -> 'Nyctibiidae'
         'N109_10X_down' -> 'N109'
         'N252_recombination_down' -> 'N252'
         'N482_N477_admixture_rate090-time2599554' -> 'N482_N477_rate090-time2599554'
    """
    s = clean_locus_name(sim_name)
    s = s.replace("_10X_up", "").replace("_10X_down", "")
    s = s.replace("_recombination_up", "").replace("_recombination_down", "")
    s = s.replace("_admixture_", "_")
    return s


_NODE_NAME_PATH_MODIFIERS = {
    "site", "snr-max", "snr-avg", "signal-max", "signal-avg", "ilr", "normalize", "norm-eps", "exp-minus", "all-null", "shuffle-null", "gaussian", "gmm",
    "var2x", "repulsion", "annealing", "floor-fix", "eig-floor", "ehd", "eps-fix", "no-eps", "entropy-scale", "total-scale", "no-jitter", "jitter-objective", "lm-best", "own-init", "current-params", "bd-ll", "hd-ll", "joint", "no-floor", "null-majority", "no-null-majority", "kde", "kde-loo",
}
_NODE_NAME_WINDOW_RE = re.compile(r'^[wc]\d+[kKmM]?_s\d+[kKmM]?(_z)?$')
_NODE_NAME_RHO_BETA_RE = re.compile(r'^rho[-\d.eE+]+_beta(prime)?[-\d.eE+]+$')
_NODE_NAME_LAM_RE = re.compile(r'^lam[\d.]+$')


def _is_node_name_path_modifier(segment):
    return (
        segment in _NODE_NAME_PATH_MODIFIERS
        or _NODE_NAME_WINDOW_RE.match(segment)
        or _NODE_NAME_RHO_BETA_RE.match(segment)
        or _NODE_NAME_LAM_RE.match(segment)
        or segment.startswith("topologies=")
        or segment.startswith("jitter=")
        or segment.startswith("mle-eps=")
        or segment.startswith(("kde=", "kde-loo=", "kde-h=", "kde-iter=", "kde-inner=", "kde-tol=", "inner-iters=", "n-iters="))
    )


def get_simulation_node_name(file_path):
    """
    Extracts the simulation directory segment (the clade/node identifier, e.g.
    'Strigiformes_N297_rate090-time7099554' or 'N555') directly from a caster/phlag
    output path. In the canonical, base-independent store/caster/ layout,
    scores.tsv/report.tsv sit exactly two directories below their simulation's
    node_name segment (.../<node_name>/<pattern>/scores.tsv), a fixed offset
    regardless of how many segments come before it. The ad-hoc out/ tree
    layout instead inserts w<window>_s<step>[_z] (or c<chunk>_s<step>[_z] for
    --pair), optional site/ilr/normalize[/norm-eps], and for phlag reports
    <dist>[/rho<X>_beta<Y>][/var2x][/repulsion][/annealing][/lam<X>] between
    <pattern> and the filename -- so instead of a fixed offset, the two
    segments right above the filename that are NOT one of those recognized
    modifiers are taken as (in order, walking up) the pattern and the node.
    Returns None if the path is too shallow to contain one.
    """
    import pathlib
    parts = pathlib.Path(file_path).parts[:-1]
    non_modifiers = [p for p in reversed(parts) if not _is_node_name_path_modifier(p)]
    if len(non_modifiers) < 2:
        return None
    return clean_locus_name(non_modifiers[1])


def get_simulation_clade(caster_scores_path, sim_root=None):
    """
    Locates this run's mapping file (neoaves_<clade>_mapping.tsv) by matching the
    caster/phlag output path's simulation directory segment (see get_simulation_node_name)
    against leaf directories under the simulations root, and splits the mapping
    filename's clade token into name and number -- e.g. 'Strigiformes:3' becomes
    clade_name='Strigiformes', clade_number='3' (the number/letter after the colon is a
    disambiguator distinguishing multiple simulated instances of the same named clade,
    not part of the clade name itself; plain tokens like 'N555' have no colon, so
    clade_number is None).
    Returns (node_name, clade_name, clade_number); clade_name is None if no matching
    mapping file was found.
    """
    import re
    import pathlib
    node_name = get_simulation_node_name(caster_scores_path)
    if not node_name:
        return None, None, None

    if sim_root is None:
        sim_root = get_data_dir() / "simulations"
    sim_root = pathlib.Path(sim_root)
    if not sim_root.exists():
        return node_name, None, None

    for mapping_file in sim_root.rglob("neoaves_*_mapping.tsv"):
        if get_short_sim_name(mapping_file.parent.name) == node_name:
            m = re.match(r'neoaves_(.+)_mapping\.tsv$', mapping_file.name)
            if m:
                clade_name, _, clade_number = m.group(1).partition(":")
                return node_name, clade_name, (clade_number or None)
    return node_name, None, None


def get_clade_info_path(filename):
    """
    Resolves a file under the repo's clade-info/ reference-data directory
    (clade_cu.csv, population-information.tsv, 63K.tre), checking the repo root
    first and the configured data dir as a fallback. Returns None if not found.
    """
    candidates = [
        get_repo_root() / "clade-info" / filename,
        get_data_dir() / "clade-info" / filename,
    ]
    return next((c for c in candidates if c.exists()), None)


def get_population_info(label, tsv_path=None):
    """
    Looks up a clade or species's row in clade-info/population-information.tsv
    by exact LABEL match (this file carries both clade-level rows, e.g.
    'Strigiformes', and species-level rows). Returns the row as a dict of
    column name -> raw string value, or None if no exact match / the file
    could not be resolved.
    """
    import csv
    import pathlib

    tsv_path = pathlib.Path(tsv_path) if tsv_path else get_clade_info_path("population-information.tsv")
    if not tsv_path or not tsv_path.exists():
        return None

    with open(tsv_path, "r", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("LABEL") == label:
                return row
    return None


def get_cu_branch_length_from_population_info(label, pop_info=None):
    """
    Computes a clade's own branch length in coalescent units as
    CU = NGEN / (2 * SIZE), using its row in clade-info/population-information.tsv
    (NGEN is that row's own branch duration in generations, not a cumulative
    root-to-tip figure -- see get_population_info's LABEL join).
    Pass an already-fetched pop_info dict (e.g. from get_population_info) to
    avoid re-reading the TSV; otherwise it's looked up by label.
    Returns None if there's no matching row, or NGEN/SIZE are missing,
    non-numeric, or SIZE is zero.
    """
    if pop_info is None:
        pop_info = get_population_info(label)
    if not pop_info:
        return None
    try:
        ngen = float(pop_info.get("NGEN"))
        size = float(pop_info.get("SIZE"))
    except (TypeError, ValueError):
        return None
    if size == 0:
        return None
    return ngen / (2 * size)


ADMIXTURE_DIVERGENCE_THRESHOLD_MYR = 3.5


def get_admixture_divergence_time(sim_name):
    """
    Extracts the admixture divergence time, in millions of years (Myr), from a
    simulation name or path carrying a 'time<NUM>' token.
    e.g. 'N482_N477_rate090-time2599554'                -> 2.599554
         '.../admixture/high/..._rate090-time7099554'   -> 7.099554
    Values above 1000 are read as raw years and normalized to Myr; values at or
    below 1000 are assumed to already be in Myr.
    Returns None when there is no 'time<NUM>' token to read.

    This is the raw quantity that get_simulation_categories() buckets into its
    'low'/'high' subcategory at ADMIXTURE_DIVERGENCE_THRESHOLD_MYR; both share
    this function so the parsing and the threshold each live in exactly one place.
    """
    import re
    m = re.search(r'time(\d+(?:\.\d+)?)', str(sim_name))
    if not m:
        return None
    val = float(m.group(1))
    return val / 1000000.0 if val > 1000 else val


SIM_CATEGORY_PAIRS = {
    ("10X", "up"), ("10X", "down"),
    ("recombination", "up"), ("recombination", "down"),
    ("admixture", "low"), ("admixture", "high"),
}


PHLAG_SEGMENT_DEFAULTS = {
    "double_variance_init": False,
    "floor_fix": False,
    "eig_floor": False,
    "ehd": False,
    "mle_eps": None,
    "entropy_scale": False,
    "total_scale": False,
    "no_jitter": False,
    "jitter": 1e-6,
    "jitter_objective": False,
    "lm_best": False,
    "own_init": False,
    "current_params": False,
    "bd_ll": False,
    "hd_ll": False,
    "joint": False,
    "no_floor": False,
    "alt_emission_parameterization": "free",
    "annealing": False,
    "emission_lambda": 1.0,
    "null_emission_parameterization": "free",
    "null_majority": None,
    "inner_iters": 275,
    "repulsion_optimizer": "lm",
    "lm_damping": 1.0,
    "silhouette_threshold": 0.5,
    "n_clusters": 2,
    "best_paths": 1,
    "correct_transition": None,
    "dirichlet_mean": False,
    "prior_init_probs": False,
    "topologies": None,
    "kde": None,
    "kde_loo": None,
    "kde_h": None,
    "kde_iter": None,
    "kde_inner": 0,
    "kde_tol": 1e-3,
}


def uses_lm(null_np, alt_np, optimizer):
    return "null-alt-equal-num" in (null_np, alt_np) or ("repulsion" in (null_np, alt_np) and optimizer == "lm")


TOPOLOGY_NAMES = ("ABBA", "BABA", "AABB")
SIGNAL_MODES = ("snr-max", "snr-avg", "signal-max", "signal-avg")
ALL_NULL_SEGMENT = "all-null"
ALL_NULL_PATTERN = "n1"
SHUFFLE_NULL_SEGMENT = "shuffle-null"
INC_SUFFIX = "_inc"


def shuffle_null_fasta(fasta, shuffle=None):
    import pathlib
    p = pathlib.Path(fasta)
    ext = next((e for e in FASTA_EXTS if p.name.endswith(e)), None)
    if ext is None:
        return p, False
    stem = p.name[:-len(ext)]
    is_inc = stem.endswith(INC_SUFFIX)
    base_stem = stem[:-len(INC_SUFFIX)] if is_inc else stem
    base, inc = p.with_name(base_stem + ext), p.with_name(base_stem + INC_SUFFIX + ext)
    if not (base.is_file() and inc.is_file()):
        return p, False
    if shuffle is None:
        shuffle = not is_inc
    return (base, True) if shuffle else (inc, False)


def write_null_order(fasta, out_dir):
    import pathlib
    p = pathlib.Path(fasta)
    ext = next((e for e in FASTA_EXTS if p.name.endswith(e)), None)
    if ext is None:
        return None
    stem = p.name[:-len(ext)]
    is_inc = stem.endswith(INC_SUFFIX)
    src = p.with_name((stem[:-len(INC_SUFFIX)] if is_inc else stem) + ".null_order")
    if not src.is_file():
        return None
    order = src.read_text().strip()
    if is_inc:
        order = "".join(f"n{i}" for i in sorted(int(n) for n in re.findall(r'n(\d+)', order)))
    dst = pathlib.Path(out_dir) / NULL_ORDER_FILENAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.read_text().strip() != order:
        dst.write_text(order + "\n")
    return dst
TOPOLOGIES_HELP = ("Fit Null/Outlier Gaussians on only these score columns, e.g. "
                   "'--topologies ABBA AABB' or 'ABBA,AABB' (default: all of ABBA BABA AABB). "
                   "Or one 1D per-window signal (--site only): snr-max = mean(d_max)/std(d_max), "
                   "snr-avg = mean(d_avg)/std(d_avg) (mean/std over the window's sites), signal-max = mean(d_max), signal-avg = mean(d_avg), with per-site "
                   "d_max = AABB - max(ABBA, BABA), d_avg = AABB - (ABBA + BABA)/2.")


def normalize_topologies(value):
    if not value:
        return None
    tokens = [value] if isinstance(value, str) else value
    raw = [t for tok in tokens for t in tok.split(",") if t]
    signals = {t.lower() for t in raw if t.lower() in SIGNAL_MODES}
    if signals:
        if len(raw) != 1:
            raise ValueError(f"{', '.join(SIGNAL_MODES)} can't be combined with other topologies")
        return signals.pop()
    wanted = {t.upper() for t in raw}
    unknown = wanted - set(TOPOLOGY_NAMES)
    if unknown or not wanted:
        raise ValueError(f"pick from {', '.join(TOPOLOGY_NAMES + SIGNAL_MODES)} (got {', '.join(sorted(unknown)) or 'none'})")
    if len(wanted) == len(TOPOLOGY_NAMES):
        return None
    return ",".join(t for t in TOPOLOGY_NAMES if t in wanted)


def signal_of_topologies(value):
    return value if value in SIGNAL_MODES else None


class TopologiesAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        try:
            value = normalize_topologies(values)
        except ValueError as e:
            parser.error(f"{option_string}: {e}")
        setattr(namespace, self.dest, value)
        namespace.signal = signal_of_topologies(value)
PHLAG_SEGMENT_BARE_VALUES = {"correct_transition": "auto", "kde": "post", "kde_loo": "post"}


KDE_MODES = ("post", "hmm", "first", "likelihood")


def kde_mode(args):
    return args.kde or args.kde_loo


class KdeAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        namespace.kde = namespace.kde_loo = None
        setattr(namespace, self.dest, values)


def kde_option(value):
    if value in KDE_MODES:
        return value
    try:
        scale = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid --kde '{value}' ({', '.join(KDE_MODES)} or a positive bandwidth scale)")
    if not scale > 0:
        raise argparse.ArgumentTypeError(f"--kde bandwidth scale must be > 0, got {value}")
    return f"{scale:g}"


def kde_h_option(value):
    try:
        h = float(value)
    except ValueError:
        h = 0.0
    if not 0 < h < float("inf"):
        raise argparse.ArgumentTypeError(f"KDE bandwidth must be a number > 0, got '{value}'")
    return h


def kde_tol_option(value):
    try:
        tol = float(value)
    except ValueError:
        tol = 0.0
    if not 0 < tol < float("inf"):
        raise argparse.ArgumentTypeError(f"--kde-tol must be a number > 0, got '{value}'")
    return tol


def rewrite_kde_h(argv):
    argv = [str(t) for t in argv]
    if not any(t.split("=")[0] in ("--kde", "--kde-loo") for t in argv):
        return argv
    out = []
    for tok, following in zip(argv, [*argv[1:], ""]):
        m = re.fullmatch(r"-h=?(.*)", tok)
        try:
            float(m and (m.group(1) or following) or "")
        except ValueError:
            out.append(tok)
            continue
        out += ["--kde-h"] + ([m.group(1)] if m.group(1) else [])
    return out


DEFAULT_RHO, DEFAULT_BETA = 0.9, 4.0


def fill_prior(args, multi=False):
    has_beta = args.beta is not None or args.beta_prime is not None
    if args.rho is None and has_beta:
        args.rho = [DEFAULT_RHO] if multi else DEFAULT_RHO
    elif args.rho is not None and not has_beta:
        args.beta = [DEFAULT_BETA] if multi else DEFAULT_BETA


OUTER_STEP = 5


def legacy_inner_iters(n_iters):
    return OUTER_STEP * n_iters * (n_iters + 1) // 2


def em_schedule(inner_iters):
    schedule = []
    while inner_iters > 0:
        schedule.append(min(OUTER_STEP * (len(schedule) + 1), inner_iters))
        inner_iters -= schedule[-1]
    return schedule


def kde_switch_step(args):
    if kde_mode(args) == "first":
        return min(OUTER_STEP, args.inner_iters)
    if args.kde_iter is None:
        return None
    return legacy_inner_iters(args.kde_iter) + max((args.kde_inner or 0) - 1, 0)


def inner_iters_option(value):
    from .caster import int_or_abbrev
    try:
        n = int_or_abbrev(value)
    except (ValueError, argparse.ArgumentTypeError):
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"-l must be an integer >= 1, got '{value}'")
    return n


class RemovedItersAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        hint = f" (-L {values} = -l {legacy_inner_iters(int(values))})" if str(values).isdigit() else ""
        parser.error(f"{option_string} was replaced by -l, the total number of inner EM steps{hint}")


def normalize_kde_args(args, parser):
    mode = kde_mode(args)
    flag = "--kde-loo" if args.kde_loo else "--kde"
    if mode != "likelihood" or args.kde_tol is None:
        args.kde_tol = PHLAG_SEGMENT_DEFAULTS["kde_tol"]
    if not mode:
        args.kde_h = args.kde_iter = None
        args.kde_inner = 0
        return
    if args.kde_h is not None and mode not in KDE_MODES:
        parser.error(f"-h sets the KDE bandwidth itself; drop the Silverman scale from {flag} {mode}")
    if args.kde_iter is not None:
        if mode != "post":
            parser.error(f"-Lk needs bare {flag}, not {flag} {mode}")
        if args.kde_iter < 0:
            parser.error(f"-Lk must be >= 0, got {args.kde_iter}")
    if args.kde_inner:
        if args.kde_iter is None:
            parser.error("-lk needs -Lk")
        most = 5 * (args.kde_iter + 1)
        if not 0 < args.kde_inner <= most:
            parser.error(f"-lk must be between 0 and {most} (inner steps of outer iteration {args.kde_iter + 1}), got {args.kde_inner}")
    if args.kde_iter is not None and kde_switch_step(args) > args.inner_iters:
        parser.error(f"the KDE switch (-Lk/-lk) is after EM step {kde_switch_step(args)}, but -l runs only {args.inner_iters}")

ANCHORED_NP = ("null-alt-zero", "null-alt-equal", "null-alt-equal-num", "null-alt-num", "bl-anchor")


def null_majority_default(null_np):
    return null_np not in ANCHORED_NP
_NAMED_SEGMENTS = {
    "var2x": ("double_variance_init", True),
    "repulsion": ("alt_emission_parameterization", "repulsion"),
    "annealing": ("annealing", True),
    "null-majority": ("null_majority", True),
    "no-null-majority": ("null_majority", False),
    "null-alt-zero": ("null_emission_parameterization", "null-alt-zero"),
    "null-alt-equal": ("null_emission_parameterization", "null-alt-equal"),
    "null-alt-equal-num": ("null_emission_parameterization", "null-alt-equal-num"),
    "null-alt-num": ("null_emission_parameterization", "null-alt-num"),
    "bl-anchor": ("null_emission_parameterization", "bl-anchor"),
}


def phlag_segment_value(args, dest):
    value = args.get(dest) if isinstance(args, dict) else getattr(args, dest, None)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return PHLAG_SEGMENT_DEFAULTS[dest] if value is None else value


def phlag_param_segment(dest, value):
    for seg, (seg_dest, seg_value) in _NAMED_SEGMENTS.items():
        if dest == seg_dest and value == seg_value:
            return seg
    if dest == "emission_lambda":
        return f"lam{value}"
    name = dest.replace("_", "-")
    if value is True or value == PHLAG_SEGMENT_BARE_VALUES.get(dest):
        return name
    value = re.sub(r"[\s/]+", ",", str(value).strip())
    return f"{name}={value}"


def get_phlag_param_segments(args):
    """
    Phlag-param directory segments, in store/phlag's order:
    <dist_type>[/rho<X>_beta[prime]<Y>][/var2x][/repulsion][/annealing][/lam<X>]
    then '<flag>[=<value>]' for every other PHLAG_SEGMENT_DEFAULTS flag off its default.
    """
    segments = [getattr(args, "model_design", None) or "gaussian"]
    rho, beta = getattr(args, "rho", None), getattr(args, "beta", None)
    beta_prime = getattr(args, "beta_prime", None)
    if rho is not None and beta is not None:
        segments.append(f"rho{float(rho)}_beta{float(beta)}")
    elif rho is not None and beta_prime is not None:
        segments.append(f"rho{float(rho)}_betaprime{float(beta_prime)}")
    for dest, default in PHLAG_SEGMENT_DEFAULTS.items():
        value = phlag_segment_value(args, dest)
        if dest == "null_majority" and value == null_majority_default(phlag_segment_value(args, "null_emission_parameterization")):
            continue
        if value != default:
            segments.append(phlag_param_segment(dest, value))
    return segments


def parse_phlag_param_segment(seg):
    """Inverse of get_phlag_param_segments for one non-dist segment: a
    {dest: value} dict, or None if seg isn't a phlag-param segment."""
    m = re.fullmatch(r"rho([-\d.eE+]+)_beta(prime)?([-\d.eE+]+)", seg)
    if m:
        return {"rho": float(m.group(1)), "beta_prime" if m.group(2) else "beta": float(m.group(3))}
    m = re.fullmatch(r"lam([-\d.eE+]+)", seg)
    if m:
        return {"emission_lambda": float(m.group(1))}
    if seg in _NAMED_SEGMENTS:
        return dict([_NAMED_SEGMENTS[seg]])
    if seg in ("eps-fix", "no-eps"):
        return {}
    name, sep, raw = seg.partition("=")
    dest = name.replace("-", "_")
    if dest == "n_iters" and raw.isdigit():
        return {"inner_iters": legacy_inner_iters(int(raw))}
    if dest not in PHLAG_SEGMENT_DEFAULTS:
        return None
    default = PHLAG_SEGMENT_DEFAULTS[dest]
    if not sep:
        if isinstance(default, bool):
            return {dest: True}
        return {dest: PHLAG_SEGMENT_BARE_VALUES[dest]} if dest in PHLAG_SEGMENT_BARE_VALUES else None
    if dest in ("mle_eps", "kde_h"):
        return {dest: float(raw)}
    if dest == "kde_iter":
        return {dest: int(raw)}
    return {dest: raw if default is None else type(default)(raw)}


def get_simulation_categories(sim_name):
    """
    Categorizes a simulation name or path into two subdirectory levels.
    Returns (level1, level2) or () if not a recognized 10X/recombination/admixture simulation.

    Always prefer passing a full path over a bare node name: the bare-stub
    fallbacks at the end map names like 'N717'/'N228' to a single fixed category,
    but those node names are reused across several category directories on disk,
    so a bare stub is genuinely ambiguous and the fallback will silently pick one.

    10X:
      up: '10X_up', '10X/up', 'Nyctibiidae', 'N497', 'N544', 'N554', 'N716' -> ('10X', 'up')
      down: '10X_down', '10X/down', 'N109', 'N498', 'N717' -> ('10X', 'down')

    recombination:
      up: 'recombination_up', 'recombination/up', 'recombination_increase' -> ('recombination', 'up')
      down: 'recombination_down', 'recombination/down', 'recombination_suppression', 'N252' -> ('recombination', 'down')

    admixture:
      'admixture', or ('rate' and 'time') -> ('admixture', 'low' if time < 3.5 else 'high')
      Time is read by get_admixture_divergence_time() and compared against
      ADMIXTURE_DIVERGENCE_THRESHOLD_MYR; an unreadable/absent time falls back to 'low'.
    """
    s = str(sim_name)
    if "10X_down" in s or "10X/down" in s:
        return ("10X", "down")
    elif "10X_up" in s or "10X/up" in s:
        return ("10X", "up")
    elif "recombination_down" in s or "recombination/down" in s or "recombination_suppression" in s:
        return ("recombination", "down")
    elif "recombination_up" in s or "recombination/up" in s or "recombination_increase" in s:
        return ("recombination", "up")
    elif "admixture" in s or ("rate" in s and "time" in s):
        t_val = get_admixture_divergence_time(s)
        sub2 = "low" if (t_val is None or t_val < ADMIXTURE_DIVERGENCE_THRESHOLD_MYR) else "high"
        return ("admixture", sub2)
    elif "10X" in s:
        if "down" in s or any(k in s for k in ["N109", "N498", "N717"]):
            return ("10X", "down")
        if "up" in s or any(k in s for k in ["Nyctibiidae", "N497", "N544", "N554", "N716"]):
            return ("10X", "up")
    elif "recombination" in s:
        if re.search(r'(?<![A-Za-z])down(?![A-Za-z])', s) or "suppression" in s or "N252" in s:
            return ("recombination", "down")
        if re.search(r'(?<![A-Za-z])up(?![A-Za-z])', s) or "increase" in s:
            return ("recombination", "up")
    # Check node stubs
    if any(k in s for k in ["Nyctibiidae", "N497", "N544", "N554", "N716"]):
        return ("10X", "up")
    if any(k in s for k in ["N109", "N498", "N717"]):
        return ("10X", "down")
    if "N252" in s:
        return ("recombination", "down")
    return ()

def convert_pattern_to_interval(pattern_str):
    """
    Converts a pattern string (which may be a string pattern like 'n1n2n3n4n5n6a1a2a3n8n10n11'
    or 'n4n6n3n8n9a3a1a2n1n10n12n2_45-55') into an interval representation (e.g. '45-55').
    """
    if not pattern_str:
        return ""
    import re
    s = str(pattern_str).strip()

    # 1. Check for trailing explicit interval suffix e.g. '_45-55', ';45-55', '45-55'
    m_suffix = re.search(r'(?:^|[;_,])(\d+-\d+(?:[;_,]\d+-\d+)*)$', s)
    if m_suffix:
        return m_suffix.group(1)

    # 2. Check if string is already a pure interval (e.g., '45-55', '1-6,7-9,10-11', '37-62,80-85')
    if re.fullmatch(r'\d+-\d+(?:[;_,]\d+-\d+)*', s):
        return s

    # 3. Check for aXXk-aYYk_ZZM format
    m_ak = re.search(r'a(\d+)k-a(\d+)k_(\d+)M', s, re.IGNORECASE)
    if m_ak:
        start_k = int(m_ak.group(1))
        end_k = int(m_ak.group(2))
        total_m = int(m_ak.group(3))
        start_pct = int(round((start_k * 1000) / (total_m * 1000000) * 100))
        end_pct = int(round((end_k * 1000) / (total_m * 1000000) * 100))
        return f"{start_pct}-{end_pct}"

    # 4. Handle token patterns containing 'a' and 'n' (e.g. 'n1n2n3n4n5n6a1a2a3n8n10n11')
    if re.search(r'[an]\d+', s, re.IGNORECASE):
        # General conversion via parse_pattern_string
        try:
            blocks, anomaly_intervals, total_span = parse_pattern_string(s)
            if anomaly_intervals and total_span:
                parts = []
                for start_bp, end_bp in anomaly_intervals:
                    start_pct = int(round((start_bp / total_span) * 100))
                    end_pct = int(round((end_bp / total_span) * 100))
                    parts.append(f"{start_pct}-{end_pct}")
                if parts:
                    return ",".join(parts)
        except Exception:
            pass

    return s

def locus_dir(path):
    import re
    import pathlib
    path = pathlib.Path(path)
    variant_segments = {"site", *SIGNAL_MODES, "ilr", "normalize", "norm-eps", "exp-minus", ALL_NULL_SEGMENT, SHUFFLE_NULL_SEGMENT}
    while path.name in variant_segments or re.fullmatch(r'[cw]\d+[km]?_s\d+[km]?\w*', path.name):
        path = path.parent
    return path


def get_locus_description(file_path):
    """
    Extracts a full locus description (branch, params, change/pattern, category, window/step size)
    from a file path or filename, matching Caster's scatter plot locus format.
    e.g. 'N482_N477_rate090-time2599554_45-55_admixture_w50k_s1k'
    """
    if not file_path:
        return ""
    import re
    import pathlib

    file_path = pathlib.Path(file_path)
    parts = locus_dir(file_path.parent).parts + (file_path.name,)

    w_s_part = None
    cat_part = None
    sim_part = None
    pattern_stem = None

    for idx, p in enumerate(parts):
        if re.fullmatch(r'c\d+[km]?_s\d+[km]?\w*', p):
            continue
        if re.match(r'w\w+_s\w+', p):
            w_s_part = p
        elif p in ['admixture', '10X', 'recombination']:
            cat_part = p
            if idx + 1 < len(parts) and parts[idx + 1] in ['up', 'down', 'low', 'high']:
                cat_part = f"{p}_{parts[idx + 1]}"
        elif p not in ['scores.tsv', 'report.tsv', 'caster', 'phlag', 'store', 'gaussian', 'gmm', 'low', 'high', 'up', 'down', 'simulations']:
            if '_' in p or 'N' in p or 'Nyctibiidae' in p or 'Strigiformes' in p:
                if not sim_part and not re.match(r'^\d+-\d+(?:[;_,]\d+-\d+)*$', p):
                    sim_part = clean_locus_name(p)

    # scores.tsv (the only kind of path ever passed in here) sits directly in
    # its pattern directory, which sits directly in its simulation directory
    # -- a fixed two-level offset from the filename, regardless of how many
    # caster/<category>/<subcategory>/<base> segments come before it.
    if len(parts) >= 2:
        candidate = clean_locus_name(parts[-2])
        if candidate not in ['low', 'high', 'up', 'down', 'admixture', '10X', 'recombination', 'gaussian', 'gmm', 'simulations', 'caster']:
            if re.match(r'^\d+-\d+(?:[;_,]\d+-\d+)*$', candidate) or 'a' in candidate.lower() or 'n' in candidate.lower():
                pattern_stem = candidate
            elif not sim_part:
                sim_part = candidate
    if len(parts) >= 3 and not sim_part:
        candidate2 = clean_locus_name(parts[-3])
        if candidate2 not in ['low', 'high', 'up', 'down', 'admixture', '10X', 'recombination', 'gaussian', 'gmm', 'simulations', 'caster']:
            sim_part = candidate2

    locus_tokens = []
    if sim_part:
        locus_tokens.append(clean_locus_name(sim_part))
    if pattern_stem and pattern_stem != sim_part:
        locus_tokens.append(convert_pattern_to_interval(pattern_stem))
    if cat_part and (not sim_part or cat_part not in sim_part):
        locus_tokens.append(cat_part)
    if w_s_part:
        locus_tokens.append(w_s_part)

    if locus_tokens:
        return "_".join(filter(None, locus_tokens))
    return clean_locus_name(file_path.stem)

def parse_filename_to_dir_structure(filename):
    """
    Parses a filename like 'null-neoaves_alt-Nyctibiidae_10X_up_n1n8a1n5_0_2m_w50k_s1k'
    or 'null-neoaves_alt-Nyctibiidae_10X_up_1-6,7-9,10-11_w50k_s1k'
    Returns a dict with 'null', 'alt', 'pattern', 'locus', 'window_step'.
    """
    import re
    pattern_regex = r'((?:[a-zA-Z0-9;_-]+[;_,])?(?:[an]?\d+-[an]?\d+[;_,]?)+|(?:[an]\d+)+|\d+-\d+(?:[;_,]\d+-\d+)*)'
    # Fallback structure
    m = re.search(r'null-(.*?)_alt-(.*?)_' + pattern_regex + r'_(\d+_\d+m)_(w\w+_s\w+)', filename)
    if m:
        alt_name = m.group(2)
        short_alt = get_short_sim_name(alt_name)
        cats = get_simulation_categories(alt_name)
        cat_prefix = f"{cats[0]}/{cats[1]}/" if cats else ""
        pattern_val = convert_pattern_to_interval(m.group(3))
        return {
            "null": m.group(1),
            "alt": alt_name,
            "pattern": pattern_val,
            "locus": m.group(4),
            "window_step": m.group(5),
            "relative_dir": f"{m.group(5)}/{cat_prefix}{short_alt}/{pattern_val}",
            "relative_dir_no_window": f"{cat_prefix}{short_alt}/{pattern_val}",
        }
    # Attempt parsing without locus chunk
    m2 = re.search(r'null-(.*?)_alt-(.*?)_' + pattern_regex + r'_(w\w+_s\w+)', filename)
    if m2:
        alt_name = m2.group(2)
        short_alt = get_short_sim_name(alt_name)
        cats = get_simulation_categories(alt_name)
        cat_prefix = f"{cats[0]}/{cats[1]}/" if cats else ""
        pattern_val = convert_pattern_to_interval(m2.group(3))
        return {
            "null": m2.group(1),
            "alt": alt_name,
            "pattern": pattern_val,
            "window_step": m2.group(4),
            "relative_dir": f"{m2.group(4)}/{cat_prefix}{short_alt}/{pattern_val}",
            "relative_dir_no_window": f"{cat_prefix}{short_alt}/{pattern_val}",
        }
    return None

def get_repo_root():
    import os
    import pathlib
    override = os.environ.get("PHLAG_REPO_ROOT")
    if override:
        return pathlib.Path(override)
    return pathlib.Path(__file__).resolve().parent.parent


def get_out_root():
    return get_repo_root() / "store" / "out" / "msa"


def get_out_relative_parts(parts):
    parts = tuple(parts)
    if "out" not in parts:
        return None
    rel = parts[len(parts) - parts[::-1].index("out"):]
    return rel[1:] if rel[:1] == ("msa",) else rel


def get_data_dir():
    """
    Returns the user data output directory where scores and HMM state files should be stored.
    Checks CONNECTION_DIR environment variable or .env file first, then defaults to /drive2/iang if present.
    Raises if neither is available -- there is no repo-relative fallback.
    """
    import os
    import pathlib
    conn_env = os.environ.get("CONNECTION_DIR")
    if not conn_env:
        try:
            env_file = get_repo_root() / ".env"
            if env_file.exists():
                for line in env_file.read_text().splitlines():
                    line = line.strip()
                    if line.startswith("CONNECTION_DIR="):
                        conn_env = line.split("=", 1)[1].strip().strip("\"'")
                        break
        except Exception:
            pass

    if conn_env:
        return pathlib.Path(conn_env)

    drive2_dir = pathlib.Path("/drive2/iang")
    if drive2_dir.exists():
        return drive2_dir

    raise RuntimeError(
        "CONNECTION_DIR is not set (env var or .env) and /drive2/iang does not exist. "
        "Set CONNECTION_DIR to the shared data directory."
    )


def get_phlag_output_base(base_path=None):
    """
    Ensures that output paths do not duplicate 'phlag/phlag' when base_path already ends with 'phlag'.
    """
    import pathlib
    if base_path is None:
        base_path = get_data_dir()
    p = pathlib.Path(base_path)
    if p.name.lower() == "phlag":
        return p
    return p / "phlag"


def find_mapping_file(leaf_dir):
    """
    Finds the single population mapping file (neoaves_*_mapping.tsv, falling back to
    *_mapping.tsv) directly inside a simulation leaf directory.
    Returns (mapping_path, None) if exactly one is found, else (None, reason).
    """
    import pathlib
    leaf_dir = pathlib.Path(leaf_dir)
    mapping_candidates = sorted(leaf_dir.glob("neoaves_*_mapping.tsv")) or sorted(leaf_dir.glob("*_mapping.tsv"))
    if len(mapping_candidates) == 0:
        return None, "no mapping file found"
    if len(mapping_candidates) > 1:
        return None, f"ambiguous mapping files ({len(mapping_candidates)} found)"
    return mapping_candidates[0], None


def resolve_input_file(path_input, default_subdirs=None, default_exts=None):
    """
    Resolves a user-provided file or directory path flexibly.
    Supports absolute paths, relative paths, filenames without directory,
    stem names without extension, directory names containing fasta files,
    and automatic searches within repo store/msa/simulations directories.
    """
    import pathlib

    if path_input is None:
        return None

    path_obj = pathlib.Path(path_input)

    # 1. Direct path check (file exists)
    if path_obj.exists() and path_obj.is_file():
        return path_obj.resolve()

    # 2. Build candidate filenames
    candidates = []
    if path_obj.suffix:
        candidates.append(path_obj)
    else:
        if default_exts:
            for ext in default_exts:
                if not ext.startswith("."):
                    ext = "." + ext
                candidates.append(pathlib.Path(str(path_obj) + ext))
        else:
            candidates.extend([
                pathlib.Path(str(path_obj) + ".fa"),
                pathlib.Path(str(path_obj) + ".fasta"),
                pathlib.Path(str(path_obj) + ".tsv"),
                pathlib.Path(str(path_obj) + ".txt"),
            ])

    # Direct candidate checks relative to CWD
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()

    # 3. Build search directories
    repo_root = get_repo_root()
    data_dir = get_data_dir()

    search_bases = [
        pathlib.Path.cwd(),
        data_dir,
        repo_root,
        repo_root / "connection_dir",
        repo_root / "connection_dir" / "simulations",
        repo_root / "store",
        repo_root / "test",
        pathlib.Path.cwd() / "test",
        pathlib.Path("/drive2/iang"),
    ]

    if default_subdirs is None:
        default_subdirs = [
            "store/msa/concat", "store/msa", "store", 
            "msa/concat", "msa", "concat", "simulations"
        ]

    search_dirs = []
    for base in search_bases:
        if base.exists():
            search_dirs.append(base)
            for s in default_subdirs:
                sub_path = base / s
                if sub_path.exists():
                    search_dirs.append(sub_path)
            try:
                for sim_sub in list(base.glob("simulations/*/*/*/concat")) + list(base.glob("simulations/*/concat")):
                    if sim_sub.is_dir():
                        search_dirs.append(sim_sub)
            except Exception:
                pass

    seen_dirs = set()
    unique_dirs = []
    for d in search_dirs:
        try:
            resolved_d = d.resolve()
            if resolved_d not in seen_dirs:
                seen_dirs.add(resolved_d)
                unique_dirs.append(d)
        except Exception:
            pass

    for cand in candidates:
        cand_name = cand.name
        for sdir in unique_dirs:
            check_path = sdir / cand_name
            if check_path.exists() and check_path.is_file():
                return check_path.resolve()

    # 5. Directory resolution
    clean_name = path_obj.name
    if clean_name.startswith("alt-"):
        clean_name = clean_name[4:]
    parts = clean_name.rsplit("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        clean_name = parts[0]

    cats = get_simulation_categories(clean_name) or get_simulation_categories(path_obj.name)
    short_clean = get_short_sim_name(clean_name)
    short_path_name = get_short_sim_name(path_obj.name)
    names_to_try = []
    for n in [short_clean, short_path_name, clean_name, path_obj.name]:
        if n and n not in names_to_try:
            names_to_try.append(n)

    dir_candidates = [path_obj]
    if cats:
        cat_rel = pathlib.Path(cats[0]) / cats[1]
        for sname in names_to_try:
            dir_candidates.extend([
                repo_root / "connection_dir" / "simulations" / cat_rel / sname,
                data_dir / "simulations" / cat_rel / sname,
                repo_root / "simulations" / cat_rel / sname,
                pathlib.Path("/drive2/iang/simulations") / cat_rel / sname,
            ])
    for sname in names_to_try:
        dir_candidates.extend([
            repo_root / "connection_dir" / "simulations" / sname,
            data_dir / "simulations" / sname,
            data_dir / sname,
            repo_root / "simulations" / sname,
            pathlib.Path("/drive2/iang/simulations") / sname,
        ])
    for dcand in dir_candidates:
        if dcand.exists() and dcand.is_dir():
            concat_dir = dcand / "concat"
            target_dirs = [concat_dir] if (concat_dir.exists() and concat_dir.is_dir()) else [dcand]
            for tdir in target_dirs:
                if tdir.name == "simulated" or tdir.parent.name == "simulated":
                    continue
                files = list(tdir.glob("*.fa")) + list(tdir.glob("*.fasta")) + list(tdir.glob("*.fa.gz"))
                files = [f for f in files if "simulated" not in f.parts]
                if files:
                    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
                    return files[0].resolve()

    return path_obj


def resolve_locus_spec(spec, exts=None):
    """
    Resolves a '<category>/<sub>/<node>/<pattern>' locus spec (e.g.
    'recombination/down/N564/37-62') to that simulation's concat FASTA,
    <simulations root>/<category>/<sub>/<node dir>/concat/<pattern>.fa. <node>
    may be the full directory name or its short form (get_short_sim_name, or
    the leading token before the first '_'). Returns None if spec isn't of
    that shape or no matching FASTA exists.
    """
    import pathlib
    exts = FASTA_EXTS if exts is None else exts
    parts = pathlib.PurePath(str(spec)).parts
    if len(parts) == 3 and parts[0] == NULL_SIM_CATEGORY:
        if null_sim_mapping(parts[1]) is None:
            return None
        for d in _sim_roots():
            for ext in exts:
                cand = d / NULL_SIM_CATEGORY / "concat" / f"{parts[2]}{ext}"
                if cand.is_file():
                    return cand.resolve()
        return None
    if len(parts) != 4:
        return None
    cat, sub, node, pattern = parts
    for d in _locus_node_dirs(cat, sub, node):
        for ext in exts:
            cand = d / "concat" / f"{pattern}{ext}"
            if cand.is_file():
                return cand.resolve()
    return None


FASTA_EXTS = (".fa", ".fasta", ".fa.gz")
NULL_SIM_CATEGORY = "null"


def _sim_roots():
    import pathlib
    roots = [get_repo_root() / "store" / "simulations", get_repo_root() / "simulations", pathlib.Path("/drive2/iang/simulations")]
    try:
        roots.insert(1, get_data_dir() / "simulations")
    except Exception:
        pass
    return roots


def null_sim_mapping(node):
    for cat, sub in sorted(SIM_CATEGORY_PAIRS):
        for d in _locus_node_dirs(cat, sub, node):
            mappings = sorted(d.glob("neoaves_*_mapping.tsv"))
            if mappings:
                return mappings[0].resolve()
    return None


def all_null_order(scores_path):
    import pathlib
    src = pathlib.Path(scores_path)
    local = src.parent / NULL_ORDER_FILENAME
    if local.is_file():
        return local.read_text().strip()
    node = get_simulation_node_name(src)
    mapping = null_sim_mapping(node) if node else None
    if mapping is None:
        return None
    null_order = mapping.parent / "concat" / f"{clean_locus_name(locus_dir(src.parent).name)}.null_order"
    if not null_order.is_file():
        return None
    order = null_order.read_text().strip()
    if SHUFFLE_NULL_SEGMENT in src.parts:
        return order
    return "".join(f"n{i}" for i in sorted(int(n) for n in re.findall(r'n(\d+)', order)))


def all_null_title(scores_path):
    import pathlib
    src = pathlib.Path(scores_path)
    if ALL_NULL_SEGMENT not in src.parts:
        return None
    order = all_null_order(src)
    pattern = locus_dir(src.parent).name
    return f"Null order {order} | Anomaly pattern {pattern}" if order else f"Anomaly pattern {pattern}"


def _is_ordered_null_stem(stem):
    nums = [int(n) for n in re.findall(r'n(\d+)', stem)]
    return bool(nums) and stem == "".join(f"n{n}" for n in nums) and nums == sorted(nums)


def is_null_sim_fasta(fasta_file):
    import pathlib
    d = pathlib.Path(fasta_file).parent
    if d.name == "concat" or d.name.startswith("concat_"):
        d = d.parent
    return d.name == NULL_SIM_CATEGORY and d.parent.name == "simulations"


def _locus_node_dirs(cat, sub, node):
    for root in _sim_roots():
        level = root / cat / sub
        if not level.is_dir():
            continue
        node_dirs = sorted(
            (d for d in level.iterdir() if d.is_dir()),
            key=lambda d: (d.name != node, get_short_sim_name(d.name) != node, d.name.split("_")[0] != node),
        )
        for d in node_dirs:
            if d.name == node or get_short_sim_name(d.name) == node or d.name.split("_")[0] == node:
                yield d


def expand_node_spec(spec):
    import pathlib
    parts = pathlib.PurePath(str(spec)).parts
    if pathlib.Path(spec).exists():
        return None
    if len(parts) == 2 and parts[0] == NULL_SIM_CATEGORY:
        stems = sorted({f.name[:-len(ext)] for root in _sim_roots() for ext in FASTA_EXTS
                        for f in (root / NULL_SIM_CATEGORY / "concat").glob(f"*{ext}")
                        if _is_ordered_null_stem(f.name[:-len(ext)])})
        return [str(pathlib.PurePath(*parts, s)) for s in stems] if stems and null_sim_mapping(parts[1]) else None
    if len(parts) == 1:
        expanded = [s for cat, sub in sorted(SIM_CATEGORY_PAIRS)
                    for s in (expand_node_spec(pathlib.PurePath(cat, sub, parts[0])) or [])]
        return expanded or None
    if len(parts) == 2:
        expanded = [str(pathlib.PurePath(cat, sub, *parts)) for cat, sub in sorted(SIM_CATEGORY_PAIRS)
                    if resolve_locus_spec(pathlib.PurePath(cat, sub, *parts)) is not None]
        return expanded or None
    if len(parts) != 3:
        return None
    for d in _locus_node_dirs(*parts):
        patterns = sorted({f.name[:-len(ext)] for ext in FASTA_EXTS for f in (d / "concat").glob(f"*{ext}") if not f.name[:-len(ext)].endswith(INC_SUFFIX)})
        if patterns:
            return [str(pathlib.PurePath(*parts, p)) for p in patterns]
    return None


def expand_node_specs(specs):
    return [s for spec in specs for s in (expand_node_spec(spec) or [str(spec)])]


def get_most_recent_file(default_subdirs=None, default_exts=None, exclude_prefixes=None, target_dir_name=None):
    """
    Finds the most recently created or modified file in store/scores, store/msa/concat,
    or specified subdirectories, ignoring report output files.
    """
    import pathlib

    repo_root = get_repo_root()
    data_dir = get_data_dir()

    if exclude_prefixes is None:
        exclude_prefixes = ["report_", "gaussian_", "scores_", "em_", "walkthrough", "implementation_plan"]

    if default_subdirs is None:
        default_subdirs = ["store/scores", "scores", "store/msa/concat", "msa/concat"]

    search_dirs = []
    bases_to_search = [repo_root, pathlib.Path.cwd(), data_dir, pathlib.Path("/drive2/iang")]

    if target_dir_name:
        for base in bases_to_search:
            if base.exists():
                try:
                    for d in base.rglob(target_dir_name):
                        if d.is_dir():
                            search_dirs.append(d)
                except Exception:
                    pass
    
    for s in default_subdirs:
        for base in bases_to_search:
            sp = base / s
            if sp.exists():
                search_dirs.append(sp)

    # Also search recursively in model output directories (store/phlag, phlag, data_dir) for scores files
    for base in [get_phlag_output_base(repo_root / "store" / "phlag"), get_phlag_output_base(data_dir), repo_root / "phlag", data_dir]:
        if base.exists():
            try:
                for score_file in base.rglob("scores.tsv"):
                    if score_file.is_file():
                        search_dirs.append(score_file.parent)
                for score_file in base.rglob("*.tsv"):
                    if score_file.is_file() and not any(score_file.name.startswith(p) for p in exclude_prefixes):
                        search_dirs.append(score_file.parent)
            except Exception:
                pass

    seen_dirs = set()
    newest_file = None
    newest_mtime = -1.0

    for d in search_dirs:
        try:
            resolved_d = d.resolve()
            if target_dir_name and resolved_d.name != target_dir_name:
                continue
            if resolved_d in seen_dirs:
                continue
            seen_dirs.add(resolved_d)

            for item in d.iterdir():
                if item.is_file():
                    fname = item.name
                    if exclude_prefixes and any(fname.startswith(p) for p in exclude_prefixes):
                        continue
                    if default_exts and not any(fname.endswith(ext) for ext in default_exts):
                        continue
                    mtime = item.stat().st_mtime
                    if mtime > newest_mtime:
                        newest_mtime = mtime
                        newest_file = item.resolve()
        except Exception:
            pass

    return newest_file


