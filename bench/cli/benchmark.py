"""
Benchmark driver, statistics layer, and Figure-3 rendering.

Three responsibilities live here, kept as separate classes/sections within
this one module (the same pattern ``caster.py`` uses for ``CasterPlotter``
and ``phlag.py`` uses for ``PhlagPlotter``):

  1. ``run_all()`` -- walk the source ``simulations/`` tree and run caster + phlag
     over every complete simulation that has no output yet.
  2. ``BenchmarkStats`` -- discover the finished runs, parse their ``report.tsv``
     files, bin each run into its Figure-3 cell, and aggregate per-cell summaries
     into a ``Figure3Data`` record. Pure computation -- no plotting.
  3. ``BenchmarkFigurePlotter`` -- consumes an already-built ``Figure3Data`` and
     draws it. Pure rendering -- no discovery, parsing, or aggregation.
"""

import ast
import io
import os
import fcntl
import re
import sys
import json
import time
import math
import shutil
import pathlib
import datetime
import argparse
import contextlib
import subprocess
from concurrent.futures import ThreadPoolExecutor

from zoneinfo import ZoneInfo

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from tqdm import tqdm

RED = "\033[91m"
RESET = "\033[0m"

# Total core budget shared across however many sibling `benchmark --create`
# invocations bench/cli/batch.sh's outer `xargs -P` is running concurrently
# (passed down as PHLAG_BENCH_JOBS) -- this process's own inner worker count
# is scaled down so outer_jobs * inner_workers stays <= this.
TOTAL_CORE_BUDGET = 80


def inner_worker_cap(pending, cores=1):
    if os.environ.get("PHLAG_JOBSERVER"):
        return min(pending, max(1, TOTAL_CORE_BUDGET // cores))
    outer_jobs = max(1, int(os.environ.get("PHLAG_BENCH_JOBS", "1")))
    return min(pending, max(1, TOTAL_CORE_BUDGET // outer_jobs // cores))


# bench/cli/run_batch.py's FIFO preloaded with TOTAL_CORE_BUDGET tokens, shared
# by every sibling benchmark -- each caster/phlag subprocess holds one token,
# so cores freed by a finished run go to whichever run still has work.
@contextlib.contextmanager
def core_token(n=1):
    path = os.environ.get("PHLAG_JOBSERVER")
    if not path:
        yield
        return
    fd = os.open(path, os.O_RDWR)
    try:
        with open(f"{path}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            got = 0
            while got < n:
                got += len(os.read(fd, n - got))
        try:
            yield
        finally:
            os.write(fd, b"+" * n)
    finally:
        os.close(fd)


def report_progress(done, total):
    path = os.environ.get("PHLAG_PROGRESS_FILE")
    if not path:
        return
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        fh.write(f"{done} {total}\n")
    os.replace(tmp, path)

DEFAULT_DIST_TYPE = "gaussian"
DEFAULT_WINDOW_SIZE = 10000
DEFAULT_STEP_SIZE = 10000

TOPOLOGY_NAMES = ["ABBA", "BABA", "AABB"]
RELERR_STATES = ["Null", "Alt"]

# Upper-triangle entries of the 3x3 (ABBA/BABA/AABB) gt_stats covariance
# matrix -- diagonal (variance) as var_<topo>, off-diagonal as
# cov_<topo1>_<topo2>, matching TOPOLOGY_NAMES order.
TOPO_VAR_COV_COLUMNS = [
    "var_ABBA", "var_BABA", "var_AABB",
    "cov_ABBA_BABA", "cov_ABBA_AABB", "cov_BABA_AABB",
]

# Within-window mean/variance: spread of the raw per-site topology scores
# WITHIN a single window, averaged across windows -- distinct from
# TOPO_VAR_COV_COLUMNS above, which is the BETWEEN-window covariance
# (spread of whole-window values across the file). Only populated for
# non-overlapping dstar windows (see write_ground_truth_stats).
TOPO_WITHIN_COLUMNS = [f"within_mean_{t}" for t in TOPOLOGY_NAMES] + [f"within_var_{t}" for t in TOPOLOGY_NAMES]

DEFAULT_CONCAT_PATTERNS = ["37-62", "40-60", "42-57", "45-55", "47-52", "49-51"]



COL_RECOMBINATION_INCREASE = "recombination increase"
COL_RECOMBINATION_SUPPRESSION = "recombination suppression"
COL_POPSIZE_INCREASE = "population size increase"
COL_POPSIZE_DECREASE = "population size decrease"
COL_ADMIXTURE = "admixture"

CATEGORY_TO_COLUMN = {
    ("recombination", "up"): COL_RECOMBINATION_INCREASE,
    ("recombination", "down"): COL_RECOMBINATION_SUPPRESSION,
    ("10X", "up"): COL_POPSIZE_INCREASE,
    ("10X", "down"): COL_POPSIZE_DECREASE,
    ("admixture", "low"): COL_ADMIXTURE,
    ("admixture", "high"): COL_ADMIXTURE,
}

FIGURE_COLUMNS = [
    COL_RECOMBINATION_INCREASE,
    COL_RECOMBINATION_SUPPRESSION,
    COL_POPSIZE_INCREASE,
    COL_POPSIZE_DECREASE,
    COL_ADMIXTURE,
]

BRANCH_LENGTH_BIN_EDGES = [
    ("(0,0.1]", 0.0, 0.1),
    ("(0.1,1]", 0.1, 1.0),
    ("(1,5]", 1.0, 5.0),
]
BRANCH_LENGTH_BINS = [label for label, _, _ in BRANCH_LENGTH_BIN_EDGES]

ADMIXTURE_BINS = ["low", "high"]

FRACTION_BIN_EDGES = [
    ("(0,0.1]", 0.0, 0.1),
    ("(0.1,0.25]", 0.1, 0.25),
]
FRACTION_BINS = [label for label, _, _ in FRACTION_BIN_EDGES]

# hd-by-alt-proportion heatmap bin count -- edges are computed per-run from
# the actual observed gt_hd min/max (see BenchmarkStats._compute_hd_bins),
# not fixed over [0, 1], so a run whose separation values cluster in a narrow
# sub-range still gets visually spread across all 6 rows instead of piling
# into one or two.
HD_NUM_BINS = 6

BIN_EDGE_TOL = 0.002

ERRORBAR_KINDS = ("sd", "sem", "ci95")



_RE_STATE_PATH = re.compile(r'^[01](?:,[01])+$')
_RE_CLADE = re.compile(r'^Clade:\s*(.+?)\s*$')
_RE_CLADE_NUMBER = re.compile(r'^Clade number:\s*(.+?)\s*$')
_RE_BRANCH_LENGTH = re.compile(r'^Branch length \(CU[^)]*\):\s*(.+?)\s*$')
_RE_ANOMALY_FRACTION = re.compile(
    r'^Anomaly fraction:\s*([0-9.eE+-]+)(?:\s*\((\d+)\s*/\s*(\d+)\s+windows\))?\s*$'
)
_RE_CONFUSION = re.compile(
    r'^Confusion:\s*TP=(\d+)\s+FP=(\d+)\s+FN=(\d+)\s+TN=(\d+)\s*$'
)
_RE_FLIPPED = re.compile(
    r'^Label polarity flipped for evaluation:\s*(True|False)\s*$', re.IGNORECASE
)
_RE_METRICS = re.compile(
    r'^TPR:\s*([-\d.eE+]+),\s*FPR:\s*([-\d.eE+]+),\s*'
    r'F1:\s*([-\d.eE+]+),\s*Accuracy:\s*([-\d.eE+]+)\s*$'
)
_RE_METRICS_WITH_PRECISION = re.compile(
    r'^TPR:\s*([-\d.eE+]+),\s*FPR:\s*([-\d.eE+]+),\s*Precision:\s*([-\d.eE+]+),\s*'
    r'F1:\s*([-\d.eE+]+),\s*Accuracy:\s*([-\d.eE+]+)\s*$'
)
_RE_METRICS_WITH_PRECISION_AUC = re.compile(
    r'^TPR:\s*([-\d.eE+]+),\s*FPR:\s*([-\d.eE+]+),\s*Precision:\s*([-\d.eE+]+),\s*'
    r'F1:\s*([-\d.eE+]+),\s*Accuracy:\s*([-\d.eE+]+),\s*(?:ROC-)?AUC:\s*([-\d.eE+]+)\s*$'
)
_RE_RELERR_ROW = re.compile(
    r'^(\w+)\s*\t(Null|Alt|Outlier)\s*\t([-\d.eE+]+|nan)\s*\t([-\d.eE+]+|nan)\s*\t([-\d.eE+]+|nan)\s*\t([-\d.eE+]+|nan)(?:\s*\t([-\d.eE+]+|nan))?(?:\s*\t([-\d.eE+]+|nan))?\s*$',
    re.IGNORECASE,
)
_RE_TABLE_HEADER = re.compile(r'^Topology\s*\tState\s*\t.*\t(KL|GTHD)$')
_RE_JOINT_HD_ROW = re.compile(r'^Joint(?:\s*\t-){5}\s*\t([-\d.eE+]+|nan|-)\s*\t([-\d.eE+]+|nan|-)$')
_RE_EM_DIVERGENCE = re.compile(
    r'^em_hd:\s*([-\d.eE+]+)\s*$'
)
_RE_EM_DIVERGENCE_LEGACY_HD_LABEL = re.compile(
    r'^EM divergence \(Hellinger\^2\):\s*([-\d.eE+]+)\s*$'
)
_RE_EM_DIVERGENCE_LEGACY_HELLINGER = re.compile(
    r'^EM divergence \(Hellinger\):\s*([-\d.eE+]+)\s*$'
)
_RE_EM_DIVERGENCE_LEGACY = re.compile(
    r'^EM divergence \(Bhattacharyya\):\s*([-\d.eE+]+)\s*$'
)
_RE_GT_EM_DIVERGENCE = re.compile(
    r'^(?:em_)?gt_hd:\s*([-\d.eE+]+)\s*$'
)
_RE_GT_EM_DIVERGENCE_LEGACY_HD_LABEL = re.compile(
    r'^Ground truth EM divergence \(Hellinger\^2\):\s*([-\d.eE+]+)\s*$'
)
_RE_GT_EM_DIVERGENCE_LEGACY_HELLINGER = re.compile(
    r'^Ground truth EM divergence \(Hellinger\):\s*([-\d.eE+]+)\s*$'
)
_RE_GT_EM_DIVERGENCE_LEGACY = re.compile(
    r'^Ground truth EM divergence \(Bhattacharyya\):\s*([-\d.eE+]+)\s*$'
)
_RE_TRANSITION_MATRIX = re.compile(
    r'^(Ground truth|Viterbi path|Final) transition matrix(?: \(pooled\))?(?: \(after EM\))?:\s*'
    r'\[\[([-\d.eE+]+|nan),\s*([-\d.eE+]+|nan)\],\s*\[([-\d.eE+]+|nan),\s*([-\d.eE+]+|nan)\]\]\s*$'
)
_RE_TRANSITION_ROW = re.compile(
    r'^(Ground truth|Viterbi path|Final) transition matrix(?: \(after EM\))? \((Null|Alt|Outlier) row\):\s*'
    r'\[([-\d.eE+]+|nan),\s*([-\d.eE+]+|nan)\]\s*$'
)
def _report_state(state):
    return "Alt" if state.lower() in ("alt", "outlier") else state.capitalize()


_TRANSITION_ROW_PREFIX = {"Ground truth": "gt_transition", "Viterbi path": "viterbi_transition", "Final": "transition"}
_RE_VIT_EHD = re.compile(r'^Viterbi eHD:\s*(\S+)\s*$')
_RE_GT_EHD = re.compile(r'^Ground truth eHD:\s*(\S+)\s*$')
_RE_CASTER_MTIME = re.compile(r'^Caster source mtime:\s*([\d.eE+]+)\s*$')
_RE_PHLAG_MTIME = re.compile(r'^Phlag source mtime:\s*([\d.eE+]+)\s*$')
_RE_CLIP_ACTIVATIONS = re.compile(
    r'^Gradient clip activations:\s*(\d+)\s*\(rate:\s*([-\d.eE+]+),\s*unsafe:\s*(True|False)\)\s*$'
)
_RE_COV_FLOOR = re.compile(
    r"^Covariance floor:\s*([-\d.eE+]+)\s*\(dims below floor: Null (\d+), Outlier (\d+) of \d+\)\s*$"
)
_RE_BIC = re.compile(
    r'^BIC:\s*([-\d.eE+]+|-?nan|-?inf)\s*\(log-likelihood=([-\d.eE+]+|-?nan|-?inf),\s*'
    r'k=(\d+)\s*trainable params,\s*n=(\d+)\s*windows\)\s*$'
)
# Older reports' "--- Bookkeeping ---"/"--- Fitted parameters ..." section --
# no longer written by phlag.py, but archived reports still carry it, and
# it's the only way to recompute em_hd exactly for those (see parse_report).
_RE_FITTED_MEAN = re.compile(r'^(Null|Alt) fitted mean:\s*(\[.+\])\s*$')
_RE_FITTED_COV = re.compile(r'^(Null|Alt) fitted covariance:\s*(\[\[.+\]\])\s*$')


def gaussian_hellinger2_distance_1d(mu1, var1, mu2, var2, eps=1e-6):
    """
    1D Gaussian squared Hellinger distance -- var1/var2 are variances
    (std**2), bounded [0, 1] (0 = identical distributions, 1 = fully
    separated). Squared (1 - BC) rather than plain Hellinger (sqrt(1 - BC)),
    since sqrt compresses the spread near 1. Algebraically
    hmm.gaussian_hellinger2 reduced to one dimension, kept as a plain-math
    reimplementation here so this module doesn't need a jax dependency just
    for this.
    """
    sigma_avg = 0.5 * (var1 + var2) + eps
    log_coef = 0.25 * math.log(var1 + eps) + 0.25 * math.log(var2 + eps) - 0.5 * math.log(sigma_avg)
    quad = (mu1 - mu2) ** 2 / sigma_avg
    bc = math.exp(log_coef - 0.125 * quad)
    return max(1.0 - bc, 0.0)


def gaussian_hellinger2_distance_nd(mu1, Sigma1, mu2, Sigma2, eps=1e-6):
    """
    General-N Gaussian squared Hellinger distance (numpy), matching
    hmm.gaussian_hellinger2 -- used to recompute em_hd for archived reports
    whose "EM divergence" header line predates the Hellinger-distance
    convention, straight from the joint fitted mean/covariance bookkeeping
    block those older reports still carry.
    """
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


def _parse_branch_length_value(value_str):
    """
    Turns the right-hand side of a 'Branch length (CU...):' header into a float.
    Both emitted forms are handled:
      '0.123456'                                     -> 0.123456
      'N/A (node not found directly in clade_cu.csv)' -> None
    """
    token = (value_str or "").strip().split()
    if not token:
        return None
    head = token[0]
    if head.upper().startswith("N/A"):
        return None
    try:
        return float(head)
    except ValueError:
        return None


def pareto_set_f1(report_path, f1):
    import pandas as pd

    report_path = pathlib.Path(report_path)
    tsv = report_path.with_name("pareto.tsv" if report_path.stem == "report" else f"{report_path.stem}_pareto.tsv")
    if f1 is None or "pareto-knee" not in report_path.parts or not tsv.exists():
        return f1
    df = pd.read_csv(tsv, sep="\t")
    if not {"knee_solution", "F1"} <= set(df):
        return f1
    mean = df.loc[df["knee_solution"].astype(str) == "True", "F1"].mean()
    return float(mean) if np.isfinite(mean) else f1


def parse_report(report_path):
    """
    Parses a phlag report.tsv header block into a plain dict.

    Every key is always present; values are None when the corresponding header
    line is missing, which is the normal state of affairs for reports written
    before the Clade / Anomaly fraction / Confusion / Label polarity lines
    existed. Raises only on unreadable files.
    """
    parsed = {
        "clade_name": None,
        "clade_number": None,
        "branch_length": None,
        "branch_length_present": False,
        "anomaly_fraction": None,
        "n_anomaly_windows": None,
        "n_windows": None,
        "tp": None, "fp": None, "fn": None, "tn": None,
        "label_flipped": None,
        "tpr": None, "fpr": None, "precision": None, "f1": None, "accuracy": None, "auc": None,
        "n_path_entries": None,
        "rel_err": {},
        "ground_truth_stats": {},
        "fitted_null_mean": None, "fitted_null_cov": None,
        "fitted_alt_mean": None, "fitted_alt_cov": None,
        "em_hd": None,
        "gt_hd": None,
        "vit_ehd": None,
        "gt_ehd": None,
        "gt_hd_is_joint": False,
        "topology_hd": {},
        "transition_null_to_null": None, "transition_null_to_alt": None,
        "transition_alt_to_null": None, "transition_alt_to_alt": None,
        "gt_transition_null_to_null": None, "gt_transition_null_to_alt": None,
        "gt_transition_alt_to_null": None, "gt_transition_alt_to_alt": None,
        "viterbi_transition_null_to_null": None, "viterbi_transition_null_to_alt": None,
        "viterbi_transition_alt_to_null": None, "viterbi_transition_alt_to_alt": None,
        "caster_source_mtime": None, "phlag_source_mtime": None,
        "bic": None, "log_likelihood": None, "n_trainable_params": None,
        "clip_activation_count": None, "clip_activation_rate": None, "clip_unsafe": None,
        "cov_floor": None, "cov_floor_dims_null": None, "cov_floor_dims_alt": None,
    }

    table_metric = "KL"
    with open(report_path, "r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            m = _RE_TABLE_HEADER.match(line)
            if m:
                table_metric = m.group(1)
                continue

            m = _RE_JOINT_HD_ROW.match(line)
            if m:
                if m.group(1) != "-":
                    parsed["em_hd"] = float(m.group(1))
                if m.group(2) != "-":
                    parsed["gt_hd"] = float(m.group(2))
                    parsed["gt_hd_is_joint"] = True
                continue

            if _RE_STATE_PATH.match(line):
                parsed["n_path_entries"] = line.count(",") + 1
                break

            m = _RE_METRICS_WITH_PRECISION_AUC.match(line)
            if m:
                parsed["tpr"] = float(m.group(1))
                parsed["fpr"] = float(m.group(2))
                parsed["precision"] = float(m.group(3))
                parsed["f1"] = float(m.group(4))
                parsed["accuracy"] = float(m.group(5))
                parsed["auc"] = float(m.group(6))
                continue

            m = _RE_METRICS_WITH_PRECISION.match(line)
            if m:
                parsed["tpr"] = float(m.group(1))
                parsed["fpr"] = float(m.group(2))
                parsed["precision"] = float(m.group(3))
                parsed["f1"] = float(m.group(4))
                parsed["accuracy"] = float(m.group(5))
                continue

            m = _RE_METRICS.match(line)
            if m:
                parsed["tpr"] = float(m.group(1))
                parsed["fpr"] = float(m.group(2))
                parsed["f1"] = float(m.group(3))
                parsed["accuracy"] = float(m.group(4))
                continue

            m = _RE_CLADE.match(line)
            if m:
                value = m.group(1)
                parsed["clade_name"] = None if value.upper().startswith("N/A") else value
                continue

            m = _RE_CLADE_NUMBER.match(line)
            if m:
                parsed["clade_number"] = m.group(1)
                continue

            m = _RE_BRANCH_LENGTH.match(line)
            if m:
                parsed["branch_length_present"] = True
                parsed["branch_length"] = _parse_branch_length_value(m.group(1))
                continue

            m = _RE_ANOMALY_FRACTION.match(line)
            if m:
                parsed["anomaly_fraction"] = float(m.group(1))
                if m.group(2) is not None:
                    parsed["n_anomaly_windows"] = int(m.group(2))
                    parsed["n_windows"] = int(m.group(3))
                continue

            m = _RE_CONFUSION.match(line)
            if m:
                parsed["tp"] = int(m.group(1))
                parsed["fp"] = int(m.group(2))
                parsed["fn"] = int(m.group(3))
                parsed["tn"] = int(m.group(4))
                continue

            m = _RE_FLIPPED.match(line)
            if m:
                parsed["label_flipped"] = (m.group(1).lower() == "true")
                continue

            m = _RE_RELERR_ROW.match(line)
            if m:
                # New KL-table row shape: one row per (topology, state), no
                # separate mean/std rows any more -- KL is a property of the
                # pair of full Gaussians, not a per-statistic quantity.
                topology, state, _fitted_mean_str, _fitted_std_str, gt_mean_str, gt_std_str, kl_str, gt_hd_str = m.groups()
                if table_metric == "KL" and kl_str is not None and not math.isnan(float(kl_str)):
                    parsed["rel_err"][(topology, _report_state(state))] = float(kl_str)
                elif table_metric == "GTHD" and kl_str is not None:
                    parsed["topology_hd"][topology] = (float(kl_str), float(gt_hd_str))
                try:
                    gt_mean_value = float(gt_mean_str)
                except ValueError:
                    gt_mean_value = None
                if gt_mean_value is not None and not math.isnan(gt_mean_value):
                    parsed["ground_truth_stats"][(topology, _report_state(state), "mean")] = gt_mean_value
                try:
                    gt_std_value = float(gt_std_str)
                except ValueError:
                    gt_std_value = None
                if gt_std_value is not None and not math.isnan(gt_std_value):
                    parsed["ground_truth_stats"][(topology, _report_state(state), "std")] = gt_std_value
                continue

            m = (
                _RE_EM_DIVERGENCE.match(line)
                or _RE_EM_DIVERGENCE_LEGACY_HD_LABEL.match(line)
                or _RE_EM_DIVERGENCE_LEGACY_HELLINGER.match(line)
                or _RE_EM_DIVERGENCE_LEGACY.match(line)
            )
            if m:
                parsed["em_hd"] = float(m.group(1))
                continue

            m = _RE_VIT_EHD.match(line) or _RE_GT_EHD.match(line)
            if m:
                try:
                    parsed["vit_ehd" if line.startswith("Viterbi") else "gt_ehd"] = float(m.group(1))
                except ValueError:
                    pass
                continue

            m = _RE_GT_EM_DIVERGENCE.match(line) or _RE_GT_EM_DIVERGENCE_LEGACY_HD_LABEL.match(line)
            if m:
                parsed["gt_hd"] = float(m.group(1))
                parsed["gt_hd_is_joint"] = True
                continue

            m = _RE_GT_EM_DIVERGENCE_LEGACY_HELLINGER.match(line) or _RE_GT_EM_DIVERGENCE_LEGACY.match(line)
            if m:
                parsed["gt_hd"] = float(m.group(1))
                continue

            m = _RE_CLIP_ACTIVATIONS.match(line)
            if m:
                parsed["clip_activation_count"] = int(m.group(1))
                parsed["clip_activation_rate"] = float(m.group(2))
                parsed["clip_unsafe"] = (m.group(3) == "True")
                continue

            m = _RE_COV_FLOOR.match(line)
            if m:
                parsed["cov_floor"] = float(m.group(1))
                parsed["cov_floor_dims_null"] = int(m.group(2))
                parsed["cov_floor_dims_alt"] = int(m.group(3))
                continue

            m = _RE_FITTED_MEAN.match(line)
            if m:
                state, vec_str = m.groups()
                try:
                    vec = ast.literal_eval(vec_str)
                except (ValueError, SyntaxError):
                    vec = None
                parsed[f"fitted_{state.lower()}_mean"] = vec
                continue

            m = _RE_FITTED_COV.match(line)
            if m:
                state, mat_str = m.groups()
                try:
                    mat = ast.literal_eval(mat_str)
                except (ValueError, SyntaxError):
                    mat = None
                parsed[f"fitted_{state.lower()}_cov"] = mat
                continue

            m = _RE_TRANSITION_ROW.match(line)
            if m:
                prefix, state, to_null, to_alt = m.groups()
                state = _report_state(state).lower()
                parsed[f"{_TRANSITION_ROW_PREFIX[prefix]}_{state}_to_null"] = float(to_null)
                parsed[f"{_TRANSITION_ROW_PREFIX[prefix]}_{state}_to_alt"] = float(to_alt)
                continue

            m = _RE_TRANSITION_MATRIX.match(line)
            if m:
                prefix = _TRANSITION_ROW_PREFIX[m.group(1)]
                parsed[f"{prefix}_null_to_null"] = float(m.group(2))
                parsed[f"{prefix}_null_to_alt"] = float(m.group(3))
                parsed[f"{prefix}_alt_to_null"] = float(m.group(4))
                parsed[f"{prefix}_alt_to_alt"] = float(m.group(5))
                continue

            m = _RE_CASTER_MTIME.match(line)
            if m:
                parsed["caster_source_mtime"] = float(m.group(1))
                continue

            m = _RE_PHLAG_MTIME.match(line)
            if m:
                parsed["phlag_source_mtime"] = float(m.group(1))
                continue

            m = _RE_BIC.match(line)
            if m:
                parsed["bic"] = float(m.group(1))
                parsed["log_likelihood"] = float(m.group(2))
                parsed["n_trainable_params"] = int(m.group(3))
                continue

    if parsed["n_windows"] is None and parsed["n_path_entries"] is not None:
        parsed["n_windows"] = parsed["n_path_entries"]

    # precision: reports written before the "Precision:" field existed still
    # carry tp/fp in the "Confusion:" line, which is all precision needs --
    # backfill it here instead of leaving it null for every older report.
    if parsed["precision"] is None and parsed["tp"] is not None and parsed["fp"] is not None:
        denom = parsed["tp"] + parsed["fp"]
        parsed["precision"] = (parsed["tp"] / denom) if denom > 0 else 0.0

    # auc: same reasoning -- reports written before the "AUC:" field existed
    # still carry tpr/fpr, which is all the single-operating-point proxy
    # (tpr + (1 - fpr)) / 2 needs.
    if parsed["auc"] is None and parsed["tpr"] is not None and parsed["fpr"] is not None:
        parsed["auc"] = (parsed["tpr"] + (1.0 - parsed["fpr"])) / 2.0

    # gt_hd: trust the header line when it's the current joint (all-
    # topologies-at-once, full-covariance) convention -- gt_hd_is_joint is
    # only set by the em_hd:/gt_hd: or legacy "(Hellinger^2)"-labeled
    # regex, both of which are now guaranteed joint (see phlag.py's
    # compute_output). Only fall back to recomputing from the per-topology
    # GroundTruth mean/std -- a marginals-only average that ignores
    # cross-topology covariance entirely, strictly less accurate than the
    # joint value -- when no such line is present at all (older reports, or
    # a genuinely legacy Bhattacharyya/plain-Hellinger-labeled line, which
    # predates the joint-vs-marginal distinction and can't be trusted either
    # way).
    if not parsed["gt_hd_is_joint"] and parsed["ground_truth_stats"]:
        topologies = sorted({topo for (topo, _state, _stat) in parsed["ground_truth_stats"]})
        distances = []
        for topo in topologies:
            try:
                mu_null = parsed["ground_truth_stats"][(topo, "Null", "mean")]
                std_null = parsed["ground_truth_stats"][(topo, "Null", "std")]
                mu_alt = parsed["ground_truth_stats"][(topo, "Alt", "mean")]
                std_alt = parsed["ground_truth_stats"][(topo, "Alt", "std")]
            except KeyError:
                continue
            distances.append(gaussian_hellinger2_distance_1d(mu_null, std_null ** 2, mu_alt, std_alt ** 2))
        if distances:
            parsed["gt_hd"] = sum(distances) / len(distances)

    # em_hd: same reasoning -- if this report still carries the "Null/Alt
    # fitted mean/covariance" bookkeeping block, recompute straight from it
    # instead of trusting the "EM divergence" header line's possibly-stale-
    # convention number. Reports without that block (not just "written after
    # it was removed" -- some older reports, predating when it was ever
    # added, also lack it) fall through to whatever _RE_EM_DIVERGENCE parsed
    # above.
    if (
        parsed["fitted_null_mean"] is not None and parsed["fitted_null_cov"] is not None
        and parsed["fitted_alt_mean"] is not None and parsed["fitted_alt_cov"] is not None
    ):
        parsed["em_hd"] = gaussian_hellinger2_distance_nd(
            parsed["fitted_null_mean"], parsed["fitted_null_cov"],
            parsed["fitted_alt_mean"], parsed["fitted_alt_cov"],
        )

    # A Hellinger distance is mathematically bounded to [0, 1] -- a header
    # line outside that range (with slack for float error) can only be a
    # relic of an earlier "EM divergence" convention (this report predates
    # the Hellinger-distance one AND lacks the bookkeeping block needed to
    # recompute it), not a valid value. Drop it rather than propagate a
    # number that would blow up downstream error-bar/axis math.
    if parsed["em_hd"] is not None and not (-1e-6 <= parsed["em_hd"] <= 1 + 1e-6):
        parsed["em_hd"] = None

    return parsed


def transition_total(parsed):
    to_alt, to_null = parsed["transition_null_to_alt"], parsed["transition_alt_to_null"]
    if to_alt is None or to_null is None or not math.isfinite(to_alt + to_null):
        return None
    return to_alt + to_null


def nominal_anomaly_fraction(pattern_str):
    """
    Fallback anomaly fraction for reports written before the 'Anomaly fraction:'
    header existed: the NOMINAL portion of the genome the locus pattern marks as
    anomalous, e.g. '37-62' -> 0.25, '47-52' -> 0.05, '49-51' -> 0.02.

    This is a design-level number read off the pattern alone; the measured
    fraction in the report header is the authoritative one because it also
    accounts for where the window grid actually falls. Runs that fall back to
    this are tagged 'nominal' in runs.tsv.
    """
    from phlag.utils import parse_pattern_string

    if not pattern_str:
        return None
    try:
        _blocks, anomaly_intervals, total_span = parse_pattern_string(str(pattern_str))
    except Exception:
        return None
    if not anomaly_intervals or not total_span or total_span <= 0:
        return None
    covered = sum(max(0.0, float(end) - float(start)) for start, end in anomaly_intervals)
    fraction = covered / float(total_span)
    return fraction if 0.0 < fraction <= 1.0 else None


def assign_bin(value, bin_edges, tol=BIN_EDGE_TOL):
    """
    Assigns a value to the first (label, low, high) bin with low < value <= high + tol.
    Returns None when the value falls outside every bin (or is None).
    """
    if value is None:
        return None
    for label, low, high in bin_edges:
        if value > low and value <= high + tol:
            return label
    return None



@dataclass
class RunRecord:
    """One discovered phlag run: everything needed to trace a bar back to its source."""
    run_id: str
    source_leaf: str
    report_path: str
    category: str
    subcategory: str
    column: str
    pattern: str
    clade_name: Optional[str] = None
    clade_number: Optional[str] = None
    branch_length: Optional[float] = None
    x_variable: str = ""
    x_value: Optional[float] = None
    x_bin: Optional[str] = None
    anomaly_fraction: Optional[float] = None
    anomaly_fraction_source: str = ""
    fraction_bin: Optional[str] = None
    tpr: Optional[float] = None
    fpr: Optional[float] = None
    precision: Optional[float] = None
    f1: Optional[float] = None
    accuracy: Optional[float] = None
    auc: Optional[float] = None
    tp: Optional[int] = None
    fp: Optional[int] = None
    fn: Optional[int] = None
    tn: Optional[int] = None
    n_windows: Optional[int] = None
    label_flipped: Optional[bool] = None
    in_panel_a: bool = False
    in_panel_b: bool = False
    in_panel_relerr: bool = False
    in_panel_em_divergence: bool = False
    in_panel_hd_alt: bool = False
    hd_bin: Optional[str] = None
    exclusion: str = ""
    rel_err: Dict[Tuple[str, str], float] = field(default_factory=dict)
    null_kl_agg: Optional[float] = None
    alt_kl_agg: Optional[float] = None
    em_hd: Optional[float] = None
    gt_hd: Optional[float] = None
    vit_ehd: Optional[float] = None
    gt_ehd: Optional[float] = None
    null_mean_norm: Optional[float] = None
    null_cov_norm: Optional[float] = None
    null_mean_ABBA: Optional[float] = None
    null_mean_BABA: Optional[float] = None
    null_mean_AABB: Optional[float] = None
    null_var_ABBA: Optional[float] = None
    null_var_BABA: Optional[float] = None
    null_var_AABB: Optional[float] = None
    null_cov_ABBA_BABA: Optional[float] = None
    null_cov_ABBA_AABB: Optional[float] = None
    null_cov_BABA_AABB: Optional[float] = None
    null_within_mean_ABBA: Optional[float] = None
    null_within_mean_BABA: Optional[float] = None
    null_within_mean_AABB: Optional[float] = None
    null_within_var_ABBA: Optional[float] = None
    null_within_var_BABA: Optional[float] = None
    null_within_var_AABB: Optional[float] = None
    alt_mean_norm: Optional[float] = None
    alt_cov_norm: Optional[float] = None
    alt_mean_ABBA: Optional[float] = None
    alt_mean_BABA: Optional[float] = None
    alt_mean_AABB: Optional[float] = None
    alt_var_ABBA: Optional[float] = None
    alt_var_BABA: Optional[float] = None
    alt_var_AABB: Optional[float] = None
    alt_cov_ABBA_BABA: Optional[float] = None
    alt_cov_ABBA_AABB: Optional[float] = None
    alt_cov_BABA_AABB: Optional[float] = None
    alt_within_mean_ABBA: Optional[float] = None
    alt_within_mean_BABA: Optional[float] = None
    alt_within_mean_AABB: Optional[float] = None
    alt_within_var_ABBA: Optional[float] = None
    alt_within_var_BABA: Optional[float] = None
    alt_within_var_AABB: Optional[float] = None
    pooled_mean_norm: Optional[float] = None
    pooled_cov_norm: Optional[float] = None
    pooled_mean_ABBA: Optional[float] = None
    pooled_mean_BABA: Optional[float] = None
    pooled_mean_AABB: Optional[float] = None
    pooled_var_ABBA: Optional[float] = None
    pooled_var_BABA: Optional[float] = None
    pooled_var_AABB: Optional[float] = None
    pooled_cov_ABBA_BABA: Optional[float] = None
    pooled_cov_ABBA_AABB: Optional[float] = None
    pooled_cov_BABA_AABB: Optional[float] = None
    pooled_within_mean_ABBA: Optional[float] = None
    pooled_within_mean_BABA: Optional[float] = None
    pooled_within_mean_AABB: Optional[float] = None
    pooled_within_var_ABBA: Optional[float] = None
    pooled_within_var_BABA: Optional[float] = None
    pooled_within_var_AABB: Optional[float] = None
    transition_null_to_null: Optional[float] = None
    transition_null_to_alt: Optional[float] = None
    transition_alt_to_null: Optional[float] = None
    transition_alt_to_alt: Optional[float] = None
    transition_total: Optional[float] = None
    bic: Optional[float] = None
    log_likelihood: Optional[float] = None
    n_trainable_params: Optional[int] = None
    clip_activation_count: Optional[int] = None
    clip_activation_rate: Optional[float] = None
    clip_unsafe: Optional[bool] = None
    cov_floor: Optional[float] = None
    cov_floor_dims_null: Optional[int] = None
    cov_floor_dims_alt: Optional[int] = None


@dataclass
class PanelACell:
    """One grouped-bar cell of panel A: mean F1 over the runs in this cell."""
    column: str
    fraction_bin: str
    x_bin: str
    n_runs: int
    mean_f1: float
    sd_f1: float
    err_minus: float
    err_plus: float
    run_ids: List[str] = field(default_factory=list)


@dataclass
class PanelBCell:
    """
    One point of panel B: the macro-averaged TPR/FPR over the runs in this
    (column, fraction_bin, x_bin) cell -- the same x_bin (branch-length bin,
    or admixture divergence-time bin) panel A groups by, so panel B draws one
    connected line of points per (column, fraction_bin) subplot instead of a
    single aggregate point.

    Macro (mean of each run's own rate), not micro (a rate recomputed from pooled
    confusion counts), so that panel B estimates the same quantity panel A does --
    performance on a randomly drawn replicate run rather than on a randomly drawn
    genomic window.
    """
    column: str
    fraction_bin: str
    x_bin: str
    n_runs: int
    mean_tpr: float
    mean_fpr: float
    sd_tpr: float
    sd_fpr: float
    tpr_err_minus: float
    tpr_err_plus: float
    fpr_err_minus: float
    fpr_err_plus: float
    run_ids: List[str] = field(default_factory=list)


@dataclass
class RelErrCell:
    """
    One grouped-bar cell of the relerr figure: two bars, the mean KL
    divergence KL(Fitted || GroundTruth) between the EM-fitted 1D Gaussian
    and the ground-truth-split empirical fit, averaged across topologies,
    for the Null state and for the Alt state respectively.

    Same (column, fraction_bin, x_bin) grouping panel A uses, so relerr.png
    and f1.png are directly comparable bucket for bucket.
    """
    column: str
    fraction_bin: str
    x_bin: str
    n_runs: int
    null_kl: float
    null_kl_sd: float
    null_kl_err_minus: float
    null_kl_err_plus: float
    alt_kl: float
    alt_kl_sd: float
    alt_kl_err_minus: float
    alt_kl_err_plus: float
    run_ids: List[str] = field(default_factory=list)


@dataclass
class EmDivergenceCell:
    """
    One grouped-bar cell of the em_divergence figure: mean squared Hellinger
    distance between the fitted Null/Alt states' Gaussians, over the runs in
    this cell.

    Same (column, fraction_bin, x_bin) grouping panel A/relerr use, so
    em_divergence.png lines up bucket for bucket with f1.png and relerr.png.
    """
    column: str
    fraction_bin: str
    x_bin: str
    n_runs: int
    mean_distance: float
    sd_distance: float
    err_minus: float
    err_plus: float
    run_ids: List[str] = field(default_factory=list)
    n_gt_runs: int = 0
    gt_mean_distance: float = 0.0
    gt_sd_distance: float = 0.0
    gt_err_minus: float = 0.0
    gt_err_plus: float = 0.0


@dataclass
class HdAltCell:
    """
    One cell of the hd-by-alt-proportion heatmaps: mean F1 and mean ROC-AUC
    (record.auc -- a real per-window-posterior-swept ROC AUC for reports
    written after phlag.py started emitting one, else the legacy
    single-operating-point (tpr + (1 - fpr)) / 2 estimate parse_report()
    falls back to for older reports) over the runs in this (pattern, hd_bin)
    cell.
    """
    pattern: str
    hd_bin: str
    n_runs: int
    mean_f1: float
    mean_auc: float
    run_ids: List[str] = field(default_factory=list)


@dataclass
class Figure3Data:
    """
    The complete, already-aggregated contents of the two Figure-3 panels.

    This is the ONLY thing that crosses from the statistics layer
    (``BenchmarkStats``) to the rendering layer (``BenchmarkFigurePlotter``,
    below). Everything the plotter draws is a field read off this record; the
    plotter opens no files and computes no aggregates.
    """
    columns: List[str]
    fraction_bins: List[str]
    x_bins_by_column: Dict[str, List[str]]
    x_axis_label_by_column: Dict[str, str]
    panel_a: Dict[Tuple[str, str, str], PanelACell]
    panel_b: Dict[Tuple[str, str, str], PanelBCell]
    panel_relerr: Dict[Tuple[str, str, str], RelErrCell]
    panel_em_divergence: Dict[Tuple[str, str, str], EmDivergenceCell]
    panel_hd_alt: Dict[Tuple[str, str], HdAltCell]
    hd_bins: List[str]
    errorbar: str
    dist_type: str
    window_size: int
    step_size: int
    n_reports_found: int = 0
    n_runs_panel_a: int = 0
    n_runs_panel_b: int = 0
    n_runs_relerr: int = 0
    n_runs_em_divergence: int = 0
    n_runs_hd_alt: int = 0
    n_runs_excluded: int = 0
    exclusions: Dict[str, int] = field(default_factory=dict)
    all_null: bool = False



def _t_critical_95(n):
    """Two-sided 95% critical value for n observations; normal approx if scipy is absent."""
    if n < 2:
        return 0.0
    try:
        from scipy import stats as scipy_stats
        return float(scipy_stats.t.ppf(0.975, n - 1))
    except Exception:
        return 1.96


def summarize_values(values, errorbar="sd", low=0.0, high=1.0):
    """
    Reduces a list of per-run values to (mean, sd, err_minus, err_plus).

    The whisker halves are returned pre-clipped to [low, high] so a bar's error
    bar can never run below 0 or above 1 -- both F1 and TPR/FPR are bounded
    rates, and an unclipped +/- SD on a mean near 1.0 would draw outside the axis.
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = sum(values) / n
    if n > 1:
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        sd = math.sqrt(max(0.0, variance))
    else:
        sd = 0.0

    if errorbar == "sd":
        err = sd
    elif errorbar == "sem":
        err = sd / math.sqrt(n)
    elif errorbar == "ci95":
        err = (sd / math.sqrt(n)) * _t_critical_95(n)
    else:
        raise ValueError(f"Unknown errorbar kind '{errorbar}' (expected one of {ERRORBAR_KINDS})")

    lower = max(low, mean - err)
    upper = min(high, mean + err)
    return mean, sd, mean - lower, upper - mean


class BenchmarkStats:
    """
    Discovers finished phlag runs, parses their reports, bins them, and aggregates.

    Discovery walks the SOURCE ``simulations/`` tree rather than the phlag output
    tree: the output tree carries stale directories left over from earlier runs
    (e.g. a ``recombination/down/N115`` output whose source actually lives under
    ``recombination/up/N115``) and interleaves several dist-type/window/step
    configurations. Walking the source tree and computing each leaf's expected
    output directory keeps the run set pinned to one configuration and free of
    orphans.

    Statistics only -- this class never imports matplotlib and never draws.
    """

    def __init__(self, sim_root=None, dist_type=DEFAULT_DIST_TYPE,
                 window_size=DEFAULT_WINDOW_SIZE, step_size=DEFAULT_STEP_SIZE,
                 pair=False, site=False, chunk_size=None, normalize=False, zscale=False, ilr=False,
                 norm_eps=False, exp_minus=False, signal=None, errorbar="sd", all_null=False, shuffle_null=False):
        from phlag.utils import get_data_dir

        if errorbar not in ERRORBAR_KINDS:
            raise ValueError(f"Unknown errorbar kind '{errorbar}' (expected one of {ERRORBAR_KINDS})")

        self.sim_root = pathlib.Path(sim_root) if sim_root is not None else get_data_dir() / "simulations"
        self.dist_type = dist_type
        self.window_size = window_size
        self.step_size = step_size
        # Forwarded to get_expected_caster_sim_dir (see _build_record's
        # gt_stats.txt lookup) so a --pair/--site/-z/-i/-n run's caster
        # ground-truth is read from ITS OWN c<chunk>_s<S>/variant tree,
        # not the base w<W>_s<S> dstar tree every other constructor arg
        # here already gets pinned to.
        self.pair = pair
        self.site = site
        self.chunk_size = chunk_size
        self.normalize = normalize
        self.zscale = zscale
        self.ilr = ilr
        self.norm_eps = norm_eps
        self.exp_minus = exp_minus
        self.signal = signal
        self.errorbar = errorbar
        self.all_null = all_null
        self.shuffle_null = shuffle_null

        self.runs = []
        self.notes = []
        self.n_leaf_dirs = 0
        self.n_leaf_dirs_uncategorized = 0
        self.n_leaf_dirs_without_output = 0
        self.hd_bin_edges = []
        self.hd_bins = []


    def collect(self, base_override=None, report_map=None):
        """
        Populates ``self.runs`` with one RunRecord per report.tsv found under the
        expected output directory of a categorized source simulation, restricted to
        the current DEFAULT_CONCAT_PATTERNS sweep. This always re-walks the output
        tree on disk, so it picks up every finished default-pattern run that exists
        there -- not only ones produced by a `run_all()` call earlier in this process.

        base_override: None reads the plain <dist_type>/w<W>_s<S> shared tree
        (nested '<pattern>/report.tsv' shape). A given base_override is always
        a specific benchmark run's own <out_dir>/reports/ tree (see
        get_run_reports_base_override) -- phlag writes report.tsv there as a
        flat '<pattern>.tsv' file (--bench mode), so this reads that shape
        instead.
        """
        from phlag.utils import get_simulation_categories

        self.runs = []
        self.notes = []

        if not self.sim_root.exists():
            self.notes.append(f"simulations root not found at '{self.sim_root}' -- nothing to summarize")
            return self.runs

        leaf_dirs = discover_leaf_dirs(self.sim_root)
        self.n_leaf_dirs = len(leaf_dirs)
        self.n_leaf_dirs_uncategorized = 0
        self.n_leaf_dirs_without_output = 0

        for leaf_dir in leaf_dirs:
            rel_leaf = leaf_dir.relative_to(self.sim_root).as_posix()

            cats = get_simulation_categories(str(leaf_dir))
            if not cats:
                self.n_leaf_dirs_uncategorized += 1
                self.notes.append(f"[skip] {rel_leaf}: not a recognized simulation category")
                continue

            category, subcategory = cats[0], cats[1]
            column = CATEGORY_TO_COLUMN.get((category, subcategory))
            if column is None:
                self.n_leaf_dirs_uncategorized += 1
                self.notes.append(
                    f"[skip] {rel_leaf}: category ('{category}', '{subcategory}') "
                    f"has no Figure-3 column in CATEGORY_TO_COLUMN"
                )
                continue

            sim_output_dir = get_expected_sim_output_dir(
                leaf_dir, leaf_dir,
                dist_type=self.dist_type,
                window_size=self.window_size,
                step_size=self.step_size,
                base_override=base_override,
            )
            if base_override is not None:
                report_paths = sorted(
                    p for p in sim_output_dir.glob("*.tsv")
                    if p.stem in DEFAULT_CONCAT_PATTERNS
                )
                pattern_of = lambda p: p.stem
            else:
                report_paths = sorted(
                    p for p in sim_output_dir.glob("*/report.tsv")
                    if p.parent.name in DEFAULT_CONCAT_PATTERNS
                )
                pattern_of = lambda p: p.parent.name
            if not report_paths:
                self.n_leaf_dirs_without_output += 1
                self.notes.append(
                    f"[skip] {rel_leaf}: no default-pattern report.tsv under {sim_output_dir} "
                    f"(patterns: {', '.join(DEFAULT_CONCAT_PATTERNS)})"
                )
                continue

            for report_path in report_paths:
                pattern = pattern_of(report_path)
                if report_map is not None:
                    report_path = report_map(report_path)
                    if report_path is None:
                        continue
                self.runs.append(
                    self._build_record(report_path, leaf_dir.name, rel_leaf, category, subcategory, column, pattern)
                )

        return self.runs

    def _build_record(self, report_path, leaf_name, rel_leaf, category, subcategory, column, pattern):
        """Parses one report.tsv and bins it. Never raises on a malformed report."""
        record = RunRecord(
            run_id=f"{rel_leaf}::{pattern}",
            source_leaf=rel_leaf,
            report_path=str(report_path),
            category=category,
            subcategory=subcategory,
            column=column,
            pattern=pattern,
        )

        try:
            parsed = parse_report(report_path)
        except Exception as exc:
            record.exclusion = f"unreadable report ({exc})"
            return record

        record.clade_name = parsed["clade_name"]
        record.clade_number = parsed["clade_number"]
        record.branch_length = parsed["branch_length"]
        record.tpr = parsed["tpr"]
        record.fpr = parsed["fpr"]
        record.precision = parsed["precision"]
        record.f1 = pareto_set_f1(report_path, parsed["f1"])
        record.accuracy = parsed["accuracy"]
        record.auc = parsed["auc"]
        record.tp, record.fp = parsed["tp"], parsed["fp"]
        record.fn, record.tn = parsed["fn"], parsed["tn"]
        record.n_windows = parsed["n_windows"]
        record.label_flipped = parsed["label_flipped"]

        record.rel_err = parsed["rel_err"]
        if record.rel_err:
            # KL is already non-negative by construction, so no abs() (unlike
            # the old rel-err aggregate) -- averaged across topologies, split
            # by state (Null vs Alt) rather than by statistic (mean vs std),
            # since KL is a property of the whole (mean, std) pair, not of
            # either statistic alone.
            null_vals = [v for (_, state), v in record.rel_err.items() if state == "Null"]
            alt_vals = [v for (_, state), v in record.rel_err.items() if state == "Alt"]
            record.null_kl_agg = sum(null_vals) / len(null_vals) if null_vals else None
            record.alt_kl_agg = sum(alt_vals) / len(alt_vals) if alt_vals else None

        record.em_hd = parsed["em_hd"]
        record.gt_hd = parsed["gt_hd"]
        record.vit_ehd = parsed["vit_ehd"]
        record.gt_ehd = parsed["gt_ehd"]

        # Global mean/covariance norms (Null, Alt, Overall/pooled), plus the
        # raw per-topology mean vector itself (ABBA/BABA/AABB, matching
        # phlag/caster.py's write_ground_truth_stats topo_order) -- from
        # caster's gt_stats.txt (see phlag/caster.py's write_ground_truth_stats),
        # not report.tsv itself: that file carries the joint (cross-topology)
        # mean/covariance this needs, computed once by caster rather than
        # re-split from scores.tsv per report. Only present for runs whose
        # caster scores were (re)generated after gt_stats.txt was introduced --
        # missing for older/unregenerated ones, left as None rather than
        # recomputed here.
        from phlag.utils import read_gt_stats_file
        leaf_dir = self.sim_root / rel_leaf
        caster_dir = get_expected_caster_sim_dir(
            leaf_dir, leaf_dir, window_size=self.window_size, step_size=self.step_size,
            pair=self.pair, site=self.site, chunk_size=self.chunk_size,
            normalize=self.normalize, zscale=self.zscale, ilr=self.ilr, norm_eps=self.norm_eps,
            exp_minus=self.exp_minus, signal=self.signal, all_null=self.all_null, shuffle_null=self.shuffle_null,
        )
        gt_stats = read_gt_stats_file(caster_dir / pattern / "gt_stats.txt")
        for label, prefix in (("Null", "null"), ("Alt", "alt"), ("Overall", "pooled")):
            if label not in gt_stats:
                continue
            mean_arr = np.asarray(gt_stats[label][0], dtype=float)
            cov_arr = np.asarray(gt_stats[label][1], dtype=float)
            setattr(record, f"{prefix}_mean_norm", float(np.linalg.norm(mean_arr)))
            setattr(record, f"{prefix}_cov_norm", float(np.linalg.norm(cov_arr)))
            for topo, val in zip(TOPOLOGY_NAMES, mean_arr):
                setattr(record, f"{prefix}_mean_{topo}", float(val))
            for i, ti in enumerate(TOPOLOGY_NAMES):
                for j, tj in enumerate(TOPOLOGY_NAMES):
                    if j < i:
                        continue
                    attr = f"var_{ti}" if i == j else f"cov_{ti}_{tj}"
                    setattr(record, f"{prefix}_{attr}", float(cov_arr[i, j]))
            within_mean, within_var = gt_stats.get(f"{label}WithinMean"), gt_stats.get(f"{label}WithinVariance")
            if within_mean is not None:
                for topo, val in zip(TOPOLOGY_NAMES, within_mean):
                    setattr(record, f"{prefix}_within_mean_{topo}", float(val))
            if within_var is not None:
                for topo, val in zip(TOPOLOGY_NAMES, within_var):
                    setattr(record, f"{prefix}_within_var_{topo}", float(val))

        record.bic = parsed["bic"]
        record.log_likelihood = parsed["log_likelihood"]
        record.n_trainable_params = parsed["n_trainable_params"]
        record.clip_activation_count = parsed["clip_activation_count"]
        record.clip_activation_rate = parsed["clip_activation_rate"]
        record.clip_unsafe = parsed["clip_unsafe"]
        record.cov_floor = parsed["cov_floor"]
        record.cov_floor_dims_null = parsed["cov_floor_dims_null"]
        record.cov_floor_dims_alt = parsed["cov_floor_dims_alt"]

        record.transition_null_to_null = parsed["transition_null_to_null"]
        record.transition_null_to_alt = parsed["transition_null_to_alt"]
        record.transition_alt_to_null = parsed["transition_alt_to_null"]
        record.transition_alt_to_alt = parsed["transition_alt_to_alt"]
        record.transition_total = transition_total(parsed)

        if parsed["anomaly_fraction"] is not None:
            record.anomaly_fraction = parsed["anomaly_fraction"]
            record.anomaly_fraction_source = "report"
        else:
            record.anomaly_fraction = nominal_anomaly_fraction(pattern)
            record.anomaly_fraction_source = "nominal" if record.anomaly_fraction is not None else "missing"
        record.fraction_bin = assign_bin(nominal_anomaly_fraction(pattern) if self.all_null else record.anomaly_fraction,
                                         FRACTION_BIN_EDGES)

        if column == COL_ADMIXTURE:
            from phlag.utils import get_admixture_divergence_time, ADMIXTURE_DIVERGENCE_THRESHOLD_MYR
            record.x_variable = "divergence time (Myr)"
            record.x_value = get_admixture_divergence_time(leaf_name)
            record.x_bin = subcategory if subcategory in ADMIXTURE_BINS else None
            if record.x_bin is None and record.x_value is not None:
                record.x_bin = (
                    "low" if record.x_value < ADMIXTURE_DIVERGENCE_THRESHOLD_MYR else "high"
                )
        else:
            record.x_variable = "branch length (CU)"
            record.x_value = record.branch_length
            record.x_bin = assign_bin(record.branch_length, BRANCH_LENGTH_BIN_EDGES)

        has_rates = record.tpr is not None and record.fpr is not None
        if not has_rates:
            record.exclusion = "no TPR/FPR metrics line in report"
            return record
        if record.fraction_bin is None:
            record.exclusion = (
                f"anomaly fraction {record.anomaly_fraction} outside every row bin"
                if record.anomaly_fraction is not None
                else "anomaly fraction could not be determined"
            )
            return record

        record.in_panel_b = True

        if (record.accuracy if self.all_null else record.f1) is None:
            record.exclusion = "no F1 in report (panel B only)"
        elif record.x_bin is None:
            record.exclusion = f"x value {record.x_value} outside every x bin (panel B only)"
        else:
            record.in_panel_a = True

        if record.x_bin is not None and record.null_kl_agg is not None and record.alt_kl_agg is not None:
            record.in_panel_relerr = True
        elif not record.exclusion:
            record.exclusion = (
                "no KL table in report (relerr panel only)"
                if record.x_bin is not None
                else f"x value {record.x_value} outside every x bin (relerr panel only)"
            )

        if record.x_bin is not None and record.em_hd is not None:
            record.in_panel_em_divergence = True
        elif not record.exclusion:
            record.exclusion = (
                "no EM divergence line in report (em_divergence panel only)"
                if record.x_bin is not None
                else f"x value {record.x_value} outside every x bin (em_divergence panel only)"
            )

        # hd_bin/in_panel_hd_alt are assigned in aggregate() instead of here --
        # the hd-by-alt-proportion heatmap's bin edges depend on the observed
        # em_hd range across ALL records, which isn't known until every
        # report in this collect() call has been parsed.

        return record

    def _compute_hd_bins(self):
        """
        Builds HD_NUM_BINS equal-width bins spanning the observed gt_hd
        range across self.runs, rounded to 3 decimals at the ends -- unlike
        the old fixed-[0, 1] version, this keeps the hd-by-alt-proportion
        heatmap's rows meaningful when every run's separation clusters in a
        narrow sub-range instead of spanning the whole theoretical range.
        Sets self.hd_bin_edges (for assign_bin) and self.hd_bins (labels, in
        row order). No gt_hd values at all -> both end up empty.
        """
        values = [r.gt_hd for r in self.runs if r.gt_hd is not None]
        if not values:
            self.hd_bin_edges = []
            self.hd_bins = []
            return

        lo = round(min(values), 3)
        hi = round(max(values), 3)
        if hi <= lo:
            hi = lo + 0.001

        width = (hi - lo) / HD_NUM_BINS
        edges = []
        for i in range(HD_NUM_BINS):
            bin_lo = lo + i * width
            bin_hi = lo + (i + 1) * width if i < HD_NUM_BINS - 1 else hi
            label = f"[{bin_lo:.3f},{bin_hi:.3f}]" if i == 0 else f"({bin_lo:.3f},{bin_hi:.3f}]"
            # assign_bin's "value > low" excludes a value exactly equal to
            # low -- only the very first bin needs the epsilon-lowered bound
            # so the true minimum (which sits exactly on lo) still lands
            # somewhere, matching the inclusive "[" the label shows.
            assign_lo = bin_lo - 1e-9 if i == 0 else bin_lo
            edges.append((label, assign_lo, bin_hi))

        self.hd_bin_edges = edges
        self.hd_bins = [label for label, _, _ in edges]

    def aggregate(self):
        """Reduces ``self.runs`` to a Figure3Data. Call ``collect()`` first."""
        self._compute_hd_bins()
        for record in self.runs:
            record.hd_bin = assign_bin(record.gt_hd, self.hd_bin_edges)
            if self.all_null:
                pass
            elif record.hd_bin is not None and record.f1 is not None:
                record.in_panel_hd_alt = True
            elif not record.exclusion:
                record.exclusion = (
                    "no ground-truth EM divergence line in report (hd_alt panel only)"
                    if record.hd_bin is None
                    else "no F1 in report (hd_alt panel only)"
                )

        panel_a_groups = defaultdict(list)
        panel_b_groups = defaultdict(list)
        panel_relerr_groups = defaultdict(list)
        panel_em_divergence_groups = defaultdict(list)
        panel_hd_alt_groups = defaultdict(list)
        exclusions = defaultdict(int)

        for record in self.runs:
            if record.exclusion:
                exclusions[record.exclusion] += 1
            if record.in_panel_a:
                panel_a_groups[(record.column, record.fraction_bin, record.x_bin)].append(record)
            if record.in_panel_b and record.x_bin is not None:
                panel_b_groups[(record.column, record.fraction_bin, record.x_bin)].append(record)
            if record.in_panel_relerr:
                panel_relerr_groups[(record.column, record.fraction_bin, record.x_bin)].append(record)
            if record.in_panel_em_divergence:
                panel_em_divergence_groups[(record.column, record.fraction_bin, record.x_bin)].append(record)
            if record.in_panel_hd_alt:
                panel_hd_alt_groups[(record.pattern, record.hd_bin)].append(record)

        panel_a = {}
        for key, records in panel_a_groups.items():
            column, fraction_bin, x_bin = key
            mean, sd, err_minus, err_plus = summarize_values(
                [r.accuracy if self.all_null else r.f1 for r in records], self.errorbar
            )
            panel_a[key] = PanelACell(
                column=column, fraction_bin=fraction_bin, x_bin=x_bin,
                n_runs=len(records), mean_f1=mean, sd_f1=sd,
                err_minus=err_minus, err_plus=err_plus,
                run_ids=sorted(r.run_id for r in records),
            )

        panel_b = {}
        for key, records in panel_b_groups.items():
            column, fraction_bin, x_bin = key
            tpr_mean, tpr_sd, tpr_minus, tpr_plus = summarize_values(
                [r.tpr for r in records], self.errorbar
            )
            fpr_mean, fpr_sd, fpr_minus, fpr_plus = summarize_values(
                [r.fpr for r in records], self.errorbar
            )
            panel_b[key] = PanelBCell(
                column=column, fraction_bin=fraction_bin, x_bin=x_bin, n_runs=len(records),
                mean_tpr=tpr_mean, mean_fpr=fpr_mean,
                sd_tpr=tpr_sd, sd_fpr=fpr_sd,
                tpr_err_minus=tpr_minus, tpr_err_plus=tpr_plus,
                fpr_err_minus=fpr_minus, fpr_err_plus=fpr_plus,
                run_ids=sorted(r.run_id for r in records),
            )

        panel_relerr = {}
        for key, records in panel_relerr_groups.items():
            column, fraction_bin, x_bin = key
            null_kl, null_kl_sd, null_minus, null_plus = summarize_values(
                [r.null_kl_agg for r in records], self.errorbar, low=0.0, high=math.inf
            )
            alt_kl, alt_kl_sd, alt_minus, alt_plus = summarize_values(
                [r.alt_kl_agg for r in records], self.errorbar, low=0.0, high=math.inf
            )
            panel_relerr[key] = RelErrCell(
                column=column, fraction_bin=fraction_bin, x_bin=x_bin, n_runs=len(records),
                null_kl=null_kl, null_kl_sd=null_kl_sd,
                null_kl_err_minus=null_minus, null_kl_err_plus=null_plus,
                alt_kl=alt_kl, alt_kl_sd=alt_kl_sd,
                alt_kl_err_minus=alt_minus, alt_kl_err_plus=alt_plus,
                run_ids=sorted(r.run_id for r in records),
            )

        panel_em_divergence = {}
        for key, records in panel_em_divergence_groups.items():
            column, fraction_bin, x_bin = key
            mean_dist, sd_dist, dist_minus, dist_plus = summarize_values(
                [r.em_hd for r in records], self.errorbar, low=0.0, high=1.0
            )
            gt_values = [r.gt_hd for r in records if r.gt_hd is not None]
            gt_mean_dist, gt_sd_dist, gt_dist_minus, gt_dist_plus = summarize_values(
                gt_values, self.errorbar, low=0.0, high=1.0
            )
            panel_em_divergence[key] = EmDivergenceCell(
                column=column, fraction_bin=fraction_bin, x_bin=x_bin, n_runs=len(records),
                mean_distance=mean_dist, sd_distance=sd_dist,
                err_minus=dist_minus, err_plus=dist_plus,
                run_ids=sorted(r.run_id for r in records),
                n_gt_runs=len(gt_values), gt_mean_distance=gt_mean_dist, gt_sd_distance=gt_sd_dist,
                gt_err_minus=gt_dist_minus, gt_err_plus=gt_dist_plus,
            )

        panel_hd_alt = {}
        for key, records in panel_hd_alt_groups.items():
            pattern, hd_bin = key
            mean_f1 = sum(r.f1 for r in records) / len(records)
            mean_auc = sum(r.auc for r in records) / len(records)
            panel_hd_alt[key] = HdAltCell(
                pattern=pattern, hd_bin=hd_bin, n_runs=len(records),
                mean_f1=mean_f1, mean_auc=mean_auc,
                run_ids=sorted(r.run_id for r in records),
            )

        x_bins_by_column = {}
        x_axis_label_by_column = {}
        for column in FIGURE_COLUMNS:
            if column == COL_ADMIXTURE:
                from phlag.utils import ADMIXTURE_DIVERGENCE_THRESHOLD_MYR
                x_bins_by_column[column] = list(ADMIXTURE_BINS)
                x_axis_label_by_column[column] = (
                    f"Divergence time (split at {ADMIXTURE_DIVERGENCE_THRESHOLD_MYR:g} Myr)"
                )
            else:
                x_bins_by_column[column] = list(BRANCH_LENGTH_BINS)
                x_axis_label_by_column[column] = "Branch length (CU)"

        return Figure3Data(
            columns=list(FIGURE_COLUMNS),
            fraction_bins=list(FRACTION_BINS),
            x_bins_by_column=x_bins_by_column,
            x_axis_label_by_column=x_axis_label_by_column,
            panel_a=panel_a,
            panel_b=panel_b,
            panel_relerr=panel_relerr,
            panel_em_divergence=panel_em_divergence,
            panel_hd_alt=panel_hd_alt,
            hd_bins=list(self.hd_bins),
            errorbar=self.errorbar,
            dist_type=self.dist_type,
            window_size=self.window_size,
            step_size=self.step_size,
            n_reports_found=len(self.runs),
            n_runs_panel_a=sum(1 for r in self.runs if r.in_panel_a),
            n_runs_panel_b=sum(1 for r in self.runs if r.in_panel_b),
            n_runs_relerr=sum(1 for r in self.runs if r.in_panel_relerr),
            n_runs_em_divergence=sum(1 for r in self.runs if r.in_panel_em_divergence),
            n_runs_hd_alt=sum(1 for r in self.runs if r.in_panel_hd_alt),
            all_null=self.all_null,
            n_runs_excluded=sum(exclusions.values()),
            exclusions=dict(exclusions),
        )


    RELERR_RUN_COLUMNS = [
        f"relerr_{topo}_{state}"
        for topo in TOPOLOGY_NAMES
        for state in RELERR_STATES
    ]

    RUN_COLUMNS = [
        "run_id", "source_leaf", "category", "subcategory", "column", "pattern",
        "anomaly_fraction", "anomaly_fraction_source", "fraction_bin",
        "x_variable", "x_value", "x_bin", "branch_length_cu",
        "clade_name", "clade_number",
        "tpr", "fpr", "precision", "f1", "accuracy", "roc_auc", "tp", "fp", "fn", "tn",
        "alt_prop_pred",
        "n_windows", "label_flipped",
        "in_panel_a", "in_panel_b", "in_panel_relerr", "in_panel_em_divergence",
        "in_panel_hd_alt", "hd_bin",
        "null_kl_agg", "alt_kl_agg",
        "em_hd", "gt_hd", "vit_ehd", "gt_ehd",
        "null_mean_norm", "null_cov_norm",
        "null_mean_ABBA", "null_mean_BABA", "null_mean_AABB",
    ] + [f"null_{c}" for c in TOPO_VAR_COV_COLUMNS] + [f"null_{c}" for c in TOPO_WITHIN_COLUMNS] + [
        "alt_mean_norm", "alt_cov_norm",
        "alt_mean_ABBA", "alt_mean_BABA", "alt_mean_AABB",
    ] + [f"alt_{c}" for c in TOPO_VAR_COV_COLUMNS] + [f"alt_{c}" for c in TOPO_WITHIN_COLUMNS] + [
        "pooled_mean_norm", "pooled_cov_norm",
        "pooled_mean_ABBA", "pooled_mean_BABA", "pooled_mean_AABB",
    ] + [f"pooled_{c}" for c in TOPO_VAR_COV_COLUMNS] + [f"pooled_{c}" for c in TOPO_WITHIN_COLUMNS] + [
        "transition_null_to_null", "transition_null_to_alt",
        "transition_alt_to_null", "transition_alt_to_alt", "transition_total",
        "bic", "log_likelihood", "n_trainable_params",
        "clip_activation_count", "clip_activation_rate", "clip_unsafe",
        "cov_floor", "cov_floor_dims_null", "cov_floor_dims_alt",
    ] + RELERR_RUN_COLUMNS + [
        "exclusion", "report_path",
    ]

    BIN_COLUMNS = [
        "panel", "column", "fraction_bin", "x_bin", "metric",
        "n_runs", "mean", "sd", "err_minus", "err_plus", "errorbar", "run_ids",
    ]

    # Columns whose float values are written at full precision instead of
    # format_number's 3-decimal rounding -- gt_hd (the ground-truth joint
    # Hellinger2, straight from gt_stats.txt) is often small enough that
    # 3-decimal rounding destroys most of its significant digits (e.g.
    # 0.0026 -> "0.003"), same reasoning as phlag.py's own report.tsv header.
    _FULL_PRECISION_COLUMNS = {"gt_hd"}

    @classmethod
    def _fmt(cls, value, column=None):
        if value is None:
            return ""
        if isinstance(value, bool):
            return "True" if value else "False"
        if isinstance(value, float):
            if column in cls._FULL_PRECISION_COLUMNS:
                return str(value)
            from phlag.utils import format_number
            formatted = format_number(value)
            return str(formatted) if formatted is not None else ""
        return str(value)

    @staticmethod
    def run_row(record):
        row = {
            "run_id": record.run_id,
            "source_leaf": record.source_leaf,
            "category": record.category,
            "subcategory": record.subcategory,
            "column": record.column,
            "pattern": record.pattern,
            "anomaly_fraction": record.anomaly_fraction,
            "anomaly_fraction_source": record.anomaly_fraction_source,
            "fraction_bin": record.fraction_bin,
            "x_variable": record.x_variable,
            "x_value": record.x_value,
            "x_bin": record.x_bin,
            "branch_length_cu": record.branch_length,
            "clade_name": record.clade_name,
            "clade_number": record.clade_number,
            "tpr": record.tpr, "fpr": record.fpr,
            "precision": record.precision,
            "f1": record.f1, "accuracy": record.accuracy,
            "roc_auc": record.auc,
            "tp": record.tp, "fp": record.fp,
            "fn": record.fn, "tn": record.tn,
            "alt_prop_pred": (
                (record.tp + record.fp) / total
                if None not in (record.tp, record.fp, record.fn, record.tn)
                and (total := record.tp + record.fp + record.fn + record.tn) > 0
                else None
            ),
            "n_windows": record.n_windows,
            "label_flipped": record.label_flipped,
            "in_panel_a": record.in_panel_a,
            "in_panel_b": record.in_panel_b,
            "in_panel_relerr": record.in_panel_relerr,
            "in_panel_em_divergence": record.in_panel_em_divergence,
            "in_panel_hd_alt": record.in_panel_hd_alt,
            "hd_bin": record.hd_bin,
            "null_kl_agg": record.null_kl_agg,
            "alt_kl_agg": record.alt_kl_agg,
            "em_hd": record.em_hd,
            "gt_hd": record.gt_hd,
            "vit_ehd": record.vit_ehd,
            "gt_ehd": record.gt_ehd,
            "null_mean_norm": record.null_mean_norm,
            "null_cov_norm": record.null_cov_norm,
            "null_mean_ABBA": record.null_mean_ABBA,
            "null_mean_BABA": record.null_mean_BABA,
            "null_mean_AABB": record.null_mean_AABB,
            **{f"null_{c}": getattr(record, f"null_{c}") for c in TOPO_VAR_COV_COLUMNS},
            **{f"null_{c}": getattr(record, f"null_{c}") for c in TOPO_WITHIN_COLUMNS},
            "alt_mean_norm": record.alt_mean_norm,
            "alt_cov_norm": record.alt_cov_norm,
            "alt_mean_ABBA": record.alt_mean_ABBA,
            "alt_mean_BABA": record.alt_mean_BABA,
            "alt_mean_AABB": record.alt_mean_AABB,
            **{f"alt_{c}": getattr(record, f"alt_{c}") for c in TOPO_VAR_COV_COLUMNS},
            **{f"alt_{c}": getattr(record, f"alt_{c}") for c in TOPO_WITHIN_COLUMNS},
            "pooled_mean_norm": record.pooled_mean_norm,
            "pooled_cov_norm": record.pooled_cov_norm,
            "pooled_mean_ABBA": record.pooled_mean_ABBA,
            "pooled_mean_BABA": record.pooled_mean_BABA,
            "pooled_mean_AABB": record.pooled_mean_AABB,
            **{f"pooled_{c}": getattr(record, f"pooled_{c}") for c in TOPO_VAR_COV_COLUMNS},
            **{f"pooled_{c}": getattr(record, f"pooled_{c}") for c in TOPO_WITHIN_COLUMNS},
            "transition_null_to_null": record.transition_null_to_null,
            "transition_null_to_alt": record.transition_null_to_alt,
            "transition_alt_to_null": record.transition_alt_to_null,
            "transition_alt_to_alt": record.transition_alt_to_alt,
            "transition_total": record.transition_total,
            "bic": record.bic,
            "log_likelihood": record.log_likelihood,
            "n_trainable_params": record.n_trainable_params,
            "clip_activation_count": record.clip_activation_count,
            "clip_activation_rate": record.clip_activation_rate,
            "clip_unsafe": record.clip_unsafe,
            "cov_floor": record.cov_floor,
            "cov_floor_dims_null": record.cov_floor_dims_null,
            "cov_floor_dims_alt": record.cov_floor_dims_alt,
            "exclusion": record.exclusion,
            "report_path": record.report_path,
        }
        for topo in TOPOLOGY_NAMES:
            for state in RELERR_STATES:
                row[f"relerr_{topo}_{state}"] = record.rel_err.get((topo, state))
        return row

    def write_tables(self, out_dir, figure_data=None):
        """
        Writes runs.tsv (one row per discovered report, excluded ones
        included with their reason) and bins.tsv (one row per
        panel/cell/metric, carrying the source run ids) next to the PNGs.
        """
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if figure_data is None:
            figure_data = self.aggregate()

        runs_path = out_dir / "runs.tsv"
        with open(runs_path, "w") as handle:
            handle.write("\t".join(self.RUN_COLUMNS) + "\n")
            for record in sorted(self.runs, key=lambda r: r.run_id):
                row = self.run_row(record)
                handle.write("\t".join(self._fmt(row[c], c) for c in self.RUN_COLUMNS) + "\n")

        bins_path = out_dir / "bins.tsv"
        with open(bins_path, "w") as handle:
            handle.write("\t".join(self.BIN_COLUMNS) + "\n")

            def emit(panel, column, fraction_bin, x_bin, metric, n_runs,
                     mean, sd, err_minus, err_plus, run_ids):
                row = {
                    "panel": panel, "column": column, "fraction_bin": fraction_bin,
                    "x_bin": x_bin, "metric": metric, "n_runs": n_runs,
                    "mean": mean, "sd": sd,
                    "err_minus": err_minus, "err_plus": err_plus,
                    "errorbar": self.errorbar, "run_ids": ";".join(run_ids),
                }
                handle.write("\t".join(self._fmt(row[c]) for c in self.BIN_COLUMNS) + "\n")

            for key in sorted(figure_data.panel_a.keys()):
                cell = figure_data.panel_a[key]
                emit("A", cell.column, cell.fraction_bin, cell.x_bin, "accuracy" if figure_data.all_null else "f1", cell.n_runs,
                     cell.mean_f1, cell.sd_f1, cell.err_minus, cell.err_plus, cell.run_ids)

            for key in sorted(figure_data.panel_b.keys()):
                cell = figure_data.panel_b[key]
                emit("B", cell.column, cell.fraction_bin, cell.x_bin, "tpr", cell.n_runs,
                     cell.mean_tpr, cell.sd_tpr, cell.tpr_err_minus, cell.tpr_err_plus,
                     cell.run_ids)
                emit("B", cell.column, cell.fraction_bin, cell.x_bin, "fpr", cell.n_runs,
                     cell.mean_fpr, cell.sd_fpr, cell.fpr_err_minus, cell.fpr_err_plus,
                     cell.run_ids)

            for key in sorted(figure_data.panel_relerr.keys()):
                cell = figure_data.panel_relerr[key]
                emit("RELERR", cell.column, cell.fraction_bin, cell.x_bin, "null_kl", cell.n_runs,
                     cell.null_kl, cell.null_kl_sd, cell.null_kl_err_minus, cell.null_kl_err_plus,
                     cell.run_ids)
                emit("RELERR", cell.column, cell.fraction_bin, cell.x_bin, "alt_kl", cell.n_runs,
                     cell.alt_kl, cell.alt_kl_sd, cell.alt_kl_err_minus, cell.alt_kl_err_plus,
                     cell.run_ids)

            for key in sorted(figure_data.panel_em_divergence.keys()):
                cell = figure_data.panel_em_divergence[key]
                emit("EM_DIVERGENCE", cell.column, cell.fraction_bin, cell.x_bin, "hellinger_distance",
                     cell.n_runs, cell.mean_distance, cell.sd_distance,
                     cell.err_minus, cell.err_plus, cell.run_ids)

        return runs_path, bins_path


_SURFACE = "#fcfcfb"
_INK_PRIMARY = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_INK_MUTED = "#898781"
_GRIDLINE = "#e1e0d9"
_BASELINE = "#c3c2b7"

_ORDINAL_BLUE = ["#86b6ef", "#3987e5", "#1c5cab"]

_SERIES_PHLAG = "#2a78d6"

_SERIES_RELERR_NULL = "#2B4C7E"
_SERIES_RELERR_ALT = "#E05A47"
_SERIES_GT_DIVERGENCE = "#1B998B"

_BAR_WIDTH = 0.62
_MARKER_SIZE = 8.0
_N_GRIDLINES = 6


def _ordinal_colors(n):
    """A light-to-dark single-hue ramp of n ordered steps."""
    if n <= 0:
        return []
    if n == 1:
        return [_ORDINAL_BLUE[1]]
    if n == 2:
        return [_ORDINAL_BLUE[0], _ORDINAL_BLUE[2]]
    if n == 3:
        return list(_ORDINAL_BLUE)
    cmap = matplotlib.colormaps["Blues"]
    return [cmap(v) for v in np.linspace(0.40, 0.92, n)]


class BenchmarkFigurePlotter:
    """
    Draws the two Figure-3 panels from a ``Figure3Data``.

    Panel A: a fraction-bin x category grid of grouped bar charts, F1 on y and
    the branch-length (or admixture divergence-time) bins on x.
    Panel B: the same grid with a single TPR-vs-FPR point per cell. This repo
    implements only Phlag -- there is no baseline method and no rho sweep -- so a
    cell holds one point, not a curve.

    Rendering only; see the section comment above.
    """

    def __init__(self, figure_data: "Figure3Data", out_dir):
        self.data = figure_data
        self.out_dir = pathlib.Path(out_dir)


    def _apply_theme(self):
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "figure.facecolor": _SURFACE,
            "axes.facecolor": _SURFACE,
            "savefig.facecolor": _SURFACE,
            "text.color": _INK_PRIMARY,
            "axes.labelcolor": _INK_SECONDARY,
            "xtick.color": _INK_MUTED,
            "ytick.color": _INK_MUTED,
        })

    def _style_axes(self, ax, grid_axis="y"):
        ax.set_axisbelow(True)
        ax.grid(axis=grid_axis, color=_GRIDLINE, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_BASELINE)
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(labelsize=7.5, length=3, color=_BASELINE)

    def _annotate_empty(self, ax):
        ax.text(
            0.5, 0.5, "no runs", transform=ax.transAxes,
            ha="center", va="center", fontsize=9, style="italic", color=_INK_MUTED,
        )

    def _bin_colors_for_column(self, column):
        """
        Assigns each of a column's x_bins (e.g. branch-length bins, or the
        admixture low/high split) a color from the ordinal ramp. Shared by
        panel A's bars and panel B's per-bin points so the same bin reads as
        the same color in both.
        """
        x_bins = self.data.x_bins_by_column[column]
        ramp = _ordinal_colors(len(x_bins))
        return {b: ramp[i] for i, b in enumerate(x_bins)}

    def _width_ratios(self):
        """
        Column widths proportional to each column's number of x_bins, so a
        column with fewer categories (e.g. admixture's low/high split vs. the
        4 branch-length bins elsewhere) renders narrower instead of matching
        width with empty space.
        """
        return [len(self.data.x_bins_by_column[c]) for c in self.data.columns]

    def _add_provenance_footer(self, fig, n_total):
        """
        Bottom-left: N=<n_total>, the count of runs actually plotted in this
        figure (not the full discovered run set -- see each render_* call
        site for which Figure3Data n_runs_* field that is). Bottom-right: the
        base+run output path (self.out_dir) this figure was written into, so
        a saved PNG is traceable back to its source tables without relying on
        the filename alone.
        """
        fig.text(
            0.005, 0.003, f"N={n_total}",
            ha="left", va="bottom", fontsize=7, color=_INK_MUTED,
        )
        fig.text(
            0.995, 0.003, str(self.out_dir),
            ha="right", va="bottom", fontsize=7, color=_INK_MUTED,
        )


    def render_panel_a(self, filename="f1.png"):
        data = self.data
        n_rows, n_cols = len(data.fraction_bins), len(data.columns)

        self._apply_theme()
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(3.3 * n_cols, 3.1 * n_rows + 0.8),
            squeeze=False,
            gridspec_kw={"width_ratios": self._width_ratios()},
        )

        for row_idx, fraction_bin in enumerate(data.fraction_bins):
            for col_idx, column in enumerate(data.columns):
                ax = axes[row_idx][col_idx]
                x_bins = data.x_bins_by_column[column]
                color_for_bin = self._bin_colors_for_column(column)

                self._style_axes(ax)
                ax.set_xlim(-0.7, len(x_bins) - 0.3)
                ax.set_ylim(0.0, 1.18)
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ax.set_xticks(list(range(len(x_bins))))
                ax.set_xticklabels(x_bins, rotation=30, ha="right", fontsize=7.5)

                drew_any = False
                for pos, x_bin in enumerate(x_bins):
                    cell = data.panel_a.get((column, fraction_bin, x_bin))
                    if cell is None or cell.n_runs == 0:
                        continue
                    drew_any = True
                    ax.bar(
                        pos, cell.mean_f1, width=_BAR_WIDTH,
                        color=color_for_bin[x_bin],
                        edgecolor=_SURFACE, linewidth=1.2, zorder=2,
                    )
                    ax.errorbar(
                        pos, cell.mean_f1,
                        yerr=[[cell.err_minus], [cell.err_plus]],
                        fmt="none", ecolor=_INK_SECONDARY,
                        elinewidth=1.2, capsize=3, capthick=1.2, zorder=3,
                    )
                    ax.text(
                        pos, min(1.0, cell.mean_f1 + cell.err_plus) + 0.035,
                        f"n={cell.n_runs}",
                        ha="center", va="bottom", fontsize=6.5, color=_INK_MUTED,
                    )

                if not drew_any:
                    self._annotate_empty(ax)

                if row_idx == 0:
                    ax.set_title(column, fontsize=9.5, color=_INK_PRIMARY, pad=8)
                if row_idx == n_rows - 1:
                    ax.set_xlabel(data.x_axis_label_by_column[column], fontsize=8)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if col_idx == 0:
                    ax.set_ylabel(f"{'dropped ' if data.all_null else ''}alt proportion {fraction_bin}", fontsize=8.5)
                else:
                    ax.tick_params(axis="y", labelleft=False)

        fig.suptitle(
            "Phlag all-Null: accuracy by branch length and dropped alternative fraction" if data.all_null else
            "Phlag anomaly detection: F1 by branch length and alternative sequence fraction",
            fontsize=12, color=_INK_PRIMARY, y=0.995,
        )
        fig.tight_layout(rect=[0, 0.045, 1, 0.97])
        self._add_provenance_footer(fig, data.n_runs_panel_a)

        out_path = self.out_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path


    def render_panel_b(self, filename="tpr_fpr.png"):
        from matplotlib.lines import Line2D

        data = self.data
        n_rows, n_cols = len(data.fraction_bins), len(data.columns)

        self._apply_theme()
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(3.3 * n_cols, 3.1 * n_rows + 0.8),
            squeeze=False,
            gridspec_kw={"width_ratios": self._width_ratios()},
        )

        for row_idx, fraction_bin in enumerate(data.fraction_bins):
            for col_idx, column in enumerate(data.columns):
                ax = axes[row_idx][col_idx]
                self._style_axes(ax, grid_axis="both")
                ax.set_xlim(-0.015, 0.515)
                ax.set_ylim(-0.03, 1.03)
                ax.set_xticks([0.0, 0.125, 0.25, 0.375, 0.5])
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ax.plot([0, 0.5], [0, 0.5], color=_GRIDLINE, linewidth=1.0,
                        linestyle="--", zorder=1)

                x_bins = data.x_bins_by_column[column]
                color_for_bin = self._bin_colors_for_column(column)

                points = []
                for x_bin in x_bins:
                    cell = data.panel_b.get((column, fraction_bin, x_bin))
                    if cell is None or cell.n_runs == 0:
                        continue
                    points.append((x_bin, cell))

                if not points:
                    self._annotate_empty(ax)
                else:
                    if len(points) > 1:
                        ax.plot(
                            [c.mean_fpr for _, c in points],
                            [c.mean_tpr for _, c in points],
                            color=_INK_MUTED, linewidth=1.0, zorder=2,
                        )
                    for x_bin, cell in points:
                        color = color_for_bin[x_bin]
                        ax.errorbar(
                            cell.mean_fpr, cell.mean_tpr,
                            xerr=[[cell.fpr_err_minus], [cell.fpr_err_plus]],
                            yerr=[[cell.tpr_err_minus], [cell.tpr_err_plus]],
                            fmt="o", markersize=_MARKER_SIZE, color=color,
                            ecolor=_INK_SECONDARY, elinewidth=1.2,
                            capsize=3, capthick=1.2,
                            markeredgecolor=_SURFACE, markeredgewidth=1.5, zorder=3,
                        )
                        ax.annotate(
                            f"n={cell.n_runs}",
                            xy=(cell.mean_fpr, cell.mean_tpr),
                            xytext=(6, -9), textcoords="offset points",
                            fontsize=5.5, color=_INK_MUTED,
                        )

                    legend_handles = [
                        Line2D([0], [0], marker="o", linestyle="none",
                               markersize=5.5, markerfacecolor=color_for_bin[x_bin],
                               markeredgecolor=_SURFACE, markeredgewidth=0.8, label=x_bin)
                        for x_bin in x_bins
                    ]
                    ax.legend(
                        handles=legend_handles, loc="upper right",
                        fontsize=5.5, framealpha=0.85, borderpad=0.4,
                        handletextpad=0.4, labelspacing=0.3, borderaxespad=0.4,
                    )

                if row_idx == 0:
                    ax.set_title(column, fontsize=9.5, color=_INK_PRIMARY, pad=8)
                if row_idx == n_rows - 1:
                    ax.set_xlabel("FPR", fontsize=8.5)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if col_idx == 0:
                    ax.set_ylabel(f"TPR   |   alt proportion {fraction_bin}", fontsize=8.5)
                else:
                    ax.tick_params(axis="y", labelleft=False)

        fig.suptitle(
            "Phlag anomaly detection: TPR vs FPR by branch length and alternative sequence fraction",
            fontsize=12, color=_INK_PRIMARY, y=0.995,
        )
        fig.tight_layout(rect=[0, 0.035, 1, 0.97])
        self._add_provenance_footer(fig, data.n_runs_panel_b)

        out_path = self.out_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path


    def render_relerr(self, filename="relerr.png"):
        """
        Same grid as f1.png (fraction bin x category x branch-length/divergence
        bin), but each cell holds two bars instead of one: mean KL divergence
        KL(Fitted || GroundTruth) between the EM-fitted 1D Gaussian and the
        ground-truth-split empirical fit, averaged across topologies, for the
        Null state and for the Alt state. Lower is better -- this is EM fit
        quality, not detection performance.
        """
        data = self.data
        n_rows, n_cols = len(data.fraction_bins), len(data.columns)

        pair_offset = _BAR_WIDTH * 0.27
        pair_width = _BAR_WIDTH * 0.42

        # KL divergence is unbounded in [0, inf) -- unlike the old decimal-
        # fraction relative error, there's no natural fixed ceiling, so scale
        # the axis to whatever this run set actually produced (with a floor
        # so a near-all-zero run set doesn't render as a razor-thin axis).
        finite_tops = [
            v for cell in data.panel_relerr.values() if cell.n_runs > 0
            for v in (cell.null_kl + cell.null_kl_err_plus, cell.alt_kl + cell.alt_kl_err_plus)
            if v is not None and math.isfinite(v)
        ]
        raw_max = max(finite_tops) if finite_tops else 1.0
        y_top = max(raw_max * 1.15, 0.5)
        yticks = np.linspace(0, y_top, 7)

        self._apply_theme()
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(3.3 * n_cols, 3.1 * n_rows + 0.8),
            squeeze=False,
            gridspec_kw={"width_ratios": self._width_ratios()},
        )

        for row_idx, fraction_bin in enumerate(data.fraction_bins):
            for col_idx, column in enumerate(data.columns):
                ax = axes[row_idx][col_idx]
                x_bins = data.x_bins_by_column[column]

                self._style_axes(ax)
                ax.set_xlim(-0.7, len(x_bins) - 0.3)
                ax.set_ylim(0.0, y_top)
                ax.set_yticks(yticks)
                ax.set_xticks(list(range(len(x_bins))))
                ax.set_xticklabels(x_bins, rotation=30, ha="right", fontsize=7.5)

                drew_any = False
                for pos, x_bin in enumerate(x_bins):
                    cell = data.panel_relerr.get((column, fraction_bin, x_bin))
                    if cell is None or cell.n_runs == 0:
                        continue
                    drew_any = True

                    ax.bar(
                        pos - pair_offset, cell.null_kl, width=pair_width,
                        color=_SERIES_RELERR_NULL, edgecolor=_SURFACE, linewidth=1.0,
                        zorder=2, label="Null KL",
                    )
                    ax.errorbar(
                        pos - pair_offset, cell.null_kl,
                        yerr=[[cell.null_kl_err_minus], [cell.null_kl_err_plus]],
                        fmt="none", ecolor=_INK_SECONDARY,
                        elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3,
                    )
                    ax.bar(
                        pos + pair_offset, cell.alt_kl, width=pair_width,
                        color=_SERIES_RELERR_ALT, edgecolor=_SURFACE, linewidth=1.0,
                        zorder=2, label="Alt KL",
                    )
                    ax.errorbar(
                        pos + pair_offset, cell.alt_kl,
                        yerr=[[cell.alt_kl_err_minus], [cell.alt_kl_err_plus]],
                        fmt="none", ecolor=_INK_SECONDARY,
                        elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3,
                    )
                    top = max(
                        cell.null_kl + cell.null_kl_err_plus,
                        cell.alt_kl + cell.alt_kl_err_plus,
                    )
                    ax.text(
                        pos, top * 1.03, f"n={cell.n_runs}",
                        ha="center", va="bottom", fontsize=6.5, color=_INK_MUTED,
                    )

                if not drew_any:
                    self._annotate_empty(ax)

                if row_idx == 0:
                    ax.set_title(column, fontsize=9.5, color=_INK_PRIMARY, pad=8)
                if row_idx == n_rows - 1:
                    ax.set_xlabel(data.x_axis_label_by_column[column], fontsize=8)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if col_idx == 0:
                    ax.set_ylabel(f"alt proportion {fraction_bin}", fontsize=8.5)
                else:
                    ax.tick_params(axis="y", labelleft=False)

        unique = {}
        for row_axes in axes:
            for ax in row_axes:
                handles, labels = ax.get_legend_handles_labels()
                for handle, label in zip(handles, labels):
                    if label and label not in unique:
                        unique[label] = handle
        if unique:
            fig.legend(
                unique.values(), unique.keys(),
                loc="upper right", bbox_to_anchor=(0.995, 0.97),
                fontsize=7.5, framealpha=0.9,
            )

        fig.suptitle(
            "Phlag EM fit quality: mean KL(Fitted || GroundTruth) by state, averaged across topologies",
            fontsize=12, color=_INK_PRIMARY, y=0.995,
        )
        fig.tight_layout(rect=[0, 0.045, 1, 0.93])
        self._add_provenance_footer(fig, data.n_runs_relerr)

        out_path = self.out_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path


    def render_em_divergence(self, filename="em_divergence.png"):
        """
        Same grid as f1.png/relerr.png: one paired bar per x_bin. The left
        (bin-colored, same ramp as f1.png) bar is the mean squared Hellinger
        distance between the fitted Null/Alt states' Gaussians
        (hmm.PhlagHMMEmissions.em_divergence) -- bounded [0, 1], where 0 means
        the two states are statistically identical and 1 means fully
        separated (higher is better separation). This is state separation,
        not detection performance or fit quality.

        The right (fixed teal) bar is the same distance computed directly on
        the ground-truth Null/Alt split instead of the fitted states -- the
        per-topology marginal average described at RunRecord.gt_hd -- so a
        cell where the model's fitted states are less separated than the
        ground truth's inherent separation (fitted bar shorter than ground
        truth) is visible at a glance, not just inferable from F1.
        """
        import matplotlib.patches as mpatches

        data = self.data
        n_rows, n_cols = len(data.fraction_bins), len(data.columns)

        pair_offset = _BAR_WIDTH * 0.27
        pair_width = _BAR_WIDTH * 0.42

        self._apply_theme()
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(3.3 * n_cols, 3.1 * n_rows + 0.8),
            squeeze=False,
            gridspec_kw={"width_ratios": self._width_ratios()},
        )

        for row_idx, fraction_bin in enumerate(data.fraction_bins):
            for col_idx, column in enumerate(data.columns):
                ax = axes[row_idx][col_idx]
                x_bins = data.x_bins_by_column[column]
                color_for_bin = self._bin_colors_for_column(column)

                self._style_axes(ax)
                ax.set_xlim(-0.7, len(x_bins) - 0.3)
                ax.set_ylim(0.0, 1.18)
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ax.set_xticks(list(range(len(x_bins))))
                ax.set_xticklabels(x_bins, rotation=30, ha="right", fontsize=7.5)

                drew_any = False
                for pos, x_bin in enumerate(x_bins):
                    cell = data.panel_em_divergence.get((column, fraction_bin, x_bin))
                    if cell is None or cell.n_runs == 0:
                        continue
                    drew_any = True

                    ax.bar(
                        pos - pair_offset, cell.mean_distance, width=pair_width,
                        color=color_for_bin[x_bin],
                        edgecolor=_SURFACE, linewidth=1.0, zorder=2,
                    )
                    ax.errorbar(
                        pos - pair_offset, cell.mean_distance,
                        yerr=[[cell.err_minus], [cell.err_plus]],
                        fmt="none", ecolor=_INK_SECONDARY,
                        elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3,
                    )
                    top = cell.mean_distance + cell.err_plus

                    if cell.n_gt_runs > 0:
                        ax.bar(
                            pos + pair_offset, cell.gt_mean_distance, width=pair_width,
                            color=_SERIES_GT_DIVERGENCE,
                            edgecolor=_SURFACE, linewidth=1.0, zorder=2,
                        )
                        ax.errorbar(
                            pos + pair_offset, cell.gt_mean_distance,
                            yerr=[[cell.gt_err_minus], [cell.gt_err_plus]],
                            fmt="none", ecolor=_INK_SECONDARY,
                            elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3,
                        )
                        top = max(top, cell.gt_mean_distance + cell.gt_err_plus)

                    ax.text(
                        pos, top * 1.03, f"n={cell.n_runs}",
                        ha="center", va="bottom", fontsize=6.5, color=_INK_MUTED,
                    )

                if not drew_any:
                    self._annotate_empty(ax)

                if row_idx == 0:
                    ax.set_title(column, fontsize=9.5, color=_INK_PRIMARY, pad=8)
                if row_idx == n_rows - 1:
                    ax.set_xlabel(data.x_axis_label_by_column[column], fontsize=8)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if col_idx == 0:
                    ax.set_ylabel(f"alt proportion {fraction_bin}", fontsize=8.5)
                else:
                    ax.tick_params(axis="y", labelleft=False)

        fitted_proxy = mpatches.Patch(color=_SERIES_PHLAG, alpha=0.85, label="Fitted (Null/Alt EM states, bin-colored)")
        gt_proxy = mpatches.Patch(color=_SERIES_GT_DIVERGENCE, label="Ground truth (Null/Alt split)")
        fig.legend(
            handles=[fitted_proxy, gt_proxy],
            loc="upper right", bbox_to_anchor=(0.995, 0.97),
            fontsize=7.5, framealpha=0.9,
        )

        fig.suptitle(
            "Phlag EM state separation: squared Hellinger distance, fitted vs. ground truth",
            fontsize=12, color=_INK_PRIMARY, y=0.995,
        )
        fig.tight_layout(rect=[0, 0.045, 1, 0.93])
        self._add_provenance_footer(fig, data.n_runs_em_divergence)

        out_path = self.out_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path


    def _render_hd_alt_heatmap(self, metric_attr, title, filename):
        """
        Shared drawing code for the two hd-by-alt-proportion heatmaps: a
        data.hd_bins x DEFAULT_CONCAT_PATTERNS grid, cells colored by the
        mean of ``metric_attr`` (an HdAltCell field) over the runs in that
        cell. hd_bins is computed per-run from the observed gt_hd range (see
        BenchmarkStats._compute_hd_bins), not a fixed [0, 1] split. Empty
        cells (no runs landed there) are left blank, not zero.
        """
        data = self.data
        rows = data.hd_bins
        cols = DEFAULT_CONCAT_PATTERNS
        if not rows:
            print(f"[skip] {filename}: no gt_hd values available to bin -- nothing to draw.")
            return None

        grid = np.full((len(rows), len(cols)), np.nan)
        n_runs_grid = np.zeros((len(rows), len(cols)), dtype=int)
        for r, hd_bin in enumerate(rows):
            for c, pattern in enumerate(cols):
                cell = data.panel_hd_alt.get((pattern, hd_bin))
                if cell is not None and cell.n_runs > 0:
                    grid[r, c] = getattr(cell, metric_attr)
                    n_runs_grid[r, c] = cell.n_runs

        self._apply_theme()
        fig, ax = plt.subplots(figsize=(1.15 * len(cols) + 2.0, 1.0 * len(rows) + 1.8))

        cmap = matplotlib.colormaps["Blues"].copy()
        cmap.set_bad(color=_GRIDLINE)
        masked = np.ma.masked_invalid(grid)
        im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

        for r in range(len(rows)):
            for c in range(len(cols)):
                if np.isnan(grid[r, c]):
                    continue
                value = grid[r, c]
                label_color = _SURFACE if value > 0.55 else _INK_PRIMARY
                ax.text(
                    c, r - 0.12, f"{value:.2f}",
                    ha="center", va="center", fontsize=9, color=label_color,
                )
                ax.text(
                    c, r + 0.22, f"n={n_runs_grid[r, c]}",
                    ha="center", va="center", fontsize=6.5, color=label_color,
                )

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        ax.set_xlabel("alt proportion (concat pattern)", fontsize=9)
        ax.set_ylabel("Squared Hellinger distance (ground-truth Null/Alt separation)", fontsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color=_SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=7.5, color=_BASELINE)

        ax.set_title(title, fontsize=11.5, color=_INK_PRIMARY, pad=10)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        self._add_provenance_footer(fig, data.n_runs_hd_alt)

        out_path = self.out_dir / filename
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path

    def render_hd_alt_f1(self, filename="hd_alt_proportion_f1.png"):
        """
        Squared Hellinger distance (6 equal bins over the observed range) x
        alt proportion (the 6 DEFAULT_CONCAT_PATTERNS values) heatmap,
        colored by mean F1.
        """
        return self._render_hd_alt_heatmap(
            "mean_f1", "Mean F1 by squared Hellinger distance x alt proportion", filename
        )

    def render_hd_alt_auc(self, filename="hd_alt_proportion_auc.png"):
        """
        Same grid as hd_alt_proportion_f1.png, colored by mean ROC-AUC
        (record.auc, averaged per cell) instead of F1 -- see HdAltCell for
        real-vs-legacy-proxy ROC-AUC.
        """
        return self._render_hd_alt_heatmap(
            "mean_auc", "Mean ROC-AUC by squared Hellinger distance x alt proportion", filename
        )

    def render(self):
        """Renders all figures; returns the list of written PNG paths."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.data.all_null:
            renders = [lambda: self.render_panel_a("accuracy.png"), self.render_relerr, self.render_em_divergence]
        else:
            renders = [self.render_panel_a, self.render_panel_b, self.render_relerr, self.render_em_divergence,
                       self.render_hd_alt_f1, self.render_hd_alt_auc]
        return [path for path in (r() for r in renders) if path is not None]



# Caster/phlag flags mirrored onto benchmark.py's own parser -- recorded per
# run into <out_dir>/args.json -- (dest, forwarded flag string, is_store_true_flag).
# Each dest matches caster.py's/phlag.py's own build_parser() dest exactly, so
# vars(args) values can be forwarded straight through. step_size is caster's
# alone here but shared with phlag (see _build_forward_args's callers in
# run_all()) since phlag's -s is passed
# separately from this list.
CASTER_ARG_SPECS = [
    ("window_size", "-w", False),
    ("step_size", "-s", False),
    ("dist_type", "-d", False),
    ("normalize", "-n", True),
    ("norm_eps", "--norm-eps", True),
    ("exp_minus", "--exp-minus", True),
    ("all_null", "--all-null", True),
    ("shuffle_null", "--shuffle-null", "bool"),
    ("signal", "--topologies", False),
    ("shift_caster", "--shift-caster", True),
    ("pair", "--pair", True),
    ("site", "--site", "bool"),
    ("chunk_size", "--chunk", False),
    ("chunk_scores", "--chunk-scores", False),
    ("zscale", "-z", True),
    ("ilr", "-i", True),
]
PHLAG_ARG_SPECS = [
    ("dist_type", "-d", False),
    ("null_emission_parameterization", "--np", False),
    ("alt_emission_parameterization", "--ap", False),
    ("inner_iters", "-l", False),
    ("emission_lambda", "--lam", False),
    ("double_variance_init", "--double-variance-init", True),
    ("floor_fix", "--floor-fix", "bool"),
    ("eig_floor", "--eig-floor", "bool"),
    ("ehd", "--ehd", True),
    ("mle_eps", "--mle-eps", False),
    ("entropy_scale", "--entropy-scale", True),
    ("total_scale", "--total-scale", True),
    ("no_jitter", "--no-jitter", True),
    ("kde", "--kde", False),
    ("kde_loo", "--kde-loo", False),
    ("kde_h", "--kde-h", False),
    ("kde_iter", "--kde-iter", False),
    ("kde_inner", "--kde-inner", False),
    ("kde_tol", "--kde-tol", False),
    ("lm_best", "--lm-best", True),
    ("own_init", "--own-init", "bool"),
    ("current_params", "--current-params", "bool"),
    ("bd_ll", "--bd-ll", "bool"),
    ("hd_ll", "--hd-ll", "bool"),
    ("joint", "--joint", True),
    ("no_floor", "--no-floor", True),
    ("null_majority", "--null-majority", "tristate"),
    ("repulsion_optimizer", "--repulsion-optimizer", False),
    ("annealing", "--annealing", True),
    ("lm_damping", "--mu", False),
    ("silhouette_threshold", "-t", False),
    ("n_clusters", "-k", False),
    ("best_paths", "-p", False),
    ("correct_transition", "--correct-transition", False),
    ("dirichlet_mean", "--dirichlet-mean", True),
    ("prior_init_probs", "--prior-init-probs", True),
    ("topologies", "--topologies", False),
    ("rho", "--rho", False),
    ("beta", "--beta", False),
    ("beta_prime", "--beta-prime", False),
    ("pareto", "--pareto", "optional"),
]
MIRRORED_DESTS = [dest for dest, _, _ in CASTER_ARG_SPECS] + [dest for dest, _, _ in PHLAG_ARG_SPECS]

# Path-segment <-> phlag-flag conventions used by hand-typed --create paths
# (see bench/script.sh, e.g. ".../rho0.9_beta4.0", ".../annealing",
# ".../var2x", ".../repulsion", ".../lam2.0", ".../correct-transition";
# rho/beta below, the rest from phlag.utils.PHLAG_SEGMENT_DEFAULTS) -- an
# omitted --create derives them (default_create_path), but a hand-typed one
# can silently drift from the flags actually passed. Shared by resolve_run_dir's fail-fast check
# below and .claude/skills/check-run-args/audit_args.py's retroactive sweep,
# so the two stay in sync instead of duplicating the regexes by hand.
SEGMENT_CONVENTIONS = [
    dict(
        name="rho_beta",
        regex=re.compile(r"^rho([-\d.eE+]+)_beta([-\d.eE+]+)$"),
        is_set=lambda d: (d.get("rho") is not None or d.get("beta") is not None)
            and not (d.get("beta") is None and d.get("beta_prime") is not None),
        matches=lambda m, d: d.get("rho") == float(m.group(1)) and d.get("beta") == float(m.group(2)),
        expected=lambda d: f"rho{d.get('rho')}_beta{d.get('beta')}",
    ),
    dict(
        name="rho_betaprime",
        regex=re.compile(r"^rho([-\d.eE+]+)_betaprime([-\d.eE+]+)$"),
        is_set=lambda d: d.get("beta") is None and d.get("beta_prime") is not None,
        matches=lambda m, d: d.get("rho") == float(m.group(1)) and d.get("beta_prime") == float(m.group(2)),
        expected=lambda d: f"rho{d.get('rho')}_betaprime{d.get('beta_prime')}",
    ),
    dict(
        name="shuffle_null",
        regex=re.compile(r"^shuffle-null$"),
        is_set=lambda d: bool(d.get("shuffle_null")),
        matches=lambda m, d: bool(d.get("shuffle_null")),
        expected=lambda d: "shuffle-null",
    ),
]


def check_segment_conventions(rel_parts, data):
    """Cross-checks SEGMENT_CONVENTIONS both ways against a run dir's path
    parts and its (would-be or on-disk) args.json dict: a convention segment
    present in rel_parts must match data's value, and a non-default value in
    data must have a matching segment somewhere in rel_parts. Returns a list
    of human-readable problem strings, empty if consistent."""
    problems = []
    for conv in SEGMENT_CONVENTIONS:
        matched_part = next((p for p in rel_parts if conv["regex"].match(p)), None)
        if matched_part is not None:
            if not conv["matches"](conv["regex"].match(matched_part), data):
                problems.append(f"'{matched_part}' segment present but args disagree (expected {conv['expected'](data)!r})")
        elif conv["is_set"](data):
            problems.append(f"{conv['name']} flags imply a {conv['expected'](data)!r} segment, but none found in the path")
    from phlag.utils import PHLAG_SEGMENT_DEFAULTS, parse_phlag_param_segment, phlag_param_segment, phlag_segment_value
    found = {}
    for part in rel_parts:
        for dest in (parse_phlag_param_segment(part) or {}):
            if dest in PHLAG_SEGMENT_DEFAULTS:
                found[dest] = part
    for dest, default in PHLAG_SEGMENT_DEFAULTS.items():
        value = phlag_segment_value(data, dest)
        expected = phlag_param_segment(dest, value)
        if dest in found:
            if parse_phlag_param_segment(found[dest]) != parse_phlag_param_segment(expected):
                problems.append(f"'{found[dest]}' segment present but args disagree (expected {expected!r})")
        elif value != default:
            problems.append(f"{dest} flags imply a {expected!r} segment, but none found in the path")
    return problems


def _build_forward_args(args, specs):
    """Builds a flat CLI token list from args' mirrored-flag dests, per specs
    (see CASTER_ARG_SPECS/PHLAG_ARG_SPECS) -- store_true flags are included
    only when true, everything else is included whenever set (not None)."""
    tokens = []
    for dest, flag, is_store_true in specs:
        value = getattr(args, dest)
        if is_store_true == "tristate":
            if value is not None:
                tokens.append(flag if value else "--no-" + flag.lstrip("-"))
        elif is_store_true == "bool":
            tokens.append(flag if value else "--no-" + flag.lstrip("-"))
        elif is_store_true == "optional":
            if flag == "--pareto" and value:
                tokens += [flag] + ([] if value is True else [str(value)])
            elif value:
                tokens += [flag] if value is True else [flag, str(value)]
        elif is_store_true:
            if value:
                tokens.append(flag)
        elif value is not None:
            tokens += [flag, str(value)]
    if specs is PHLAG_ARG_SPECS and getattr(args, "pareto", False) and not args.joint:
        tokens.append("--no-joint")
    if specs is PHLAG_ARG_SPECS and not getattr(args, "pareto", False) and all(getattr(args, d, None) is None for d in ("rho", "beta", "beta_prime")):
        tokens.append("--no-prior")
    return tokens


def _explicit_dests(argv, parser):
    """The set of option dests actually set by argv (as opposed to left at
    their parser default) -- every non-positional default is swapped for a
    unique sentinel first, so a dest surviving parse_known_args with a
    non-sentinel value must have come from argv itself, even if that value
    happens to equal the flag's real default. Used by --sweep (to refuse
    also passing its own FLAG directly on this invocation)."""
    sentinel = object()
    dests = [a.dest for a in parser._actions if a.dest != "help" and a.option_strings]
    empty_ns = argparse.Namespace(**{dest: sentinel for dest in dests})
    ns, _ = parser.parse_known_args(argv, namespace=empty_ns)
    return {dest for dest in dests if getattr(ns, dest) is not sentinel}


def _build_parser():
    from phlag.utils import KdeAction, RemovedItersAction, inner_iters_option, kde_h_option, kde_option, kde_tol_option
    parser = argparse.ArgumentParser(
        description="Benchmark: run caster and phlag over every dataset in simulations/ "
                    "(always a fresh caster+phlag pass, skipping only items whose "
                    "report.tsv already exists), then summarize every "
                    "finished run into the Figure-3 panels."
    )
    parser.add_argument(
        "--create",
        dest="create",
        type=str,
        default=None,
        metavar="PATH",
        help="Omitted: derived from this invocation's flags (see "
             "default_create_path). Otherwise runs at PATH -- a FULL output tree path relative to the repo "
             "root, starting with 'store/' (the symlink to $CONNECTION_DIR), "
             "e.g. 'store/phlag/gaussian/repulsion/w50k_s1k/benchmark/"
             "annealing/tau2x'. This is exactly what an earlier command's own "
             "printed output paths, or shell tab-completion from the repo "
             "root, produce -- paste/complete straight from there. Always "
             "just runs against PATH with THIS invocation's flags, whether "
             "PATH is new or partially done; already finished (report.txt) with "
             "the same flags is skipped unless --resummarize -- to force a "
             "clean redo, delete PATH's own report.txt/args.json/source/"
             "runs.tsv/bins.tsv/analysis.tsv/reports/*.png first. This "
             "invocation's resolved caster/phlag flags (see below) are "
             "recorded into PATH's args.json immediately, before any "
             "processing.",
    )
    parser.add_argument(
        "--sweep",
        dest="sweep",
        default=None,
        metavar="FLAG=V1,V2,...",
        help="Runs one leaf per comma-separated value "
             "of FLAG (one of the mirrored caster/phlag flags below), nested "
             "under --create's PATH as one container (each leaf named "
             "'<dest>=<value>/') instead of a single run. "
             "Must be given as one glued token, '--sweep=FLAG=V1,V2,...' (e.g. "
             "'--sweep=-w=500k,250k,100k') -- a space before FLAG makes argparse "
             "mistake it for another flag, since FLAG itself starts with '-'. "
             "FLAG must not also be passed directly on this invocation. "
             "Single-axis only -- --sweep can't be repeated.",
    )
    parser.add_argument(
        "--resummarize", action="store_true",
        help="Run even if PATH already has report.txt with these same flags "
             "(otherwise skipped) -- rewrites runs.tsv/bins.tsv/analysis.tsv "
             "from the existing reports.",
    )
    parser.add_argument(
        "--errorbar",
        dest="errorbar",
        default="sd",
        choices=list(ERRORBAR_KINDS),
        help="Error bar shown on each aggregated cell (default: sd)",
    )

    from phlag.caster import int_or_abbrev, DEFAULT_NORM_EPS
    caster_group = parser.add_argument_group(
        "caster flags", "Forwarded to caster (and, when both stages run, to phlagster)."
    )
    caster_group.add_argument(
        "-w", "--window-size", dest="window_size", type=int_or_abbrev, default=10000,
        help="Forwarded to caster's -w (default: 10000 / 10k).",
    )
    caster_group.add_argument(
        "-s", "--step-size", dest="step_size", type=int_or_abbrev, default=None,
        help="Forwarded to both caster's -s and phlag's -s/--step-size (default: -w, non-overlapping).",
    )
    caster_group.add_argument(
        "-d", "--dist-type", dest="dist_type", default="gaussian", choices=["gaussian", "gmm"],
        help="Forwarded to caster's -d/--dist-type (default: gaussian).",
    )
    caster_group.add_argument(
        "-n", "--normalize", dest="normalize", action="store_true",
        help="Forwarded to caster's -n.",
    )
    caster_group.add_argument(
        "--norm-eps", dest="norm_eps", action="store_true",
        help="Forwarded to caster's --norm-eps: guards -n/--normalize's near-zero "
             f"divisor blowup (clamped to {DEFAULT_NORM_EPS}) instead of the "
             "original unguarded division. Off by default; on writes to its own "
             "'normalize/norm-eps' cache entry rather than overwriting the "
             "existing 'normalize' one.",
    )
    caster_group.add_argument(
        "--exp-minus", dest="exp_minus", action="store_true",
        help="Forwarded to caster's --exp-minus: topology columns x -> exp(-x), "
             "cached under its own nested 'exp-minus' entry.",
    )
    caster_group.add_argument(
        "--shift-caster", dest="shift_caster", action="store_true",
        help="Forwarded to caster's --shift-caster.",
    )
    caster_group.add_argument(
        "--pair", dest="pair", action="store_true",
        help="Forwarded to caster's --pair (caster-pair/quartet-scoring mode instead of dstar).",
    )
    caster_group.add_argument(
        "--site", dest="site", action=argparse.BooleanOptionalAction, default=None,
        help="Forwarded to caster's --site (caster-site mode instead of dstar; mutually exclusive with --pair).",
    )
    caster_group.add_argument(
        "-c", "--chunk", dest="chunk_size", type=int_or_abbrev, default=None,
        help="Forwarded to caster's -c/--chunk (default: -w's window size).",
    )
    caster_group.add_argument(
        "--chunk-scores", dest="chunk_scores", type=str, default=None,
        help="Forwarded to caster's --chunk-scores.",
    )
    caster_group.add_argument(
        "-z", "--zscale", dest="zscale", action="store_true",
        help="Forwarded to caster's -z/--zscale.",
    )
    caster_group.add_argument(
        "-i", "--ilr", dest="ilr", action="store_true",
        help="Forwarded to caster's -i/--ilr.",
    )

    phlag_group = parser.add_argument_group("phlag flags", "Forwarded to phlag.")
    phlag_group.add_argument(
        "--np", dest="null_emission_parameterization", type=str.lower,
        default="free", choices=["free", "repulsion", "null-alt-zero", "null-alt-equal", "null-alt-equal-num", "null-alt-num", "bl-anchor"],
        help="Forwarded to phlag's --np (default: free).",
    )
    phlag_group.add_argument(
        "--ap", dest="alt_emission_parameterization", type=str.lower,
        default="free", choices=["free", "repulsion"],
        help="Forwarded to phlag's --ap (default: free).",
    )
    phlag_group.add_argument(
        "-l", "--inner-iters", dest="inner_iters", type=inner_iters_option, default=275, metavar="N",
        help="Forwarded to phlag's -l/--inner-iters: total inner EM steps (default: 275).",
    )
    phlag_group.add_argument("-L", "--n-iters", dest="removed_iters", action=RemovedItersAction, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    phlag_group.add_argument(
        "--lam", dest="emission_lambda", type=float, default=1.0,
        help="Forwarded to phlag's --lam (default: 1.0).",
    )
    phlag_group.add_argument(
        "--double-variance-init", dest="double_variance_init", action="store_true",
        help="Forwarded to phlag's --double-variance-init.",
    )
    parser.add_argument(
        "--floor-fix", dest="floor_fix", action=argparse.BooleanOptionalAction, default=True,
        help="Forwarded to phlag's --floor-fix/--no-floor-fix (default: on).",
    )
    parser.add_argument(
        "--eig-floor", dest="eig_floor", action=argparse.BooleanOptionalAction, default=True,
        help="Forwarded to phlag's --eig-floor/--no-eig-floor (repulsion only; default: on).",
    )
    parser.add_argument(
        "--ehd", dest="ehd", action="store_true",
        help="Forwarded to phlag's --ehd (repulsion only).",
    )
    parser.add_argument(
        "--mle-eps", dest="mle_eps", type=float, default=1e-7,
        help="Forwarded to phlag's --mle-eps (repulsion only; default: 1e-7).",
    )
    parser.add_argument(
        "--entropy-scale", dest="entropy_scale", action="store_true",
        help="Forwarded to phlag's --entropy-scale (repulsion only).",
    )
    parser.add_argument(
        "--total-scale", dest="total_scale", action="store_true",
        help="Forwarded to phlag's --total-scale (repulsion only).",
    )
    phlag_group.add_argument(
        "--own-init", dest="own_init", action=argparse.BooleanOptionalAction, default=True,
        help="Forwarded to phlag's --own-init/--no-own-init (repulsion only; default: on).",
    )
    phlag_group.add_argument(
        "--current-params", dest="current_params", action=argparse.BooleanOptionalAction, default=True,
        help="Forwarded to phlag's --current-params/--no-current-params (repulsion only; default: on).",
    )
    phlag_group.add_argument(
        "--bd-ll", dest="bd_ll", action=argparse.BooleanOptionalAction, default=False,
        help="Forwarded to phlag's --bd-ll/--no-bd-ll (repulsion only; overrides --hd-ll; default: off).",
    )
    phlag_group.add_argument(
        "--hd-ll", dest="hd_ll", action=argparse.BooleanOptionalAction, default=False,
        help="Forwarded to phlag's --hd-ll/--no-hd-ll (repulsion only; default: off).",
    )
    phlag_group.add_argument(
        "--joint", dest="joint", action=argparse.BooleanOptionalAction, default=None,
        help="Forwarded to phlag's --joint (repulsion only; default: on with --pareto, else off).",
    )
    parser.add_argument(
        "--lm-best", dest="lm_best", action="store_true",
        help="Forwarded to phlag's --lm-best (LM fits only).",
    )
    parser.add_argument(
        "--no-jitter", dest="no_jitter", action="store_true",
        help="Forwarded to phlag's --no-jitter (gaussian only).",
    )
    parser.add_argument(
        "--kde", dest="kde", action=KdeAction, nargs="?", const="post", default=None, type=kde_option,
        help="Forwarded to phlag's --kde [post|hmm|first|likelihood|X] (gaussian only; default: off).",
    )
    parser.add_argument(
        "--kde-loo", dest="kde_loo", action=KdeAction, nargs="?", const="post", default=None, type=kde_option,
        help="Forwarded to phlag's --kde-loo [mode]: used instead of --kde, leave-one-out densities (default: off).",
    )
    parser.add_argument(
        "-Lk", "--kde-iter", dest="kde_iter", type=int, default=None, metavar="K",
        help="Forwarded to phlag's -Lk: switch to KDE EM after outer iteration K, 0 = from the start (bare --kde only).",
    )
    parser.add_argument(
        "-lk", "--kde-inner", dest="kde_inner", type=int, default=0, metavar="N",
        help="Forwarded to phlag's -lk: switch to KDE at the N-th inner step after outer iteration -Lk "
             "(-Lk 0: 0 = uniform 1/n weights, 1 = initial Gaussian posterior).",
    )
    parser.add_argument(
        "--kde-tol", dest="kde_tol", type=kde_tol_option, default=1e-3, metavar="TOL",
        help="Forwarded to phlag's --kde-tol: M-step log-likelihood change that triggers --kde likelihood's switch (default: 0.001).",
    )
    parser.add_argument(
        "--kde-h", dest="kde_h", type=kde_h_option, default=None, metavar="H",
        help="Forwarded to phlag's --kde-h: KDE bandwidth. Written '-h H' when --kde is given.",
    )
    parser.add_argument(
        "--no-floor", dest="no_floor", action="store_true",
        help="Forwarded to phlag's --no-floor.",
    )
    parser.add_argument(
        "--null-majority", dest="null_majority", action=argparse.BooleanOptionalAction, default=None,
        help="Forwarded to phlag's --null-majority/--no-null-majority.",
    )
    phlag_group.add_argument(
        "--repulsion-optimizer", dest="repulsion_optimizer", type=str.lower,
        default="lm", choices=["lm", "gd"],
        help="Forwarded to phlag's --repulsion-optimizer (default: lm).",
    )
    phlag_group.add_argument(
        "--annealing", dest="annealing", action="store_true",
        help="Forwarded to phlag's --annealing.",
    )
    phlag_group.add_argument(
        "--pareto-jobs", dest="pareto_jobs", type=int, default=8,
        help="Bare --pareto: cores per locus, one single-threaded worker per config (forwarded as phlag --pareto-jobs); "
             "TOTAL_CORE_BUDGET // this loci run at once.",
    )
    phlag_group.add_argument(
        "--pareto", dest="pareto", nargs="?", const=True, default=False, choices=("em", "transition", "hmm", "oracle", "knee", "likelihood"),
        help="Forwarded to phlag's --pareto. Bare: per-locus ext-avg sweep -> <pattern>_pareto.tsv next to each report (no plot); "
             "pareto/ leaf = per-locus max Viterbi eHD - null_frac config (its report in <label>/). em/transition/hmm: per locus, only the chosen "
             "preset fit is reported; path segment 'pareto-<mode>'. oracle: per locus, the max-F1 config of the parent run's bare sweep "
             "(<pattern>_pareto.tsv with every config's fit saved; only that config is fit), else a full ext-avg sweep; path segment 'pareto-oracle'. "
             "knee: per locus, the knee config (see phlag --pareto), picked from the parent run's bare sweep or its pareto-oracle/ "
             "sweep if every config's fit was saved, else a full sweep; knee_solution column of <pattern>_pareto.tsv = the solution set, summary F1 = mean F1 over it (other metrics: knee config); path segment 'pareto-knee'. "
             "likelihood: per locus, the max Viterbi log-likelihood config, picked like knee; path segment 'pareto-likelihood'. "
             "Every sweep saves each config's report and fit in <label>/.",
    )
    phlag_group.add_argument(
        "--mu", dest="lm_damping", type=float, default=1.0,
        help="Forwarded to phlag's --mu (default: 1.0).",
    )
    phlag_group.add_argument(
        "-t", "--silhouette-threshold", dest="silhouette_threshold", type=float, default=0.5,
        help="Forwarded to phlag's -t/--silhouette-threshold (default: 0.5).",
    )
    phlag_group.add_argument(
        "-k", "--n-clusters", dest="n_clusters", type=int, default=2,
        help="Forwarded to phlag's -k/--n-clusters (default: 2).",
    )
    phlag_group.add_argument(
        "-p", "--best-paths", dest="best_paths", type=int, default=1,
        help="Forwarded to phlag's -p/--best-paths (default: 1).",
    )
    phlag_group.add_argument(
        "--correct-transition", dest="correct_transition", nargs="?", const="auto", default=None,
        help="Forwarded to phlag's --correct-transition.",
    )
    phlag_group.add_argument(
        "--dirichlet-mean", dest="dirichlet_mean", action="store_true",
        help="Forwarded to phlag's --dirichlet-mean.",
    )
    phlag_group.add_argument(
        "--prior-init-probs", dest="prior_init_probs", action="store_true",
        help="Forwarded to phlag's --prior-init-probs.",
    )
    from phlag.utils import TopologiesAction, TOPOLOGIES_HELP
    phlag_group.add_argument(
        "--topologies", dest="topologies", nargs="+", action=TopologiesAction, default=None,
        help=f"Forwarded to phlag's --topologies. {TOPOLOGIES_HELP}",
    )
    phlag_group.add_argument(
        "--rho", dest="rho", type=float, default=None,
        help="Forwarded to phlag's --rho (default: 0.9, also with only --beta/--beta-prime; none with --no-prior or bare --pareto).",
    )
    phlag_group.add_argument(
        "--beta", dest="beta", type=float, default=None,
        help="Forwarded to phlag's --beta (default: 4, also with only --rho).",
    )
    phlag_group.add_argument(
        "--no-prior", dest="no_prior", action="store_true",
        help="No sticky Dirichlet transition prior (forwards phlag's --no-prior).",
    )
    phlag_group.add_argument(
        "--beta-prime", dest="beta_prime", type=float, default=None,
        help="Forwarded to phlag's --beta-prime (beta = beta_prime * window count; "
             "ignored if --beta is set).",
    )

    parser.add_argument(
        "--shuffle-null", dest="shuffle_null", action=argparse.BooleanOptionalAction, default=True,
        help="Forwarded to caster's --shuffle-null: score the shuffled-Null-block <pattern>.fa "
             "(default, 'shuffle-null' caster/run-dir segment) or, with --no-shuffle-null, the "
             "ordered <pattern>_inc.fa (no segment; matches pre-shuffle runs).",
    )
    parser.add_argument(
        "--all-null", dest="all_null", action="store_true",
        help="Forwarded to caster's --all-null: each run's anomaly windows dropped, leaving "
             "a shorter all-Null sequence; ground truth all Null. "
             "Adds an 'all-null' run-dir segment.",
    )
    parser.add_argument(
        "change",
        nargs="?",
        default=None,
        help="Short description of what's different in this run compared to earlier ones; "
             "written to report.txt in the run's output folder, alongside how long the run took",
    )
    parser.set_defaults(signal=None)
    return parser


def _resolve_sweep_spec(raw, parser, explicit_dests):
    """Parses --sweep's 'FLAG=V1,V2,...' into (dest, [(raw_value, converted_value), ...]),
    converting each raw value through FLAG's own argparse action type (so
    int_or_abbrev-typed flags like -w/-s/-L parse '500k' etc. correctly).
    Errors (via parser.error) on an unrecognized/non-mirrored FLAG, no values,
    or FLAG also being passed directly on this invocation."""
    if "=" not in raw:
        parser.error(f"--sweep {raw!r} must be of the form FLAG=V1,V2,...")
    flag_str, values_str = raw.split("=", 1)
    action = parser._option_string_actions.get(flag_str)
    if action is None or action.dest not in MIRRORED_DESTS:
        parser.error(f"--sweep flag {flag_str!r} is not one of this parser's mirrored caster/phlag flags")
    dest = action.dest
    if dest in explicit_dests:
        parser.error(f"--sweep {flag_str}=... can't be combined with passing {flag_str} directly")
    raw_values = [v for v in values_str.split(",") if v]
    if not raw_values:
        parser.error(f"--sweep {raw!r}: no values given")
    type_fn = action.type or (lambda v: v)
    return dest, [(v, type_fn(v)) for v in raw_values]


def parse_arguments(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    from phlag.utils import fill_prior, normalize_kde_args, rewrite_kde_h
    argv = rewrite_kde_h(argv)
    parser = _build_parser()
    args = parser.parse_args(argv)
    normalize_kde_args(args, parser)
    args.explicit_dests = _explicit_dests(argv, _build_parser())
    if args.step_size is None:
        args.step_size = args.window_size
    if args.no_prior and (args.rho is not None or args.beta is not None or args.beta_prime is not None):
        parser.error("--no-prior excludes --rho/--beta/--beta-prime")
    if not args.pareto and not args.no_prior and args.rho is None and args.beta is None and args.beta_prime is None:
        args.rho, args.beta = 0.9, 4.0
    fill_prior(args)
    if args.site is None:
        args.site = not args.pair
    if args.joint is None:
        args.joint = bool(args.pareto) and args.dist_type == "gaussian" and all(
            getattr(args, d) in ("free", "repulsion") for d in ("null_emission_parameterization", "alt_emission_parameterization")
            if d in args.explicit_dests)
    if args.joint:
        for dest in ("null_emission_parameterization", "alt_emission_parameterization"):
            if dest not in args.explicit_dests:
                setattr(args, dest, "repulsion")
    if not args.pareto and "repulsion" not in (args.null_emission_parameterization, args.alt_emission_parameterization):
        args.eig_floor = False
        args.ehd = False
        if not (args.kde or args.kde_loo) or args.mle_eps == 1e-7:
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
    if not args.pareto:
        from phlag.utils import uses_lm
        if not uses_lm(args.null_emission_parameterization, args.alt_emission_parameterization, args.repulsion_optimizer or "lm"):
            args.lm_best = False
    if args.joint:
        args.own_init = False
        args.total_scale = False
    if args.sweep is not None:
        args.sweep = _resolve_sweep_spec(args.sweep, parser, args.explicit_dests)
    return args


def discover_leaf_dirs(sim_root):
    """Every simulation leaf directory (one holding a 'concat' subdirectory), sorted.
    The 'null' category is excluded -- it has no Figure-3 column mapping and is not
    part of the benchmark."""
    leaf_dirs = sorted(
        {p.parent for p in sim_root.rglob("concat") if p.is_dir()},
        key=lambda p: p.relative_to(sim_root).as_posix(),
    )
    return [d for d in leaf_dirs if d.relative_to(sim_root).parts[0] != "null"]


def get_expected_sim_output_dir(sim_path, leaf_dir, dist_type=DEFAULT_DIST_TYPE,
                                window_size=DEFAULT_WINDOW_SIZE, step_size=DEFAULT_STEP_SIZE,
                                base_override=None):
    """
    Where phlag's report.tsv for ``leaf_dir`` lands under one pinned
    (dist_type, window, step) configuration (or under ``base_override``).
    Caster's scores.tsv has its own, base-independent location -- see
    get_expected_caster_sim_dir.

    ``sim_path`` only feeds ``get_simulation_categories`` -- it may be the source
    FASTA or the leaf directory itself, and need not exist; it must, however, be
    a FULL path rather than a bare node name, because node names such as 'N228'
    live under four different category directories at once.

    ``base_override``: a path (relative to the phlag output root) to use in
    place of the usual ``<dist_type>/w<W>_s<S>`` prefix -- for locating
    output that has been relocated under a differently-structured
    caster/phlag ``--output-base`` variant tree.
    """
    from phlag.utils import get_data_dir, get_phlag_output_base, get_simulation_categories, get_short_sim_name
    from phlag.caster import format_val

    phlag_base = get_phlag_output_base(get_data_dir())
    cats = get_simulation_categories(str(sim_path))
    short_sim = get_short_sim_name(leaf_dir.name)

    if base_override is not None:
        base = phlag_base / base_override
    else:
        window_str = format_val(window_size)
        step_str = format_val(step_size)
        base = phlag_base / dist_type / f"w{window_str}_s{step_str}"
    if cats:
        return base / cats[0] / cats[1] / short_sim
    return base / short_sim


def get_expected_caster_sim_dir(sim_path, leaf_dir,
                                window_size=DEFAULT_WINDOW_SIZE, step_size=DEFAULT_STEP_SIZE,
                                pair=False, site=False, chunk_size=None, normalize=False, zscale=False, ilr=False,
                                norm_eps=False, exp_minus=False, signal=None, all_null=False, shuffle_null=False):
    """
    Where caster's scores.tsv for ``leaf_dir`` lands -- always the canonical,
    --output-base/dist_type-independent store/caster/w<W>_s<S>/ location (see
    phlag/caster.py's own output-path derivation), not nested under
    store/phlag/ at all: unlike get_expected_sim_output_dir there's no
    dist_type/base_override here -- caster's windowed dstar statistics don't
    depend on any phlag-side model/variant choice, so every dist_type/variant
    tree reads the same cached scores.tsv instead of each getting its own
    copy recomputed from scratch.

    ``pair``/``site``/``chunk_size`` mirror phlag/caster.py's own --bench
    keying: when pair or site is set, the tree is keyed
    store/caster/c<chunk>_s<S>/ instead, so a --pair/--site run never
    collides with a dstar run (or each other) sharing the same -w/-s.
    ``site``/``normalize``/``ilr`` each nest their own named subdirectory
    ('site'/'normalize'/'ilr') under the size segment rather than a flat
    suffix (matching phlag/caster.py's own directory naming); ``zscale``
    still appends a flat "_z" suffix to the size segment itself. ``ilr``
    implies closure, so it nests in place of (not stacked with)
    ``normalize``, even if ``normalize`` is also True -- mirrors
    phlag/caster.py's own `_derive_output_path` precedence. ``norm_eps`` is a
    boolean (mirrors --norm-eps, itself a boolean -- see apply_normalize) that
    nests its own 'norm-eps' segment under 'normalize' when True, same
    reasoning as site/normalize/ilr: it changes what's in scores.tsv, so it
    must not share a cache entry with the (default, unguarded) 'normalize'
    tree. Any new caster/phlag flag that changes cached output should get the
    same treatment here and in phlag/caster.py's `_derive_output_path`.

    ``sim_path``/``leaf_dir`` semantics match get_expected_sim_output_dir.
    """
    from phlag.utils import get_data_dir, get_simulation_categories, get_short_sim_name
    from phlag.caster import format_val

    cats = get_simulation_categories(str(sim_path))
    short_sim = get_short_sim_name(leaf_dir.name)

    step_str = format_val(step_size)
    zscale_suffix = "_z" if zscale else ""
    if pair or site:
        pair_chunk = chunk_size if chunk_size is not None else window_size
        size_prefix = f"c{format_val(pair_chunk)}_s{step_str}{zscale_suffix}"
    else:
        size_prefix = f"w{format_val(window_size)}_s{step_str}{zscale_suffix}"
    base = get_data_dir() / "caster" / size_prefix
    if site:
        base = base / "site"
    if signal:
        base = base / signal
    if ilr:
        base = base / "ilr"
    elif normalize:
        base = base / "normalize"
        if norm_eps:
            base = base / "norm-eps"
    if exp_minus:
        base = base / "exp-minus"
    if all_null:
        base = base / "all-null"
    if shuffle_null:
        base = base / "shuffle-null"
    if cats:
        return base / cats[0] / cats[1] / short_sim
    return base / short_sim


def get_expected_scores_path(fasta_path, leaf_dir,
                             window_size=DEFAULT_WINDOW_SIZE, step_size=DEFAULT_STEP_SIZE,
                             pair=False, site=False, chunk_size=None, normalize=False, zscale=False, ilr=False,
                             norm_eps=False, exp_minus=False, signal=None, all_null=False, shuffle_null=False):
    from phlag.utils import clean_locus_name

    sim_output_dir = get_expected_caster_sim_dir(
        fasta_path, leaf_dir,
        window_size=window_size, step_size=step_size,
        pair=pair, site=site, chunk_size=chunk_size, normalize=normalize, zscale=zscale, ilr=ilr,
        norm_eps=norm_eps, exp_minus=exp_minus, signal=signal, all_null=all_null, shuffle_null=shuffle_null,
    )
    pattern_stem = clean_locus_name(fasta_path.stem)
    return sim_output_dir / pattern_stem / "scores.tsv"


def get_expected_report_path(fasta_path, leaf_dir, dist_type=DEFAULT_DIST_TYPE,
                             window_size=DEFAULT_WINDOW_SIZE, step_size=DEFAULT_STEP_SIZE,
                             base_override=None):
    from phlag.utils import clean_locus_name

    sim_output_dir = get_expected_sim_output_dir(
        fasta_path, leaf_dir, dist_type=dist_type,
        window_size=window_size, step_size=step_size,
        base_override=base_override,
    )
    pattern_stem = clean_locus_name(fasta_path.stem)
    if base_override is not None:
        # A base_override always names a specific benchmark run's own
        # <out_dir>/reports/ tree -- phlag writes there flat (--bench mode).
        return sim_output_dir / f"{pattern_stem}.tsv"
    return sim_output_dir / pattern_stem / "report.tsv"


def get_run_reports_base_override(out_dir):
    """
    out_dir's own reports/ subdir, expressed relative to the shared phlag
    output root -- the single value used both as phlag's --output-base (so it
    writes report.tsv directly into <out_dir>/reports/..., flat, via --bench)
    and as get_expected_report_path/BenchmarkStats.collect's base_override
    (so the same location is read back), keeping write and read in lockstep.
    """
    from phlag.utils import get_data_dir, get_phlag_output_base

    phlag_base = get_phlag_output_base(get_data_dir()).resolve()
    return (out_dir / "reports").relative_to(phlag_base).as_posix()


def run_step(cmd, label, cwd=None, env=None):
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, env=env)
    if result.returncode != 0:
        return False, result.stderr
    return True, result.stdout


def create_source_snapshot():
    """
    Copies both phlag/ (the package caster/phlag run out of) and bench/ (this
    module, phlagster.py) into a temp dir, so a run_all() call's subprocess
    invocations -- including the phlagster path -- stay frozen against
    whatever the source tree looked like when the run started, immune to
    concurrent edits.
    """
    import os
    import tempfile

    from phlag.utils import get_repo_root

    repo_root = get_repo_root()
    snapshot_root = pathlib.Path(tempfile.mkdtemp(prefix="phlag_snapshot_"))
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")
    shutil.copytree(repo_root / "phlag", snapshot_root / "phlag", ignore=ignore)
    shutil.copytree(repo_root / "bench", snapshot_root / "bench", ignore=ignore)
    snapshot_env = dict(os.environ)
    snapshot_env["PHLAG_REPO_ROOT"] = str(repo_root)
    return snapshot_root, snapshot_env


def discover_work_items(sim_root):
    from phlag.utils import find_mapping_file
    work_items, incomplete = [], []
    for leaf_dir in discover_leaf_dirs(sim_root):
        rel_path = leaf_dir.relative_to(sim_root).as_posix()
        mapping_path, mapping_reason = find_mapping_file(leaf_dir)
        if mapping_path is None:
            incomplete.append(f"[skip] {rel_path}: incomplete ({mapping_reason})")
            continue
        concat_dir = leaf_dir / "concat"
        fasta_paths = [concat_dir / f"{p}.fa" for p in DEFAULT_CONCAT_PATTERNS
                       if (concat_dir / f"{p}.fa").is_file() or any(concat_dir.glob(f"*{p}.fa.zst"))
                       ] if concat_dir.is_dir() else []
        if not fasta_paths:
            incomplete.append(f"[skip] {rel_path}: incomplete (missing default-pattern concat FASTAs)")
            continue
        work_items += [(leaf_dir, rel_path, fasta_path) for fasta_path in fasta_paths]
    return work_items, incomplete


def scores_path_for(args, fasta_path, leaf_dir):
    return get_expected_scores_path(
        fasta_path, leaf_dir, window_size=args.window_size, step_size=args.step_size,
        pair=args.pair, site=args.site, chunk_size=args.chunk_size,
        normalize=args.normalize, zscale=args.zscale, ilr=args.ilr, norm_eps=args.norm_eps,
        exp_minus=args.exp_minus, signal=args.signal, all_null=args.all_null, shuffle_null=args.shuffle_null,
    )


def planned_work(argv, work_items):
    with contextlib.redirect_stdout(io.StringIO()):
        args = parse_arguments(argv)
        out_dir = resolve_run_dir(args)
    leaves = [(out_dir, args)]
    if args.sweep is not None:
        dest, value_pairs = args.sweep
        leaves = []
        for raw_value, value in value_pairs:
            leaf_args = argparse.Namespace(**vars(args))
            setattr(leaf_args, dest, value)
            if dest == "window_size" and "step_size" not in args.explicit_dests:
                leaf_args.step_size = value
            leaves.append((out_dir / f"{dest}={raw_value}", leaf_args))
    for leaf_dir, leaf_args in leaves:
        if not args.resummarize and finished_with_same_args(leaf_args, leaf_dir):
            continue
        pending = {path for path in (scores_path_for(leaf_args, fasta_path, sim_leaf)
                                     for sim_leaf, _, fasta_path in work_items)
                   if not path.exists()}
        yield leaf_dir, pending


def run_all(args, sim_root, out_dir):
    """
    Runs phlagster (caster + phlag) over every complete simulation leaf x concat-fasta
    combination, restricted to the current affected-fraction sweep (DEFAULT_CONCAT_PATTERNS).
    Every default-pattern FASTA under a leaf's concat/ directory is its own unit of work.
    Anything else found there -- older one-off intervals, stray pattern-token files -- is
    left alone: it is neither run here nor counted by summarize().

    Caster and phlag run as two separate passes over work_items, not one
    combined `phlagster` invocation, so phlag never starts against a
    partially-scored tree: phase 1 runs caster (alone) for every item still
    missing its scores.tsv; phase 2 runs phlag (alone) for every item still
    missing its report.tsv, using whatever scores.tsv now exists (from this
    run's phase 1 or an earlier run). Each stage's own existing output is
    what it checks -- an item whose scores.tsv is already present skips
    caster (even with no report.tsv yet), and an item whose report.tsv is
    already present skips phlag -- so a rerun of the same --create PATH
    continues past whatever finished last time, at whichever stage. If phase
    1 fails or leaves a scores.tsv missing, phase 2 records a failure for
    that item instead of running phlag against a nonexistent input. To force
    a clean redo of an item, delete its scores.tsv and/or report.tsv (or the
    whole PATH, per --create's help).

    args' mirrored-flag values (already fully resolved by the caller -- a
    plain --create's parsed args, or --sweep's args with the swept dest
    overridden onto a copy) are written to <out_dir>/args.json immediately,
    before any processing, mainly as a record of exactly what this run used.

    Caster's scores.tsv stays canonical/shared in its own store/caster/
    w<W>_s<S> tree regardless (see get_expected_caster_sim_dir/caster.py),
    with atomic (write-then-rename) writes, unaffected by this run's own
    output location or dist_type. Phlag, in contrast, is pointed (via --output-base and
    --bench together) directly at THIS run's own <out_dir>/reports/ tree --
    it never touches the shared tree at all, and writes report.tsv there as
    a flat '<pattern>.tsv' file, so there's no separate archive-copy step
    afterward (see get_run_reports_base_override).
    """
    snapshot_root, snapshot_env = create_source_snapshot()

    out_dir.mkdir(parents=True, exist_ok=True)
    mirrored_values = {dest: getattr(args, dest) for dest in MIRRORED_DESTS}
    args_json_path = out_dir / "args.json"
    args_json_path.write_text(json.dumps(mirrored_values, indent=2, default=str) + "\n")
    print(f"Wrote args:           {args_json_path}")

    # Persist a cheap copy of the phlag/ source snapshot (just the .py files
    # this invocation actually ran, already assembled above) into the run
    # dir, overwritten every call -- that's the only place to see what code
    # produced a given run after the fact -- the temp snapshot_root itself is
    # deleted at the end of this function.
    source_snapshot_dir = out_dir / "source"
    if source_snapshot_dir.exists():
        shutil.rmtree(source_snapshot_dir)
    shutil.copytree(snapshot_root / "phlag", source_snapshot_dir)
    print(f"Wrote source snapshot: {source_snapshot_dir}")

    work_items, incomplete = discover_work_items(sim_root)
    for msg in incomplete:
        print(msg)
    skipped_incomplete = len(incomplete)

    report_base_override = get_run_reports_base_override(out_dir)

    caster_forward_args = _build_forward_args(args, CASTER_ARG_SPECS)
    phlag_forward_args = _build_forward_args(args, PHLAG_ARG_SPECS)

    config_lines = [
        f"{len(work_items)} file(s) to process -- caster and phlag run as separate "
        "passes, each skipping items whose own output (scores.tsv / report.tsv) "
        "already exists",
        f"phlag reports write directly to {out_dir / 'reports'} (--bench)",
        "[caster] Effective flags: " + " ".join(f"{d}={getattr(args, d)}" for d, _, _ in CASTER_ARG_SPECS),
        "[phlag] Effective flags: " + " ".join(f"{d}={getattr(args, d)}" for d, _, _ in PHLAG_ARG_SPECS),
    ]
    # Printed once, plainly, before the bar starts -- multiple stacked
    # position= bars (the previous approach) rely on the terminal supporting
    # multi-line ANSI cursor addressing, which not every terminal (e.g. some
    # IDE panels) handles for redraws, so each update was landing on a new
    # line instead of overwriting in place. A single bar's own carriage-return
    # redraw is reliable everywhere, so the header is now just plain text.
    for line in config_lines:
        print(line)

    caster_processed = 0
    processed = 0
    skipped_present = 0
    failures = []

    def record_failure(progress, msg):
        progress.write(f"{RED}[fail] {msg}{RESET}")
        failures.append(msg)

    items = []
    for leaf_dir, rel_path, fasta_path in work_items:
        scores_path = scores_path_for(args, fasta_path, leaf_dir)
        report_path = get_expected_report_path(
            fasta_path, leaf_dir, base_override=report_base_override
        )
        if not scores_path.exists() and not fasta_path.is_file():
            incomplete.append(f"[skip] {rel_path}/{fasta_path.stem}: no scores.tsv and no {fasta_path.name} to run caster on")
            print(incomplete[-1])
            continue
        items.append((rel_path, fasta_path, scores_path, report_path))
    skipped_incomplete = len(incomplete)

    # Phase 1: caster, run in parallel (one worker per pending item, capped
    # at the machine's core count) over every item still missing scores.tsv.
    # Phase 2 only starts once every item above has had its chance to get
    # one -- phlag never runs against an item still missing it (a caster
    # failure is recorded in phase 1, not re-raised here). Results are
    # consumed from pool.map in the main thread only, so caster_processed/
    # failures/the progress bar all stay single-threaded despite the actual
    # subprocess work running concurrently.
    def run_caster_item(item):
        rel_path, fasta_path, scores_path, report_path = item
        with core_token():
            ok, out = run_step(
                [sys.executable, "-m", "phlag.caster", str(fasta_path)]
                + ["--bench"] + caster_forward_args,
                "caster",
                cwd=str(snapshot_root), env=snapshot_env,
            )
        return item, ok, out

    pending_caster = [item for item in items if not item[2].exists()]
    progress = tqdm(total=len(items), desc="[caster]", unit="file")
    progress.update(len(items) - len(pending_caster))
    report_progress(progress.n, 2 * len(items))
    if pending_caster:
        workers = inner_worker_cap(len(pending_caster))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item, ok, out in pool.map(run_caster_item, pending_caster):
                rel_path, fasta_path, scores_path, report_path = item
                pattern_rel = f"{rel_path}/{fasta_path.stem}"
                if not ok:
                    record_failure(progress, f"{pattern_rel}: caster failed\n{out}")
                elif not scores_path.exists():
                    record_failure(
                        progress,
                        f"{pattern_rel}: caster reported success but scores file not found at {scores_path}",
                    )
                else:
                    caster_processed += 1
                progress.update(1)
                report_progress(progress.n, 2 * len(items))
    progress.close()

    from phlag.phlag import pinned_ws_args

    def pareto_fits_args(report_path):
        if not isinstance(args.pareto, str) and args.pareto is not True:
            return []
        reports = (out_dir / "reports").resolve()
        rel = pathlib.Path(report_path).resolve().relative_to(reports)
        if args.pareto in ("oracle", "knee", "likelihood"):
            import pandas as pd
            from phlag.phlag import pareto_tsv_covers
            for base in (out_dir.parent, *([out_dir.parent / "pareto-oracle"] if args.pareto in ("knee", "likelihood") else [])):
                src = (base / "reports" / rel).resolve()
                src = src.with_name(f"{src.stem}_pareto.tsv")
                if src.exists() and ("F1" in (d := pd.read_csv(src, sep="\t")) or args.pareto == "likelihood") and pareto_tsv_covers(d, pareto_labels):
                    return ["--pareto-fits", str(src)]
            return []
        src_reports = out_dir / "pareto-oracle" / "reports" if args.pareto is True else out_dir.parent / "reports"
        src = (src_reports / rel).resolve()
        src = src.with_name(f"{src.stem}_pareto.tsv")
        if args.pareto is True:
            import pandas as pd
            from phlag.phlag import pareto_tsv_full
            if (not src.exists() or "final" not in (d := pd.read_csv(src, sep="\t")) or not pareto_labels <= set(d["config"])
                    or not pareto_tsv_full(d[d["config"].isin(pareto_labels)])):
                return []
        return ["--pareto-fits", str(src)] if src.exists() else []

    pareto_labels = None
    if args.pareto in (True, "oracle", "knee", "likelihood"):
        from phlag.phlag import PARETO_EXT_PRESET, add_pareto_preset, pareto_configs, split_pareto_flag, _silenced
        with _silenced():
            pareto_labels = {lab for lab, _ in pareto_configs(add_pareto_preset(split_pareto_flag(["scores.tsv", "--bench"] + phlag_forward_args)[1], PARETO_EXT_PRESET), full=True)}

    def full_sweep(report_path):
        return args.pareto in (True, "oracle", "knee", "likelihood") and not pareto_fits_args(report_path)

    def run_phlag_item(item):
        rel_path, fasta_path, scores_path, report_path = item
        sweep = full_sweep(report_path)
        with core_token(args.pareto_jobs if sweep else 1):
            ok, out = run_step(
                [sys.executable, "-m", "phlag.phlag", str(scores_path)]
                + ["--output-base", report_base_override, "--bench"]
                + phlag_forward_args
                + (["-o", str(report_path)] if args.pareto else [])
                + pinned_ws_args(scores_path)
                + pareto_fits_args(report_path)
                + (["--pareto-jobs", str(args.pareto_jobs)] if sweep else []),
                "phlag",
                cwd=str(snapshot_root), env=snapshot_env,
            )
        return item, ok, out

    pending_phlag = []
    for item in items:
        rel_path, fasta_path, scores_path, report_path = item
        pattern_rel = f"{rel_path}/{fasta_path.stem}"
        if report_path.exists() and not (args.pareto is True and not pareto_tsv_complete(report_path, pareto_labels)):
            skipped_present += 1
        elif not scores_path.exists():
            msg = f"{pattern_rel}: scores.tsv missing (caster failed above), skipping phlag"
            tqdm.write(f"{RED}[fail] {msg}{RESET}")
            failures.append(msg)
        else:
            pending_phlag.append(item)

    progress = tqdm(total=len(items), desc="[phlag]", unit="file")
    progress.update(len(items) - len(pending_phlag))
    report_progress(len(items) + progress.n, 2 * len(items))
    if pending_phlag:
        workers = inner_worker_cap(len(pending_phlag), args.pareto_jobs if any(full_sweep(it[3]) for it in pending_phlag) else 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item, ok, out in pool.map(run_phlag_item, pending_phlag):
                rel_path, fasta_path, scores_path, report_path = item
                pattern_rel = f"{rel_path}/{fasta_path.stem}"
                if not ok:
                    record_failure(progress, f"{pattern_rel}: phlag failed\n{out}")
                elif not report_path.exists():
                    record_failure(
                        progress,
                        f"{pattern_rel}: phlag reported success but report file not found at {report_path}",
                    )
                else:
                    processed += 1
                progress.update(1)
                report_progress(len(items) + progress.n, 2 * len(items))
    progress.close()

    shutil.rmtree(snapshot_root, ignore_errors=True)

    print(
        f"\nBenchmark complete: {caster_processed} caster-processed, "
        f"{processed} phlag-processed, "
        f"{skipped_incomplete} skipped (incomplete), "
        f"{skipped_present} skipped (already present), "
        f"{len(failures)} failed."
    )

    if failures:
        print(f"{RED}\nFailures:{RESET}")
        for failure in failures:
            print(f"{RED}- {failure}{RESET}")

    return processed, skipped_incomplete, skipped_present, failures


ANALYSIS_NAN_AS_ZERO = {"tpr", "fpr", "f1"}
ANALYSIS_METRICS = ["accuracy", "tpr", "fpr", "precision", "f1", "roc_auc"] + ["tp", "fp", "fn", "tn"] + [
    f"relerr_{topo}_{state}"
    for topo in TOPOLOGY_NAMES
    for state in RELERR_STATES
] + ["em_hd", "gt_hd", "vit_ehd", "gt_ehd"] + [
    "null_mean_norm", "null_cov_norm",
    "null_mean_ABBA", "null_mean_BABA", "null_mean_AABB",
] + [f"null_{c}" for c in TOPO_VAR_COV_COLUMNS] + [f"null_{c}" for c in TOPO_WITHIN_COLUMNS] + [
    "alt_mean_norm", "alt_cov_norm",
    "alt_mean_ABBA", "alt_mean_BABA", "alt_mean_AABB",
] + [f"alt_{c}" for c in TOPO_VAR_COV_COLUMNS] + [f"alt_{c}" for c in TOPO_WITHIN_COLUMNS] + [
    "pooled_mean_norm", "pooled_cov_norm",
    "pooled_mean_ABBA", "pooled_mean_BABA", "pooled_mean_AABB",
] + [f"pooled_{c}" for c in TOPO_VAR_COV_COLUMNS] + [f"pooled_{c}" for c in TOPO_WITHIN_COLUMNS] + [
    "transition_null_to_null", "transition_null_to_alt",
    "transition_alt_to_null", "transition_alt_to_alt",
] + ["bic"] + ["clip_activation_count", "clip_activation_rate"] + ["cov_floor_dims_null", "cov_floor_dims_alt"]


def compute_analysis(runs_path, out_path=None):
    """
    Reads runs.tsv into a pandas DataFrame and reduces every metric
    in ANALYSIS_METRICS (accuracy/tpr/fpr/f1, the raw confusion counts
    tp/fp/fn/tn, every per-topology per-state KL divergence column,
    EM state divergence, and the fitted Null/Alt transition probabilities) to
    its mean plus the run with the maximum and the minimum value -- so an
    outlier is traceable straight back to its run_id without re-scanning
    every report.tsv.

    Writes analysis.tsv next to runs_path (or to out_path if given) and
    returns (analysis_df, out_path).
    """
    import pandas as pd

    runs_path = pathlib.Path(runs_path)
    # keep_default_na=False/na_values=[""]: pandas' default NA sniffing
    # treats literal "nan"/"null"/etc. text as missing, indistinguishable
    # from a genuinely absent field -- since a diverged EM fit's
    # log-likelihood is written out as the literal text "nan"/"inf"/"-inf"
    # (see phlag.py's BIC line), that default would erase exactly the
    # signal log_likelihood_exploded below needs. Only "" (this module's
    # _fmt() output for a field that's truly absent) counts as missing.
    df = pd.read_csv(runs_path, sep="\t", keep_default_na=False, na_values=[""])

    rows = []
    for metric in ANALYSIS_METRICS:
        if metric not in df.columns:
            continue
        values = pd.to_numeric(df[metric], errors="coerce")
        if metric in ANALYSIS_NAN_AS_ZERO:
            values = values.fillna(0.0)
        valid = values.notna()
        n = int(valid.sum())
        if n == 0:
            rows.append({
                "metric": metric, "n": 0, "mean_value": None,
                "max_value": None, "max_run_id": None,
                "min_value": None, "min_run_id": None,
            })
            continue
        max_idx = values[valid].idxmax()
        min_idx = values[valid].idxmin()
        rows.append({
            "metric": metric, "n": n, "mean_value": float(values[valid].mean()),
            "max_value": float(values[max_idx]), "max_run_id": df.loc[max_idx, "run_id"],
            "min_value": float(values[min_idx]), "min_run_id": df.loc[min_idx, "run_id"],
        })

    if "log_likelihood" in df.columns:
        ll_present = df["log_likelihood"].notna()
        ll_numeric = pd.to_numeric(df["log_likelihood"], errors="coerce")
        exploded = ll_present & ~np.isfinite(ll_numeric)
        n_exploded = int(exploded.sum())
        rows.append({
            "metric": "log_likelihood_exploded",
            "n": int(ll_present.sum()),
            "mean_value": float(n_exploded),
            "max_value": None,
            "max_run_id": ",".join(sorted(df.loc[exploded, "run_id"])) if n_exploded > 0 else None,
            "min_value": None, "min_run_id": None,
        })

    analysis_df = pd.DataFrame(
        rows,
        columns=["metric", "n", "mean_value", "max_value", "max_run_id", "min_value", "min_run_id"],
    )

    if out_path is None:
        out_path = runs_path.parent / "analysis.tsv"
    out_path = pathlib.Path(out_path)

    from phlag.utils import format_number
    write_df = analysis_df.copy()
    for col in ("mean_value", "max_value", "min_value"):
        write_df[col] = write_df[col].apply(format_number)
    write_df.to_csv(out_path, sep="\t", index=False)
    return analysis_df, out_path


def _format_duration(seconds):
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _validate_store_path(flag_label, run_path):
    """Used by resolve_run_dir (--create): run_path must be a path relative
    to the repo root starting with 'store/' (the symlink to $CONNECTION_DIR)
    and must resolve under the phlag output tree. Returns the resolved
    candidate Path, or
    sys.exit()s with a red error."""
    if not run_path.startswith("store/"):
        sys.exit(
            f"{RED}{flag_label} must be a path relative to the repo root starting "
            f"with 'store/' (e.g. 'store/phlag/.../benchmark/annealing/"
            f"tau2x') -- got {run_path!r}.{RESET}"
        )

    from phlag.utils import get_repo_root, get_data_dir, get_phlag_output_base
    candidate = (get_repo_root() / run_path).resolve()
    phlag_base = get_phlag_output_base(get_data_dir()).resolve()
    try:
        candidate.relative_to(phlag_base)
    except ValueError:
        sys.exit(
            f"{RED}{flag_label} {run_path!r} resolves to {candidate}, which isn't "
            f"under the phlag output tree ({phlag_base}).{RESET}"
        )
    return candidate


def default_create_path(args):
    from phlag.caster import format_val
    from phlag.utils import get_phlag_param_segments
    parts = ["store", "phlag", args.dist_type]
    if args.dist_type == "gmm":
        parts.append(f"k{args.n_clusters}")
    parts.append(f"w{format_val(args.window_size)}_s{format_val(args.step_size)}" + ("_z" if args.zscale else ""))
    parts += [seg for flag, seg in (("pair", "pair"), ("site", "site"), ("shift_caster", "shift-caster")) if getattr(args, flag)]
    if args.ilr:
        parts.append("ilr")
    elif args.normalize:
        parts += ["normalize"] + (["norm-eps"] if args.norm_eps else [])
    if args.exp_minus:
        parts.append("exp-minus")
    parts += [f"{dest.replace('_', '-')}={getattr(args, dest)}"
              for dest in ("chunk_size", "chunk_scores") if getattr(args, dest) is not None]
    parts += [seg for seg in get_phlag_param_segments(args)[1:]
              if not (args.dist_type == "gmm" and seg.startswith("n-clusters="))]
    if args.all_null:
        parts.append("all-null")
    if args.shuffle_null:
        parts.append("shuffle-null")
    if isinstance(args.pareto, str):
        parts.append(f"pareto-{args.pareto}")
    return "/".join(parts)


def resolve_run_dir(args):
    """
    Resolves the full output directory this invocation targets, straight
    from --create's PATH value -- called from main() before
    run_all()/summarize() run against it.

    A path relative to the repo root, always starting with 'store/' (the
    symlink to $CONNECTION_DIR) -- e.g.
    'store/phlag/gaussian/repulsion/w50k_s1k/benchmark/annealing/tau2x'.
    This fully determines out_dir (validated as falling under the phlag
    output tree, nothing more specific than that -- there's no separate
    --base to join it against, and so nothing left to accidentally double
    up). Always just runs against out_dir with this invocation's flags,
    whether it's new or partially done (finished + same flags: main() skips
    unless --resummarize) -- to force a
    clean redo, delete out_dir's own report.txt/args.json/source/runs.tsv/
    bins.tsv/analysis.tsv/reports/*.png first.

    Also fails fast (see SEGMENT_CONVENTIONS/check_segment_conventions) if
    this invocation's rho/beta/lam/annealing/var2x/repulsion flags disagree
    with -- or aren't reflected in -- the path's own segments, so a mistyped
    --create can't silently write args.json out of step with its directory.
    """
    if args.create is None:
        args.create = default_create_path(args)
        print(f"[benchmark] --create {args.create}")
    candidate = _validate_store_path("--create", args.create)

    from phlag.utils import get_repo_root, get_data_dir, get_phlag_output_base
    phlag_base = get_phlag_output_base(get_data_dir()).resolve()
    rel_parts = candidate.relative_to(phlag_base).parts
    problems = check_segment_conventions(rel_parts, vars(args))
    if problems:
        sys.exit(
            f"{RED}--create {args.create!r} is inconsistent with its flags:\n  "
            + "\n  ".join(problems)
            + RESET
        )
    return candidate


def _read_args_json(args_json_path):
    """Tolerant JSON load for a run's args.json: missing file or bad JSON -> {}."""
    if not args_json_path.exists():
        return {}
    try:
        args = json.loads(args_json_path.read_text())
    except Exception:
        return {}
    if "mle_eps" not in args and args.get("no_eps"):
        args["mle_eps"] = 0.0 if args.get("no_floor") else 1e-7 if args.get("floor_fix") else 1e-5
    if "n_iters" in args:
        from phlag.utils import legacy_inner_iters
        args["inner_iters"] = legacy_inner_iters(args.pop("n_iters") or 10)
    return args


def finished_with_same_args(args, out_dir):
    recorded = _read_args_json(out_dir / "args.json")
    if not (out_dir / "report.txt").exists() or not recorded:
        return False
    parser = _build_parser()
    current = json.loads(json.dumps({dest: getattr(args, dest) for dest in MIRRORED_DESTS}, default=str))
    defaults = json.loads(json.dumps({dest: parser.get_default(dest) for dest in MIRRORED_DESTS}, default=str))
    defaults["site"] = False
    defaults["shuffle_null"] = False
    if args.pareto is True:
        current.pop("pareto")
        if _read_args_json(out_dir / "pareto" / "args.json").get("pareto_final") != PARETO_FINAL:
            return False
        if not all(_pareto_tsv_has_final(t) for t in (out_dir / "reports").rglob("*_pareto.tsv")):
            return False
    return all(recorded.get(dest, defaults[dest]) == value for dest, value in current.items())


def claim_run_dir(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / ".benchmark.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


PARETO_FINAL = "ehd-null"


def _pareto_tsv_has_final(tsv):
    with open(tsv) as f:
        return {"final", "viterbi_ll"} <= set(f.readline().rstrip("\n").split("\t"))


def pareto_tsv_complete(report_path, labels):
    import pandas as pd

    tsv = report_path.with_name(f"{report_path.stem}_pareto.tsv")
    if not tsv.exists():
        return False
    from phlag.phlag import pareto_tsv_full
    df = pd.read_csv(tsv, sep="\t")
    return "final" in df and set(df["config"]) == labels and pareto_tsv_full(df)


def best_pareto_report(report_path):
    import pandas as pd

    pareto_tsv = report_path.with_name(f"{report_path.stem}_pareto.tsv")
    if not pareto_tsv.exists():
        return None
    df = pd.read_csv(pareto_tsv, sep="\t")
    if "chosen" in df and df["chosen"].astype(bool).any():
        row = df[df["chosen"].astype(bool)].iloc[0]
        return pathlib.Path(row["report"]), row["config"]
    if "final" in df:
        df = df[df["report"].fillna("") != ""]
    best = df.sort_values("final" if "final" in df else "score", ascending=False, na_position="last", kind="stable")
    return pathlib.Path(best["report"].iloc[0]), best["config"].iloc[0]


def summarize_pareto(stats, out_dir, dest_dir=None):
    import collections
    import copy

    dest_dir = pathlib.Path(dest_dir) if dest_dir is not None else out_dir / "pareto"
    chosen = collections.Counter()

    def report_map(path):
        best = best_pareto_report(path)
        if best is None:
            return None
        chosen[best[1]] += 1
        return best[0]

    best_stats = copy.copy(stats)
    best_stats.collect(base_override=get_run_reports_base_override(out_dir), report_map=report_map)
    if not best_stats.runs:
        print(f"{RED}[pareto] no *_pareto.tsv under {out_dir / 'reports'} -- skipping pareto tables{RESET}")
        return
    runs_path, _ = best_stats.write_tables(dest_dir)
    compute_analysis(runs_path)
    (dest_dir / "args.json").write_text(
        json.dumps({**_read_args_json(out_dir / "args.json"), "pareto": True,
                    **({"pareto_final": PARETO_FINAL} if all(_pareto_tsv_has_final(t) for t in (out_dir / "reports").rglob("*_pareto.tsv")) else {})},
                   indent=2, default=str) + "\n")
    print(f"Wrote pareto max:     {dest_dir} ({len(best_stats.runs)} reports; top configs: "
          + ", ".join(f"{c} x{n}" for c, n in chosen.most_common(3)) + ")")


def summarize(args, sim_root, stats, out_dir, start_time=None):
    """
    Aggregates every finished run into the Figure-3 panels and writes them out.

    stats, out_dir: resolved by main() via resolve_run_dir() before
    run_all() executes.

    start_time: time.perf_counter() value from when the `benchmark` command
    started (main()'s first line) -- used to record how long the run took
    in report.txt alongside the change note and a readable wall-clock
    timestamp of when this entry was appended.
    """

    # Phlag writes report.tsv directly into out_dir/reports/ (see run_all's
    # --output-base/--bench) -- there's no separate shared-tree location to
    # fall back to any more, so this always reads straight from there,
    # whether that's a fresh run (nothing yet), a fully-populated existing
    # one being resummarized, or a partial rerun (a mix of untouched and
    # freshly-rewritten leaves).
    stats.collect(base_override=get_run_reports_base_override(out_dir))
    figure_data = stats.aggregate()

    out_dir.mkdir(parents=True, exist_ok=True)

    phlag_cmd = " ".join(
        ["phlag", "<scores.tsv>", "--output-base", get_run_reports_base_override(out_dir), "--bench"]
        + _build_forward_args(args, PHLAG_ARG_SPECS)
        + ["-s", str(args.step_size)]
    )

    run_at = datetime.datetime.now(ZoneInfo("America/Los_Angeles"))
    report_lines = [f"Run at: {run_at.strftime('%Y-%m-%d %H:%M:%S %Z')}", f"phlag cmd: {phlag_cmd}"]
    if args.change:
        report_lines.append(args.change)
    if start_time is not None:
        report_lines.append(f"Benchmark took {_format_duration(time.perf_counter() - start_time)}")

    if report_lines:
        report_txt_path = out_dir / "report.txt"
        text = "\n".join(report_lines) + "\n"
        if report_txt_path.exists():
            with open(report_txt_path, "a") as f:
                f.write(text)
            print(f"Appended to report:  {report_txt_path}")
        else:
            report_txt_path.write_text(text)
            print(f"Wrote report:         {report_txt_path}")

    runs_path, bins_path = stats.write_tables(out_dir, figure_data)
    print(f"\nWrote per-run table:  {runs_path}")
    print(f"Wrote per-cell table: {bins_path}")

    _analysis_df, analysis_path = compute_analysis(runs_path)
    print(f"Wrote analysis table: {analysis_path}")

    if args.pareto is True:
        summarize_pareto(stats, out_dir)
        (out_dir / "args.json").write_text(
            json.dumps({**_read_args_json(out_dir / "args.json"), "pareto": False}, indent=2, default=str) + "\n")

    print(f"Reports at: {out_dir / 'reports'}")

    if (
        figure_data.n_runs_panel_a == 0 and figure_data.n_runs_panel_b == 0
        and figure_data.n_runs_relerr == 0 and figure_data.n_runs_em_divergence == 0
    ):
        print(f"{RED}No runs qualified for any panel -- skipping figures "
              f"(see the exclusions above).{RESET}")
        return figure_data

    plotter = BenchmarkFigurePlotter(figure_data, out_dir)
    for figure_path in plotter.render():
        print(f"Wrote figure:         {figure_path}")

    return figure_data


def main(argv=None):
    start_time = time.perf_counter()
    args = parse_arguments(argv)

    flags_str = " ".join(
        f"{k}={v}" for k, v in vars(args).items() if k not in ("explicit_dests", "sweep")
    )
    print(f"[benchmark] Effective flags: {flags_str}")

    from phlag.utils import get_data_dir

    sim_root = get_data_dir() / "simulations"
    if not sim_root.exists():
        sys.exit(f"Error: simulations directory not found at '{sim_root}'")

    def make_stats(for_args):
        # Built fresh from `for_args` every call, never shared/reused across a
        # --sweep's leaves -- a leaf whose swept dest is one of these
        # (e.g. --sweep=-w=...) needs summarize()'s gt_stats.txt lookup
        # (_build_record) pinned to THAT leaf's own value, not whatever the
        # top-level invocation happened to carry.
        return BenchmarkStats(
            sim_root=sim_root,
            window_size=for_args.window_size,
            step_size=for_args.step_size,
            pair=for_args.pair,
            site=for_args.site,
            chunk_size=for_args.chunk_size,
            normalize=for_args.normalize,
            zscale=for_args.zscale,
            ilr=for_args.ilr,
            norm_eps=for_args.norm_eps,
            exp_minus=for_args.exp_minus,
            signal=for_args.signal,
            errorbar=for_args.errorbar,
            all_null=for_args.all_null,
            shuffle_null=for_args.shuffle_null,
        )

    out_dir = resolve_run_dir(args)

    if args.sweep is not None:
        dest, value_pairs = args.sweep
        for raw_value, value in value_pairs:
            leaf_dir = out_dir / f"{dest}={raw_value}"
            print(f"\n=== {dest}={raw_value} ===")
            leaf_args = argparse.Namespace(**vars(args))
            setattr(leaf_args, dest, value)
            if dest == "window_size" and "step_size" not in args.explicit_dests:
                leaf_args.step_size = value
            lock = claim_run_dir(leaf_dir)
            if lock is None:
                print(f"[skip] {leaf_dir}: already running in another benchmark process")
                continue
            with lock:
                if not args.resummarize and finished_with_same_args(leaf_args, leaf_dir):
                    print(f"[skip] {leaf_dir}: report.txt already exists with this config")
                    continue
                run_all(leaf_args, sim_root, leaf_dir)
                summarize(leaf_args, sim_root, make_stats(leaf_args), leaf_dir, start_time=start_time)
        return

    lock = claim_run_dir(out_dir)
    if lock is None:
        print(f"[skip] {out_dir}: already running in another benchmark process")
        return
    with lock:
        if not args.resummarize and finished_with_same_args(args, out_dir):
            print(f"[skip] {out_dir}: report.txt already exists with this config")
            return
        run_all(args, sim_root, out_dir)
        summarize(args, sim_root, make_stats(args), out_dir, start_time=start_time)


if __name__ == "__main__":
    main()
