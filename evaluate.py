#!/usr/bin/env python3
"""
Evaluation script for VLM extraction benchmark.
Computes RMS_F1 (table_datapoints_f1) metric for each model.
"""

import csv
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dataclasses
import itertools
import editdistance
import numpy as np
from scipy import optimize
from tqdm import tqdm

# ============================================================================
# Error type constants for ECS breakdown
# ============================================================================

ERROR_TYPES = [
    "refusal",
    "missed_series",
    "label_mismatch",
    "missed_datapoints",
    "surplus_datapoints",
    "numerical_error",
]

# ============================================================================
# Normalization utilities
# ============================================================================

def normalize_table_value(value: str) -> str:
    """Normalize a table cell value."""
    value = value.lower().strip()
    if not value:
        return "0"

    # Remove commas in numbers
    value_without_commas = re.sub(r"(?<=\d),(?=\d)", "", value)

    # Check for scientific notation
    scientific_pattern = r"-?\d+(?:\.\d+)?[e][+-]?\d+"
    scientific_match = re.search(scientific_pattern, value_without_commas)

    if scientific_match:
        try:
            num_value = float(scientific_match.group())
            if num_value % 1 == 0:
                return str(int(num_value)) + ".0"
            else:
                return str(num_value)
        except ValueError:
            pass

    # Extract numeric patterns
    pattern = r"-?\d+(?:\.\d+)?"
    matches = re.findall(pattern, value_without_commas)

    if matches:
        return matches[0]
    else:
        return "0"


def normalize_tsv_table(tsv_content: str) -> str:
    """Normalize a TSV table string."""
    reader = csv.reader(io.StringIO(tsv_content), delimiter="\t")
    rows = list(reader)

    if not rows:
        return tsv_content

    processed_rows = []
    for row_idx, row in enumerate(rows):
        processed_row = []
        for col_idx, cell in enumerate(row):
            if row_idx == 0 or col_idx == 0:
                processed_row.append(cell)
            else:
                processed_row.append(normalize_table_value(cell))
        processed_rows.append(processed_row)

    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    for row in processed_rows:
        writer.writerow(row)
    return output.getvalue()


# ============================================================================
# Metrics (adapted from provided code)
# ============================================================================

def anls_metric(target: str, prediction: str, theta: float = 0.5) -> float:
    """Calculates ANLS for DocVQA."""
    if not target and not prediction:
        return 1.0
    if target == prediction:
        return 1.0

    edit_distance = editdistance.eval(target, prediction)
    max_len = max(len(target), len(prediction))
    if max_len == 0:
        return 1.0

    normalized_ld = edit_distance / max_len
    return 1 - normalized_ld if normalized_ld < theta else 0


def is_cases_deaths_series(label: str) -> bool:
    """Check if series label represents case/death counts (not rates/percentages)."""
    label_lower = label.lower()
    exclude = ['%', 'percent', 'rate', 'ratio', 'cfr', 'per 100']
    if any(e in label_lower for e in exclude):
        return False
    return any(k in label_lower for k in ['case', 'death', 'died', 'mortality', 'fatality'])


# ============================================================================
# ECS (EpiCurve Similarity) Metric
# ============================================================================

def _as_2d_series(x) -> np.ndarray:
    """Ensure series is 2D numpy array of shape (m, d)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return x


def _get_distance_axis_normalized(target, prediction, series_axis_max, series_axis_min, theta=0.01):
    """Returns min(1, |target-prediction|/|series_axis_max - series_axis_min|)."""
    distance = min(abs(target - prediction) / (series_axis_max - series_axis_min), 1)
    return distance if distance < theta else 1


def ecs_distance(x, y, dist, window=None, verbose=False):
    """
    Compute EpiCurveSimilarity alignment cost using DTW-like DP.

    Args:
        x: Target time series (m, d)
        y: Prediction time series (n, d)
        dist: Distance function(x_i, y_j) -> cost
        window: Optional Sakoe-Chiba band width
        verbose: If True, print step-by-step alignment operations

    Returns:
        (total_cost, path_length, error_analysis_dict)
    """
    X = _as_2d_series(x)
    Y = _as_2d_series(y)
    m, n = len(X), len(Y)

    if m == 0 or n == 0:
        return float('inf'), 0, {
            "missed_datapoints": 0,
            "surplus_datapoints": 0,
            "numerical_error": 0.0,
        }

    gap_cost = 1.0  # Fixed cost for a gap

    # Initialize cost (C), path length (L), and backpointer (PTR) matrices
    # PTR codes: 0=match(diagonal), 1=deletion(up), 2=insertion(left), 255=unset
    C = np.full((m + 1, n + 1), np.inf)
    L = np.full((m + 1, n + 1), np.inf)
    PTR = np.full((m + 1, n + 1), 255, dtype=np.uint8)

    C[0, 0] = 0.0
    L[0, 0] = 0.0

    # Base row/col (aligning prefixes to gaps)
    for i in range(1, m + 1):
        C[i, 0] = C[i - 1, 0] + gap_cost
        L[i, 0] = L[i - 1, 0] + 1
        PTR[i, 0] = 1  # deletion
    for j in range(1, n + 1):
        C[0, j] = C[0, j - 1] + gap_cost
        L[0, j] = L[0, j - 1] + 1
        PTR[0, j] = 2  # insertion

    # Window handling
    if window is not None:
        if window < 0:
            raise ValueError("window >= 0 or None")
        if window < abs(m - n):
            window = abs(m - n)
    else:
        window = max(m, n)

    # Main DP
    for i in range(1, m + 1):
        j_lo = max(1, i - window)
        j_hi = min(n, i + window)

        for j in range(j_lo, j_hi + 1):
            # Candidates: match (diagonal), deletion (up), insertion (left)
            cand = [
                (C[i - 1, j - 1] + dist(X[i - 1], Y[j - 1]), L[i - 1, j - 1] + 1, 0),
                (C[i - 1, j] + gap_cost, L[i - 1, j] + 1, 1),
                (C[i, j - 1] + gap_cost, L[i, j - 1] + 1, 2),
            ]
            min_cost = min(c[0] for c in cand)
            tied = [c for c in cand if np.isclose(c[0], min_cost)]
            # tie-break: shortest path, then prefer order match > deletion > insertion
            best = min(tied, key=lambda x: (x[1], x[2]))

            C[i, j] = float(best[0])
            L[i, j] = float(best[1])
            PTR[i, j] = best[2]

    total_cost = float(C[m, n])
    total_path_len = float(L[m, n])

    # Backtrack optimal path from (m,n) to (0,0)
    states = []
    i, j = m, n
    while i > 0 or j > 0:
        states.append((i, j))
        op = PTR[i, j]
        if op == 0:  # match: came from (i-1, j-1)
            i, j = i - 1, j - 1
        elif op == 1:  # deletion: came from (i-1, j)
            i = i - 1
        elif op == 2:  # insertion: came from (i, j-1)
            j = j - 1
        else:
            raise RuntimeError(f"Backpointer missing at {(i, j)}; window too tight?")
    states.append((0, 0))
    states.reverse()  # now forward from (0,0) -> (m,n)

    # Build forward-ordered op list
    ops = []
    for k in range(1, len(states)):
        i_prev, j_prev = states[k - 1]
        i_cur, j_cur = states[k]
        di, dj = i_cur - i_prev, j_cur - j_prev
        if di == 1 and dj == 1:
            cost = dist(X[i_cur - 1], Y[j_cur - 1])
            ops.append({"op": "M", "i": i_cur - 1, "j": j_cur - 1, "cost": float(cost)})
        elif di == 1 and dj == 0:
            ops.append({"op": "D", "i": i_cur - 1, "j": None, "cost": float(gap_cost)})
        elif di == 0 and dj == 1:
            ops.append({"op": "I", "i": None, "j": j_cur - 1, "cost": float(gap_cost)})
        else:
            raise RuntimeError(f"Non-monotone step {states[k-1]} -> {states[k]}")

    # Compute error counts from operations
    missed_datapoints = sum(1 for op in ops if op["op"] == 'D')
    surplus_datapoints = sum(1 for op in ops if op["op"] == 'I')
    numerical_error = sum(op["cost"] for op in ops if op["op"] == 'M')

    # Verbose logging
    if verbose:
        print(f"\n--- ECS Alignment (target_len={m}, pred_len={n}) ---")
        for step, op in enumerate(ops):
            if op["op"] == 'M':
                t_val = X[op["i"], 0] if op["i"] is not None else None
                p_val = Y[op["j"], 0] if op["j"] is not None else None
                print(f"  Step {step+1}: M target[{op['i']}]={t_val:.4f} <-> pred[{op['j']}]={p_val:.4f} cost={op['cost']:.4f}")
            elif op["op"] == 'D':
                t_val = X[op["i"], 0] if op["i"] is not None else None
                print(f"  Step {step+1}: D target[{op['i']}]={t_val:.4f} (missed) cost={op['cost']:.4f}")
            else:  # I
                p_val = Y[op["j"], 0] if op["j"] is not None else None
                print(f"  Step {step+1}: I pred[{op['j']}]={p_val:.4f} (surplus) cost={op['cost']:.4f}")
        print(f"  Total cost={total_cost:.4f}, path_length={total_path_len}")
        print(f"  Errors: missed={missed_datapoints}, surplus={surplus_datapoints}, numerical={numerical_error:.4f}")

    # Error analysis
    error_analysis = {
        "missed_datapoints": missed_datapoints,
        "surplus_datapoints": surplus_datapoints,
        "numerical_error": numerical_error,
    }

    return total_cost, total_path_len, error_analysis


# ============================================================================
# DTW (Dynamic Time Warping) — classic, no insertion/deletion (no gap penalty)
# ============================================================================

try:
    from numba import njit

    @njit(cache=True)
    def _dtw_dp_jit(X, Y, band, theta, y_range):
        """Numba-jitted DTW dynamic-programming loop with axis-normalized cost
        and the same tolerance-clipping rule as ECS. Returns (cost, path_len)."""
        m = X.shape[0]
        n = Y.shape[0]
        INF = 1e18
        diff = m - n
        if diff < 0:
            diff = -diff
        if band < diff:
            band = diff
        C = np.full((m + 1, n + 1), INF)
        L = np.zeros((m + 1, n + 1), dtype=np.int64)
        C[0, 0] = 0.0
        for i in range(1, m + 1):
            j_lo = i - band
            if j_lo < 1:
                j_lo = 1
            j_hi = i + band
            if j_hi > n:
                j_hi = n
            for j in range(j_lo, j_hi + 1):
                ad = X[i - 1] - Y[j - 1]
                if ad < 0:
                    ad = -ad
                d = ad / y_range
                if d > 1.0:
                    d = 1.0
                if d > theta:
                    d = 1.0
                c_diag = C[i - 1, j - 1]
                c_up = C[i - 1, j]
                c_left = C[i, j - 1]
                cm = c_diag
                lm = L[i - 1, j - 1]
                if c_up < cm:
                    cm = c_up
                    lm = L[i - 1, j]
                if c_left < cm:
                    cm = c_left
                    lm = L[i, j - 1]
                C[i, j] = cm + d
                L[i, j] = lm + 1
        return C[m, n], L[m, n]

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


def dtw_distance(x, y, dist, window=None):
    """
    Classic DTW alignment: every step is a match. Vertical (i+1, j) and
    horizontal (i, j+1) moves correspond to many-to-one matches of the same
    point on one side, with cost dist(x_{i+1}, y_j) or dist(x_i, y_{j+1}).
    There are no insertions or deletions and no gap penalty — every predicted
    point must align to some ground-truth point and vice versa.

    Args:
        x: Target time series (m, d)
        y: Prediction time series (n, d)
        dist: Distance function(x_i, y_j) -> cost in [0, 1]
        window: Optional Sakoe-Chiba band width

    Returns:
        (total_cost, path_length)
    """
    X = _as_2d_series(x)
    Y = _as_2d_series(y)
    m, n = len(X), len(Y)

    if m == 0 or n == 0:
        return float('inf'), 0

    if window is not None:
        if window < 0:
            raise ValueError("window >= 0 or None")
        if window < abs(m - n):
            window = abs(m - n)
    else:
        window = max(m, n)

    C = np.full((m + 1, n + 1), np.inf)
    L = np.full((m + 1, n + 1), 0.0)
    C[0, 0] = 0.0

    for i in range(1, m + 1):
        j_lo = max(1, i - window)
        j_hi = min(n, i + window)
        for j in range(j_lo, j_hi + 1):
            d = dist(X[i - 1], Y[j - 1])
            # candidates: diagonal, vertical (repeat y_{j-1}), horizontal (repeat x_{i-1})
            cands = [
                (C[i - 1, j - 1] + d, L[i - 1, j - 1] + 1),
                (C[i - 1, j] + d, L[i - 1, j] + 1),
                (C[i, j - 1] + d, L[i, j - 1] + 1),
            ]
            best = min(cands, key=lambda c: c[0])
            C[i, j] = best[0]
            L[i, j] = best[1]

    return float(C[m, n]), float(L[m, n])


def _dtw_score(series1, series2, series_max, series_min):
    """
    Calculate DTW-based similarity in [0, 1] using the same y-axis
    normalization and tolerance threshold as ECS, but with no gap penalty.

    Uses a Sakoe-Chiba band wide enough to accommodate the length difference
    plus a slack of 50 (so any reasonable warp is reachable but the DP is
    O(m * band) rather than O(m * n)).

    Returns: score in [0, 1] (1.0 = identical after warping).
    """
    if not series1 or not series2:
        return 0.0

    s1 = np.asarray(series1, dtype=np.float64)
    s2 = np.asarray(series2, dtype=np.float64)

    y_range = series_max - series_min
    if y_range <= 0:
        return 0.0

    band = max(50, abs(len(s1) - len(s2)) + 5)

    if _HAS_NUMBA:
        total_cost, path_length = _dtw_dp_jit(s1, s2, band, 0.01, float(y_range))
    else:
        def dist_func(a, b):
            return _get_distance_axis_normalized(
                float(a[0]) if hasattr(a, '__len__') else float(a),
                float(b[0]) if hasattr(b, '__len__') else float(b),
                series_max, series_min, theta=0.01,
            )
        total_cost, path_length = dtw_distance(s1, s2, dist=dist_func, window=band)

    if path_length == 0:
        return 0.0
    return max(0.0, 1.0 - total_cost / path_length)


def compute_dtw_for_pair(
    pred_tsv: str,
    gt_tsv: str,
    axes_bounds: Dict[str, Tuple[float, float]],
) -> float:
    """Compute DTW-based similarity score in [0, 1] for a prediction/ground-truth pair.

    Uses the same series-matching protocol as ECS (label similarity via ANLS),
    same per-series y-axis normalization, but classic DTW alignment (no
    insertion/deletion, no gap penalty).
    """
    pred_tables = [_parse_table(pred_tsv, transposed=t) for t in [False, True]]
    gt_table = _parse_table(gt_tsv)

    target_series = _extract_series_from_table(gt_table)
    if not target_series:
        return 0.0

    best_score = 0.0
    for pred_table in pred_tables:
        pred_series = _extract_series_from_table(pred_table)
        if not pred_series:
            continue

        matches = _match_series_by_label(target_series, pred_series)
        if not matches:
            continue

        matched_scores = []
        matched_target_labels = set()
        for target_label, pred_label, label_similarity in matches:
            if label_similarity <= 0:
                continue
            target_values = target_series[target_label]
            pred_values = pred_series[pred_label]
            if target_label not in axes_bounds:
                raise ValueError(f"Missing axes bounds for series '{target_label}'")
            series_min, series_max = axes_bounds[target_label]
            dtw_sim = _dtw_score(target_values, pred_values, series_max, series_min)
            matched_scores.append(dtw_sim)
            matched_target_labels.add(target_label)

        unmatched_count = len(target_series) - len(matched_target_labels)
        all_scores = matched_scores + [0.0] * unmatched_count
        if all_scores:
            avg = sum(all_scores) / len(all_scores)
            if avg > best_score:
                best_score = avg

    return best_score


# ============================================================================
# SCRM (Structured Chart Representation Metric) — RMS variant with
# chart-type-aware numeric tolerance. Per StructChart (Xia et al. 2024,
# arxiv:2309.11268), SCRM uses tolerance-aware matching of structured chart
# representations; we instantiate it on the same key-value paradigm as RMS,
# with tolerances differentiated by chart type.
# ============================================================================

# Chart-type-aware numeric tolerances. Bars give discrete read-offs of bar
# heights and are typically reported precisely, hence the tighter tolerance;
# line charts are read off by interpolation so a relaxed tolerance is used.
SCRM_TOLERANCES = {
    "bar": 0.05,
    "line": 0.10,
    "both": 0.10,
    "default": 0.05,
}


def compute_scrm_for_pair(
    pred_tsv: str,
    gt_tsv: str,
    chart_type: Optional[str] = None,
    text_theta: float = 0.5,
    max_rows: int = 500,
) -> float:
    """Compute SCRM F1 for a prediction/ground-truth pair.

    SCRM = RMS-style precision/recall/F1 over (row_label, col_header) →
    value cells, but with chart-type-aware numeric tolerance applied to value
    comparisons. Text tolerance for label matching is kept at the standard
    ANLS theta (0.5) following the StructChart paper.

    Hungarian assignment on the cost matrix is O((max(n,m))^3 / min(n,m));
    for the very-long-series tail in EpiCurveBench, this can be catastrophic.
    We bound it by capping both prediction and ground-truth to ``max_rows``
    rows, which preserves the head of each series and degrades fairly: an
    over-extracting model still loses cells past the cap to surplus
    predictions, and a long ground-truth series gets sub-sampled identically
    for every model so the comparison stays apples-to-apples.
    """
    number_theta = SCRM_TOLERANCES.get(
        (chart_type or "").strip().lower(), SCRM_TOLERANCES["default"]
    )

    pred_tables = [_parse_table(pred_tsv, transposed=t) for t in [False, True]]
    gt_table = _parse_table(gt_tsv)

    if max_rows is not None:
        pred_tables = [
            Table(title=t.title, headers=t.headers, rows=t.rows[:max_rows])
            if len(t.rows) > max_rows else t
            for t in pred_tables
        ]
        if len(gt_table.rows) > max_rows:
            gt_table = Table(
                title=gt_table.title,
                headers=gt_table.headers,
                rows=gt_table.rows[:max_rows],
            )

    best_f1 = 0.0
    for pred_table in pred_tables:
        _, _, f1 = _table_datapoints_precision_recall_f1(
            gt_table, pred_table,
            text_theta=text_theta, number_theta=number_theta,
        )
        best_f1 = max(best_f1, f1)
    return best_f1


def _ecs_score(
    series1,
    series2,
    series_max,
    series_min,
    verbose=False,
):
    """
    Calculate ECS score between two time series.

    Args:
        series1: Target time series (list of floats)
        series2: Prediction time series (list of floats)
        series_max: Maximum y-axis value for normalization
        series_min: Minimum y-axis value for normalization
        verbose: If True, print step-by-step alignment operations

    Returns:
        (score, error_analysis_dict) where score is in [0, 1]
    """
    if not series1 or not series2:
        error_analysis = {
            "missed_datapoints": 1,
            "surplus_datapoints": 0,
            "numerical_error": 0.0,
        }
        return 0.0, error_analysis

    s1 = np.array(series1)
    s2 = np.array(series2)

    def dist_func(a, b):
        # a and b are 1D arrays from _as_2d_series, extract scalar values
        return _get_distance_axis_normalized(
            float(a[0]) if hasattr(a, '__len__') else float(a),
            float(b[0]) if hasattr(b, '__len__') else float(b),
            series_max, series_min, theta=0.01
        )

    total_cost, path_length, error_analysis = ecs_distance(
        s1, s2, dist=dist_func, window=1, verbose=verbose
    )

    # Normalize error counts by path length
    error_analysis["missed_datapoints"] = error_analysis["missed_datapoints"] / path_length
    error_analysis["surplus_datapoints"] = error_analysis["surplus_datapoints"] / path_length
    error_analysis["numerical_error"] = error_analysis["numerical_error"] / path_length

    # ECS score: 1 - (average cost per step)
    score = 1.0 - total_cost / path_length

    return score, error_analysis


def _to_float(text: str):
    """Convert text to float, handling percentages."""
    try:
        if text.endswith("%"):
            # Convert percentages to floats (don't divide by 100)
            return float(text.rstrip("%"))
        else:
            if text == "nan":
                return 0
            return float(text)
    except ValueError:
        return 0


def _get_relative_distance(target, prediction, theta=0.1):
    if not target and not prediction:
        return 0.0
    if not target:
        return int(not prediction)
    distance = min(abs((target - prediction) / target), 1)
    return distance if distance < theta else 1


def _get_value_penalty(
    target_value: str,
    pred_value: str,
    *,
    text_theta: float,
    number_theta: float,
) -> float:
    pred_float = _to_float(pred_value)
    target_float = _to_float(target_value)

    if pred_float is not None and target_float is not None:
        return float(_get_relative_distance(target_float, pred_float, number_theta))

    if target_value == pred_value:
        return 0.0

    val_anls = anls_metric(target_value, pred_value, text_theta)
    return float(1.0 - val_anls)


@dataclasses.dataclass(frozen=True)
class Table:
    title: Optional[str] = None
    headers: tuple = dataclasses.field(default_factory=tuple)
    rows: tuple = dataclasses.field(default_factory=tuple)


def _parse_table(text: str, transposed: bool = False) -> Table:
    """Builds a table from a TSV representation."""
    lines = text.lower().splitlines()
    if not lines:
        return Table()

    if lines[0].startswith("title\t"):
        title = lines[0][len("title\t"):].strip()
        offset = 1
    else:
        title = None
        offset = 0

    if len(lines) < offset + 1:
        return Table(title=title)

    rows = []
    for line in lines[offset:]:
        rows.append(tuple(v.strip() for v in line.split("\t")))

    if transposed:
        rows = [tuple(row) for row in itertools.zip_longest(*rows, fillvalue="")]

    return Table(title=title, headers=rows[0] if rows else (), rows=tuple(rows[1:]))


def _get_table_datapoints(table: Table) -> Dict[str, str]:
    """Extracts a dict of datapoints from a table."""
    datapoints: Dict[str, str] = {}
    if table.title is not None:
        datapoints["title"] = table.title
    if not table.rows or len(table.headers) <= 1:
        return datapoints
    for row in table.rows:
        for header, cell in zip(table.headers[1:], row[1:]):
            datapoints[f"{row[0]} {header}"] = cell
    return datapoints


def _table_datapoints_precision_recall_f1(
    target_table: Table,
    prediction_table: Table,
    text_theta: float = 0.5,
    number_theta: float = 0.1,
) -> Tuple[float, float, float]:
    """Returns (precision, recall, f1)."""
    target_items = list(_get_table_datapoints(target_table).items())
    pred_items = list(_get_table_datapoints(prediction_table).items())

    ng = len(target_items)
    npred = len(pred_items)

    if ng == 0 and npred == 0:
        return 1.0, 1.0, 1.0
    if ng == 0:
        return 0.0, 1.0, 0.0
    if npred == 0:
        return 1.0, 0.0, 0.0

    # Build cost matrix
    target_keys = [k for k, _ in target_items]
    pred_keys = [k for k, _ in pred_items]
    cost_matrix = np.zeros((ng, npred), dtype=float)
    for i, tk in enumerate(target_keys):
        for j, pk in enumerate(pred_keys):
            cost_matrix[i, j] = 1.0 - anls_metric(tk, pk, text_theta)

    row_ind, col_ind = optimize.linear_sum_assignment(cost_matrix)

    score = 0.0
    for r, c in zip(row_ind, col_ind):
        tk, tv = target_items[r]
        pk, pv = pred_items[c]

        key_score = float(anls_metric(tk, pk, text_theta))
        if key_score <= 0.0:
            continue

        value_penalty = _get_value_penalty(
            tv, pv, text_theta=text_theta, number_theta=number_theta
        )
        dp_score = key_score * (1.0 - float(value_penalty))
        score += dp_score

    precision = score / npred if npred > 0 else 1.0
    recall = score / ng if ng > 0 else 1.0
    f1 = 0.0 if score == 0 else (2.0 * score) / (ng + npred)

    return precision, recall, f1


def compute_f1_for_pair(pred_tsv: str, gt_tsv: str) -> float:
    """Compute F1 for a single prediction/ground-truth pair."""
    # Try both transposed and non-transposed
    pred_tables = [_parse_table(pred_tsv, transposed=t) for t in [False, True]]
    gt_table = _parse_table(gt_tsv)

    best_f1 = 0.0
    for pred_table in pred_tables:
        _, _, f1 = _table_datapoints_precision_recall_f1(gt_table, pred_table)
        best_f1 = max(best_f1, f1)

    return best_f1


def _extract_series_from_table(table: Table) -> Dict[str, List[float]]:
    """
    Extract time series from table by matching series labels.

    Args:
        table: Table object with headers and rows

    Returns:
        Dictionary mapping series labels to their values
    """
    series_dict = {}

    if not table.rows or len(table.headers) <= 1:
        return series_dict

    # First column contains the x-axis labels (time points)
    # Remaining columns contain different series
    for col_idx, header in enumerate(table.headers[1:], start=1):
        series_values = []
        for row in table.rows:
            if col_idx < len(row):
                value = _to_float(row[col_idx])
                if value is not None:
                    series_values.append(value)

        if series_values:  # Only add non-empty series
            series_dict[header] = series_values

    return series_dict


def _match_series_by_label(
    target_series: Dict[str, List[float]],
    pred_series: Dict[str, List[float]],
    text_theta: float = 0.5,
) -> List[Tuple[str, str, float]]:
    """
    Match series between target and prediction by label similarity.

    Args:
        target_series: Dictionary of target series
        pred_series: Dictionary of predicted series
        text_theta: Threshold for label matching

    Returns:
        List of tuples (target_label, pred_label, similarity_score)
    """
    if not target_series or not pred_series:
        return []

    target_labels = list(target_series.keys())
    pred_labels = list(pred_series.keys())

    # If one of GT/pred only has 1 series and the other has >1, then label matching
    # will not work because the one with 1 series has no labels ==> match first series
    if len(target_labels) == 1 or len(pred_labels) == 1 or target_labels[0] == "y1":
        return list(zip(target_labels, pred_labels, [1.0] * len(target_labels)))

    # Create cost matrix for label matching
    distance_matrix = []
    for target_label in target_labels:
        row = []
        for pred_label in pred_labels:
            # Calculate label similarity using ANLS
            similarity = anls_metric(target_label, pred_label, text_theta)
            distance = 1 - similarity
            row.append(distance)
        distance_matrix.append(row)

    # Use Hungarian algorithm to find optimal matching
    cost_matrix = np.array(distance_matrix)
    row_ind, col_ind = optimize.linear_sum_assignment(cost_matrix)

    matches = []
    for r, c in zip(row_ind, col_ind):
        target_label = target_labels[r]
        pred_label = pred_labels[c]
        similarity = 1 - cost_matrix[r, c]
        matches.append((target_label, pred_label, similarity))

    return matches


def compute_ecs_for_pair(
    pred_tsv: str,
    gt_tsv: str,
    axes_bounds: Dict[str, Tuple[float, float]],
    verbose: bool = False,
    return_error_breakdown: bool = False,
    return_per_series_data: bool = False,
):
    """
    Compute ECS score for a single prediction/ground-truth pair.

    Args:
        pred_tsv: Prediction table as TSV string
        gt_tsv: Ground truth table as TSV string
        axes_bounds: Dict mapping series name to (min, max) bounds
        verbose: If True, print step-by-step alignment operations
        return_error_breakdown: If True, return tuple of (score, error_breakdown)
        return_per_series_data: If True, include per-series ECS scores and sums

    Returns:
        ECS score in [0, 1], or tuple with additional data based on flags
    """
    # Initialize error breakdown
    error_breakdown = {et: 0.0 for et in ERROR_TYPES}

    # Try both transposed and non-transposed for prediction
    pred_tables = [_parse_table(pred_tsv, transposed=t) for t in [False, True]]
    gt_table = _parse_table(gt_tsv)

    target_series = _extract_series_from_table(gt_table)
    if not target_series:
        if return_per_series_data:
            return 0.0, error_breakdown, []
        if return_error_breakdown:
            return 0.0, error_breakdown
        return 0.0

    best_score = 0.0
    best_error_breakdown = error_breakdown.copy()
    best_per_series_data = []
    any_valid_pred = False

    for pred_table in pred_tables:
        pred_series = _extract_series_from_table(pred_table)
        if not pred_series:
            continue

        any_valid_pred = True
        series_error_breakdown = {et: 0.0 for et in ERROR_TYPES}
        per_series_data = []

        # Missed series calculation
        series_error_breakdown["missed_series"] = max(
            0, (len(target_series) - len(pred_series)) / len(target_series)
        )

        # Match series by label
        matches = _match_series_by_label(target_series, pred_series)

        if not matches:
            series_error_breakdown["label_mismatch"] = (
                1 - series_error_breakdown["missed_series"]
            )
            continue

        # Calculate ECS score for each matched pair
        matched_scores = []
        matched_target_labels = set()

        for target_label, pred_label, label_similarity in matches:
            if label_similarity > 0:  # Only consider matches above threshold
                target_values = target_series[target_label]
                pred_values = pred_series[pred_label]

                # Get bounds for this series
                if target_label not in axes_bounds:
                    raise ValueError(f"Missing axes bounds for series '{target_label}'")
                series_min, series_max = axes_bounds[target_label]

                if verbose:
                    print(f"\n=== Series: {target_label} <-> {pred_label} (sim={label_similarity:.4f}) ===")

                # Calculate ECS similarity
                ecs, err_analysis = _ecs_score(
                    target_values, pred_values, series_max, series_min, verbose=verbose
                )

                matched_scores.append(ecs)
                matched_target_labels.add(target_label)

                # Capture per-series data
                if return_per_series_data:
                    # Also compute DTW under the same y-axis normalization so we
                    # can compare ECS vs. DTW downstream-correlation downstream.
                    dtw_sim = _dtw_score(
                        target_values, pred_values, series_max, series_min,
                    )
                    per_series_data.append({
                        "target_label": target_label,
                        "pred_label": pred_label,
                        "ecs_score": ecs,
                        "dtw_score": dtw_sim,
                        "gt_sum": sum(target_values),
                        "pred_sum": sum(pred_values),
                        "gt_values": [float(v) for v in target_values],
                        "pred_values": [float(v) for v in pred_values],
                    })

                # Aggregate errors
                for k in series_error_breakdown:
                    series_error_breakdown[k] += err_analysis.get(k, 0)

        # Count unmatched ground truth series as 0
        unmatched_count = len(target_series) - len(matched_target_labels)
        series_error_breakdown["label_mismatch"] = (
            min(len(pred_series), len(target_series)) - len(matched_target_labels)
        ) / len(target_series)

        # Add zeros for unmatched ground truth series
        all_scores = matched_scores + [0.0] * unmatched_count

        if all_scores:
            avg_score = sum(all_scores) / len(all_scores)

            # Normalize per-datapoint errors by number of series
            curr_error_breakdown = {
                k: (
                    (v / len(all_scores))
                    if k in ("missed_datapoints", "surplus_datapoints", "numerical_error")
                    else v
                )
                for k, v in series_error_breakdown.items()
            }

            if avg_score >= best_score:
                best_score = avg_score
                best_error_breakdown = curr_error_breakdown
                best_per_series_data = per_series_data

    # If no valid prediction series was found, attribute to refusal
    if not any_valid_pred:
        best_error_breakdown["refusal"] = 1.0

    if return_per_series_data:
        return best_score, best_error_breakdown, best_per_series_data
    if return_error_breakdown:
        return best_score, best_error_breakdown
    return best_score


# ============================================================================
# Main evaluation
# ============================================================================

def load_ground_truth(
    gt_dir: Path,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Tuple[float, float]]]]:
    """
    Load ground truth CSV files as TSV and extract axes bounds.

    Returns:
        Tuple of (tables_dict, axes_bounds_dict)
        - tables_dict: {image_id: tsv_content}
        - axes_bounds_dict: {image_id: {series_name: (min, max)}}
    """
    tables = {}
    all_axes_bounds = {}

    for csv_file in gt_dir.glob("*.csv"):
        with open(csv_file, "r", encoding="utf-8") as f:
            csv_content = f.read()

        # Parse CSV and extract MIN/MAX rows for axes bounds
        reader = csv.reader(io.StringIO(csv_content))
        rows_list = list(reader)

        headers = []
        data_rows = []
        min_row = None
        max_row = None

        for row in rows_list:
            if not row:
                continue
            if row[0] == "MIN":
                min_row = row
            elif row[0] == "MAX":
                max_row = row
            elif not headers:
                headers = row
            else:
                data_rows.append(row)

        # Extract axes bounds for each series (column)
        axes_bounds = {}
        if headers and len(headers) > 1:
            if min_row is None:
                raise ValueError(f"Missing MIN row in {csv_file}")
            if max_row is None:
                raise ValueError(f"Missing MAX row in {csv_file}")

            for col_idx, header in enumerate(headers[1:], start=1):
                series_name = header.lower().strip()

                if col_idx >= len(min_row):
                    raise ValueError(f"MIN row missing value for column '{header}' in {csv_file}")
                if col_idx >= len(max_row):
                    raise ValueError(f"MAX row missing value for column '{header}' in {csv_file}")

                try:
                    series_min = float(min_row[col_idx])
                except ValueError:
                    raise ValueError(f"Invalid MIN value '{min_row[col_idx]}' for column '{header}' in {csv_file}")

                try:
                    series_max = float(max_row[col_idx])
                except ValueError:
                    raise ValueError(f"Invalid MAX value '{max_row[col_idx]}' for column '{header}' in {csv_file}")

                axes_bounds[series_name] = (series_min, series_max)

        all_axes_bounds[csv_file.stem] = axes_bounds

        # Convert to TSV without MIN/MAX rows
        output = io.StringIO()
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        if headers:
            writer.writerow(headers)
        for row in data_rows:
            writer.writerow(row)

        tsv_content = output.getvalue()
        tsv_content = normalize_tsv_table(tsv_content)
        tables[csv_file.stem] = "title\t\n" + tsv_content.strip().lower()

    return tables, all_axes_bounds


def load_predictions(output_dir: Path, model: str) -> Dict[str, str]:
    """Load model predictions.

    Only files of the form ``{model}_{IMAGE_ID}.tsv`` are returned, where
    IMAGE_ID is purely numeric. This avoids accidentally matching variant
    directories like ``gemini_code_execution_*.tsv`` when loading ``gemini``.
    """
    predictions = {}
    for tsv_file in output_dir.glob(f"{model}_*.tsv"):
        suffix = tsv_file.stem[len(model) + 1:]
        if not suffix.isdigit():
            continue
        image_id = suffix
        with open(tsv_file, "r", encoding="utf-8") as f:
            content = f.read()
        # Normalize and prepare
        content = normalize_tsv_table(content)
        content = re.sub(r"[ ]{2,}", "\t", content)  # Replace multiple spaces with tab
        predictions[image_id] = "title\t\n" + content.strip().lower()
    return predictions


def evaluate_model(
    model: str,
    output_dir: Path,
    gt_tables: Dict[str, str],
    axes_bounds: Dict[str, Dict[str, Tuple[float, float]]],
    metrics: List[str] = None,
    image_filter: set = None,
    return_error_breakdown: bool = False,
    verbose: bool = False,
    return_per_image: bool = False,
    return_per_series_data: bool = False,
    metadata: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """
    Evaluate a single model.

    Args:
        model: Model name
        output_dir: Directory with model outputs
        gt_tables: Ground truth tables {image_id: tsv_content}
        axes_bounds: Axes bounds {image_id: {series: (min, max)}}
        metrics: List of metrics to compute ("rms_f1", "ecs")
        image_filter: Optional set of image IDs to include
        return_error_breakdown: If True, include detailed ECS error breakdown
        verbose: If True, print step-by-step ECS alignment operations
        return_per_image: If True, include per-image scores in result
        return_per_series_data: If True, collect per-series ECS scores and sums

    Returns:
        Dict with evaluation results
    """
    if metrics is None:
        metrics = ["rms_f1"]

    predictions = load_predictions(output_dir, model)

    # Filter predictions if image_filter is specified
    if image_filter:
        predictions = {k: v for k, v in predictions.items() if k in image_filter}

    if not predictions:
        return {"model": model, "error": "No predictions found"}

    f1_scores = []
    ecs_scores = []
    dtw_scores = []
    scrm_scores = []
    error_breakdowns = []  # Per-image error breakdowns
    per_image_scores = {}  # Per-image results for stratified analysis
    all_per_series_data = []  # Per-series data for downstream analysis
    evaluated = 0

    for image_id, pred_tsv in tqdm(predictions.items(), desc=f"Evaluating {model}"):
        gt_tsv = gt_tables.get(image_id)
        if gt_tsv is None:
            continue

        image_scores = {}

        if "rms_f1" in metrics:
            f1 = compute_f1_for_pair(pred_tsv, gt_tsv)
            f1_scores.append(f1)
            image_scores["rms_f1"] = f1 * 100

        if "scrm" in metrics:
            chart_type = None
            if metadata is not None:
                m_row = metadata.get(image_id, {})
                chart_type = m_row.get("chart_type")
            scrm = compute_scrm_for_pair(pred_tsv, gt_tsv, chart_type=chart_type)
            scrm_scores.append(scrm)
            image_scores["scrm"] = scrm * 100

        if "dtw" in metrics:
            image_bounds = axes_bounds.get(image_id, {})
            dtw_sim = compute_dtw_for_pair(pred_tsv, gt_tsv, image_bounds)
            dtw_scores.append(dtw_sim)
            image_scores["dtw"] = dtw_sim * 100

        if "ecs" in metrics:
            image_bounds = axes_bounds.get(image_id, {})
            if return_per_series_data:
                ecs, err_breakdown, per_series_data = compute_ecs_for_pair(
                    pred_tsv, gt_tsv, image_bounds,
                    verbose=verbose, return_per_series_data=True
                )
                error_breakdowns.append(err_breakdown)
                # Annotate per-series data with image_id and model
                for entry in per_series_data:
                    entry["image_id"] = image_id
                    entry["model"] = model
                all_per_series_data.extend(per_series_data)
            elif return_error_breakdown or verbose:
                if verbose:
                    print(f"\n{'='*60}")
                    print(f"Image: {image_id}")
                    print('='*60)
                ecs, err_breakdown = compute_ecs_for_pair(
                    pred_tsv, gt_tsv, image_bounds,
                    verbose=verbose, return_error_breakdown=True
                )
                error_breakdowns.append(err_breakdown)
            else:
                ecs = compute_ecs_for_pair(pred_tsv, gt_tsv, image_bounds)
            ecs_scores.append(ecs)
            image_scores["ecs"] = ecs * 100

        if return_per_image:
            per_image_scores[image_id] = image_scores

        evaluated += 1

    if evaluated == 0:
        return {"model": model, "error": "No matching ground truth found"}

    result = {
        "model": model,
        "num_evaluated": evaluated,
    }

    if "rms_f1" in metrics and f1_scores:
        result["mean_f1"] = np.mean(f1_scores) * 100
        result["std_f1"] = np.std(f1_scores) * 100
        result["min_f1"] = np.min(f1_scores) * 100
        result["max_f1"] = np.max(f1_scores) * 100

    if "scrm" in metrics and scrm_scores:
        result["mean_scrm"] = np.mean(scrm_scores) * 100
        result["std_scrm"] = np.std(scrm_scores) * 100

    if "dtw" in metrics and dtw_scores:
        result["mean_dtw"] = np.mean(dtw_scores) * 100
        result["std_dtw"] = np.std(dtw_scores) * 100

    if "ecs" in metrics and ecs_scores:
        result["mean_ecs"] = np.mean(ecs_scores) * 100
        result["std_ecs"] = np.std(ecs_scores) * 100
        result["min_ecs"] = np.min(ecs_scores) * 100
        result["max_ecs"] = np.max(ecs_scores) * 100

        # Aggregate error breakdown if requested
        if (return_error_breakdown or return_per_series_data) and error_breakdowns:
            aggregated_errors = {et: 0.0 for et in ERROR_TYPES}
            for eb in error_breakdowns:
                for et in ERROR_TYPES:
                    aggregated_errors[et] += eb.get(et, 0.0)

            # Compute mean error for each type
            n = len(error_breakdowns)
            result["error_breakdown"] = {
                et: aggregated_errors[et] / n for et in ERROR_TYPES
            }

    if return_per_image:
        result["per_image_scores"] = per_image_scores

    if return_per_series_data:
        result["per_series_data"] = all_per_series_data

    return result


def load_metadata(metadata_path: Path) -> Dict[str, Dict]:
    """Load image metadata from CSV file."""
    metadata = {}
    if not metadata_path.exists():
        return metadata

    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = str(row.get("id", ""))
            if image_id:
                metadata[image_id] = {
                    "chart_type": row.get("chart_type", ""),
                    "disease": row.get("disease", ""),
                    "country": row.get("country", ""),
                    "cumulative": row.get("cumulative", ""),
                    "num_series": int(row.get("num_series", 0)) if row.get("num_series") else 0,
                    "series_len": int(row.get("series_len", 0)) if row.get("series_len") else 0,
                    "source": row.get("source", ""),
                }
    return metadata


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate VLM extraction results")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/EpiCurveBench"),
        help="Directory containing model outputs",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=Path("data/EpiCurveBench/tables"),
        help="Directory containing ground truth CSVs",
    )
    parser.add_argument(
        "--model",
        nargs="+",
        default=["gpt", "claude", "gemini", "qwen"],
        help="Model(s) to evaluate",
    )
    parser.add_argument(
        "--metric",
        nargs="+",
        choices=["rms_f1", "ecs", "dtw", "scrm"],
        default=["rms_f1"],
        help="Metric(s) to compute (default: rms_f1)",
    )
    parser.add_argument(
        "--images",
        type=str,
        help="Image ID range to evaluate (e.g., '1-100')",
    )
    parser.add_argument(
        "--error-breakdown",
        action="store_true",
        help="Return detailed ECS error breakdown by category",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print step-by-step ECS alignment operations",
    )
    parser.add_argument(
        "--error-analysis-file",
        type=Path,
        help="Path to save detailed error analysis JSON",
    )
    parser.add_argument(
        "--save-per-image",
        action="store_true",
        help="Save per-image results for stratified analysis",
    )
    parser.add_argument(
        "--save-per-series",
        action="store_true",
        help="Save per-series ECS scores and value sums for downstream analysis",
    )

    args = parser.parse_args()

    # Parse image range if specified
    image_filter = None
    if args.images:
        if "-" in args.images:
            start, end = map(int, args.images.split("-"))
            image_filter = set(str(i) for i in range(start, end + 1))
        else:
            image_filter = set(args.images.split(","))

    print(f"Loading ground truth from {args.gt_dir}...")
    gt_tables, axes_bounds = load_ground_truth(args.gt_dir)
    print(f"Loaded {len(gt_tables)} ground truth tables")

    # Load metadata for per-image results (and SCRM chart-type tolerance lookup)
    metadata = {}
    needs_metadata = args.save_per_image or "scrm" in args.metric
    if needs_metadata:
        metadata_path = args.gt_dir.parent / "metadata.csv"
        print(f"Loading metadata from {metadata_path}...")
        metadata = load_metadata(metadata_path)
        print(f"Loaded metadata for {len(metadata)} images")

    results = []
    all_per_image_scores = {}  # Collect per-image scores from all models
    all_per_series_data = []  # Collect per-series data from all models

    for model in args.model:
        result = evaluate_model(
            model, args.output_dir, gt_tables, axes_bounds, args.metric, image_filter,
            return_error_breakdown=args.error_breakdown or args.error_analysis_file is not None,
            verbose=args.verbose,
            return_per_image=args.save_per_image,
            return_per_series_data=args.save_per_series,
            metadata=metadata if metadata else None,
        )

        # Extract per-image scores before adding to results
        if args.save_per_image and "per_image_scores" in result:
            for image_id, scores in result["per_image_scores"].items():
                if image_id not in all_per_image_scores:
                    all_per_image_scores[image_id] = {}
                all_per_image_scores[image_id][model] = scores
            # Remove from result to keep eval_results.json clean
            del result["per_image_scores"]

        # Extract per-series data before adding to results
        if args.save_per_series and "per_series_data" in result:
            all_per_series_data.extend(result["per_series_data"])
            # Remove from result to keep eval_results.json clean
            del result["per_series_data"]

        results.append(result)

    # Print results table
    print("\n" + "=" * 80)
    metrics_str = ", ".join(m.upper() for m in args.metric)
    print(f"EVALUATION RESULTS ({metrics_str})")
    print("=" * 80)

    # Build header based on selected metrics
    header = f"{'Model':<10} {'N':>6}"
    if "rms_f1" in args.metric:
        header += f" {'RMS_F1':>10} {'Std':>8}"
    if "scrm" in args.metric:
        header += f" {'SCRM':>10} {'Std':>8}"
    if "dtw" in args.metric:
        header += f" {'DTW':>10} {'Std':>8}"
    if "ecs" in args.metric:
        header += f" {'ECS':>10} {'Std':>8}"
    print(header)
    print("-" * 100)

    for r in results:
        if "error" in r:
            print(f"{r['model']:<10} {r['error']}")
        else:
            line = f"{r['model']:<10} {r['num_evaluated']:>6}"
            if "rms_f1" in args.metric:
                line += f" {r.get('mean_f1', 0):>10.2f} {r.get('std_f1', 0):>8.2f}"
            if "scrm" in args.metric:
                line += f" {r.get('mean_scrm', 0):>10.2f} {r.get('std_scrm', 0):>8.2f}"
            if "dtw" in args.metric:
                line += f" {r.get('mean_dtw', 0):>10.2f} {r.get('std_dtw', 0):>8.2f}"
            if "ecs" in args.metric:
                line += f" {r.get('mean_ecs', 0):>10.2f} {r.get('std_ecs', 0):>8.2f}"
            print(line)

    print("=" * 80)

    # Print error breakdown if requested
    if args.error_breakdown and "ecs" in args.metric:
        print("\nERROR BREAKDOWN (mean per image):")
        print("-" * 80)
        header = f"{'Model':<10}"
        for et in ERROR_TYPES:
            header += f" {et[:12]:>12}"
        print(header)
        print("-" * 80)
        for r in results:
            if "error" in r:
                continue
            eb = r.get("error_breakdown", {})
            line = f"{r['model']:<10}"
            for et in ERROR_TYPES:
                line += f" {eb.get(et, 0.0):>12.4f}"
            print(line)
        print("=" * 80)

    # Save results
    results_file = args.output_dir / "eval_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    # Save error analysis to separate file if requested
    if args.error_analysis_file and "ecs" in args.metric:
        error_analysis = {}
        for r in results:
            if "error" not in r and "error_breakdown" in r:
                error_analysis[r["model"]] = {
                    "mean_ecs": r.get("mean_ecs", 0.0),
                    "error_breakdown": r["error_breakdown"],
                }
        with open(args.error_analysis_file, "w") as f:
            json.dump(error_analysis, f, indent=2)
        print(f"Error analysis saved to {args.error_analysis_file}")

    # Save per-image results for stratified analysis
    if args.save_per_image and all_per_image_scores:
        per_image_results = {
            "scores": all_per_image_scores,
            "metadata": {
                image_id: metadata.get(image_id, {})
                for image_id in all_per_image_scores.keys()
            },
        }
        per_image_file = args.output_dir / "per_image_results.json"
        with open(per_image_file, "w") as f:
            json.dump(per_image_results, f, indent=2)
        print(f"Per-image results saved to {per_image_file}")

    # Save per-series data for downstream relevance analysis
    if args.save_per_series and all_per_series_data:
        per_series_file = args.output_dir / "per_series_data.json"
        with open(per_series_file, "w") as f:
            json.dump(all_per_series_data, f, indent=2)
        print(f"Per-series data saved to {per_series_file}")


if __name__ == "__main__":
    main()
