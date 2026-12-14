"""Decoding metrics, repeated-run statistics, and inference timing.

Accuracies and AUCs are fractions. Exact score ties follow candidate order.
Targets are read by scoring functions only."""
from __future__ import annotations

import hashlib
import platform
import time
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, Callable

import numpy as np

__all__ = ['topk_accuracy', 'topk_multi_positive_accuracy', 'composition_scores', 'seen_unseen_curve', 'curve_percentages', 'retrieval_metrics', 'nway_accuracy', 'binary_behavioral_metrics', 'behavioral_metrics', 'summarize_repeated_runs', 'paired_comparison', 'bootstrap_subject_ci', 'holm_correction', 'benchmark_callable', 'benchmark_model']


# Decoding metrics

def _scores(value: Any) -> np.ndarray:
    scores = np.asarray(value, dtype=np.float64)
    if scores.ndim != 2 or min(scores.shape) == 0:
        raise ValueError("scores must be a nonempty [queries, candidates] matrix")
    if not np.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")
    return scores


def _targets(value: Any, n_queries: int, n_candidates: int) -> np.ndarray:
    targets = np.asarray(value)
    if targets.shape != (n_queries,) or targets.dtype.kind not in "iu":
        raise ValueError("targets must be one integer candidate index per query")
    if np.any(targets < 0) or np.any(targets >= n_candidates):
        raise ValueError("target index is outside the fixed candidate bank")
    return targets.astype(np.int64, copy=False)


def _ks(ks: Sequence[int], n_candidates: int) -> tuple[int, ...]:
    result = tuple(ks)
    if not result or any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
                         or k < 1 or k > n_candidates for k in result):
        raise ValueError("each k must be an integer in [1, number of candidates]")
    if len(set(result)) != len(result):
        raise ValueError("ks must be unique")
    return result


def _relevance(value: Any, shape: tuple[int, int]) -> np.ndarray:
    relevant = np.asarray(value)
    if relevant.shape != shape or relevant.dtype.kind not in "biuf":
        raise ValueError("relevance must be a binary [queries, candidates] matrix")
    if not np.isin(relevant, [0, 1]).all():
        raise ValueError("relevance must be binary, not graded relevance")
    return relevant.astype(bool)


def topk_accuracy(scores, targets, ks=(1, 5)) -> dict[str, float]:
    """Single-positive Top-k; keys are ``top1``, ``top5``, etc.

    Stable sorting preserves the released candidate-bank order at exact ties.
    A k larger than the bank is rejected rather than silently clipped.
    """
    scores = _scores(scores)
    targets = _targets(targets, *scores.shape)
    ks = _ks(ks, scores.shape[1])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :max(ks)]
    correct = order == targets[:, None]
    return {f"top{k}": float(correct[:, :k].any(axis=1).mean()) for k in ks}


def topk_multi_positive_accuracy(scores, relevance, ks=(1, 5), *,
                                 zero_positive="error") -> dict[str, Any]:
    """At-least-one-positive accuracy. This is Hit@k, not fractional Recall@k."""
    result = retrieval_metrics(scores, relevance, ks, zero_positive=zero_positive)
    return {**{f"top{k}": result[f"hit@{k}"] for k in ks},
            "n_queries": result["n_queries"],
            "n_evaluated": result["n_evaluated"],
            "n_no_positive": result["n_no_positive"]}


def composition_scores(image_scores, image_compositions):
    """Composition score is max over its image exemplars.

    Composition IDs must be hashable labels. Their first occurrence in the fixed
    gallery determines composition order and subsequent tie handling. Returns
    ``(query_by_composition_scores, ordered_unique_composition_ids)``.
    """
    scores = _scores(image_scores)
    labels = list(image_compositions)
    if len(labels) != scores.shape[1]:
        raise ValueError("one composition annotation is required per image candidate")
    unique, columns = [], {}
    for index, label in enumerate(labels):
        if label is None or (isinstance(label, str) and not label.strip()):
            raise ValueError("missing composition annotation in candidate bank")
        try:
            hash(label)
        except TypeError as exc:
            raise ValueError("composition IDs must be hashable scalar labels or tuples") from exc
        if isinstance(label, (float, np.floating)) and not np.isfinite(label):
            raise ValueError("nonfinite composition ID")
        if label not in columns:
            unique.append(label)
            columns[label] = []
        columns[label].append(index)
    pooled = np.column_stack([scores[:, columns[label]].max(axis=1) for label in unique])
    return pooled, unique


def _transition_biases(thresholds: np.ndarray) -> np.ndarray:
    """Finite extremes, every transition, and each representable open interval."""
    values = np.unique(thresholds)
    with np.errstate(over="ignore"):
        low, high = np.nextafter(values[0], -np.inf), np.nextafter(values[-1], np.inf)
    if not np.isfinite([low, high]).all():
        raise ValueError("score margins are too large to bracket with finite biases")
    points = [float(low)]
    for index, value in enumerate(values):
        points.append(float(value))
        if index + 1 < len(values):
            following = values[index + 1]
            middle = value / 2.0 + following / 2.0
            if not value < middle < following:
                middle = np.nextafter(value, following)
            if value < middle < following:
                points.append(float(middle))
    points.append(float(high))
    return np.asarray(points, dtype=np.float64)


def seen_unseen_curve(scores, targets, seen_candidates, biases=None) -> dict[str, Any]:
    """Exact composition calibration curve.

    Positive bias is added to *unseen* candidates. Within each query only the
    best seen and best unseen candidates can win. A sorted event sweep computes
    all accuracies in O(N C + N log N + J log N), without making J copies of the
    score bank. Ties are decided in margin space by original candidate order.

    When biases=None, all transition values, adjacent intervals and both finite
    extremes are evaluated. Custom biases are sorted/deduplicated and may yield
    a partial curve; ``covers_both_extremes`` reports that limitation.
    """
    scores = _scores(scores)
    targets = _targets(targets, *scores.shape)
    seen = np.asarray(seen_candidates)
    if seen.shape != (scores.shape[1],) or seen.dtype.kind != "b":
        raise ValueError("seen_candidates must be a boolean mask of candidate columns")
    if seen.all() or not seen.any():
        raise ValueError("both seen and unseen candidates are required")
    is_seen_query = seen[targets]
    n_seen, n_unseen = int(is_seen_query.sum()), int((~is_seen_query).sum())
    if not n_seen or not n_unseen:
        raise ValueError("both seen-target and unseen-target test queries are required")

    seen_ids, unseen_ids = np.flatnonzero(seen), np.flatnonzero(~seen)
    seen_best = seen_ids[np.argmax(scores[:, seen_ids], axis=1)]
    unseen_best = unseen_ids[np.argmax(scores[:, unseen_ids], axis=1)]
    rows = np.arange(len(scores))
    with np.errstate(over="ignore", invalid="ignore"):
        thresholds = scores[rows, seen_best] - scores[rows, unseen_best]
    if not np.isfinite(thresholds).all():
        raise ValueError("score-margin subtraction overflowed; use normalized similarities")
    automatic = biases is None
    if automatic:
        bias = _transition_biases(thresholds)
    else:
        bias = np.asarray(biases, dtype=np.float64)
        if bias.ndim != 1 or not len(bias) or not np.isfinite(bias).all():
            raise ValueError("biases must be a nonempty finite one-dimensional sequence")
        bias = np.unique(bias)

    transitions, group = np.unique(thresholds, return_inverse=True)
    correct_seen = (seen_best == targets) & is_seen_query
    correct_unseen = (unseen_best == targets) & ~is_seen_query
    unseen_wins_tie = unseen_best < seen_best

    def counts(weights):
        return np.bincount(group, weights=np.asarray(weights, dtype=np.int64),
                           minlength=len(transitions)).astype(np.int64)

    s_lost = counts(correct_seen)
    u_gained = counts(correct_unseen)
    s_tie = counts(correct_seen & unseen_wins_tie)
    u_tie = counts(correct_unseen & unseen_wins_tie)
    # searchsorted(..., left) counts only transitions strictly below this bias.
    left = np.searchsorted(transitions, bias, side="left")
    s_prefix = np.concatenate(([0], np.cumsum(s_lost)))
    u_prefix = np.concatenate(([0], np.cumsum(u_gained)))
    equal = (left < len(transitions))
    safe = np.minimum(left, len(transitions) - 1)
    equal &= transitions[safe] == bias
    S = (correct_seen.sum() - s_prefix[left] - np.where(equal, s_tie[safe], 0)) / n_seen
    U = (u_prefix[left] + np.where(equal, u_tie[safe], 0)) / n_unseen
    HM = np.divide(2 * S * U, S + U, out=np.zeros_like(S), where=(S + U) > 0)
    best = int(np.argmax(HM))  # first/smallest bias at equal maximum HM
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    auc = float(integrate(S, U))
    return {
        "S_best": float(S.max()), "U_best": float(U.max()),
        "HM_best": float(HM[best]), "AUC": auc,
        "S_at_best_HM": float(S[best]), "U_at_best_HM": float(U[best]),
        "bias_at_best_HM": float(bias[best]),
        "curve": [{"bias": float(b), "S": float(s), "U": float(u), "HM": float(h)}
                  for b, s, u, h in zip(bias, S, U, HM)],
        "n_seen_queries": n_seen, "n_unseen_queries": n_unseen,
        "seen_candidates": seen.tolist(), "scale": "fraction",
        "bias_applied_to": "unseen", "auc_axes": {"x": "U", "y": "S"},
        "bias_sampling": "all_transitions_intervals_and_extremes" if automatic else "provided_sorted_unique",
        "covers_both_extremes": bool(bias[0] < thresholds.min() and bias[-1] > thresholds.max()),
        "tie_rule": "lowest_original_candidate_index",
        "best_HM_tie_rule": "smallest_evaluated_bias",
    }


def curve_percentages(result: dict[str, Any]) -> dict[str, Any]:
    """Separate presentation conversion; AUC is also multiplied by 100, not 100²."""
    if result.get("scale") != "fraction":
        raise ValueError("expected an unconverted fraction-scale curve result")
    converted = dict(result)
    for key in ("S_best", "U_best", "HM_best", "AUC", "S_at_best_HM", "U_at_best_HM"):
        converted[key] *= 100.0
    converted["curve"] = [{**point, **{key: point[key] * 100.0 for key in ("S", "U", "HM")}}
                          for point in result["curve"]]
    converted["scale"] = "percent"
    return converted


def retrieval_metrics(scores, relevance, ks=(1, 5, 10), *, zero_positive="error") -> dict[str, Any]:
    """Compute macro Recall@k and Hit@k for a fixed gallery.
    
    Recall divides retrieved positives by all relevant candidates. Hit indicates
    whether at least one positive was retrieved. Queries without positives raise
    an error unless exclusion is requested; excluded counts are returned."""
    scores = _scores(scores)
    relevant = _relevance(relevance, scores.shape)
    ks = _ks(ks, scores.shape[1])
    if zero_positive not in {"error", "exclude"}:
        raise ValueError("zero_positive must be 'error' or 'exclude'")
    n_relevant = relevant.sum(axis=1)
    valid = n_relevant > 0
    if not valid.all() and zero_positive == "error":
        raise ValueError(f"{int((~valid).sum())} queries have no relevant candidate")
    if not valid.any():
        raise ValueError("no query has a relevant candidate; recall is undefined")
    order = np.argsort(-scores[valid], axis=1, kind="stable")[:, :max(ks)]
    hits = np.take_along_axis(relevant[valid], order, axis=1)
    result = {"n_queries": len(scores), "n_evaluated": int(valid.sum()),
              "n_no_positive": int((~valid).sum()), "zero_positive": zero_positive,
              "scale": "fraction", "tie_rule": "lowest_original_candidate_index"}
    for k in ks:
        result[f"R@{k}"] = float((hits[:, :k].sum(axis=1) / n_relevant[valid]).mean())
        result[f"hit@{k}"] = float(hits[:, :k].any(axis=1).mean())
    result["mR"] = float(np.mean([result[f"R@{k}"] for k in ks]))
    result["mean_hit"] = float(np.mean([result[f"hit@{k}"] for k in ks]))
    return result


def nway_accuracy(scores, targets, n_way, k=1, repetitions=1000, seed=0,
                  candidate_draws=None) -> dict[str, Any]:
    """Sampled N-way Top-k with reusable candidate draws.

    Draw shape is [repetitions, queries, n_way]. Every draw contains the target
    exactly once and distinct negatives without replacement. Candidate columns
    are sorted to preserve the common bank's tie rule. Save ``candidate_draws``
    (NumPy array) and reuse it for all methods/runs; changing seed per baseline
    violates the shared-candidate evaluation protocol.
    """
    scores = _scores(scores)
    targets = _targets(targets, *scores.shape)
    if isinstance(n_way, (bool, np.bool_)) or not isinstance(n_way, (int, np.integer)) or not 1 <= n_way <= scores.shape[1]:
        raise ValueError("n_way must be an integer within the candidate bank size")
    _ks((k,), n_way)
    if isinstance(repetitions, (bool, np.bool_)) or not isinstance(repetitions, (int, np.integer)) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if candidate_draws is None:
        rng = np.random.default_rng(seed)
        draws = np.empty((repetitions, len(scores), n_way), dtype=np.int64)
        candidates = np.arange(scores.shape[1])
        for query, target in enumerate(targets):
            negatives = candidates[candidates != target]
            for repeat in range(repetitions):
                draws[repeat, query, 0] = target
                draws[repeat, query, 1:] = rng.choice(negatives, n_way - 1, replace=False)
        supplied = False
    else:
        draws = np.asarray(candidate_draws)
        if draws.dtype.kind not in "iu" or draws.shape != (repetitions, len(scores), n_way):
            raise ValueError("candidate_draws must be integer [repetitions, queries, n_way] with requested shape")
        if np.any(draws < 0) or np.any(draws >= scores.shape[1]):
            raise ValueError("candidate draw outside the fixed candidate bank")
        draws = draws.astype(np.int64, copy=True)
        supplied = True
    draws.sort(axis=-1)
    if n_way > 1 and np.any(np.diff(draws, axis=-1) == 0):
        raise ValueError("each N-way draw must contain distinct candidates")
    if not np.all((draws == targets[None, :, None]).sum(axis=-1) == 1):
        raise ValueError("every N-way draw must include its true candidate exactly once")
    sampled = scores[np.arange(len(scores))[None, :, None], draws]
    target_scores = scores[np.arange(len(scores)), targets][None, :, None]
    precede = (sampled > target_scores) | ((sampled == target_scores) & (draws < targets[None, :, None]))
    correct = precede.sum(axis=-1) < k
    # Explicit little-endian canonical representation yields cross-platform hashes.
    digest = hashlib.sha256(draws.astype("<i8", copy=False).tobytes(order="C")).hexdigest()
    return {"accuracy": float(correct.mean()), "per_query": correct.mean(axis=0),
            "per_repeat": correct.mean(axis=1), "candidate_draws": draws,
            "candidate_draws_sha256": digest, "draws_supplied": supplied,
            "n_way": int(n_way), "k": int(k), "repetitions": int(repetitions),
            "seed": None if supplied else seed, "scale": "fraction",
            "tie_rule": "lowest_original_candidate_index"}


def binary_behavioral_metrics(predicted_same, target_same) -> dict[str, Any]:
    """Sensitivity/specificity for one participant and one requested cue."""
    predicted, targets = np.asarray(predicted_same), np.asarray(target_same)
    if predicted.ndim != 1 or not len(predicted) or predicted.shape != targets.shape:
        raise ValueError("predictions and targets must be nonempty matching vectors")
    if not np.isin(predicted, [0, 1]).all() or not np.isin(targets, [0, 1]).all():
        raise ValueError("behavioral responses must be boolean or binary 0/1")
    predicted, targets = predicted.astype(bool), targets.astype(bool)
    tp, fn = int((predicted & targets).sum()), int((~predicted & targets).sum())
    tn, fp = int((~predicted & ~targets).sum()), int((predicted & ~targets).sum())
    if not tp + fn or not tn + fp:
        raise ValueError("both positive and negative trials are required for sensitivity/specificity")
    return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "accuracy": float((predicted == targets).mean()),
            "TP": tp, "FN": fn, "TN": tn, "FP": fp, "n_trials": len(targets)}


def behavioral_metrics(predicted_same, cues, category_first, category_second,
                       structure_first, structure_second, subject_ids=None) -> dict[str, Any]:
    """Cue-dependent relation labels; equal cue weights, then equal subject weights.

    Semantic cue: positive iff categories match. Structure cue: positive iff
    structures match. Both cue conditions and both label classes must be present
    per participant; missing denominators are errors, not silently zero rates.
    """
    predictions = np.asarray(predicted_same)
    if predictions.ndim != 1 or not len(predictions):
        raise ValueError("predicted_same must be a nonempty vector")
    fields = [np.asarray(value) for value in
              (cues, category_first, category_second, structure_first, structure_second)]
    if any(field.shape != predictions.shape for field in fields):
        raise ValueError("all trial annotations must have the same length")
    cues, c1, c2, s1, s2 = fields
    if not np.isin(cues, ["semantic", "structure"]).all():
        raise ValueError("cue values must be 'semantic' or 'structure'")
    subjects = np.asarray(subject_ids if subject_ids is not None else ["subject"] * len(predictions))
    if subjects.shape != predictions.shape:
        raise ValueError("subject_ids must align with trials")
    for values in (c1, c2, s1, s2, subjects):
        for value in values.tolist():
            if value is None or (isinstance(value, str) and not value.strip()) or (
                    isinstance(value, (float, np.floating)) and not np.isfinite(value)):
                raise ValueError("behavioral labels and subject IDs must not be missing")
    targets = np.where(cues == "semantic", c1 == c2, s1 == s2)
    per_subject = []
    for subject in dict.fromkeys(subjects.tolist()):
        cue_results = {}
        for cue in ("semantic", "structure"):
            mask = (subjects == subject) & (cues == cue)
            if not mask.any():
                raise ValueError(f"subject {subject!r} has no {cue} trials")
            cue_results[cue] = binary_behavioral_metrics(predictions[mask], targets[mask])
        average = {metric: float(np.mean([cue_results[cue][metric] for cue in cue_results]))
                   for metric in ("sensitivity", "specificity", "accuracy")}
        per_subject.append({"subject_id": subject, "by_cue": cue_results, "cue_mean": average})
    group = {}
    for metric in ("sensitivity", "specificity", "accuracy"):
        values = np.array([row["cue_mean"][metric] for row in per_subject])
        group[metric] = float(values.mean())
        group[f"{metric}_participant_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
    return {"per_subject": per_subject, "group": group, "n_subjects": len(per_subject),
            "scale": "fraction", "positive_response": "same",
            "aggregation": "cue_mean_within_subject_then_subject_mean"}


# Repeated-run statistics

def _runs(values, name="scores") -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite [participants, runs] with no missing cells")
    return values


def summarize_repeated_runs(scores) -> dict[str, Any]:
    """Return run-level and participant-level means and sample standard deviations."""
    values = _runs(scores)
    subjects, runs = values.shape
    subject_means, run_means = values.mean(axis=1), values.mean(axis=0)
    return {"mean": float(run_means.mean()),
            "run_sd": float(run_means.std(ddof=1)) if runs > 1 else None,
            "participant_sd": float(subject_means.std(ddof=1)) if subjects > 1 else None,
            "subject_means": subject_means.tolist(), "run_means": run_means.tolist(),
            "n_subjects": subjects, "n_runs": runs,
            "ablation_plus_minus": "sample_sd_of_run_level_subject_means",
            "independent_unit": "participant"}


def bootstrap_subject_ci(differences, confidence=0.95, n_bootstrap=10000, seed=0) -> dict[str, Any]:
    """Percentile bootstrap of participant mean paired differences (optional)."""
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("bootstrap requires at least two finite participant differences")
    if not 0 < confidence < 1 or isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 2:
        raise ValueError("invalid confidence or bootstrap replicate count")
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=np.float64)
    # Bound memory without changing the deterministic RNG stream.
    for start in range(0, n_bootstrap, 4096):
        count = min(4096, n_bootstrap - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means[start:start + count] = values[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    interval = np.quantile(means, [alpha, 1 - alpha])
    return {"low": float(interval[0]), "high": float(interval[1]),
            "confidence": confidence, "n_bootstrap": int(n_bootstrap), "seed": seed,
            "unit": "participant", "method": "percentile_bootstrap",
            "status": "optional_additional_analysis_not_primary_CI"}


def paired_comparison(method_scores, baseline_scores, *, confidence=0.95,
                      test="ttest", bootstrap_samples=0, seed=0) -> dict[str, Any]:
    """Average seeds per participant before a paired two-sided group comparison.

    Arrays must share participant/run order; the caller retains those IDs in the
    evaluation manifest. ``test='ttest'`` is the primary statistical protocol.
    """
    method = _runs(method_scores, "method_scores")
    baseline = _runs(baseline_scores, "baseline_scores")
    if method.shape != baseline.shape:
        raise ValueError("paired methods must have identical participant/run shape and ordering")
    if method.shape[0] < 2 or not 0 < confidence < 1:
        raise ValueError("at least two participants and 0 < confidence < 1 are required")
    if test not in {"ttest", "wilcoxon"}:
        raise ValueError("test must be 'ttest' or 'wilcoxon'")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, (int, np.integer)) or bootstrap_samples < 0 or bootstrap_samples == 1:
        raise ValueError("bootstrap_samples must be 0 or an integer >= 2")
    from scipy import stats

    differences = (method - baseline).mean(axis=1)
    n = len(differences)
    mean, sd = float(differences.mean()), float(differences.std(ddof=1))
    se = sd / np.sqrt(n)
    critical = float(stats.t.ppf((1 + confidence) / 2, df=n - 1))
    ci = [float(mean - critical * se), float(mean + critical * se)]
    degenerate = sd == 0
    if test == "ttest":
        if degenerate:
            statistic = 0.0 if mean == 0 else None
            pvalue = 1.0 if mean == 0 else 0.0
        else:
            statistic = float(mean / se)
            pvalue = float(2 * stats.t.sf(abs(statistic), df=n - 1))
    elif np.all(differences == 0):
        statistic, pvalue = 0.0, 1.0
    else:
        result = stats.wilcoxon(differences, alternative="two-sided", zero_method="wilcox", method="auto")
        statistic, pvalue = float(result.statistic), float(result.pvalue)
    output = {"mean_difference": mean, "participant_difference_sd": sd,
              "participant_differences": differences.tolist(), "n_subjects": n,
              "n_runs": method.shape[1], "independent_unit": "participant",
              "df": n - 1 if test == "ttest" else None,
              "test": "paired_t_two_sided" if test == "ttest" else "wilcoxon_two_sided",
              "test_status": "primary_protocol" if test == "ttest" else "optional_additional_analysis",
              "statistic": statistic, "p_value": pvalue,
              "confidence": confidence, "confidence_interval": ci,
              "ci_method": "paired_t_interval_on_participant_mean_differences",
              "degenerate_zero_variance": degenerate,
              "assumptions": "independent_participants_and_approximately_normal_paired_differences"}
    if bootstrap_samples:
        output["bootstrap_ci"] = bootstrap_subject_ci(differences, confidence, bootstrap_samples, seed)
    return output


def holm_correction(pvalues, *, alpha=0.05) -> dict[str, Any]:
    """Apply Holm step-down correction to one caller-defined comparison family."""
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("pvalues must be a nonempty vector of probabilities")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    order = np.argsort(values, kind="stable")
    adjusted_ordered = np.maximum.accumulate((len(values) - np.arange(len(values))) * values[order])
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1.0, adjusted_ordered)
    return {"raw_p": values.tolist(), "adjusted_p": adjusted.tolist(),
            "reject": (adjusted <= alpha).tolist(), "alpha": alpha,
            "method": "Holm", "family_size": len(values)}


# Inference timing

def _synchronize(device):
    if str(device).split(":")[0] == "cuda":
        import torch
        torch.cuda.synchronize(device)


def benchmark_callable(function: Callable[[], Any], *, warmup=5, repetitions=20,
                       device="cpu") -> dict[str, Any]:
    """Measure one callable after warmup; CUDA work is synchronized both sides.

    The callable owns no-grad/eval and input placement. Transfer, disk I/O and
    model/reference construction belong in separate preparation measurements.
    """
    if isinstance(warmup, bool) or not isinstance(warmup, (int, np.integer)) or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    if isinstance(repetitions, bool) or not isinstance(repetitions, (int, np.integer)) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    for _ in range(warmup):
        function()
    _synchronize(device)
    durations = []
    for _ in range(repetitions):
        _synchronize(device)
        start = time.perf_counter()
        function()
        _synchronize(device)
        durations.append(time.perf_counter() - start)
    samples = np.asarray(durations) * 1000.0
    return {"mean_ms": float(samples.mean()), "median_ms": float(np.median(samples)),
            "p95_ms": float(np.quantile(samples, .95)), "min_ms": float(samples.min()),
            "sample_sd_ms": float(samples.std(ddof=1)) if len(samples) > 1 else None,
            "samples_ms": samples.tolist(), "warmup": int(warmup),
            "repetitions": int(repetitions), "device": str(device),
            "cuda_synchronized": str(device).split(":")[0] == "cuda"}


def benchmark_model(model, reference_fmri, query_fmri, candidate_features, *,
                    mode="visual", precision="float32", warmup=5,
                    repetitions=20, seed=0) -> dict[str, Any]:
    """Measure BraTop model/reference preparation and fixed-reference query cost.

    Inputs and model must already be on the same device. Loading/transfer is
    excluded and explicitly recorded. Query timing includes encode/predict and
    cosine ranking against a prepared candidate bank. No ground truth is used.
    Original RNG and each submodule's train/eval flags are restored afterwards.
    """
    import torch
    import torch.nn.functional as F

    if mode not in {"visual", "semantic"}:
        raise ValueError("candidate mode must be visual or semantic")
    if precision not in {"float32", "float16", "bfloat16"}:
        raise ValueError("precision must be float32, float16 or bfloat16")
    for name, values in (("reference_fmri", reference_fmri), ("query_fmri", query_fmri),
                         ("candidate_features", candidate_features)):
        if not torch.is_tensor(values) or values.ndim != 2 or min(values.shape) == 0:
            raise ValueError(f"{name} must be a nonempty matrix tensor")
        if not torch.is_floating_point(values) or not torch.isfinite(values).all():
            raise ValueError(f"{name} must contain finite floating point values")
    device = query_fmri.device
    if reference_fmri.device != device or candidate_features.device != device:
        raise ValueError("all benchmark inputs must be on the same device")
    if any(parameter.device != device for parameter in model.parameters()):
        raise ValueError("model and inputs must already share a device")
    if precision == "float16" and device.type != "cuda":
        raise ValueError("float16 benchmark requires CUDA; use CPU float32 or bfloat16")
    if precision == "float32":
        if any(parameter.is_floating_point() and parameter.dtype != torch.float32
               for parameter in model.parameters()):
            raise ValueError("float32 benchmark requires float32 model parameters")
        if any(value.dtype != torch.float32 for value in (reference_fmri, query_fmri, candidate_features)):
            raise ValueError("float32 benchmark requires float32 inputs")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(precision)
    modes = {module: module.training for module in model.modules()}
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []

    def autocast():
        return torch.autocast(device.type, dtype=dtype) if dtype is not None else nullcontext()

    def one_preparation(function):
        _synchronize(device)
        start = time.perf_counter()
        with autocast():
            result = function()
        _synchronize(device)
        return result, (time.perf_counter() - start) * 1000.0

    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices), torch.inference_mode():
            torch.manual_seed(seed)
            reference, reference_ms = one_preparation(lambda: model.build_reference(reference_fmri))
            candidates, candidate_ms = one_preparation(lambda: model.candidate_embeddings(candidate_features, mode=mode))
            candidates = F.normalize(candidates.float(), dim=-1)

            def query():
                with autocast():
                    prediction = model.predict(query_fmri, reference)
                # Keep ranking precision fixed even when the network is mixed precision.
                return F.normalize(prediction.float(), dim=-1) @ candidates.T

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                baseline_bytes = torch.cuda.memory_allocated(device)
            else:
                baseline_bytes = None
            measured = benchmark_callable(query, warmup=warmup, repetitions=repetitions, device=device)
            peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    finally:
        for module, was_training in modes.items():
            module.training = was_training
    return {
        "preparation": {"reference_ms": reference_ms, "candidate_mapping_ms": candidate_ms,
                        "measurement": "single_separately_timed_call_before_query_warmup",
                        "model_load_and_transfer": "excluded"},
        "query": {**measured, "per_query_mean_ms": measured["mean_ms"] / len(query_fmri),
                  "queries_per_second": len(query_fmri) * 1000.0 / measured["mean_ms"],
                  "includes": ["brain_encoder", "fixed_reference_prediction", "candidate_cosine_scores"]},
        "batch_size": len(query_fmri), "n_references": len(reference_fmri),
        "n_candidates": len(candidate_features), "num_voxels": query_fmri.shape[1],
        "precision": precision, "ranking_precision": "float32", "candidate_mode": mode,
        "seed": seed, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(), "platform": platform.platform(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "cuda_baseline_allocated_bytes": baseline_bytes, "cuda_peak_allocated_bytes": peak_bytes,
        "cuda_incremental_peak_bytes": peak_bytes - baseline_bytes if peak_bytes is not None else None,
        "scope": "inference",
    }
