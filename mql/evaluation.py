"""Use independent fitting, threshold calibration and final assessment cohorts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from mql.data import CUSTOMER, TARGET, save_submission


@dataclass
class Cohorts:
    fit: np.ndarray
    calibration: np.ndarray
    holdout: np.ndarray
    method: str


def groups_from(train):
    if CUSTOMER not in train:
        return None
    customer = train[CUSTOMER].astype("string").str.strip()
    known = customer.notna() & customer.ne("").fillna(False)
    if not known.any():
        return None
    unknown = pd.Series([f"missing:{row}" for row in range(len(train))], index=train.index)
    return ("customer:" + customer).where(known, unknown).to_numpy(dtype=str)


def stratified_folds(y, groups=None, n_splits=5, seed=42):
    x = np.zeros(len(y))
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yield from splitter.split(x, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yield from splitter.split(x, y, groups)


def split_cohorts(train, seed=42):
    y = train[TARGET].to_numpy()
    groups = groups_from(train)
    development, holdout = next(stratified_folds(y, groups, n_splits=5, seed=seed))
    development_groups = groups[development] if groups is not None else None
    fit_relative, calibration_relative = next(
        stratified_folds(y[development], development_groups, n_splits=4, seed=seed)
    )
    fit = development[fit_relative]
    calibration = development[calibration_relative]
    if any(np.unique(y[rows]).size != 2 for rows in (fit, calibration, holdout)):
        raise ValueError("Both classes are required in fit, calibration and holdout cohorts.")
    method = "StratifiedGroupKFold" if groups is not None else "StratifiedKFold"
    return Cohorts(fit, calibration, holdout, method)


def best_f1_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    score = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    # The largest threshold wins an exact tie.
    best = np.flatnonzero(score == score.max())[-1]
    return float(thresholds[best]), float(score[best])


def score_predictions(y, probability, threshold):
    predicted = probability >= threshold
    _, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y, predicted, zero_division=0),
        "f1_at_0_5": f1_score(y, probability >= 0.5, zero_division=0),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "average_precision": average_precision_score(y, probability),
        "flagged": int(tp + fp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def compare_models(train, cohorts, predictors):
    """Each predictor fits on its first argument and returns positive-class probabilities."""
    fit = train.iloc[cohorts.fit]
    calibration = train.iloc[cohorts.calibration]
    holdout = train.iloc[cohorts.holdout]
    inference = pd.concat([calibration, holdout]).drop(columns=TARGET)
    n_calibration = len(calibration)
    outcomes = []

    for name, predict in predictors.items():
        probabilities = predict(fit.drop(columns=TARGET), fit[TARGET], inference)
        calibration_probability = probabilities[:n_calibration]
        threshold, calibration_f1 = best_f1_threshold(calibration[TARGET], calibration_probability)
        holdout_scores = score_predictions(holdout[TARGET], probabilities[n_calibration:], threshold)
        outcomes.append(
            {
                "model": name,
                "threshold": threshold,
                "calibration_f1": calibration_f1,
                **{f"holdout_{metric}": value for metric, value in holdout_scores.items()},
            }
        )

    return pd.DataFrame(outcomes).sort_values("calibration_f1", ascending=False, kind="stable")


def publish_predictions(train, submission, predictors, results, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "validation.csv", index=False)
    selected = results.iloc[0]
    probabilities = predictors[selected["model"]](
        train.drop(columns=TARGET), train[TARGET], submission.drop(columns=TARGET, errors="ignore")
    )
    return save_submission(submission, probabilities, selected["threshold"], out_dir / "submission.csv")
