"""Read the two MQL tables and write predictions in the submission layout."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "is_converted"
CUSTOMER = "customer_idx"
MQL_COLUMNS = {"business_unit", "customer_country", "product_category", "inquiry_type"}


def _check_mql(frame, path):
    if len(MQL_COLUMNS.intersection(frame.columns)) < 3:
        found = ", ".join(frame.columns[:5])
        expected = ", ".join(sorted(MQL_COLUMNS))
        raise ValueError(
            f"{path.name} has no LG AIMERS 4th MQL feature table. "
            f"Expected columns such as {expected}. Found {found}."
        )
    if frame.empty:
        raise ValueError(f"{path.name} contains no records.")


def load_train(data_dir):
    path = Path(data_dir) / "train.csv"
    train = pd.read_csv(path, dtype={CUSTOMER: "string"}, encoding="utf-8-sig")
    _check_mql(train, path)
    if TARGET not in train:
        raise ValueError(f"{path.name} requires the {TARGET} label.")
    labels = train[TARGET].astype("string").str.strip().str.lower()
    encoded = labels.map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if encoded.isna().any() or encoded.nunique() != 2:
        raise ValueError(f"{TARGET} must contain two valid Boolean classes.")
    return train.assign(**{TARGET: encoded.astype("int8")})


def load_submission(data_dir):
    path = Path(data_dir) / "submission.csv"
    submission = pd.read_csv(path, dtype="string", keep_default_na=False, encoding="utf-8-sig")
    _check_mql(submission, path)
    return submission


def save_submission(template, probabilities, threshold, path):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(template),) or not np.isfinite(probabilities).all():
        raise ValueError("Expected one finite probability per submission row.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template.assign(**{TARGET: probabilities >= threshold}).to_csv(path, index=False)
    return path
