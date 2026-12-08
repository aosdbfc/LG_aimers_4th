"""Row-level feature blocks and training-only feature schemas."""

import numpy as np
import pandas as pd

from mql.data import CUSTOMER, TARGET

BLOCKS = ("country", "intent", "counts", "context")
INTENT_COLS = ("expected_timeline", "inquiry_type", "product_category", "bant_submit")
COUNT_COLS = ("historical_existing_cnt", "lead_desc_length")
PRIOR_RATE_COLS = ("com_reg_ver_win_rate", "ver_win_rate_x", "ver_win_ratio_per_bu")
CONTEXT_CROSSES = (("business_unit", "product_category"), ("business_area", "customer_type"))
# Exclude identifiers, raw contact text, and rates with unverified collection timestamps.
EXCLUDED = (TARGET, CUSTOMER, "id", "lead_owner", "lead_description", *PRIOR_RATE_COLS)
MISSING_CATEGORY = "__missing__"


def clean_text(series):
    value = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    return value.mask(value.isin(["", "nan", "none", "null", "<na>"]))


def numeric_values(series):
    return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def country_tail(series):
    text = clean_text(series).str.rstrip("/")
    return clean_text(text.str.rsplit("/", n=1).str[-1])


def make_features(frame, blocks=BLOCKS):
    features = frame.drop(columns=list(EXCLUDED), errors="ignore").copy()

    if "country" in blocks and "customer_country" in features:
        features["fe_country_token"] = country_tail(features["customer_country"])

    if "intent" in blocks:
        intent = [name for name in INTENT_COLS if name in features]
        if intent:
            present = pd.DataFrame(
                {name: clean_text(features[name]).notna() for name in intent},
                index=features.index,
            )
            features["fe_intent_fields_present"] = present.sum(axis=1)
            for name in present:
                features[f"fe_{name}_present"] = present[name].astype("int8")

    if "counts" in blocks:
        for name in COUNT_COLS:
            if name in features:
                observed = numeric_values(features[name])
                count = observed.where(observed.ge(0))
                features[f"fe_{name}_log1p"] = np.log1p(count)
                features[f"fe_{name}_missing"] = observed.isna().astype("int8")

    if "context" in blocks:
        for left, right in CONTEXT_CROSSES:
            if left in features and right in features:
                first = clean_text(features[left]).fillna(MISSING_CATEGORY)
                second = clean_text(features[right]).fillna(MISSING_CATEGORY)
                features[f"fe_{left}_by_{right}"] = first.str.cat(second, sep=" | ")

    return features


def feature_columns(train):
    numeric = train.select_dtypes(include="number").columns.tolist()
    categorical = [name for name in train if name not in numeric]
    return numeric, categorical


def transform_tree(frame, numeric, categorical):
    columns = numeric + categorical
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"MQL model input is missing feature columns: {', '.join(missing)}")
    # A schema learned from train also handles numeric features read from CSV as text.
    values = {name: numeric_values(frame[name]) for name in numeric}
    values.update(
        {
            name: clean_text(frame[name]).fillna(MISSING_CATEGORY).astype(str)
            for name in categorical
        }
    )
    return pd.DataFrame(values, index=frame.index)
