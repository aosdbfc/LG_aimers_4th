"""Train-fitted encoding shared by the PyTorch and TabNet notebooks."""

import numpy as np

from mql.features import feature_columns, transform_tree


def encode_arrays(train, inference, category_limit=127):
    numeric, categorical = feature_columns(train)
    train = transform_tree(train, numeric, categorical)
    inference = transform_tree(inference, numeric, categorical)

    median = train[numeric].median().fillna(0.0)
    scale = train[numeric].std().replace(0, 1.0).fillna(1.0)
    train_numeric = ((train[numeric].fillna(median) - median) / scale).to_numpy(dtype=np.float32)
    inference_numeric = (
        (inference[numeric].fillna(median) - median) / scale
    ).to_numpy(dtype=np.float32)
    train_category = np.empty((len(train), len(categorical)), dtype=np.int64)
    inference_category = np.empty((len(inference), len(categorical)), dtype=np.int64)
    cardinalities = []

    for position, name in enumerate(categorical):
        frequent = train[name].value_counts().head(category_limit).index
        vocabulary = {value: index for index, value in enumerate(frequent, start=1)}
        train_category[:, position] = train[name].map(vocabulary).fillna(0).to_numpy(dtype=np.int64)
        inference_category[:, position] = (
            inference[name].map(vocabulary).fillna(0).to_numpy(dtype=np.int64)
        )
        cardinalities.append(len(vocabulary) + 1)

    return (train_numeric, train_category), (inference_numeric, inference_category), cardinalities
