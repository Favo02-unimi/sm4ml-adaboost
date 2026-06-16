"""Data loading, preprocessing, and synthetic dataset generation."""

import os
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo


def get_real_data(n_samples=None, random_state=42, cache_dir="./data"):
    """Load, preprocess, and optionally subsample the UCI Adult dataset.

    Returns:
        X: pd.DataFrame of features.
        y: pd.Series of labels in {-1, +1}.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "real_dataset.csv")

    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file)
    else:
        df = fetch_ucirepo(id=2).data.original
        df.to_csv(cache_file, index=False)

    # Preprocess data
    y = (
        df["income"]
        .astype(str)
        .str.strip()
        .replace({"<=50K": -1, ">50K": 1, "<=50K.": -1, ">50K.": 1})
    )
    X = df.drop(columns=["income", "fnlwgt"], errors="ignore")
    for col in X.columns:
        if X[col].dtype == object or isinstance(X[col].dtype, pd.StringDtype):
            X[col] = X[col].astype(str).str.strip().fillna("?").replace("", "?")
        elif X[col].isna().any():
            X[col] = X[col].fillna(X[col].median())

    # Stratified subsampling
    if n_samples is not None and n_samples < len(X):
        idx = (
            y.groupby(y, group_keys=False)
            .apply(
                lambda g: g.sample(
                    n=max(1, round(n_samples * len(g) / len(y))),
                    random_state=random_state,
                )
            )
            .index
        )
        rng = np.random.default_rng(random_state)
        shuffled_idx = rng.permutation(idx)[:n_samples]
        X = X.iloc[shuffled_idx].reset_index(drop=True)
        y = y.iloc[shuffled_idx].reset_index(drop=True)

    return X, y


def make_linear_dataset(n_samples=1000, n_features=2, noise=0.1, random_state=42):
    """Generate a linearly separable dataset with standard normal features and noise."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, n_features))
    w = rng.standard_normal(n_features)
    w /= np.linalg.norm(w)
    y = np.sign(X @ w).astype(int)
    y[y == 0] = 1

    if noise > 0:
        flip_idx = rng.choice(n_samples, size=int(noise * n_samples), replace=False)
        y[flip_idx] *= -1
    return X, y


def make_xor_dataset(n_samples=1000, noise=0.1, random_state=42):
    """Generate a 2D XOR dataset in [-2, 2]^2 with label noise."""
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2, 2, (n_samples, 2))
    y = np.sign(X[:, 0] * X[:, 1]).astype(int)
    y[y == 0] = 1

    if noise > 0:
        flip_idx = rng.choice(n_samples, size=int(noise * n_samples), replace=False)
        y[flip_idx] *= -1
    return X, y


def make_circular_dataset(n_samples=1000, noise=0.1, random_state=42):
    """Generate a 2D concentric circles dataset with noise."""
    rng = np.random.default_rng(random_state)
    n_out = n_samples // 2
    n_in = n_samples - n_out

    theta_out = rng.uniform(0, 2 * np.pi, n_out)
    theta_in = rng.uniform(0, 2 * np.pi, n_in)

    X = np.vstack(
        [
            np.concatenate([np.cos(theta_out), np.cos(theta_in) * 0.5]),
            np.concatenate([np.sin(theta_out), np.sin(theta_in) * 0.5]),
        ]
    ).T
    y = np.concatenate([np.ones(n_out, dtype=int) * -1, np.ones(n_in, dtype=int)])

    if noise > 0:
        X += rng.normal(scale=noise, size=X.shape)
    shuffled_idx = rng.permutation(n_samples)
    return X[shuffled_idx], y[shuffled_idx]
