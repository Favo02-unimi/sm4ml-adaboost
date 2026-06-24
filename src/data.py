"""Real and synthetic datasets fetch/generation."""

import os
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split


def get_real_data(cache_dir="./data"):
    """Load and preprocess the UCI Adult dataset, caching it locally.

    Parameters:
        cache_dir (str): Directory used to cache the raw CSV file.

    Returns:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target labels in {-1, +1}.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "real_dataset.csv")

    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file)
    else:
        df = fetch_ucirepo(id=2).data.original
        df.to_csv(cache_file, index=False)

    # encode labels
    y = (
        df["income"]
        .astype(str)
        .str.strip()
        .replace({"<=50K": -1, ">50K": 1, "<=50K.": -1, ">50K.": 1})
    )

    X = df.drop(columns=["income", "fnlwgt"], errors="ignore")
    # fill missing values, "?" for categorical, median for numerical
    for col in X.columns:
        if X[col].dtype == object or isinstance(X[col].dtype, pd.StringDtype):
            X[col] = X[col].astype(str).str.strip().fillna("?").replace("", "?")
        else:
            X[col] = X[col].fillna(X[col].median())

    return X, y


def make_linear_dataset(n_samples=1000, noise=0.1, random_state=42):
    """Generate a linearly separable dataset based on a normal distribution with label noise.

    Parameters:
        n_samples (int): Number of data points.
        noise (float): Fraction of labels to flip (label noise).
        random_state (int): Seed for reproducibility.

    Returns:
        X (np.ndarray): Feature matrix of shape ``(n_samples, 2)``.
        y (np.ndarray): Labels in {-1, +1} of shape ``(n_samples,)``.
    """
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, 2))
    w = rng.standard_normal(2)
    w /= np.linalg.norm(w)
    y = np.sign(X @ w).astype(int)
    y[y == 0] = 1

    if noise > 0:
        flip_idx = rng.choice(n_samples, size=int(noise * n_samples), replace=False)
        y[flip_idx] *= -1
    return X, y


def make_xor_dataset(n_samples=1000, noise=0.1, random_state=42):
    """Generate a non-linearly separable dataset based on the XOR pattern with label noise.

    Parameters:
        n_samples (int): Number of data points.
        noise (float): Fraction of labels to flip (label noise).
        random_state (int): Seed for reproducibility.

    Returns:
        X (np.ndarray): Feature matrix of shape ``(n_samples, 2)``.
        y (np.ndarray): Labels in {-1, +1} of shape ``(n_samples,)``.
    """
    rng = np.random.default_rng(random_state)
    X = rng.uniform(-2, 2, (n_samples, 2))
    y = np.sign(X[:, 0] * X[:, 1]).astype(int)
    y[y == 0] = 1

    if noise > 0:
        flip_idx = rng.choice(n_samples, size=int(noise * n_samples), replace=False)
        y[flip_idx] *= -1
    return X, y


def make_circular_dataset(n_samples=1000, noise=0.1, random_state=42):
    """Generate a non-linearly separable dataset based on concentric circles.

    Parameters:
        n_samples (int): Total number of data points (split evenly between rings).
        noise (float): Fraction of labels to flip (label noise).
        random_state (int): Seed for reproducibility.

    Returns:
        X (np.ndarray): Feature matrix of shape ``(n_samples, 2)``.
        y (np.ndarray): Labels in {-1, +1} of shape ``(n_samples,)``.
    """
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

    # spread points (not labels noise)
    X += rng.normal(scale=0.15, size=X.shape)

    if noise > 0:
        flip_idx = rng.choice(n_samples, size=int(noise * n_samples), replace=False)
        y[flip_idx] *= -1
    shuffled_idx = rng.permutation(n_samples)
    return X[shuffled_idx], y[shuffled_idx]


def get_ready_dataset(name, n_samples, noise, random_state):
    """Load or generate a dataset and split it into train, validation, and test sets (60%, 20%, 20%).

    Parameters:
        name (str): Dataset name, one of {"adult", "linear", "circles", "xor"}.
        n_samples (int): Number of samples for synthetic datasets.
        noise (float): Fraction of labels to flip for synthetic datasets.
        random_state (int): Seed for reproducibility (both for generation and split).

    Returns:
        tuple: ``(X_train, y_train, X_val, y_val, X_test, y_test)``.
    """
    assert name in ["adult", "linear", "circles", "xor"], "Dataset not found"

    if name == "adult":
        X, y = get_real_data()
    elif name == "linear":
        X, y = make_linear_dataset(
            n_samples=n_samples, noise=noise, random_state=random_state
        )
    elif name == "circles":
        X, y = make_circular_dataset(
            n_samples=n_samples, noise=noise, random_state=random_state
        )
    elif name == "xor":
        X, y = make_xor_dataset(
            n_samples=n_samples, noise=noise, random_state=random_state
        )

    # 80% train-val, 20% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    # 75% of train-val train (60% total), 25% validation (20% total)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=random_state,
        stratify=y_train_val,
    )

    return (X_train, y_train, X_val, y_val, X_test, y_test)
