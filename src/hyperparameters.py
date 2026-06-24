import time
import numpy as np
import matplotlib.pyplot as plt

from src.adaboost import AdaBoost
from src.decision_tree import DecisionTree
from src.logistic_regression import LogisticRegression


def hyper_ada(name, X_train, y_train, X_val, y_val, T_max, verbose=False):
    print("=== Training AdaBoost...")
    t0 = time.time()
    ada = AdaBoost(n_estimators=T_max, verbose=verbose)
    ada.fit(X_train, y_train)

    print(f"Trained {len(ada.stumps)} weak learners in {time.time() - t0:.2f}s")

    ada_train_errors = []
    ada_val_errors = []
    rounds_range = list(range(1, T_max + 1))

    for t in rounds_range:
        train_preds = ada.predict(X_train, n_estimators=t)
        val_preds = ada.predict(X_val, n_estimators=t)

        train_err = np.mean(train_preds != np.asarray(y_train))
        val_err = np.mean(val_preds != np.asarray(y_val))

        ada_train_errors.append(train_err)
        ada_val_errors.append(val_err)

        print(f"Rounds: {t} - Train Error: {train_err:.4f} - Val Error: {val_err:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds_range, ada_train_errors, label="Train Error")
    ax.plot(rounds_range, ada_val_errors, label="Val Error")
    ax.set_title(f"AdaBoost: Error vs Boosting Round ({name} dataset)")
    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("Classification Error")
    ax.set_xticks(range(0, T_max + 1, 10 if T_max > 100 else 5))
    ax.legend(frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def hyper_dt(name, X_train, y_train, X_val, y_val, max_depths, verbose=False):
    print("=== Training Decision Tree...")
    dt_train_errors = []
    dt_val_errors = []
    dt_models = {}

    for depth in max_depths:
        t0 = time.time()
        dt = DecisionTree(max_depth=depth, verbose=verbose)
        dt.fit(X_train, y_train)

        print(f"Trained depth {depth:2d} in {time.time() - t0:.2f}s")

        train_preds = dt.predict(X_train)
        val_preds = dt.predict(X_val)

        train_err = np.mean(train_preds != np.asarray(y_train))
        val_err = np.mean(val_preds != np.asarray(y_val))

        dt_train_errors.append(train_err)
        dt_val_errors.append(val_err)
        dt_models[depth] = dt

        print(f"Train Error: {train_err:.4f} - Val Error: {val_err:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(max_depths, dt_train_errors, marker="o", label="Train Error")
    ax.plot(max_depths, dt_val_errors, marker="s", label="Val Error")
    ax.set_title(f"Decision Tree: Error vs Max Depth ({name} dataset)")
    ax.set_xlabel("Max Depth")
    ax.set_ylabel("Classification Error")
    ax.set_xticks(max_depths)
    ax.legend(frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def hyper_lr(
    name,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs,
    learning_rate,
    verbose=False,
    random_state=42,
):
    print("=== Training Logistic Regression...")
    lr_train_errors = []
    lr_val_errors = []

    for ep in epochs:
        t0 = time.time()
        lr = LogisticRegression(
            learning_rate=learning_rate,
            epochs=ep,
            random_state=random_state,
            verbose=verbose,
        )
        lr.fit(X_train, y_train)

        print(f"Trained {ep:2d} epoch in {time.time() - t0:.2f}s")

        train_preds = lr.predict(X_train)
        val_preds = lr.predict(X_val)

        train_err = np.mean(train_preds != np.asarray(y_train))
        val_err = np.mean(val_preds != np.asarray(y_val))

        lr_train_errors.append(train_err)
        lr_val_errors.append(val_err)

        print(f"Train Error: {train_err:.4f} - Val Error: {val_err:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, lr_train_errors, marker="o", label="Train Error")
    ax.plot(epochs, lr_val_errors, marker="s", label="Val Error")
    ax.set_title(f"Logistic Regression: Error vs Epochs ({name} dataset)")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Classification Error")
    ax.set_xticks(epochs)
    ax.legend(frameon=True)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
