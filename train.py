"""Train the medal predictor with full W&B tracking.

    python train.py --sweep 20     # hyperparameter sweep, then train the best model
    python train.py                # train with default hyperparameters
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import wandb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from common import CATEGORICAL, DATA_DIR, FEATURES, NUMERIC, build_features, load_data, reference_stats

PROJECT = "paris2024-medal-predictor"
MODEL_PATH = Path(__file__).parent / "model.joblib"
SEED = 42
DEFAULTS = {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 31,
            "min_samples_leaf": 30, "l2_regularization": 1.0}


def split(X, y, groups):
    """Group-aware stratified 70/15/15 split (approximately)."""
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    rest, test = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr, va = next(inner.split(X.iloc[rest], y.iloc[rest], groups.iloc[rest]))
    return rest[tr], rest[va], test


def gbm(params):
    pre = ColumnTransformer(
        [("num", "passthrough", NUMERIC),  # HistGradientBoosting handles NaN natively
         ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)])
    mask = [False] * len(NUMERIC) + [True] * len(CATEGORICAL)
    return Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
        categorical_features=mask, early_stopping=False, random_state=SEED, **params))])


def baseline(estimator):
    pre = ColumnTransformer(
        [("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                           ("sc", StandardScaler())]), NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("pre", pre), ("clf", estimator)])


def metrics(y, p, prefix, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {f"{prefix}/roc_auc": roc_auc_score(y, p), f"{prefix}/pr_auc": average_precision_score(y, p),
            f"{prefix}/log_loss": log_loss(y, p, labels=[0, 1]), f"{prefix}/brier": brier_score_loss(y, p),
            f"{prefix}/accuracy": accuracy_score(y, pred), f"{prefix}/f1": f1_score(y, pred, zero_division=0)}


def log_curves(model, X_tr, y_tr, X_va, y_va):
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    stages = zip(clf.staged_predict_proba(pre.transform(X_tr)), clf.staged_predict_proba(pre.transform(X_va)))
    for i, (p_tr, p_va) in enumerate(stages, 1):
        wandb.log({"iteration": i, "curve/train_loss": log_loss(y_tr, p_tr[:, 1], labels=[0, 1]),
                   "curve/val_loss": log_loss(y_va, p_va[:, 1], labels=[0, 1])})


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--sweep", type=int, default=0, help="number of sweep trials")
    args = args.parse_args()

    data = load_data()
    X, y, groups = build_features(data)
    tr, va, te = split(X, y, groups)
    X_tr, y_tr, X_va, y_va = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
    print(f"{len(X)} athletes, medal rate {y.mean():.1%}")
    print("missing share:", X[NUMERIC].isna().mean().round(2).to_dict())

    # 1. Version the dataset
    with wandb.init(project=PROJECT, job_type="dataset", name="dataset") as run:
        art = wandb.Artifact("paris2024-data", type="dataset",
                             metadata={"athletes": len(X), "medal_rate": float(y.mean())})
        art.add_dir(str(DATA_DIR))
        run.log_artifact(art)

    # 2. Baselines
    for name, est in [("logistic_regression", LogisticRegression(max_iter=2000)),
                      ("random_forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                               random_state=SEED, n_jobs=-1))]:
        with wandb.init(project=PROJECT, job_type="baseline", name=name) as run:
            model = baseline(est).fit(X_tr, y_tr)
            run.log(metrics(y_va, model.predict_proba(X_va)[:, 1], "val"))

    # 3. Sweep (Bayesian search on validation log loss)
    best = {"loss": np.inf, "params": DEFAULTS}
    if args.sweep:
        sweep_id = wandb.sweep({
            "method": "bayes", "metric": {"name": "val/log_loss", "goal": "minimize"},
            "parameters": {
                "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.2},
                "max_iter": {"values": [100, 200, 300, 500]},
                "max_leaf_nodes": {"values": [7, 15, 31, 63]},
                "min_samples_leaf": {"values": [10, 30, 60, 100]},
                "l2_regularization": {"values": [0.0, 0.1, 1.0, 5.0]}}}, project=PROJECT)

        def trial():
            with wandb.init(job_type="sweep") as run:
                params = {k: run.config[k] for k in DEFAULTS}
                model = gbm(params).fit(X_tr, y_tr)
                log_curves(model, X_tr, y_tr, X_va, y_va)
                m = metrics(y_va, model.predict_proba(X_va)[:, 1], "val")
                run.log(m)
                if m["val/log_loss"] < best["loss"]:
                    best.update(loss=m["val/log_loss"], params=params)

        wandb.agent(sweep_id, function=trial, count=args.sweep)

    # 4. Final model: best hyperparameters + probability calibration
    with wandb.init(project=PROJECT, job_type="train", name="final-model", config=best["params"]) as run:
        log_curves(gbm(best["params"]).fit(X_tr, y_tr), X_tr, y_tr, X_va, y_va)
        fit_idx = np.concatenate([tr, va])
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
            X.iloc[fit_idx], y.iloc[fit_idx], groups.iloc[fit_idx]))
        model = CalibratedClassifierCV(gbm(best["params"]), method="sigmoid", cv=folds)
        model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
        p_te = model.predict_proba(X.iloc[te])[:, 1]
        test_metrics = metrics(y.iloc[te], p_te, "test")
        test_metrics["test/base_rate"] = float(y.iloc[te].mean())
        run.log(test_metrics)
        run.summary.update(test_metrics)
        run.log({"test/confusion": wandb.plot.confusion_matrix(
            y_true=y.iloc[te].tolist(), preds=(p_te >= 0.5).astype(int).tolist(),
            class_names=["no medal", "medal"])})

        # Options shown in the app's form
        athletes = data["athletes"]
        countries = {}
        for noc, g in athletes.groupby("country_code"):
            countries[noc] = {"delegation_size": int(len(g)), "continent": g["continent"].iat[0],
                              "sports": {s: int(n) for s, n in g["sport"].value_counts().items()}}
        bundle = {"model": model, "features": FEATURES, "reference": reference_stats(X.iloc[fit_idx]),
                  "countries": countries,
                  "sport_field": {s: int(n) for s, n in athletes["sport"].value_counts().items()},
                  "metrics": {k: float(v) for k, v in test_metrics.items()},
                  "ref_score_mean": float(model.predict_proba(X.iloc[fit_idx])[:, 1].mean())}
        joblib.dump(bundle, MODEL_PATH)

        # 5. Model artifact + registry
        art = wandb.Artifact("medal-predictor", type="model", metadata=bundle["metrics"])
        art.add_file(str(MODEL_PATH))
        logged = run.log_artifact(art, aliases=["latest", "production"])
        try:
            run.link_artifact(logged, "wandb-registry-model/paris2024-medal-predictor")
        except Exception as exc:
            print("Registry link failed (create the Model registry in W&B, then rerun):", exc)
        print(json.dumps(bundle["metrics"], indent=2))


if __name__ == "__main__":
    main()
