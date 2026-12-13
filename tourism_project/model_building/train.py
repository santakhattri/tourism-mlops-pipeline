# Stage 3 - Model training, experiment tracking (MLflow) and model registration (Hugging Face Hub)
import json
import os
import platform
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from huggingface_hub import HfApi, hf_hub_download
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_NAME = "tourism-package-prediction"
MODEL_NAME = "tourism-package-prediction-model"
EXPERIMENT_NAME = "tourism-package-prediction"
MODEL_FILE = "best_tourism_model_v1.joblib"
METADATA_FILE = "model_metadata.json"
TARGET = "ProdTaken"
RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]          # .../tourism_project (independent of the working directory)
ARTIFACT_DIR = PROJECT_DIR / "model_artifacts"
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc", "pr_auc": "average_precision"}


def configure_mlflow():
    """Use the MLflow server given in MLFLOW_TRACKING_URI if it answers, otherwise a local SQLite database."""
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if uri and uri.startswith("http"):
        try:
            urllib.request.urlopen(uri, timeout=5)
        except Exception:
            print(f"MLflow server {uri} is not reachable - using a local database instead")
            uri = None
    if not uri:
        uri = f"sqlite:///{PROJECT_DIR}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print("MLflow tracking URI:", uri)
    return uri


def load_split(repo_id, token):
    """Read the train / test files written by the data preparation stage."""
    def read(name):
        return pd.read_csv(hf_hub_download(repo_id=repo_id, filename=name, repo_type="dataset", token=token))
    return read("Xtrain.csv"), read("Xtest.csv"), read("ytrain.csv")[TARGET], read("ytest.csv")[TARGET]


def build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    print(f"Numeric columns ({len(numeric)}): {numeric}")
    print(f"Categorical columns ({len(categorical)}): {categorical}")
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ]), numeric, categorical


def candidate_models():
    """Algorithm -> (estimator, hyper-parameter grid). The grid keys address the 'model' step of the pipeline."""
    return {
        "logistic_regression": (
            LogisticRegression(class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE),
            {"model__C": [0.1, 1, 10]}),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [200, 400], "model__max_depth": [10, None], "model__min_samples_leaf": [1, 3]}),
        "gradient_boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5], "model__max_iter": [200, 400]}),
    }


def compute_metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "pr_auc": average_precision_score(y_true, proba)}


def best_threshold(y_true, proba):
    """Threshold that maximises F1 on the given (cross-validated) probabilities."""
    grid = np.round(np.arange(0.20, 0.801, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def model_card(algorithm, params, threshold, test_metrics, n_train, n_test):
    rows = "\n".join(f"| {k} | {v:.3f} |" for k, v in test_metrics.items())
    return (f"---\nlibrary_name: scikit-learn\ntags:\n- tabular-classification\n---\n\n"
            f"# Tourism package purchase prediction\n\nPredicts whether a customer will buy the Wellness Tourism Package.\n\n"
            f"- Algorithm: **{algorithm}**\n- Best settings: `{params}`\n- Decision threshold: **{threshold:.2f}**\n"
            f"- Trained on {n_train} customers, evaluated on {n_test} unseen customers\n\n"
            f"## Test-set performance\n\n| metric | value |\n|---|---|\n{rows}\n\n"
            f"Files: `{MODEL_FILE}` (scikit-learn pipeline, load with joblib) and `{METADATA_FILE}` (threshold, input columns, library versions).\n")


def log_model_to_mlflow(pipeline):
    """Also store the fitted pipeline as an MLflow model. This is only a convenience copy (the joblib file is logged as an
    artifact as well), and the MLflow model format has changed between versions, so a problem here must not stop the pipeline."""
    import inspect
    try:
        log_model = mlflow.sklearn.log_model
        accepted = inspect.signature(log_model).parameters
        kwargs = {"sk_model": pipeline, ("name" if "name" in accepted else "artifact_path"): "model"}
        if "serialization_format" in accepted:
            kwargs["serialization_format"] = "cloudpickle"       # newer MLflow versions default to a stricter format
        log_model(**kwargs)
        print("Model also logged as an MLflow model")
    except Exception as err:
        print(f"WARNING: the MLflow model format could not be written ({type(err).__name__}); the joblib file is stored as an artifact instead.")


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Add it as a Colab secret / GitHub Actions secret and try again.")
    api = HfApi(token=token)
    username = api.whoami()["name"]
    dataset_repo, model_repo = f"{username}/{DATASET_NAME}", f"{username}/{MODEL_NAME}"

    try:
        Xtrain, Xtest, ytrain, ytest = load_split(dataset_repo, token)
    except Exception as err:
        sys.exit(f"Could not load the train/test files from {dataset_repo}: {err}\nRun the data preparation stage first.")
    print(f"Training data: {Xtrain.shape} | test data: {Xtest.shape} | buyers in training data: {ytrain.mean():.1%}")

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(Xtrain)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    configure_mlflow()

    with mlflow.start_run(run_name="model_selection_pipeline"):
        mlflow.set_tags({"stage": "pipeline"})
        mlflow.log_params({"train_rows": len(Xtrain), "test_rows": len(Xtest), "cv_folds": 5,
                           "selection_metric": "cv_f1", "random_state": RANDOM_STATE})

        # ---- 1. tune every algorithm with cross-validation; every combination is one MLflow run ----
        results = {}
        for name, (estimator, grid) in candidate_models().items():
            print(f"\nTuning {name} ({int(np.prod([len(v) for v in grid.values()]))} combinations x 5 folds) ...")
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", estimator)])
            search = GridSearchCV(pipe, grid, scoring=SCORING, refit="f1", cv=cv, n_jobs=-1)
            search.fit(Xtrain, ytrain)
            cvr = search.cv_results_

            for i, params in enumerate(cvr["params"]):
                with mlflow.start_run(run_name=f"{name}_combination_{i + 1}", nested=True):
                    mlflow.set_tags({"stage": "grid_search", "algorithm": name})
                    mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
                    mlflow.log_metrics({f"cv_{m}": float(cvr[f"mean_test_{m}"][i]) for m in SCORING})

            proba_test = search.best_estimator_.predict_proba(Xtest)[:, 1]
            test_metrics = compute_metrics(ytest, proba_test, 0.5)
            with mlflow.start_run(run_name=f"{name}_best", nested=True):
                mlflow.set_tags({"stage": "best_per_algorithm", "algorithm": name})
                mlflow.log_params({k.replace("model__", ""): v for k, v in search.best_params_.items()})
                mlflow.log_metrics({f"cv_{m}": float(cvr[f"mean_test_{m}"][search.best_index_]) for m in SCORING})
                mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_metrics.items()})
            results[name] = {"search": search, "cv_f1": float(search.best_score_)}
            print(f"  best CV F1 = {search.best_score_:.4f} with {search.best_params_}")

        # ---- 2. select the winner by cross-validated F1 (training data only) ----
        best_name = max(results, key=lambda n: results[n]["cv_f1"])
        best_search = results[best_name]["search"]
        best_pipeline = best_search.best_estimator_
        best_params = {k.replace("model__", ""): v for k, v in best_search.best_params_.items()}
        print(f"\nSelected model: {best_name} (CV F1 = {results[best_name]['cv_f1']:.4f})")

        # ---- 3. choose the decision threshold from cross-validated probabilities on the training data ----
        oof = cross_val_predict(clone(best_pipeline), Xtrain, ytrain, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        threshold = best_threshold(ytrain, oof)
        print(f"Decision threshold chosen on training data: {threshold:.2f}")

        # ---- 4. final evaluation on the untouched test set ----
        train_metrics = compute_metrics(ytrain, best_pipeline.predict_proba(Xtrain)[:, 1], threshold)
        proba_test = best_pipeline.predict_proba(Xtest)[:, 1]
        test_metrics = compute_metrics(ytest, proba_test, threshold)
        print("\nMetric      train     test")
        for k in test_metrics:
            print(f"{k:10s} {train_metrics[k]:7.3f} {test_metrics[k]:8.3f}")
        print(f"(test F1 at the default 0.5 threshold: {compute_metrics(ytest, proba_test, 0.5)['f1']:.3f})")

        # ---- 5. save the model + metadata ----
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        model_path, meta_path = ARTIFACT_DIR / MODEL_FILE, ARTIFACT_DIR / METADATA_FILE
        joblib.dump(best_pipeline, model_path)
        metadata = {
            "algorithm": best_name, "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
            "threshold": threshold, "target": TARGET, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "feature_columns": Xtrain.columns.tolist(), "numeric_columns": numeric_cols, "categorical_columns": categorical_cols,
            "categorical_options": {c: Xtrain[c].dropna().astype(str).value_counts().index.tolist() for c in categorical_cols},  # most frequent first
            "numeric_summary": {c: {"min": float(Xtrain[c].min()), "median": float(Xtrain[c].median()), "max": float(Xtrain[c].max())}
                                for c in numeric_cols},
            "cv_f1": results[best_name]["cv_f1"], "test_metrics": {k: float(v) for k, v in test_metrics.items()},
            "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                                 "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        }
        meta_path.write_text(json.dumps(metadata, indent=2, default=str))

        with mlflow.start_run(run_name="final_model", nested=True):
            mlflow.set_tags({"stage": "final_model", "algorithm": best_name})
            mlflow.log_params({**best_params, "threshold": threshold})
            mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_metrics.items()})
            mlflow.log_metrics({f"train_{k}": float(v) for k, v in train_metrics.items()})
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(meta_path))
            log_model_to_mlflow(best_pipeline)

    # ---- 6. register the model on the Hugging Face Hub ----
    api.create_repo(repo_id=model_repo, repo_type="model", private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=str(model_path), path_in_repo=MODEL_FILE, repo_id=model_repo,
                    repo_type="model", commit_message="Upload best tourism model")
    api.upload_file(path_or_fileobj=str(meta_path), path_in_repo=METADATA_FILE, repo_id=model_repo,
                    repo_type="model", commit_message="Upload model metadata")
    card_path = ARTIFACT_DIR / "README.md"
    card_path.write_text(model_card(best_name, best_params, threshold, test_metrics, len(Xtrain), len(Xtest)), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(card_path), path_in_repo="README.md", repo_id=model_repo,
                    repo_type="model", commit_message="Add model card")
    print(f"\nModel registered: https://huggingface.co/{model_repo}")


if __name__ == "__main__":
    main()
