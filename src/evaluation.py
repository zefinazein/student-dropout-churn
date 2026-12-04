# ini evaluation protocol, tiap model harus make src/evaluation.py, biar fair comparison.

from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, fbeta_score, make_scorer, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from src import config as conf

# 1. Label and columns
LABEL_SOURCE = "final_result"        # original 4-class column
TARGET = "is_withdrawn"              # 1 = Withdrawn, 0 = Pass / Fail / Distinction
POSITIVE_CLASS = "Withdrawn"
GROUP_COL = "id_student"             # same student never in both train and test
KEY = ["code_module", "code_presentation", "id_student"]

# Never used as features: identifiers, the label, and known leakage columns
# (team decision pending: code_module / code_presentation could be used as features)
NON_FEATURE_COLS = KEY + [LABEL_SOURCE, TARGET, "date_unregistration"]

FINAL_TABLE = conf.PROCESSED_DATA / "final_table.csv"
RESULTS_FILE = conf.REPORTS / "model_results.csv"

# 2. Metrics
PRIMARY_METRIC = "pr_auc"

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": "f1",
    "f2": make_scorer(fbeta_score, beta=2),
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
}

# Pass this to GridSearchCV / RandomizedSearchCV as `scoring=`
PRIMARY_SCORING = SCORING[PRIMARY_METRIC]


def _check_config():
    if conf.TEST_SIZE is None or conf.N_FOLD is None:
        raise ValueError("Set TEST_SIZE and N_FOLD in src/config.py before using the protocol.")


# 3. Data
def make_target(df):
    """Add the binary target column from final_result."""
    df = df.copy()
    df[TARGET] = (df[LABEL_SOURCE] == POSITIVE_CLASS).astype(int)
    return df


def load_final_table(path=FINAL_TABLE):
    """Load Member C's merged table and add the binary target."""
    df = pd.read_csv(path)
    assert not df.duplicated(KEY).any(), "Final table has duplicate enrolments."
    return make_target(df)


def split_train_test(df):
    """Stratified, student-grouped hold-out split. Identical for every member.

    StratifiedGroupKFold with n_splits = 1 / TEST_SIZE; the first fold is the test set.
    With TEST_SIZE = 0.2 this gives ~80% train / ~20% test.
    """
    _check_config()
    n_splits = round(1 / conf.TEST_SIZE)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=conf.SEED)
    train_idx, test_idx = next(splitter.split(df, df[TARGET], groups=df[GROUP_COL]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df[GROUP_COL]) & set(test_df[GROUP_COL])
    assert not overlap, f"{len(overlap)} students appear in both train and test."
    return train_df, test_df


def get_X_y_groups(df):
    """Split a dataframe into features, target, and student groups."""
    X = df.drop(columns=[c for c in NON_FEATURE_COLS if c in df.columns])
    return X, df[TARGET], df[GROUP_COL]


def get_cv():
    """CV splitter for tuning and cross-validation (training data only)."""
    _check_config()
    return StratifiedGroupKFold(n_splits=conf.N_FOLD, shuffle=True, random_state=conf.SEED)


def describe_split(train_df, test_df):
    """Quick summary to paste into the notebook."""
    return pd.DataFrame({
        "rows": [len(train_df), len(test_df)],
        "students": [train_df[GROUP_COL].nunique(), test_df[GROUP_COL].nunique()],
        "withdrawn_%": [train_df[TARGET].mean() * 100, test_df[TARGET].mean() * 100],
    }, index=["train", "test"]).round(2)


# 4. Evaluation
def cross_validate_model(model_name, estimator, train_df, member, notes=""):
    """k-fold (conf.N_FOLD) grouped CV on the training data. Returns one results row (mean ± std)."""
    X, y, groups = get_X_y_groups(train_df)
    cv_res = cross_validate(estimator, X, y, groups=groups, cv=get_cv(),
                            scoring=SCORING, n_jobs=-1)
    row = {"model": model_name, "member": member, "stage": "cv"}
    for m in SCORING:
        scores = cv_res[f"test_{m}"]
        row[m] = round(float(np.mean(scores)), 4)
        row[f"{m}_std"] = round(float(np.std(scores)), 4)
    row["fit_time_s"] = round(float(np.mean(cv_res["fit_time"])), 2)
    row["notes"] = notes
    row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return row


def _positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_on_test(model_name, estimator, train_df, test_df, member,
                     threshold=0.5, notes=""):
    """Refit on the full training set, then score the test set.

    Run ONCE per model, after all tuning is finished. Returns (results_row, fitted_model).
    The threshold only applies to models with predict_proba; others use predict().
    """
    X_train, y_train, _ = get_X_y_groups(train_df)
    X_test, y_test, _ = get_X_y_groups(test_df)

    model = clone(estimator).fit(X_train, y_train)
    scores = _positive_scores(model, X_test)
    y_pred = (scores >= threshold).astype(int) if hasattr(model, "predict_proba") else model.predict(X_test)

    row = {
        "model": model_name, "member": member, "stage": "test",
        "pr_auc": average_precision_score(y_test, scores),
        "roc_auc": roc_auc_score(y_test, scores),
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred),
        "f2": fbeta_score(y_test, y_pred, beta=2),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
    }
    row = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
    row["threshold"] = threshold
    row["notes"] = notes
    row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return row, model


def save_results(row, path=RESULTS_FILE):
    """Save one row to the shared results table.

    CV rows are replaced when a notebook is re-run (no duplicates).
    Test rows can only be saved once, because the test set is used only once.
    """
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        same = ((old["model"] == row["model"]) & (old["member"] == row["member"])
                & (old["stage"] == row["stage"]))
        if row["stage"] == "test" and same.any():
            raise ValueError(f"Test result for {row['model']} already exists — the test set is used only once.")
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new