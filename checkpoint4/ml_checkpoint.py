"""Reproduce the RetailHero KNN and logistic-regression checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SEED = 42
RATE = 0.30
FOLDS = 3
GROUPS = (1, 0)
KNN_GRID = tuple((k, weights) for k in (25, 75, 200) for weights in ("uniform", "distance"))
LOGIT_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)


def purchase_features(path, client_ids):
    """Reduce the item-level CSV to receipts, then to client-level RFM."""
    receipts = (
        pl.scan_csv(path, schema_overrides={"client_id": pl.String, "transaction_id": pl.String})
        .select("client_id", "transaction_id", "transaction_datetime", "purchase_sum")
        .filter(pl.col("client_id").is_in(pl.Series(client_ids).implode()))
        .group_by("client_id", "transaction_id")
        .agg(pl.col("transaction_datetime").max(), pl.col("purchase_sum").max())
    )
    summary = (
        receipts.group_by("client_id")
        .agg(
            pl.len().alias("receipt_count"),
            pl.col("purchase_sum").sum().alias("total_spend"),
            pl.col("purchase_sum").mean().alias("mean_receipt"),
            pl.col("transaction_datetime").min().alias("first_purchase"),
            pl.col("transaction_datetime").max().alias("last_purchase"),
        )
        .collect(engine="streaming")
    )
    return pd.DataFrame(summary.to_dict(as_series=False)).set_index("client_id")


def feature_sets(clients, purchases, cutoff):
    issue = pd.to_datetime(clients["first_issue_date"], errors="coerce")
    redeem = pd.to_datetime(clients["first_redeem_date"], errors="coerce")
    issue = issue.where(issue.lt(cutoff))
    redeem = redeem.where(redeem.lt(cutoff))
    age = clients["age"].where(clients["age"].between(10, 90))
    profile = pd.DataFrame({
        "age": age,
        "gender_M": clients["gender"].eq("M"),
        "gender_F": clients["gender"].eq("F"),
        "gender_U": ~clients["gender"].isin(["M", "F"]),
        "days_since_issue": (cutoff - issue).dt.total_seconds() / 86400,
        "has_redeemed": redeem.notna(),
        "days_since_redeem": (cutoff - redeem).dt.total_seconds() / 86400,
        "days_issue_to_redeem": (redeem - issue).dt.total_seconds() / 86400,
    }, index=clients.index)

    purchases = purchases.reindex(clients.index)
    first = pd.to_datetime(purchases["first_purchase"])
    last = pd.to_datetime(purchases["last_purchase"])
    rfm = pd.DataFrame({
        "log_recency": np.log1p((cutoff - last).dt.total_seconds() / 86400),
        "log_history_days": np.log1p((last - first).dt.total_seconds() / 86400),
    }, index=clients.index)
    for column in ("receipt_count", "total_spend", "mean_receipt"):
        values = purchases[column].fillna(0)
        rfm[f"log_{column}"] = np.sign(values) * np.log1p(values.abs())
    return {"profile": profile, "profile_rfm": profile.join(rfm)}


def uplift_at_30(scores, treatment, target, tie_breaker):
    order = np.lexsort((tie_breaker, -scores))
    selected = []
    for arm in GROUPS:
        rows = order[treatment[order] == arm]
        selected.append(target[rows[:int(RATE * len(rows))]])
    treated, control = selected
    effect = treated.mean() - control.mean()
    return effect, treated, control


def preprocess(train, valid):
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    train_matrix = pipeline.fit_transform(train.to_numpy(dtype=np.float64, na_value=np.nan))
    valid_matrix = pipeline.transform(valid.to_numpy(dtype=np.float64, na_value=np.nan))
    return train_matrix, valid_matrix


def knn_uplifts(train, valid, treatment, target, candidates):
    """Share an exact neighbor search across all values of k and both weights."""
    max_k = max(k for k, _ in candidates)
    predictions = {candidate: np.zeros(len(valid)) for candidate in candidates}
    for arm in GROUPS:
        train_arm = treatment == arm
        neighbors = NearestNeighbors(n_neighbors=max_k, algorithm="brute").fit(train[train_arm])
        labels = target[train_arm]
        sign = 1 if arm == 1 else -1
        for start in range(0, len(valid), 4096):
            batch = slice(start, start + 4096)
            distances, indices = neighbors.kneighbors(valid[batch])
            neighbor_targets = labels[indices]
            zero = distances == 0
            weights = np.divide(1, distances, out=np.zeros_like(distances), where=~zero)
            has_zero = zero[:, 0]
            weights[has_zero] = zero[has_zero]
            for k, weighting in candidates:
                outcomes = neighbor_targets[:, :k]
                if weighting == "distance":
                    local_weights = weights[:, :k]
                    probability = (outcomes * local_weights).sum(axis=1) / local_weights.sum(axis=1)
                else:
                    probability = outcomes.mean(axis=1)
                predictions[k, weighting][batch] += sign * probability
    return predictions


def logit_uplifts(train, valid, treatment, target, candidates):
    predictions = {c: np.zeros(len(valid)) for c in candidates}
    for arm in GROUPS:
        train_arm = treatment == arm
        sign = 1 if arm == 1 else -1
        for c in candidates:
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=500)
            model.fit(train[train_arm], target[train_arm])
            predictions[c] += sign * model.predict_proba(valid)[:, 1]
    return predictions


def fit_predict(features, learn, evaluate, treatment, target, knn_grid, logit_grid):
    train, valid = preprocess(features.iloc[learn], features.iloc[evaluate])
    knn = knn_uplifts(train, valid, treatment[learn], target[learn], knn_grid)
    logit = logit_uplifts(train, valid, treatment[learn], target[learn], logit_grid)
    return {**{("KNN", k): v for k, v in knn.items()}, **{("Logit", c): v for c, v in logit.items()}}


def print_holdout(name, predictions, treatment, target, tie_breaker):
    effect, treated, control = uplift_at_30(predictions, treatment, target, tie_breaker)
    p1, p0 = treated.mean(), control.mean()
    error = np.sqrt(p1 * (1 - p1) / len(treated) + p0 * (1 - p0) / len(control))
    low, high = (effect - 1.96 * error) * 100, (effect + 1.96 * error) * 100
    print(f"{name} | {100 * effect:.4f} | {100 * p1:.4f} | {100 * p0:.4f} | "
          f"{treated.sum()}/{len(treated)} | {control.sum()}/{len(control)} | {low:.4f}, {high:.4f}")


def bootstrap_holdout(predictions, treatment, target, tie_breaker, repeats=1000):
    """Resample clients within arms and use each draw for every fixed ranking."""
    rng = np.random.default_rng(SEED + 1)
    effects = np.zeros((repeats, len(predictions) + 1))
    for arm in GROUPS:
        rows = treatment == arm
        outcomes = target[rows]
        n = len(outcomes)
        top_n = int(RATE * n)
        order = np.stack([np.lexsort((tie_breaker[rows], -scores[rows])) for scores in predictions.values()])
        ordered_outcomes = outcomes[order]
        sign = 1 if arm == 1 else -1
        for i in range(repeats):
            multiplicity = np.bincount(rng.integers(n, size=n), minlength=n)
            weights = multiplicity[order]
            # Keep exactly top_n records even when repeated copies cross the cutoff.
            cumulative = np.cumsum(weights, axis=1)
            selected = np.minimum(cumulative, top_n) - np.minimum(cumulative - weights, top_n)
            effects[i, :-1] += sign * (selected * ordered_outcomes).sum(axis=1) / top_n
            effects[i, -1] += sign * (multiplicity @ outcomes) / n
    return dict(zip([*predictions, "expected_random"], effects.T))


def run_experiments(sets, labels):
    treatment = labels["treatment_flg"].to_numpy(dtype=np.int8)
    target = labels["target"].to_numpy(dtype=np.int8)
    strata = 2 * treatment + target
    development, holdout = train_test_split(
        np.arange(len(labels)), test_size=0.20, random_state=SEED, stratify=strata,
    )
    tie_breaker = np.random.default_rng(SEED).permutation(len(labels))
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    print(f"Development: {len(development)}; holdout: {len(holdout)}")
    print("\nHoldout counts by group and target:")
    print(labels.iloc[holdout].groupby(["treatment_flg", "target"]).size(), flush=True)

    scores = {}
    for fold, (train, valid) in enumerate(folds.split(development, strata[development]), 1):
        learn, evaluate = development[train], development[valid]
        for feature_name, features in sets.items():
            predictions = fit_predict(features, learn, evaluate, treatment, target, KNN_GRID, LOGIT_GRID)
            for configuration, prediction in predictions.items():
                score, _, _ = uplift_at_30(prediction, treatment[evaluate], target[evaluate], tie_breaker[evaluate])
                scores.setdefault((feature_name, *configuration), []).append(score)
            print(f"Completed CV fold {fold}/{FOLDS}, {feature_name}", flush=True)

    print("\nCV | model | parameter | mean pp | sample SD pp | fold scores pp")
    for configuration, measurements in scores.items():
        pp = 100 * np.asarray(measurements)
        print(" | ".join(map(str, configuration)), f"| {pp.mean():.4f} | {pp.std(ddof=1):.4f} |",
              ", ".join(f"{score:.4f}" for score in pp))
    winner = max(scores, key=lambda configuration: np.mean(scores[configuration]))
    print(f"\nCV winner: {winner}", flush=True)

    print("\nHoldout | uplift pp | SMS % | control % | SMS buys/n | control buys/n | approx. 95% CI pp")
    t_holdout, y_holdout, tie_holdout = treatment[holdout], target[holdout], tie_breaker[holdout]
    print_holdout("Random rank", np.zeros(len(holdout)), t_holdout, y_holdout, tie_holdout)
    full_effect = y_holdout[t_holdout == 1].mean() - y_holdout[t_holdout == 0].mean()
    print(f"Expected uplift of random targeting = full holdout uplift: {100 * full_effect:.4f} pp")
    holdout_predictions = {}
    for feature_name, features in sets.items():
        best = [max((config for config in scores if config[:2] == (feature_name, family)),
                    key=lambda config: np.mean(scores[config])) for family in ("KNN", "Logit")]
        best_knn, best_logit = (config[2] for config in best)
        predictions = fit_predict(features, development, holdout, treatment, target, [best_knn], [best_logit])
        for configuration in best:
            prediction = predictions[configuration[1:]]
            print_holdout(configuration, prediction, t_holdout, y_holdout, tie_holdout)
            holdout_predictions[configuration] = prediction

    bootstrap = bootstrap_holdout(holdout_predictions, t_holdout, y_holdout, tie_holdout)
    print("\nWinner relative to comparator | paired bootstrap 95% CI pp")
    for comparator, draws in bootstrap.items():
        if comparator != winner:
            low, high = 100 * np.quantile(bootstrap[winner] - draws, [0.025, 0.975])
            print(f"{comparator} | {low:.4f}, {high:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    dtypes = {"client_id": str}
    labels = pd.read_csv(args.data / "uplift_train.csv", dtype=dtypes).set_index("client_id")
    clients = pd.read_csv(args.data / "clients.csv", dtype=dtypes).set_index("client_id")
    if not (labels.index.is_unique and clients.index.is_unique):
        raise ValueError("Expected unique client IDs in uplift_train.csv and clients.csv")
    print("Aggregating purchase history", flush=True)
    purchases = purchase_features(args.data / "purchases.csv", labels.index.tolist())
    cutoff = pd.to_datetime(purchases["last_purchase"]).max().normalize() + pd.Timedelta(days=1)
    print(f"Labelled clients: {len(labels)}; clients with receipts: {len(purchases)}; cutoff: {cutoff.date()}")
    print(labels.groupby(["treatment_flg", "target"]).size(), flush=True)
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=8, user_api="openmp"):
        run_experiments(feature_sets(clients.loc[labels.index], purchases, cutoff), labels)


if __name__ == "__main__":
    main()
