"""Train the logistic T-learner selected in the RetailHero ML checkpoint."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from app.inference import fit_model
from app.schemas import REFERENCE_DATE
from ml_checkpoint import SEED, feature_sets, purchase_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/retailhero.joblib"))
    args = parser.parse_args()

    labels = pd.read_csv(args.data / "uplift_train.csv", dtype={"client_id": str}).set_index("client_id")
    clients = pd.read_csv(args.data / "clients.csv", dtype={"client_id": str}).set_index("client_id")
    treatment = labels["treatment_flg"].to_numpy(dtype=np.int8)
    target = labels["target"].to_numpy(dtype=np.int8)
    development, _ = train_test_split(
        np.arange(len(labels)), test_size=0.20, random_state=SEED, stratify=2 * treatment + target
    )
    client_ids = labels.index[development]
    print(f"Aggregating purchase history for {len(client_ids)} training clients", flush=True)
    purchases = purchase_features(args.data / "purchases.csv", client_ids.tolist())
    features = feature_sets(clients.loc[client_ids], purchases, pd.Timestamp(REFERENCE_DATE))["profile_rfm"]
    with threadpool_limits(limits=1):
        model = fit_model(features, treatment[development], target[development])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.chmod(0o644)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
