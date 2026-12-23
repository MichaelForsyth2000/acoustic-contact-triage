"""Try to replace the current model with each new one, and record every attempt in MLflow.

See the records afterwards:  mlflow ui --backend-store-uri sqlite:///data/mlflow.db
"""
import json
import os
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # keep everything on this computer
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from acoustic_triage.baselines import feature_columns
from acoustic_triage.data import COMBINED, FEATURES
from acoustic_triage.gate import compare, confidence_error, recalls
from acoustic_triage.splits import make_folds, split_groups

table = pd.read_csv(FEATURES, low_memory=False)
classes = sorted(table["label"].unique())
truth = table["label"].map({name: i for i, name in enumerate(classes)}).to_numpy()
sonar = table[feature_columns(table)].to_numpy()
folds = make_folds(table, "new vessel")
ships = split_groups(table, "new vessel").to_numpy()


def sonar_model(share):
    """The sonar features alone, trained on a share of the ships."""
    belief = np.zeros((len(table), len(classes)))
    for train, test in folds:
        names = np.unique(ships[train])
        kept = np.random.default_rng(0).choice(names, max(1, int(share * len(names))), replace=False)
        train = train[np.isin(ships[train], kept)]
        model = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2_000)).fit(sonar[train], truth[train])
        belief[test] = model.predict_proba(sonar[test])
    return belief


def saved(path):
    rows = pd.read_csv(path)
    assert (rows["path"] == table["path"]).all(), f"{path} is out of date"
    return rows[classes].to_numpy()


attempts = {
    "sonar features": sonar_model(1.0),
    "small CNN": saved("data/processed/cnn_probabilities.csv"),
    "all three combined": saved(COMBINED),
    "all three, confidence adjusted": saved("data/processed/shortlists.csv"),  # step 6's fix
    "sonar features, a tenth of the ships": sonar_model(0.1),  # a bad update, to see it blocked
}
mlflow.set_tracking_uri("sqlite:///data/mlflow.db")
mlflow.set_experiment("acoustic-triage")
current, rows = None, []
for name, belief in attempts.items():
    rules = compare(belief, attempts[current], truth, ships, classes) if current else {}
    accepted = all(passed for passed, _ in rules.values())
    card = {"accuracy": (belief.argmax(1) == truth).mean(), "confidence_error": confidence_error(belief, truth),
            **{f"recall_{kind}": r for kind, r in zip(classes, recalls(belief, truth))}}
    with mlflow.start_run(run_name=name):
        mlflow.log_metrics({k: float(v) for k, v in card.items()})
        mlflow.set_tags({"compared with": current or "nothing", "accepted": str(accepted),
                         **{rule: why for rule, (_, why) in rules.items()}})
    print(f"\n{name}: {card['accuracy']:.1%} right. Compared with: {current or 'nothing, it is the first'}")
    for rule, (passed, why) in rules.items():
        print(f"  {'pass' if passed else 'FAIL'}  {rule} ({why})")
    print("  ACCEPTED, it is now the current model" if accepted else f"  BLOCKED, {current} stays")
    rows.append({"model": name, "compared with": current, "accepted": accepted, **card})
    if accepted:
        current, best = name, card

pd.DataFrame(rows).round(4).to_csv("results/gate.csv", index=False)
Path("results/current_model.json").write_text(json.dumps({"model": current, **{k: round(float(v), 4) for k, v in best.items()}}, indent=1) + "\n")
print(f"\nCurrent model: {current}. Saved results/gate.csv and results/current_model.json")
