"""Accuracy of the predictions during training and for all saved runs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from itertools import product

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

from src import data_utils


def accuracy(output) -> dict[str, float]:
    """Return the accuracy in percent, in the form that the `Trainer` expects."""
    labels = output.predictions.argmax(axis=1)
    return {"accuracy": 100 * accuracy_score(output.label_ids, labels)}


def save_scores(
    notebook: str, models: Iterable[str], heads: Iterable[str]
) -> pd.DataFrame:
    """Score all saved runs of a notebook, and write them to `data/results/<notebook>.csv`.

    Args:
        notebook: Name of the notebook, which also becomes the name of the CSV file.
        models: Names of the models in the notebook.
        heads: Names of the parts that are trained on top of them.

    Returns:
        Accuracy in percent on the validation set and all test sets.
    """
    pairs = data_utils.load_pairs()
    rows = []
    for model, head in product(models, heads):
        folder = data_utils.run_path(model, head)
        if not (folder / "predictions.joblib").exists():
            continue
        training = json.loads((folder / "train_results.json").read_text())
        row = {"model": model, "head": head, "seconds": training["train_runtime"]}
        for part, scores in joblib.load(folder / "predictions.joblib").items():
            labels = scores.argmax(axis=1)
            row[part] = 100 * accuracy_score(pairs[part]["label"], labels)
        rows.append(row)

    scores = pd.DataFrame(rows)
    data_utils.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = data_utils.RESULTS_DIR / f"{notebook}.csv"
    scores.to_csv(path, index=False, float_format="%.4f")
    scores = scores.set_index(["model", "head"]).drop(columns="seconds")
    return scores.rename(columns=data_utils.PARTS).round(1)
