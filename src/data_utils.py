"""Sentence pairs, model downloads, saved runs and GPU helpers that the notebooks share.

Importing this module sets the folders for all downloads, so import it before `datasets`,
`gensim` or `transformers`.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import joblib

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = DATA_DIR / "results"
LABELS = ["entailment", "neutral", "contradiction"]  # In the order of the label numbers
PARTS = {  # Names in tables
    "train": "SNLI train",
    "validation": "SNLI validation",
    "snli": "SNLI test",
    "multinli_matched": "MultiNLI matched",
    "multinli_mismatched": "MultiNLI mismatched",
    "anli_r1": "ANLI round 1",
    "anli_r2": "ANLI round 2",
    "anli_r3": "ANLI round 3",
}

# Keep all downloads inside the project folder
os.environ.setdefault("HF_HOME", str(DATA_DIR / "hf_cache"))
os.environ.setdefault("GENSIM_DATA_DIR", str(DATA_DIR / "models"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_pairs():
    """Return the labelled pairs of SNLI, MultiNLI and ANLI.

    The first call downloads them and saves a copy in `data/pairs`. Every pair has a
    `premise`, a `hypothesis` and a `label`, which is its number in `LABELS`. SNLI pairs
    without a label are left out, because their annotators did not agree on one.

    Returns:
        A `DatasetDict`. All models learn from `train` and all choices are made on
        `validation`, which both come from SNLI. The other parts are test sets. The test
        labels of MultiNLI are not public, so its two validation sets are used instead.
    """
    from datasets import DatasetDict, load_dataset  # Reads HF_HOME when it is imported

    path = DATA_DIR / "pairs"
    if not path.exists():
        snli = load_dataset("stanfordnlp/snli")
        anli = load_dataset("facebook/anli")
        names = ["validation_matched", "validation_mismatched"]
        multinli = load_dataset(
            "nyu-mll/multi_nli",
            data_files={name: f"data/{name}-*.parquet" for name in names},
        )
        parts = DatasetDict(
            train=snli["train"],
            validation=snli["validation"],
            snli=snli["test"],
            multinli_matched=multinli["validation_matched"],
            multinli_mismatched=multinli["validation_mismatched"],
            anli_r1=anli["test_r1"],
            anli_r2=anli["test_r2"],
            anli_r3=anli["test_r3"],
        )
        parts = parts.select_columns(["premise", "hypothesis", "label"])
        parts = parts.filter(lambda label: label != -1, input_columns="label")
        partial = path.with_suffix(".partial")
        parts.save_to_disk(partial)
        partial.rename(path)  # Only a complete copy gets the final name
    return DatasetDict.load_from_disk(path)


def load_word_vectors(name: str):
    """Load pretrained word vectors with gensim.

    The first call downloads them and saves a copy in the format of gensim, because reading
    the original text files takes minutes.

    Args:
        name: Name in the gensim downloader, such as "glove-wiki-gigaword-300".

    Returns:
        The vectors as gensim `KeyedVectors`.
    """
    from gensim import downloader  # Reads GENSIM_DATA_DIR when it is imported
    from gensim.models import KeyedVectors

    path = DATA_DIR / "models" / f"{name}.kv"
    if not path.exists():
        downloader.load(name).save(str(path))
    return KeyedVectors.load(str(path), mmap="r")


def ensure_local_model(model_id: str) -> str:
    """Download a model to `data/models` if needed, and return its local path.

    Only missing files are downloaded, and only those that PyTorch needs. Without an
    internet connection, the existing local copy is used.

    Args:
        model_id: Hugging Face repository ID.

    Returns:
        The local model path, ready for `from_pretrained`.
    """
    from huggingface_hub import snapshot_download  # Reads HF_HOME when it is imported

    files = ["*.json", "*.txt", "*.model", "*.safetensors"]
    if model_id == "microsoft/deberta-v3-large":
        files.append("pytorch_model.bin")  # Published without a safetensors file
    return snapshot_download(
        model_id,
        local_dir=DATA_DIR / "models" / model_id.split("/")[-1],
        allow_patterns=files,
    )


def supports_bf16() -> bool:
    """Return True if the GPU supports BF16 in hardware.

    Older GPUs can only emulate BF16, which is slow, so they do not count.
    """
    import torch

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    )


def clear_gpu_cache() -> None:
    """Free unused GPU memory. Delete the model first (`del model`)."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def run_path(model: str, head: str) -> Path:
    """Return the folder of one run, such as `data/runs/GloVe_ESIM`.

    It holds the trained model, its training time and its predictions.
    """
    return DATA_DIR / "runs" / f"{model}_{head}".replace(" ", "-")


def save_predictions(trainer, dataset, folder: Path) -> None:
    """Predict on the validation and test sets, and save the scores of all labels.

    `eval_utils.save_scores` turns them into accuracies later.

    Args:
        trainer: A `Trainer` with the trained model.
        dataset: All pairs in the form that the `Trainer` was given.
        folder: Folder of the run.
    """
    # Grouping by length would also change the order of the predictions
    trainer.args.train_sampling_strategy = "random"
    predictions = {
        part: trainer.predict(pairs).predictions
        for part, pairs in dataset.items()
        if part != "train"
    }
    joblib.dump(predictions, folder / "predictions.joblib")
