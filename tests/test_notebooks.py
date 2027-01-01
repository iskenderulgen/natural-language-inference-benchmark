"""Run all notebooks from start to end on a few tiny pairs.

The models are tiny and have random weights. These tests therefore check the saved files
and the tables, not the quality of the results.
"""

import re
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from datasets import Dataset, DatasetDict
from gensim.models import KeyedVectors
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    BertConfig,
    BertModel,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3Model,
)

from src import data_utils

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
RUNS = {
    "01_word_vectors": [
        {"MODEL": "GloVe", "MATCHER": "Decomposable Attention"},
        {"MODEL": "GloVe", "MATCHER": "ESIM"},
        {"MODEL": "Word2Vec", "MATCHER": "RE2"},
    ],
    "02_sentence_vectors": [
        {"MODEL": "Sentence-BERT", "MATCHER": "ESIM"},
        {"MODEL": "Qwen3-Embedding", "MATCHER": "RE2"},
    ],
    "03_bert_fine_tuning": [
        {"MODEL": "BERT-base", "HEAD": "Classification head"},
        {"MODEL": "RoBERTa-large", "HEAD": "Span head"},
    ],
}
WORDS = "a man woman dog cat bird runs sleeps sings outside inside near water".split()


def run_notebook(name: str, **settings) -> dict:
    """Run the code cells of a notebook in order, after changing some of its settings.

    Args:
        name: Name of the notebook without the ending.
        settings: New value for a `NAME = ...` line. A name that the notebook does not
            set exactly once fails the test, so renamed settings are noticed.

    Returns:
        All variables of the notebook.
    """
    cells = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4).cells
    code = "\n\n".join(cell.source for cell in cells if cell.cell_type == "code")
    for key, value in settings.items():
        code, count = re.subn(rf"(?m)^{key} = .*", f"{key} = {value!r}", code)
        assert count == 1, f"{name} sets {key} {count} times"
    variables = {}
    exec(compile(code, name, "exec"), variables)
    return variables


def tiny_dataset(seed: int) -> Dataset:
    """Return 20 random pairs of different lengths, then the same pairs in reverse order.

    There is one pair without a label at the start, as in SNLI.
    """
    random = np.random.default_rng(seed)
    pairs = [
        {
            "premise": " ".join(random.choice(WORDS, random.integers(3, 15))),
            "hypothesis": " ".join(random.choice([*WORDS, "zebra"], 1 + i % 5)),
            "label": int(random.integers(3)),
            "genre": "fiction",
        }
        for i in range(20)
    ]
    return Dataset.from_list([pairs[0] | {"label": -1}, *pairs, *reversed(pairs)])


def load_tiny_dataset(name: str, data_files=None) -> DatasetDict:
    """Stand in for `load_dataset`."""
    parts = {
        "stanfordnlp/snli": ["train", "validation", "test"],
        "nyu-mll/multi_nli": ["validation_matched", "validation_mismatched"],
        "facebook/anli": ["test_r1", "test_r2", "test_r3"],
    }[name]
    return DatasetDict({part: tiny_dataset(len(name + part)) for part in parts})


def save_tiny_models(folder: Path) -> KeyedVectors:
    """Save a tiny BERT and a tiny Qwen3 model, and return tiny word vectors."""
    names = ["pad_token", "unk_token", "cls_token", "sep_token", "mask_token"]
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocabulary = {word: i for i, word in enumerate(special + WORDS)}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, **dict(zip(names, special))
    )
    size = {
        "vocab_size": len(vocabulary),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
    }
    torch.manual_seed(0)
    qwen = Qwen3Config(**size, num_key_value_heads=2, head_dim=16)
    for name, model in {
        "bert": BertModel(BertConfig(**size)),
        "qwen": Qwen3Model(qwen),
    }.items():
        model.save_pretrained(folder / name)
        tokenizer.save_pretrained(folder / name)

    vectors = KeyedVectors(vector_size=16)
    vectors.add_vectors(WORDS, np.random.default_rng(0).normal(size=(len(WORDS), 16)))
    return vectors


def flatten_parameters(lstm: torch.nn.LSTM) -> None:
    """Keep all weights of an LSTM in one piece of memory, as PyTorch does on a GPU."""
    weights = lstm._flat_weights
    memory = torch.cat([weight.detach().flatten() for weight in weights])
    for weight, piece in zip(weights, memory.split([w.numel() for w in weights])):
        weight.data = piece.view_as(weight)


@pytest.fixture(scope="module")
def notebooks(tmp_path_factory):
    """Run notebooks 01 to 03 once with every setting in `RUNS`.

    Returns:
        The variables of every notebook after its last run.
    """
    folder = tmp_path_factory.mktemp("project")
    vectors = save_tiny_models(folder)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data_utils, "DATA_DIR", folder / "data")
        patch.setattr(data_utils, "RESULTS_DIR", folder / "data" / "results")
        patch.setattr(
            data_utils,
            "ensure_local_model",
            lambda name: str(folder / ("qwen" if "Qwen" in name else "bert")),
        )
        patch.setattr("datasets.load_dataset", load_tiny_dataset)
        patch.setattr("gensim.downloader.load", lambda name: vectors)
        patch.setattr(torch.nn.LSTM, "flatten_parameters", flatten_parameters)
        (folder / "data" / "models").mkdir(parents=True)
        yield {
            name: run_notebook(name, **settings, EPOCHS=1, BATCH_SIZE=8)
            for name, runs in RUNS.items()
            for settings in runs
        }


def load_runs() -> dict[tuple[str, str], dict]:
    """Read the saved predictions of all runs."""
    names = [tuple(settings.values()) for runs in RUNS.values() for settings in runs]
    return {
        name: joblib.load(data_utils.run_path(*name) / "predictions.joblib")
        for name in names
    }


def test_pairs_without_label_are_left_out(notebooks, monkeypatch):
    """All other pairs keep their order, and a second call needs no internet."""
    monkeypatch.setattr("datasets.load_dataset", None)
    pairs = data_utils.load_pairs()
    assert list(pairs) == list(data_utils.PARTS)
    snli = tiny_dataset(len("stanfordnlp/snli" + "test"))
    assert pairs["snli"].to_list() == [
        {key: pair[key] for key in ("premise", "hypothesis", "label")}
        for pair in snli
        if pair["label"] != -1
    ]


def test_word_vectors_stay_frozen(notebooks):
    """Training does not touch the word vectors. Unknown words and padding are zeros."""
    variables = notebooks["01_word_vectors"]
    vectors = variables["vectors"].numpy()
    assert np.array_equal(vectors[:-2], variables["words"].vectors)
    assert not vectors[-2:].any()

    tokenizer = variables["tokenizer"]
    ids = tokenizer("A dog, zebra!")["input_ids"]
    words = tokenizer.convert_ids_to_tokens(ids)
    assert words == ["a", "dog", "[UNK]", "[UNK]", "[UNK]"]


def test_predictions_keep_the_order_of_the_pairs(notebooks):
    """Every part ends with its first 20 pairs in reverse order, so a mix-up would show."""
    for predictions in load_runs().values():
        assert list(predictions) == list(data_utils.load_pairs())[1:]
        for scores in predictions.values():
            assert scores.shape == (40, 3)
            same_pair = np.abs(scores - scores[::-1]).max()
            assert same_pair < np.ptp(scores, axis=0).max() / 100


def test_saved_models_are_tested_without_training(notebooks, monkeypatch):
    """With `TRAIN = False`, a new session loads the model and gets the same scores."""
    monkeypatch.setattr("transformers.Trainer.train", None)
    before = load_runs()
    for name, runs in RUNS.items():
        for settings in runs:
            run_notebook(name, **settings, TRAIN=False, BATCH_SIZE=8)
    for run, predictions in load_runs().items():
        for part, scores in predictions.items():
            assert np.allclose(scores, before[run][part], atol=1e-5)


def test_own_sentences_get_the_same_scores(notebooks):
    """Notebook 05 loads every trained model, repeats its scores and shows attention."""
    pair = data_utils.load_pairs()["snli"][0]
    for (model, head), predictions in load_runs().items():
        variables = run_notebook(
            "05_prediction",
            MODEL=model,
            HEAD=head,
            PREMISE=pair["premise"],
            HYPOTHESIS=pair["hypothesis"],
        )
        scores = variables["output"]["logits"][0].cpu().numpy()
        assert np.allclose(scores, predictions["snli"][0], atol=1e-5)
        if head != "Span head":
            attention = variables["attention"].cpu().numpy()
            words = len(variables["rows"]), len(variables["columns"])
            assert attention.shape == words
            assert np.allclose(attention.sum(axis=1), 1, atol=1e-5)


def read_table(title: str, number: int = 0) -> pd.DataFrame:
    """Read a table from `README.md` in the results folder as text."""
    report = (data_utils.RESULTS_DIR / "README.md").read_text(encoding="utf-8")
    section = report.split(f"## {title}")[1].split("\n## ")[0]
    lines = re.findall(r"(?:^\|.*\n)+", section, flags=re.MULTILINE)[number]
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in lines.splitlines()
    ]
    return pd.DataFrame(rows[2:], columns=rows[0]).set_index(rows[0][0])


@pytest.mark.parametrize("part", ["validation", "snli"])
def test_tables_equal_scores_calculated_by_hand(notebooks, part):
    """The report shows the share of correct labels for every run and nothing else."""
    run_notebook("04_evaluation", PART=part)
    truth = data_utils.load_pairs()[part]["label"]
    tables = pd.concat([read_table("Accuracy on SNLI", number) for number in (0, 1)])
    tables = tables.fillna("–")
    tables.index = [name.split(" (")[0] for name in tables.index]

    runs = load_runs()
    for (model, head), predictions in runs.items():
        hits = [scores.argmax() == t for scores, t in zip(predictions[part], truth)]
        expected = 100 * sum(hits) / len(hits)
        assert float(tables.loc[model, head]) == pytest.approx(expected, abs=0.051)
    assert (tables.drop(columns="Mean") != "–").sum().sum() == len(runs)
    assert (data_utils.RESULTS_DIR / "heatmap.png").stat().st_size > 0


@pytest.mark.parametrize("name", ["01_word_vectors", "03_bert_fine_tuning"])
def test_evaluation_works_with_one_notebook(notebooks, tmp_path, monkeypatch, name):
    """The tables can be built before the other notebooks have run."""
    scores = pd.read_csv(data_utils.RESULTS_DIR / f"{name}.csv")
    scores.to_csv(tmp_path / f"{name}.csv", index=False)
    monkeypatch.setattr(data_utils, "RESULTS_DIR", tmp_path)
    run_notebook("04_evaluation")
    assert len(read_table("Accuracy on all test sets")) == len(scores)


def test_data_notebook(notebooks):
    """The exploration notebook runs through and shows all three labels."""
    variables = run_notebook("00_eda", MIN_COUNT=1)
    assert list(variables["hints"]) == data_utils.LABELS
