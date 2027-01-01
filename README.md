# Natural Language Inference Benchmark

[![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Dataset](https://img.shields.io/badge/dataset-SNLI-2E7D32)](https://huggingface.co/datasets/stanfordnlp/snli)

Natural language inference (NLI) asks whether a hypothesis follows from a premise, contradicts it, or does neither. This
repository compares two ways to answer this question. In the first one, six kinds of word and sentence vectors are
paired with three models that match two sentences word by word. In the second one, seven BERT models are fine-tuned on
both sentences together. All of them learn from the same SNLI training pairs and are tested on SNLI, MultiNLI, and ANLI.

| Premise | Hypothesis | Label |
| :--- | :--- | :--- |
| Two women are embracing while holding to go packages. | Two woman are holding packages. | entailment |
| Two women are embracing while holding to go packages. | The sisters are hugging goodbye while holding to go packages after just eating lunch. | neutral |
| Two women are embracing while holding to go packages. | The men are fighting outside a deli. | contradiction |

## Background

This repository continues the code of a master's thesis (2020) and a [conference paper
(2021)](https://doi.org/10.1109/SIU53274.2021.9478044), which used word vectors and frozen BERT vectors as input for
Decomposable Attention and ESIM. The best score of the thesis was 88.0% on SNLI, with ESIM on the vectors of BERT-large.
Both matching models and the three kinds of word vectors are still part of the benchmark. RE2, newer embedding models,
and fine-tuned BERT models were added. The earlier code remains in the git history.

## Results

Accuracy (%) on the 9,824 SNLI test pairs. Every combination was trained once. Running
[04_evaluation.ipynb](notebooks/04_evaluation.ipynb) writes all tables, the training times, and the heatmap to
**data/results/**.

| Model | Decomposable Attention | ESIM | RE2 | Mean | Classification head | Span head |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word2Vec (2013) | 83.9 | 87.4 | 87.1 | 86.1 | – | – |
| GloVe (2014) | 82.6 | 86.9 | 86.9 | 85.5 | – | – |
| FastText (2018) | 84.2 | 87.8 | 87.3 | 86.4 | – | – |
| Sentence-BERT (2021) | 83.3 | 86.0 | 88.3 | 85.9 | – | – |
| GTE-ModernBERT (2025) | 85.9 | 88.3 | **89.0** | 87.7 | – | – |
| Qwen3-Embedding (2025) | 86.3 | 88.3 | 88.7 | **87.8** | – | – |
| **Mean** | 84.4 | 87.5 | **87.9** | – | – | – |
| BERT-base (2018) | – | – | – | – | 90.7 | – |
| BERT-large (2018) | – | – | – | – | 91.1 | – |
| RoBERTa-large (2019) | – | – | – | – | 92.2 | 92.3 |
| DeBERTa-v3-large (2021) | – | – | – | – | **92.9** | – |
| ModernBERT-base (2024) | – | – | – | – | 91.2 | – |
| ModernBERT-large (2024) | – | – | – | – | 91.7 | – |
| UltraBERT-380M (2026) | – | – | – | – | 91.8 | – |

The second table shows how well the models transfer to MultiNLI and ANLI. Each model is shown with the matching model or
head that scores best on the validation set.

| Model | Head | SNLI | MultiNLI matched | MultiNLI mismatched | ANLI R1 | ANLI R2 | ANLI R3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word2Vec (2013) | ESIM | 87.4 | 63.5 | 64.0 | 27.7 | 31.7 | 33.1 |
| GloVe (2014) | RE2 | 86.9 | 62.4 | 63.3 | 26.4 | 31.5 | 32.4 |
| FastText (2018) | ESIM | 87.8 | 65.2 | 65.3 | 30.2 | 30.5 | 32.5 |
| Sentence-BERT (2021) | RE2 | 88.3 | 65.6 | 65.4 | 28.7 | 33.3 | 31.4 |
| GTE-ModernBERT (2025) | RE2 | 89.0 | 70.8 | 71.9 | 27.2 | 29.7 | 32.6 |
| Qwen3-Embedding (2025) | RE2 | 88.7 | 68.7 | 68.4 | 30.8 | 33.5 | 32.7 |
| BERT-base (2018) | Classification head | 90.7 | 73.9 | 73.6 | 28.6 | 29.1 | 32.9 |
| BERT-large (2018) | Classification head | 91.1 | 77.5 | 76.7 | 26.3 | 29.9 | 32.2 |
| RoBERTa-large (2019) | Classification head | 92.2 | 85.4 | 84.8 | 39.1 | 31.5 | 28.0 |
| DeBERTa-v3-large (2021) | Classification head | **92.9** | **87.3** | **87.4** | **56.0** | **42.8** | **39.2** |
| ModernBERT-base (2024) | Classification head | 91.2 | 79.0 | 79.5 | 32.3 | 30.6 | 31.0 |
| ModernBERT-large (2024) | Classification head | 91.7 | 83.7 | 83.3 | 41.1 | 34.7 | 32.2 |
| UltraBERT-380M (2026) | Classification head | 91.8 | 85.4 | 85.3 | 48.5 | 39.6 | 36.2 |

- **Fine-tuned models lead on SNLI.** DeBERTa-v3-large reaches the highest score (92.9). Even BERT-base (90.7) is 1.7
  points above the best combination with frozen vectors (GTE-ModernBERT with RE2, 89.0).
- **The matching model matters more than the vectors on average.** The means of the matching models span 3.5 points
  (84.4 to 87.9), while the means of the six kinds of vectors span 2.3 points (85.5 to 87.8). The gain comes from the
  step from Decomposable Attention to ESIM or RE2. These two are within 0.7 points of each other on all vectors except
  those of Sentence-BERT, where RE2 is 2.3 points higher.
- **Differences are larger on other texts.** FastText with ESIM is 1.2 points behind GTE-ModernBERT with RE2 on SNLI,
  but 5.6 points on MultiNLI matched. ModernBERT-base is about half a point above BERT-base on SNLI, but 5.1 points on
  MultiNLI matched.
- **ANLI stays difficult.** Its pairs were written to mislead BERT and RoBERTa
  ([Nie et al., 2020](https://arxiv.org/abs/1910.14599)), and most models stay near the chance level of 33%. Only
  DeBERTa-v3-large and UltraBERT-380M are above it in all three rounds, and UltraBERT-380M had already seen training
  pairs of ANLI.
- **The span head keeps the accuracy of the classification head on SNLI.** RoBERTa-large reaches 92.3 with the span
  head and 92.2 with the classification head. The span head also shows which phrase it used. In 98% of the SNLI test
  pairs, a single word gets more than 90% of the weight.

For comparison, a single SNLI annotator agrees with the final label in 89.0% of the cases
([Bowman et al., 2015](https://arxiv.org/abs/1508.05326)).

## Methods

The vectors stay frozen as published, and only the matching model on top of them is trained.

| Vectors | Description | Numbers per word |
| :--- | :--- | ---: |
| [Word2Vec](https://arxiv.org/abs/1310.4546) (2013) | One vector per word, trained on Google News | 300 |
| [GloVe](https://aclanthology.org/D14-1162/) (2014) | One vector per word, trained on Wikipedia and Gigaword | 300 |
| [FastText](https://arxiv.org/abs/1712.09405) (2018) | One vector per word, trained on Wikipedia, web pages, and news | 300 |
| [Sentence-BERT](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) (2021) | MPNet encoder trained for sentence similarity | 768 |
| [GTE-ModernBERT](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) (2025) | ModernBERT encoder trained for text embeddings | 768 |
| [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (2025) | Small language model trained for text embeddings | 1,024 |

- **Matching models:** [Decomposable Attention](https://arxiv.org/abs/1606.01933) compares the words without looking at
  their order. [ESIM](https://arxiv.org/abs/1609.06038) adds one LSTM before and one after the comparison.
  [RE2](https://arxiv.org/abs/1908.00300) repeats reading and comparing in three blocks of convolutions. They need one
  vector per word, so the embedding models provide the vectors of all word pieces from their last layer
  ([src/models.py](src/models.py)).
- **Fine-tuned models:** [BERT-base](https://huggingface.co/google-bert/bert-base-uncased),
  [BERT-large](https://huggingface.co/google-bert/bert-large-uncased),
  [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large),
  [DeBERTa-v3-large](https://huggingface.co/microsoft/deberta-v3-large),
  [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base),
  [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large), and
  [UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M), each with its own classification head.
- **Span head:** RoBERTa-large is also trained with the head of [Sun et al. (2020)](https://arxiv.org/abs/2012.01786),
  which weighs all phrases of both sentences and shows which ones were used.

## Protocol and Limits

- **Data:** All models learn from the 549,367 training pairs of [SNLI](https://huggingface.co/datasets/stanfordnlp/snli)
  (Bowman et al., 2015) and are tested on its 9,824 test pairs. All choices were made on the 9,842 validation pairs.
  Pairs without an agreed label are left out. [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) (Williams et
  al., 2018) and [ANLI](https://huggingface.co/datasets/facebook/anli) (Nie et al., 2020) are only used for testing.
- **Training:** Matching models get 5 epochs with batches of 256 pairs. Their learning rates were chosen on the
  validation set, 5e-4 for Decomposable Attention and 1e-3 for ESIM and RE2. Higher rates can make the training
  collapse. ESIM uses a dropout of 0.3, because the 0.5 of its paper scored 2.5 points lower in this short training.
  BERT models get 3 epochs with batches of 64 pairs and learning rates from their papers. The model after the last epoch
  is always used.
- **One seed:** Every combination is trained with one seed, so differences below one point should not be read as a
  ranking. Training all matching models a second time on the same GPU gave exactly the same predictions.
- **Known pairs:** Some models had already seen NLI pairs in the training of their authors, which may help them here.
  This holds for Sentence-BERT, Qwen3-Embedding, and the first GTE models
  ([Li et al., 2023](https://arxiv.org/abs/2308.03281)). It also holds for UltraBERT-380M, because 2% of its training
  text is the FLAN collection ([Park et al., 2026](https://arxiv.org/abs/2610.15028)), which contains SNLI, MultiNLI,
  and ANLI. No such pairs are reported for the word vectors and the other BERT models.
- **Limits of SNLI:** Its sentences describe photos, and many hypotheses give their label away. A classifier that never
  sees the premise already reaches about 67% ([Gururangan et al., 2018](https://arxiv.org/abs/1803.02324)).

## Reproduce

1. **Environment:**
   ```bash
   conda create -n nli-benchmark python=3.13
   conda activate nli-benchmark
   pip install -r requirements.txt
   ```
2. **Notebooks:** Notebooks 01 to 03 run independently of each other. Select **MODEL** and **MATCHER** (or **HEAD**) at
   the top and run the notebook once for every combination. Each run trains the model, saves it to **data/runs/**, loads
   it again, and tests it. With `TRAIN = False`, the notebook only tests the saved model. Notebook 04 builds the tables
   and the heatmap from all finished runs (set `PART = "validation"` while trying new models or settings). Notebook 05
   uses a saved model for your own sentence pairs.
3. **Tests:** Run the tests on tiny models (no GPU or downloads required):
   ```bash
   python -m pytest
   ```

| Notebook | Content | Time | Peak VRAM |
| :--- | :--- | ---: | ---: |
| [00_eda.ipynb](notebooks/00_eda.ipynb) | Labels, sentence lengths, word overlap, and similar words | seconds | none |
| [01_word_vectors.ipynb](notebooks/01_word_vectors.ipynb) | Select word vectors + matching model | 1–5 min / run | 8 GB |
| [02_sentence_vectors.ipynb](notebooks/02_sentence_vectors.ipynb) | Select embedding model + matching model | 5–27 min / run | 14 GB |
| [03_bert_fine_tuning.ipynb](notebooks/03_bert_fine_tuning.ipynb) | Select BERT model + head | 14–47 min / run | 20 GB |
| [04_evaluation.ipynb](notebooks/04_evaluation.ipynb) | Accuracy and runtime tables, and heatmap | seconds | none |
| [05_prediction.ipynb](notebooks/05_prediction.ipynb) | Predictions and attention heatmap for your own sentence pairs | seconds | 4 GB |

All 26 runs take about 6.5 hours. Downloads require about 21 GB under **data/**, and the trained models another 11 GB.
If VRAM is limited, lower **BATCH_SIZE**.

## Project Layout

```text
├── notebooks/
│   ├── 00_eda.ipynb                # A first look at the sentence pairs
│   ├── 01_word_vectors.ipynb       # Word2Vec, GloVe, FastText + matching model
│   ├── 02_sentence_vectors.ipynb   # Sentence-BERT, GTE-ModernBERT, Qwen3-Embedding + matching model
│   ├── 03_bert_fine_tuning.ipynb   # Seven BERT models with a classification head or the span head
│   ├── 04_evaluation.ipynb         # Aggregates data/results/*.csv into tables and heatmap
│   └── 05_prediction.ipynb         # Loads a trained model for your own sentence pairs
├── src/
│   ├── data_utils.py               # Sentence pairs, downloads, saved runs, GPU helpers
│   ├── models.py                   # Decomposable Attention, ESIM, RE2, span head, and their training
│   └── eval_utils.py               # Accuracy scores
├── tests/
│   ├── test_models.py              # Matching models and span head on small random inputs
│   └── test_notebooks.py           # All notebooks from start to end on tiny models
├── data/                           # Pairs, models, saved runs, and results (gitignored)
└── requirements.txt
```

## License and Citation

Code is released under the Apache 2.0 License ([LICENSE](LICENSE)). Pretrained models and datasets retain their
respective licenses.

```bibtex
@inproceedings{9478044,
  author={Oğul, İskender Ülgen and Tekir, Selma},
  booktitle={2021 29th Signal Processing and Communications Applications Conference (SIU)},
  title={Performance Evaluation of BERT Vectors on Natural Language Inference Models},
  year={2021},
  pages={1-4},
  doi={10.1109/SIU53274.2021.9478044}
}

@mastersthesis{ogul2020classification,
  title={Classification of Contradictory Opinions in Text Using Deep Learning Methods},
  author={Ogul, Iskender Ulgen},
  year={2020},
  school={Izmir Institute of Technology (Turkey)}
}
```
