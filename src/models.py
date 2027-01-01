"""Three models that match two sentences word by word, and the span head for encoders.

Notebooks 01 and 02 train the matching models on top of frozen vectors, and both use the
same `FixedVectorModel` and `build_trainer` for this. Notebook 03 uses the span head.

The matching models share one interface. They take the vectors of all premise words and of
all hypothesis words, each with a mask that is True for words and False for padding. They
return one score per label, and the attention that every premise word (rows) pays to every
hypothesis word (columns).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from datasets import DatasetDict
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, layer_norm
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler

from src import data_utils, eval_utils

NUM_LABELS = len(data_utils.LABELS)


def align(
    scores: Tensor,
    premise: Tensor,
    premise_mask: Tensor,
    hypothesis: Tensor,
    hypothesis_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Give every word a match, which is a weighted mean of the words in the other sentence.

    Args:
        scores: How well every premise word (rows) fits every hypothesis word (columns).
        premise: Vectors of the premise words.
        premise_mask: True for words and False for padding.
        hypothesis: Vectors of the hypothesis words.
        hypothesis_mask: True for words and False for padding.

    Returns:
        The matches of the premise words, the matches of the hypothesis words, and the
        attention of the premise words.
    """
    lowest = torch.finfo(scores.dtype).min  # Padding gets a weight of zero
    premise_attention = scores.masked_fill(~hypothesis_mask[:, None, :], lowest)
    premise_attention = premise_attention.softmax(dim=2)
    hypothesis_attention = scores.masked_fill(~premise_mask[:, :, None], lowest)
    hypothesis_attention = hypothesis_attention.softmax(dim=1).transpose(1, 2)
    return (
        premise_attention @ hypothesis,
        hypothesis_attention @ premise,
        premise_attention,
    )


class DecomposableAttention(nn.Module):
    """Decomposable Attention (Parikh et al., 2016, https://arxiv.org/abs/1606.01933).

    Every word is compared with its match, and the results of all words are added up. The
    order of the words plays no role, which makes this model small and fast.
    """

    def __init__(self, vector_size: int, hidden_size: int = 200, dropout: float = 0.2):
        super().__init__()

        def feed_forward(input_size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )

        self.project = nn.Linear(vector_size, hidden_size, bias=False)
        self.attend = feed_forward(hidden_size)
        self.compare = feed_forward(2 * hidden_size)
        self.aggregate = feed_forward(2 * hidden_size)
        self.output = nn.Linear(hidden_size, NUM_LABELS)

    def forward(self, premise, premise_mask, hypothesis, hypothesis_mask):
        premise, hypothesis = self.project(premise), self.project(hypothesis)
        scores = self.attend(premise) @ self.attend(hypothesis).transpose(1, 2)
        premise_match, hypothesis_match, attention = align(
            scores, premise, premise_mask, hypothesis, hypothesis_mask
        )

        premise = self.compare(torch.cat([premise, premise_match], dim=-1))
        hypothesis = self.compare(torch.cat([hypothesis, hypothesis_match], dim=-1))
        premise = (premise * premise_mask[..., None]).sum(dim=1)
        hypothesis = (hypothesis * hypothesis_mask[..., None]).sum(dim=1)
        pair = self.aggregate(torch.cat([premise, hypothesis], dim=-1))
        return self.output(pair), attention


class ESIM(nn.Module):
    """ESIM (Chen et al., 2017, https://arxiv.org/abs/1609.06038).

    A first LSTM reads both sentences, so that every word knows its context before it gets
    its match. A second LSTM reads the words together with their matches. The paper uses a
    dropout of 0.5, but 0.3 scored higher in the short training of this benchmark.
    """

    def __init__(self, vector_size: int, hidden_size: int = 300, dropout: float = 0.3):
        super().__init__()
        both_directions = {"batch_first": True, "bidirectional": True}
        self.dropout = nn.Dropout(dropout)
        self.context_lstm = nn.LSTM(vector_size, hidden_size, **both_directions)
        self.compare = nn.Sequential(nn.Linear(8 * hidden_size, hidden_size), nn.ReLU())
        self.match_lstm = nn.LSTM(hidden_size, hidden_size, **both_directions)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(8 * hidden_size, hidden_size),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, NUM_LABELS),
        )

    def read(self, lstm: nn.LSTM, words: Tensor, mask: Tensor) -> Tensor:
        """Run an LSTM over the words. It never sees the padding, because it is packed."""
        packed = pack_padded_sequence(
            self.dropout(words),
            mask.sum(dim=1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        output, _ = lstm(packed)
        length = words.shape[1]
        return pad_packed_sequence(output, batch_first=True, total_length=length)[0]

    def read_matches(self, words: Tensor, match: Tensor, mask: Tensor) -> Tensor:
        """Compare all words with their matches and return one vector for the sentence."""
        compared = torch.cat([words, match, words - match, words * match], dim=-1)
        words = self.read(self.match_lstm, self.compare(compared), mask)
        mask = mask[..., None]
        mean = (words * mask).sum(dim=1) / mask.sum(dim=1)
        maximum = words.masked_fill(~mask, -torch.inf).amax(dim=1)
        return torch.cat([mean, maximum], dim=-1)

    def forward(self, premise, premise_mask, hypothesis, hypothesis_mask):
        premise = self.read(self.context_lstm, premise, premise_mask)
        hypothesis = self.read(self.context_lstm, hypothesis, hypothesis_mask)
        scores = premise @ hypothesis.transpose(1, 2)
        premise_match, hypothesis_match, attention = align(
            scores, premise, premise_mask, hypothesis, hypothesis_mask
        )

        premise = self.read_matches(premise, premise_match, premise_mask)
        hypothesis = self.read_matches(hypothesis, hypothesis_match, hypothesis_mask)
        return self.classifier(torch.cat([premise, hypothesis], dim=-1)), attention


def normalized(layer: nn.Module, gain: float = 2.0) -> nn.Module:
    """Set the starting weights of an RE2 layer and add weight normalization."""
    nn.init.normal_(layer.weight, std=(gain / layer.weight[0].numel()) ** 0.5)
    nn.init.zeros_(layer.bias)
    return weight_norm(layer)


def dense(input_size: int, output_size: int) -> nn.Sequential:
    """Return a linear layer with the activation function of RE2."""
    linear = normalized(nn.Linear(input_size, output_size))
    return nn.Sequential(linear, nn.GELU(approximate="tanh"))


class RE2Block(nn.Module):
    """One of the blocks of RE2, which reads, aligns and compares both sentences."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float):
        super().__init__()
        word_size = input_size + hidden_size
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU(approximate="tanh")
        self.convolution_1 = normalized(
            nn.Conv1d(input_size, hidden_size, kernel_size=3, padding=1)
        )
        self.convolution_2 = normalized(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1)
        )
        self.project = nn.Sequential(nn.Dropout(dropout), dense(word_size, hidden_size))
        self.temperature = nn.Parameter(torch.tensor(hidden_size**-0.5))
        self.compare_both = dense(2 * word_size, hidden_size)
        self.compare_difference = dense(2 * word_size, hidden_size)
        self.compare_product = dense(2 * word_size, hidden_size)
        self.fuse = dense(3 * hidden_size, hidden_size)

    def read(self, words: Tensor, mask: Tensor) -> Tensor:
        """Add the context of every word, which two convolutions find in its neighbors."""
        mask = mask[:, None, :]
        context = words.transpose(1, 2)  # Convolutions expect the words at the end
        context = self.activation(self.convolution_1(context * mask))
        context = self.dropout(context * mask)
        context = self.dropout(self.activation(self.convolution_2(context)))
        return torch.cat([words, context.transpose(1, 2)], dim=-1)

    def compare(self, words: Tensor, match: Tensor) -> Tensor:
        """Compare every word with its match in three ways and fuse the results."""
        both = self.compare_both(torch.cat([words, match], dim=-1))
        difference = self.compare_difference(torch.cat([words, words - match], dim=-1))
        product = self.compare_product(torch.cat([words, words * match], dim=-1))
        return self.fuse(self.dropout(torch.cat([both, difference, product], dim=-1)))

    def forward(self, premise, premise_mask, hypothesis, hypothesis_mask):
        premise = self.read(premise, premise_mask)
        hypothesis = self.read(hypothesis, hypothesis_mask)
        scores = self.project(premise) @ self.project(hypothesis).transpose(1, 2)
        premise_match, hypothesis_match, attention = align(
            scores * self.temperature,
            premise,
            premise_mask,
            hypothesis,
            hypothesis_mask,
        )
        premise = self.compare(premise, premise_match)
        hypothesis = self.compare(hypothesis, hypothesis_match)
        return premise, hypothesis, attention


class RE2(nn.Module):
    """RE2 (Yang et al., 2019, https://arxiv.org/abs/1908.00300), after the authors' code.

    Three blocks follow each other. Every block after the first one gets the word vectors
    again, together with the summed results of all blocks before it.
    """

    def __init__(
        self,
        vector_size: int,
        word_size: int = 300,
        hidden_size: int = 150,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Identity()
        if vector_size != word_size:  # RE2 was designed for vectors with 300 numbers
            self.project = nn.Linear(vector_size, word_size, bias=False)
        self.blocks = nn.ModuleList(
            RE2Block(input_size, hidden_size, dropout)
            for input_size in (
                word_size,
                hidden_size + word_size,
                hidden_size + word_size,
            )
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            dense(4 * hidden_size, hidden_size),
            nn.Dropout(dropout),
            normalized(nn.Linear(hidden_size, NUM_LABELS), gain=1.0),
        )

    def forward(self, premise, premise_mask, hypothesis, hypothesis_mask):
        premise_words = self.dropout(self.project(premise))
        hypothesis_words = self.dropout(self.project(hypothesis))
        premise, hypothesis, attention = self.blocks[0](
            premise_words, premise_mask, hypothesis_words, hypothesis_mask
        )
        premise_sum, hypothesis_sum = premise, hypothesis
        for block in self.blocks[1:]:
            premise, hypothesis, attention = block(
                torch.cat([premise_sum, premise_words], dim=-1),
                premise_mask,
                torch.cat([hypothesis_sum, hypothesis_words], dim=-1),
                hypothesis_mask,
            )
            premise_sum = (premise_sum + premise) * 0.5**0.5
            hypothesis_sum = (hypothesis_sum + hypothesis) * 0.5**0.5

        premise = premise.masked_fill(~premise_mask[..., None], -torch.inf)
        hypothesis = hypothesis.masked_fill(~hypothesis_mask[..., None], -torch.inf)
        premise, hypothesis = premise.amax(dim=1), hypothesis.amax(dim=1)
        pair = [premise, hypothesis, premise - hypothesis, premise * hypothesis]
        return self.classifier(torch.cat(pair, dim=-1)), attention


MATCHERS = {
    "Decomposable Attention": DecomposableAttention,
    "ESIM": ESIM,
    "RE2": RE2,
}


class FixedVectorModel(nn.Module):
    """A frozen model that turns words into vectors, and a matching model on top of it.

    The vectors are calculated on the fly for every batch, so nothing has to be stored
    first. Only the matching model is trained.
    """

    def __init__(self, encoder: nn.Module, matcher: nn.Module):
        """Args:
        encoder: An embedding layer with word vectors, or a Hugging Face encoder.
        matcher: One of the matching models.
        """
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.matcher = matcher

    def train(self, mode: bool = True) -> FixedVectorModel:
        super().train(mode)
        self.encoder.eval()  # The frozen part never uses dropout
        return self

    def state_dict(self, *args, **kwargs) -> dict:
        """Return only the trained weights, so that the frozen vectors are never saved."""
        return self.matcher.state_dict(*args, **kwargs)

    @torch.no_grad()
    def read(self, ids: Tensor, mask: Tensor) -> Tensor:
        """Return one vector per word, scaled to a mean of 0 and a variance of 1."""
        if isinstance(self.encoder, nn.Embedding):
            vectors = self.encoder(ids)
        else:
            vectors = self.encoder(ids, attention_mask=mask).last_hidden_state
        return layer_norm(vectors.float(), vectors.shape[-1:])

    def forward(
        self, premise_ids, premise_mask, hypothesis_ids, hypothesis_mask, labels=None
    ):
        logits, attention = self.matcher(
            self.read(premise_ids, premise_mask),
            premise_mask.bool(),
            self.read(hypothesis_ids, hypothesis_mask),
            hypothesis_mask.bool(),
        )
        if labels is None:
            return {"logits": logits, "attention": attention}
        return {"loss": cross_entropy(logits, labels), "logits": logits}


def tokenize_pairs(pairs: dict, tokenizer) -> dict:
    """Turn pairs into token numbers, for `Dataset.map`.

    The numbers of both sentences are stored one after the other, because the `Trainer`
    looks at the length of `input_ids` to put similar pairs into the same batch.
    """
    premises = tokenizer(pairs["premise"])["input_ids"]
    hypotheses = tokenizer(pairs["hypothesis"])["input_ids"]
    return {
        "input_ids": [p + h for p, h in zip(premises, hypotheses)],
        "premise_length": [len(p) for p in premises],
    }


def collate_pairs(pairs: list[dict], pad: DataCollatorWithPadding) -> dict:
    """Separate the premises and hypotheses of a batch again, and pad each side."""
    premises, hypotheses = [], []
    for pair in pairs:
        length = pair["premise_length"]
        premises.append({"input_ids": pair["input_ids"][:length]})
        hypotheses.append({"input_ids": pair["input_ids"][length:]})
    premises, hypotheses = pad(premises), pad(hypotheses)
    return {
        "premise_ids": premises["input_ids"],
        "premise_mask": premises["attention_mask"],
        "hypothesis_ids": hypotheses["input_ids"],
        "hypothesis_mask": hypotheses["attention_mask"],
        "labels": torch.tensor([pair["label"] for pair in pairs]),
    }


class ShuffledGroups(LengthGroupedSampler):
    """Put pairs of similar length into the same batch, and the batches into random order.

    The original sampler goes from long to short pairs again and again. With this order,
    Decomposable Attention on GloVe lost six points of accuracy. Fine-tuning BERT-base was
    not affected, so notebook 03 uses the original sampler.
    """

    def __iter__(self):
        pairs = torch.tensor(list(super().__iter__()))
        full = len(pairs) - len(pairs) % self.batch_size
        batches = pairs[:full].view(-1, self.batch_size)
        batches = batches[torch.randperm(len(batches))]
        return iter(batches.flatten().tolist() + pairs[full:].tolist())


class MatchingTrainer(Trainer):
    """A `Trainer` with batches of similar length in random order."""

    def _get_train_sampler(self, train_dataset=None):
        return ShuffledGroups(self.args.train_batch_size, self.train_dataset)


def build_trainer(
    model: FixedVectorModel,
    tokenizer,
    dataset: DatasetDict,
    folder: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> Trainer:
    """Prepare the training of a matching model, with the same steps for all of them.

    The accuracy on the validation set is shown after every epoch. The model after the last
    epoch is used, so no epoch is selected by its score.

    Args:
        model: Frozen vectors with a matching model on top.
        tokenizer: The tokenizer that belongs to the vectors.
        dataset: All pairs after `tokenize_pairs`.
        folder: Where `trainer.save_model` writes the trained model.
        epochs: How often the training pairs are read.
        batch_size: Pairs per training step.
        learning_rate: Highest learning rate, which falls to zero until the last step.
        seed: Random seed for the order of the pairs and for dropout.
    """
    args = TrainingArguments(
        output_dir=str(folder),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=100,
        weight_decay=1e-4,
        max_grad_norm=5.0,
        remove_unused_columns=False,  # Otherwise `collate_pairs` would miss some
        dataloader_num_workers=4,
        bf16=data_utils.supports_bf16(),
        seed=seed,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
    )
    return MatchingTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=partial(collate_pairs, pad=DataCollatorWithPadding(tokenizer)),
        processing_class=tokenizer,  # Saved together with the model
        compute_metrics=eval_utils.accuracy,
    )


class SpanClassifier(nn.Module):
    """An encoder with the span head of Sun et al. (2020, https://arxiv.org/abs/2012.01786).

    The head weighs all phrases of the premise and of the hypothesis, from single words up to
    the whole sentence. The label is decided from their weighted mean, so the weights show
    which phrases were used.
    """

    def __init__(self, encoder: nn.Module, sharpness: float = 1.0):
        """Args:
        encoder: A Hugging Face encoder that reads both sentences together.
        sharpness: How strongly training prefers few phrases with high weights. The authors
            got their best SNLI score with 1.0.
        """
        super().__init__()
        size = encoder.config.hidden_size
        self.encoder = encoder
        self.sharpness = sharpness
        self.first_word = nn.Linear(size, size)
        self.last_word = nn.Linear(size, size)
        self.difference = nn.Linear(size, size)
        self.product = nn.Linear(size, size)
        self.weight = nn.Linear(size, 1)
        self.output = nn.Linear(size, NUM_LABELS)

    def weigh_phrases(self, input_ids, attention_mask, special_tokens_mask):
        """Return the first and last position, the vector and the weight of all phrases."""
        words = self.encoder(input_ids, attention_mask=attention_mask).last_hidden_state
        length = words.shape[1]
        first, last = torch.triu_indices(length, length, device=words.device)

        difference, product = self.difference(words), self.product(words)
        phrases = torch.tanh(
            self.first_word(words)[:, first]
            + self.last_word(words)[:, last]
            + (difference[:, first] - difference[:, last])
            + product[:, first] * product[:, last]
        )

        # A phrase is inside one sentence if it has no special token or padding in it
        special_before = special_tokens_mask.cumsum(dim=1)
        starts_with_word = special_tokens_mask[:, first] == 0
        inside = starts_with_word & (
            special_before[:, first] == special_before[:, last]
        )
        scores = self.weight(phrases).squeeze(-1).float()
        weights = scores.masked_fill(~inside, -torch.inf).softmax(dim=1)
        return first, last, phrases, weights

    def forward(self, input_ids, attention_mask, special_tokens_mask, labels=None):
        *_, phrases, weights = self.weigh_phrases(
            input_ids, attention_mask, special_tokens_mask
        )
        logits = self.output((weights[..., None] * phrases).sum(dim=1))
        if labels is None:
            return {"logits": logits}
        sharpness = weights.square().sum(dim=1).mean()
        loss = cross_entropy(logits, labels) - self.sharpness * sharpness
        return {"loss": loss, "logits": logits}
