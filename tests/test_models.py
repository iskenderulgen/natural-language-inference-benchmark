"""Check the matching models and the span head on small random inputs."""

import pytest
import torch
from transformers import RobertaConfig, RobertaModel

from src.models import (
    ESIM,
    RE2,
    DecomposableAttention,
    FixedVectorModel,
    ShuffledGroups,
    SpanClassifier,
)


def tiny_encoder() -> RobertaModel:
    """Return a small encoder with random weights."""
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    return RobertaModel(config, add_pooling_layer=False)


@pytest.mark.parametrize("matcher", [DecomposableAttention, ESIM, RE2])
def test_padding_does_not_change_the_result(matcher):
    """A pair gets the same scores alone and in a batch with a longer pair."""
    torch.manual_seed(0)
    model = matcher(vector_size=16).eval()
    premise, hypothesis = torch.randn(1, 5, 16), torch.randn(1, 3, 16)
    alone, attention = model(
        premise,
        torch.ones(1, 5, dtype=torch.bool),
        hypothesis,
        torch.ones(1, 3, dtype=torch.bool),
    )

    # The first row is the same pair, filled up with random vectors as padding
    long_premise, long_hypothesis = torch.randn(2, 9, 16), torch.randn(2, 8, 16)
    long_premise[0, :5], long_hypothesis[0, :3] = premise, hypothesis
    premise_mask = torch.ones(2, 9, dtype=torch.bool)
    hypothesis_mask = torch.ones(2, 8, dtype=torch.bool)
    premise_mask[0, 5:] = hypothesis_mask[0, 3:] = False
    batch, batch_attention = model(
        long_premise, premise_mask, long_hypothesis, hypothesis_mask
    )
    assert torch.allclose(alone[0], batch[0], atol=1e-5)
    assert torch.allclose(attention[0], batch_attention[0, :5, :3], atol=1e-5)
    assert batch_attention[0, :5, 3:].abs().max() == 0
    assert not torch.allclose(batch[0], batch[1], atol=1e-3)


def test_only_the_matching_model_is_trained():
    """The frozen encoder gets no gradients, never uses dropout and is not saved."""
    model = FixedVectorModel(tiny_encoder(), ESIM(vector_size=16)).train()
    assert model.matcher.training
    assert not model.encoder.training
    assert list(model.state_dict()) == list(model.matcher.state_dict())

    ids = torch.randint(5, 50, (4, 6))
    mask = torch.ones_like(ids)
    labels = torch.tensor([0, 1, 2, 0])
    model(ids, mask, ids, mask, labels)["loss"].backward()
    assert all(weight.grad is None for weight in model.encoder.parameters())
    assert all(weight.grad is not None for weight in model.matcher.parameters())


def test_batches_have_similar_lengths_and_random_order():
    """Every pair comes once per epoch, and each epoch has a new order."""
    torch.manual_seed(0)
    lengths = torch.randint(5, 60, (2003,)).tolist()
    sampler = ShuffledGroups(16, [{"input_ids": [0] * length} for length in lengths])
    order = list(sampler)
    assert sorted(order) == list(range(2003))
    assert order != list(sampler)

    batches = [[lengths[i] for i in order[j : j + 16]] for j in range(0, 2000, 16)]
    differences = [max(batch) - min(batch) for batch in batches]
    assert sum(differences) / len(differences) < 5
    # Without shuffling, almost every batch would be shorter than the one before
    longest = [max(batch) for batch in batches]
    shorter = [b < a for a, b in zip(longest, longest[1:])]
    assert 0.3 < sum(shorter) / len(shorter) < 0.7


def test_span_head_only_uses_phrases_inside_one_sentence():
    """No phrase contains a special token, padding or words of both sentences."""
    model = SpanClassifier(tiny_encoder()).eval()
    # <s> three premise words </s> </s> two hypothesis words </s>, then two times padding
    input_ids = torch.tensor([[0, 10, 11, 12, 2, 2, 20, 21, 2, 1, 1]])
    special = torch.tensor([[1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1]])
    attention_mask = (input_ids != 1).long()

    first, last, _, weights = model.weigh_phrases(input_ids, attention_mask, special)
    phrases = {(first[i].item(), last[i].item()) for i in weights[0].nonzero()[:, 0]}
    premise = {(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)}
    assert phrases == premise | {(6, 6), (6, 7), (7, 7)}
    assert weights.sum().item() == pytest.approx(1)

    # Without the padding the scores are the same
    padded = model(input_ids, attention_mask, special)["logits"]
    short = model(input_ids[:, :9], attention_mask[:, :9], special[:, :9])["logits"]
    assert torch.allclose(padded, short, atol=1e-5)
