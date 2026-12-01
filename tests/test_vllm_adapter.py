"""CPU tests for the optional vLLM adapter using a tiny offline tokenizer."""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

pytest.importorskip("vllm")

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality

from syncode import common, vllm_adapter
from syncode.vllm_adapter import SynCodeLogitsProcessor


def constrained(text):
    return SamplingParams(extra_args={"syncode_grammar": f'start: "{text}"'})


@pytest.fixture
def processor(monkeypatch, tmp_path):
    tokens = ("r", "ed", "red", "blue", "noise", "Ġ", "<unk>", "<eos>")
    vocab = {token: index for index, token in enumerate(tokens)}
    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.decoder = ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
    )
    monkeypatch.setattr(common, "SYNCODE_CACHE", f"{tmp_path}/")
    monkeypatch.setattr(vllm_adapter, "cached_tokenizer_from_config", lambda _: tokenizer)
    config = SimpleNamespace(speculative_config=None, model_config=None)
    return SynCodeLogitsProcessor(config, torch.device("cpu"), False), vocab


def test_mixed_batch_tracks_requests_across_swaps_and_removals(processor):
    batch, vocab = processor
    red, blue = vocab["red"], vocab["blue"]
    noise, eos = vocab["noise"], vocab["<eos>"]
    red_output, blue_output = [], []
    batch.update_state(BatchUpdate(3, [], [
        (0, constrained("red"), [noise], red_output),
        (1, SamplingParams(), [noise], []),
        (2, constrained("blue"), [noise], blue_output),
    ], []))

    logits = torch.arange(len(vocab) + 2, dtype=torch.float32).repeat(3, 1)
    masked = batch.apply(logits.clone())
    assert masked[0, red] == logits[0, red] and torch.isneginf(masked[0, blue])
    assert masked[2, blue] == logits[2, blue] and torch.isneginf(masked[2, red])
    assert torch.isneginf(masked[[0, 2], eos]).all()
    assert torch.isneginf(masked[[0, 2], -2:]).all()
    torch.testing.assert_close(masked[1], logits[1])

    red_output.append(red)
    batch.update_state(BatchUpdate(3, [], [], [(0, 2, MoveDirectionality.SWAP)]))
    swapped = batch.apply(logits.clone())
    assert swapped[0, blue] == logits[0, blue] and torch.isneginf(swapped[0, eos])
    assert swapped[2, eos] == logits[2, eos] and torch.isneginf(swapped[2, blue])

    batch.update_state(BatchUpdate(
        1, [0, 2], [], [(1, 0, MoveDirectionality.UNIDIRECTIONAL)]
    ))
    torch.testing.assert_close(batch.apply(logits[:1].clone()), logits[:1])


def test_eos_requires_a_complete_match(processor):
    batch, vocab = processor
    mask = batch.new_req_logits_processor(constrained("red"))
    scores = torch.zeros(len(vocab))
    eos = vocab["<eos>"]

    partial = mask([vocab["r"]], scores)
    assert torch.isneginf(partial[eos])
    assert torch.isfinite(partial[vocab["ed"]])
    complete = mask([vocab["r"], vocab["ed"]], scores)
    assert torch.isfinite(complete[eos])
    assert torch.isneginf(complete[vocab["<unk>"]])


def test_parser_exception_propagates(processor, monkeypatch):
    batch, vocab = processor
    mask = batch.new_req_logits_processor(constrained("red"))

    def fail(_):
        raise RuntimeError("injected parser failure")

    monkeypatch.setattr(mask.constrainer.inc_parser, "get_acceptable_next_terminals", fail)
    with pytest.raises(RuntimeError, match="injected parser failure"):
        mask([], torch.zeros(len(vocab)))


def test_empty_mask_raises_instead_of_returning_unmasked_scores(processor, monkeypatch):
    batch, vocab = processor
    mask = batch.new_req_logits_processor(constrained("red"))
    monkeypatch.setattr(
        mask.constrainer.dfa_mask_store, "get_accept_mask",
        lambda _: torch.zeros(len(vocab), dtype=torch.bool),
    )
    with pytest.raises(RuntimeError, match="no selectable token"):
        mask([], torch.zeros(len(vocab)))
