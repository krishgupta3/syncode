"""Opt-in SynCode masking for a vLLM V1 server."""

import torch
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from syncode.grammar_mask.grammar_constrainer import GrammarConstrainer
from syncode.larkm.exceptions import UnexpectedInput
from syncode.mask_store.byte_tokenizer import ByteTokenizer
from syncode.mask_store.fsm_set import FSMSet
from syncode.parsers import create_base_parser
from syncode.parsers.grammars import Grammar

GRAMMAR_ARG = "syncode_grammar"


def _request_grammar(params: SamplingParams) -> Grammar | None:
    if params.extra_args is None or GRAMMAR_ARG not in params.extra_args:
        return None
    source = params.extra_args[GRAMMAR_ARG]
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{GRAMMAR_ARG} must be a nonempty inline Lark grammar")
    source = source.strip()
    # Grammar also accepts server-local .lark paths. Only accept inline text.
    if source.endswith(".lark") or "%import" in source:
        raise ValueError(f"{GRAMMAR_ARG} must be self-contained inline Lark text")
    return Grammar(source + "\n")


class _RequestMask:
    def __init__(self, grammar, tokenizer, byte_tokenizer):
        self.constrainer = GrammarConstrainer(
            grammar, tokenizer, byte_tokenizer, mode="grammar_strict", dev_mode=True
        )
        self.constrainer.start_from = 0
        self.parser = create_base_parser(grammar)
        self.eos_token_id = tokenizer.eos_token_id
        self.other_special_ids = set(tokenizer.all_special_ids) - {self.eos_token_id}

    def __call__(self, output_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        constrainer = self.constrainer
        token_ids = torch.tensor([output_ids], dtype=torch.long)
        partial, remainder = constrainer._get_partial_outputs(token_ids)[0]
        result, skip = constrainer._parse_partial_output(0, partial, remainder)
        if skip:
            raise RuntimeError("SynCode could not parse the generated prefix")

        # Use the accept mask directly. mask_scores permits an empty mask to
        # fall back to the unmodified logits.
        allowed = constrainer.dfa_mask_store.get_accept_mask(result)
        allowed = torch.nn.functional.pad(
            allowed, (0, max(0, logits.numel() - allowed.numel())), value=False
        )[:logits.numel()].clone()
        for token_id in self.other_special_ids:
            if token_id < allowed.numel():
                allowed[token_id] = False
        if allowed[self.eos_token_id]:
            # An incremental prefix may still have unfinished syntax or bytes.
            allowed[self.eos_token_id] = False
            if not remainder:
                try:
                    self.parser.parse(partial)
                except UnexpectedInput:
                    pass
                else:
                    allowed[self.eos_token_id] = True

        masked = logits.masked_fill(~allowed.to(logits.device), -torch.inf)
        if not torch.isfinite(masked).any().item():
            raise RuntimeError("SynCode found no selectable token for the generated prefix")
        return masked


class SynCodeLogitsProcessor(AdapterLogitsProcessor):
    """Load explicitly with vLLM's --logits-processors option."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device, is_pin_memory: bool):
        super().__init__(vllm_config, device, is_pin_memory)
        if vllm_config.speculative_config is not None:
            raise ValueError("The SynCode prototype requires speculative decoding to be disabled")
        self.model_config = vllm_config.model_config
        self.tokenizer = None
        self.byte_tokenizer = None

    @classmethod
    def validate_params(cls, params: SamplingParams) -> None:
        grammar = _request_grammar(params)
        if grammar is None:
            return
        if (
            params.stop or params.stop_token_ids or params.ignore_eos
            or params.min_tokens or params.structured_outputs is not None
        ):
            raise ValueError(
                "SynCode requires grammar-controlled termination and cannot be "
                "combined with stop options, min_tokens, or structured_outputs"
            )
        try:
            parser = create_base_parser(grammar)
            FSMSet(parser.terminals, grammar.simplifications())
        except Exception as exc:
            raise ValueError(f"Invalid {GRAMMAR_ARG}: {exc}") from exc

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: SamplingParams) -> _RequestMask | None:
        grammar = _request_grammar(params)
        if grammar is None:
            return None
        if self.tokenizer is None:
            tokenizer = cached_tokenizer_from_config(self.model_config)
            if tokenizer is None or tokenizer.eos_token_id is None:
                raise ValueError("SynCode requires a tokenizer with an EOS token")
            self.byte_tokenizer = ByteTokenizer(tokenizer)
            self.tokenizer = tokenizer
        return _RequestMask(grammar, self.tokenizer, self.byte_tokenizer)
