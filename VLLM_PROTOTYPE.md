# SynCode on stock vLLM

The prototype loads SynCode as an opt-in vLLM V1 logits processor. The server
accepts self-contained inline Lark grammars with a `start` rule via
`vllm_xargs.syncode_grammar`. Each constrained request gets its own parser.
Treat only `finish_reason: "stop"` as completion for constrained requests.
The server reports token-budget exhaustion as `finish_reason: "length"`.

The adapter and smoke test are laid out relative to the root of the SynCode
repository. Apply them on `prototype/vllm-syncode` from upstream `main`.

## Verified GPU baseline

The direct OpenAI-compatible chat smoke test passed on `pelikan` with
Qwen2.5-0.5B-Instruct, Python 3.11, vLLM 0.17.0, and Transformers 5.11.0.
It verified concurrent red and blue requests, completed JSON, token-limit
handling, invalid grammar rejection, and ordinary chat. The first startup
attempt lacked permission to read the shared Hugging Face token. A retry
using the user's cache and anonymous Hub downloads succeeded.

## Compatibility and direct-server check

On the GPU host, use a fresh Python 3.11 environment. From the upstream
checkout, install SynCode's dependencies first, then install the candidate
Transformers and vLLM versions explicitly for the compatibility run.
This temporarily overrides the existing Transformers pin in the test
environment. Keep the pin in source until the existing suite passes.

```sh
python -m pip install -e . pytest
python -m pip install 'vllm==0.21.0' 'transformers==4.57.1'
python -m pytest tests
vllm serve Qwen/Qwen2.5-0.5B-Instruct --generation-config vllm \
  --logits-processors syncode.vllm_adapter:SynCodeLogitsProcessor
```

In another terminal, run the direct OpenAI-compatible chat check.

```sh
python scripts/smoke_vllm_syncode.py
```

The check submits two simultaneous requests, parses a JSON response, checks
that a low token limit gives a length finish reason, checks malformed grammar
rejection, and sends an ordinary chat request. Stop strings, stop token IDs,
`ignore_eos`, `min_tokens`, and vLLM structured outputs conflict with
grammar-controlled termination. Use the prototype with speculative decoding
disabled.

## Extended demo

Run the same client against the lab server with `--extended`. Use the port
printed at server startup.

```sh
python scripts/smoke_vllm_syncode.py --base-url http://127.0.0.1:8001/v1 --extended
```

The extended cases validate the shape and types of a nested JSON report with
both greedy and sampled decoding, exercise UTF-8 output, reject unsupported
inputs and stopping options, and send two rounds of concurrent constrained
and ordinary requests.
The test deliberately asks for a format or color outside the grammar to
check that the constraint is enforced during generation.

The CPU adapter tests use a small offline tokenizer and vLLM's batch update
interface. They cover request swaps and removals, exact preservation of
ordinary logits, end-of-sequence gating, and injected failures.

```sh
python -m pytest -q tests/test_vllm_adapter.py
```
