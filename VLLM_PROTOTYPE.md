# SynCode with vLLM

From this checkout, use Python 3.11. For the vLLM 0.21.0 check, use a separate environment:

```sh
python -m pip install 'vllm==0.21.0' 'transformers==4.57.1' fire interegular 'regex==2024.11.6' datasets jsonschema pytest
```

Start the server:

```sh
PYTHONPATH="$PWD" vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8001 --generation-config vllm \
  --logits-processors syncode.vllm_adapter:SynCodeLogitsProcessor
```

Send an inline Lark grammar in `vllm_xargs.syncode_grammar`. Treat a `length` finish reason as incomplete.

From another terminal:

```sh
python scripts/smoke_vllm_syncode.py --base-url http://127.0.0.1:8001/v1
```

Add `--extended` for more cases. Run `python -m pytest -q tests/test_vllm_adapter.py` for the CPU tests.

The basic smoke test passed on pelikan with vLLM 0.17.0.
