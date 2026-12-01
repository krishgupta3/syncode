"""Run against a vLLM server started with the SynCode logits processor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Barrier
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NESTED_JSON = r'''
start: "{" "\"job\"" ":" job "," "\"results\"" ":" "[" result "," result "]" "}"
job: "\"extract\"" | "\"summarize\""
result: "{" "\"score\"" ":" SCORE "," "\"passed\"" ":" BOOLEAN "}"
SCORE: /[1-9][0-9]?/
BOOLEAN: "true" | "false"
'''


def chat(base_url, grammar=None, max_tokens=32, *, prompt="Respond with a short answer.", **options):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        **options,
    }
    if grammar is not None:
        payload["vllm_xargs"] = {"syncode_grammar": grammar}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)["choices"][0]


def completed(choice):
    if choice["finish_reason"] != "stop":
        raise AssertionError(f"Expected a completed response, received {choice!r}")
    return choice["message"]["content"]


def rejected(base_url, label, grammar, **options):
    try:
        chat(base_url, grammar, **options)
    except HTTPError as exc:
        with exc:
            body = exc.read().decode()
            assert exc.code == 400, (label, exc.code, body)
    else:
        raise AssertionError(f"Server accepted {label}")


def main(base_url):
    barrier = Barrier(2)

    def check_color(color):
        barrier.wait(timeout=10)
        result = completed(chat(base_url, f'start: "{color}"'))
        assert result == color, (color, result)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(check_color, ("red", "blue")))

    grammar = r'start: "{" "\"ok\"" ":" "true" "}"'
    assert json.loads(completed(chat(base_url, grammar))) == {"ok": True}
    assert chat(base_url, grammar, max_tokens=1)["finish_reason"] == "length"

    rejected(base_url, "an undefined rule", "start: missing_rule")
    rejected(base_url, "an empty grammar", "")

    # Exercise ordinary generation after malformed requests.
    ordinary = chat(base_url)
    assert isinstance(ordinary["message"]["content"], str)
    print("Concurrent colors, completed JSON, truncation, rejection, and ordinary chat passed.")


def check_nested_json(base_url, **options):
    choice = chat(
        base_url,
        NESTED_JSON,
        max_tokens=96,
        prompt="Write a short results report as a YAML list.",
        **options,
    )
    value = json.loads(completed(choice))
    assert isinstance(value, dict) and set(value) == {"job", "results"}, value
    assert value["job"] in {"extract", "summarize"}, value
    assert type(value["results"]) is list and len(value["results"]) == 2, value
    for item in value["results"]:
        assert isinstance(item, dict) and set(item) == {"score", "passed"}, item
        assert type(item["score"]) is int and 1 <= item["score"] <= 99, item
        assert type(item["passed"]) is bool, item
    return value


def extended(base_url):
    for options in ({}, {"temperature": 0.8, "top_p": 0.95, "seed": 7}):
        value = check_nested_json(base_url, **options)
        mode = "sampled" if options else "greedy"
        print(f"PASS nested JSON ({mode}) {json.dumps(value)}")

    choice = chat(base_url, 'start: "café" " ☃"', prompt="Use plain ASCII text.")
    assert completed(choice) == "café ☃", choice
    print("PASS UTF-8 grammar output")

    grammar = 'start: "red"'
    rejected(base_url, "an inline grammar import", "%import .other (start)")
    rejected(base_url, "a grammar file path", "./grammar.lark")
    rejected(base_url, "a non-string grammar", 123)
    rejected(base_url, "a conflicting stop string", grammar, stop=["red"])
    rejected(base_url, "ignore_eos with a grammar", grammar, ignore_eos=True)
    rejected(base_url, "min_tokens with a grammar", grammar, min_tokens=2)
    print("PASS invalid grammar and conflicting stop options")

    prompt = "Reply with exactly GREEN, in uppercase."
    for colors in (("red", None, "blue", "red"), ("blue", "red", None, "blue")):
        barrier = Barrier(len(colors))

        def check(color):
            barrier.wait(timeout=10)
            request_grammar = None if color is None else f'start: "{color}"'
            choice = chat(base_url, request_grammar, prompt=prompt)
            if color is None:
                assert isinstance(choice["message"]["content"], str), choice
            else:
                assert completed(choice) == color, (color, choice)

        with ThreadPoolExecutor(max_workers=len(colors)) as executor:
            list(executor.map(check, colors))
    print("PASS two rounds of mixed concurrent requests with contradictory prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--extended", action="store_true", help="also run the extended GPU cases")
    args = parser.parse_args()
    try:
        main(args.base_url)
        if args.extended:
            extended(args.base_url)
    except HTTPError as exc:
        with exc:
            parser.exit(1, f"vLLM returned HTTP {exc.code} at {exc.url}: {exc.read().decode()}\n")
    except URLError as exc:
        parser.exit(1, f"Could not reach vLLM at {args.base_url}: {exc.reason}\n")
