#!/usr/bin/env python3
import argparse
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def make_prompt(index: int, records_count: int) -> str:
    marker = 700000 + index
    records = "\n".join(
        f"请求{index}的背景记录{i}：系统完成例行巡检，未修改唯一校验码。"
        for i in range(records_count)
    )
    return (
        f"重要档案：请求{index}的唯一校验码是{marker}。\n"
        f"{records}\n只输出请求{index}的唯一校验码，不要解释。"
    )


def extract_marker(output: str) -> str | None:
    matches = re.findall(r"(?<!\d)\d{6}(?!\d)", output)
    return matches[0] if len(matches) == 1 else None


def request_once(
    url: str,
    model: str,
    prompt: str,
    timeout: int,
    max_tokens: int,
    min_tokens: int,
):
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first_token = None
    output = []
    usage = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event.get("usage") is not None:
                    usage = event["usage"]
                choices = event.get("choices", [])
                if not choices:
                    continue
                text = choices[0].get("text", "")
                if text and first_token is None:
                    first_token = time.perf_counter()
                output.append(text)
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"HTTP {error.code}: {error.read().decode(errors='replace')}"
        ) from error
    end = time.perf_counter()
    return {
        "ttft_ms": ((first_token or end) - start) * 1000,
        "elapsed_ms": (end - start) * 1000,
        "output": "".join(output).strip(),
        "usage": usage,
    }


def run_batch(args, prompts):
    start = time.perf_counter()
    results = [None] * len(prompts)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                request_once,
                args.url,
                args.model,
                prompt,
                args.timeout,
                args.max_tokens,
                args.min_tokens,
            ): index
            for index, prompt in enumerate(prompts)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    makespan_ms = (time.perf_counter() - start) * 1000
    return results, makespan_ms


def reset_device_prefix_cache(base_url: str, timeout: int):
    request = urllib.request.Request(
        base_url + "/reset_prefix_cache",
        data=b"",
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen-7b")
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--min-tokens", type=int, default=0)
    parser.add_argument("--records", type=int, default=230)
    parser.add_argument("--validate-markers", action="store_true")
    parser.add_argument("--warmup-wait", type=float, default=3.0)
    parser.add_argument("--round-wait", type=float, default=0.5)
    parser.add_argument("--skip-prefix-reset", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prompts = [make_prompt(i, args.records) for i in range(args.concurrency)]
    warmup, _ = run_batch(args, prompts)
    if args.validate_markers:
        reference = [str(700000 + index) for index in range(args.concurrency)]
        if any(
            extract_marker(item["output"]) != expected
            for item, expected in zip(warmup, reference, strict=True)
        ):
            mismatches = [
                (index, expected, item["output"])
                for index, (item, expected) in enumerate(
                    zip(warmup, reference, strict=True)
                )
                if extract_marker(item["output"]) != expected
            ]
            raise RuntimeError(
                "warmup output did not match one or more expected markers: "
                f"{mismatches!r}"
            )
    else:
        reference = [item["output"] for item in warmup]
    time.sleep(args.warmup_wait)

    rows = []
    for round_id in range(args.rounds):
        # Drop only vLLM's device-side prefix blocks. LMCache's external CPU
        # cache remains intact, forcing the following batch through H2D load.
        if not args.skip_prefix_reset:
            reset_device_prefix_cache(args.base_url, args.timeout)
        results, makespan_ms = run_batch(args, prompts)
        if args.validate_markers:
            correct = all(
                extract_marker(item["output"]) == expected
                for item, expected in zip(results, reference, strict=True)
            )
        else:
            correct = all(
                item["output"] == expected
                for item, expected in zip(results, reference, strict=True)
            )
        row = {
            "type": "round",
            "round": round_id,
            "concurrency": args.concurrency,
            "makespan_ms": makespan_ms,
            "rps": args.concurrency / (makespan_ms / 1000),
            "mean_ttft_ms": statistics.mean(x["ttft_ms"] for x in results),
            "max_ttft_ms": max(x["ttft_ms"] for x in results),
            "correct": correct,
        }
        if not correct:
            row["mismatches"] = [
                {
                    "index": index,
                    "expected": expected,
                    "actual": item["output"],
                }
                for index, (item, expected) in enumerate(
                    zip(results, reference, strict=True)
                )
                if (
                    extract_marker(item["output"]) != expected
                    if args.validate_markers
                    else item["output"] != expected
                )
            ]
        usages = [item["usage"] for item in results]
        if all(usage is not None for usage in usages):
            prompt_tokens = sum(usage["prompt_tokens"] for usage in usages)
            completion_tokens = sum(
                usage["completion_tokens"] for usage in usages
            )
            elapsed_seconds = makespan_ms / 1000
            row.update(
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "prompt_tps": prompt_tokens / elapsed_seconds,
                    "total_tps": (
                        prompt_tokens + completion_tokens
                    )
                    / elapsed_seconds,
                }
            )
        rows.append(row)
        print(json.dumps(row), flush=True)
        if not correct:
            with open(args.output, "w") as output:
                for completed_row in rows:
                    output.write(json.dumps(completed_row) + "\n")
            raise RuntimeError(
                "measured output did not match one or more expected markers; "
                f"partial results written to {args.output}"
            )
        time.sleep(args.round_wait)

    with open(args.output, "w") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
