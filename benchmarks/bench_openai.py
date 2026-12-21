#!/usr/bin/env python3
"""OpenAI-compatible load benchmark supporting /v1/chat/completions (TensorFold & vLLM)."""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT_SEED = (
    "You are a careful assistant. Explain, step by step, how lossless compression "
    "of BF16 model weights differs from quantization, and why the distinction "
    "matters when serving a large mixture-of-experts model on a memory-limited GPU. "
)


def gpu_info() -> dict:
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if q.returncode == 0 and q.stdout.strip():
            name, total, used = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
            return {"name": name, "mem_total_mib": int(total), "mem_used_mib": int(used)}
    except Exception:
        pass
    return {}


def stream_chat(url: str, api_key: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage_tokens = j["usage"].get("completion_tokens")
            for ch in j.get("choices", []):
                delta = ch.get("delta") or {}
                text = ch.get("text") or delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    chunks += 1
                    if t_first is None:
                        t_first = time.perf_counter()
    t_end = time.perf_counter()
    tokens = usage_tokens or chunks
    ttft = (t_first - t0) if t_first else (t_end - t0)
    decode = (t_end - t_first) if t_first else 0.0
    return {"tokens": tokens, "ttft_s": ttft, "decode_s": decode, "total_s": t_end - t0}


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--requests-per-level", type=int, default=0)
    ap.add_argument("--prompt-chars", type=int, default=2000)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--api-key", default="x")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    url = args.base_url.rstrip("/") + "/chat/completions"
    prompt = (PROMPT_SEED * (args.prompt_chars // len(PROMPT_SEED) + 1))[: args.prompt_chars]
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": bool(args.thinking)},
    }

    def one():
        return stream_chat(url, args.api_key, payload, args.timeout)

    w = one()
    print(f"warmup: {w['tokens']} tok, TTFT={w['ttft_s']*1000:.1f}ms", flush=True)

    levels = []
    for conc in args.concurrency:
        n = args.requests_per_level or max(2, 2 * conc)
        mem_before = gpu_info().get("mem_used_mib")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            results = list(pool.map(lambda _: one(), range(n)))
        wall = time.perf_counter() - t0
        mem_after = gpu_info().get("mem_used_mib")
        toks = sum(r["tokens"] for r in results)
        ttft_med = 1000 * statistics.median(r["ttft_s"] for r in results)
        tpot_med = 1000 * statistics.median(r["decode_s"] / max(1, r["tokens"] - 1) for r in results)
        level = {
            "concurrency": conc,
            "requests": n,
            "wall_s": wall,
            "output_tokens": toks,
            "output_tok_s": toks / wall,
            "request_s": n / wall,
            "ttft_ms": {"median": ttft_med, "p90": 1000 * (pct([r["ttft_s"] for r in results], 90) or 0)},
            "tpot_ms": {"median": tpot_med},
            "gpu_mem_before_mib": mem_before,
            "gpu_mem_after_mib": mem_after,
        }
        levels.append(level)
        print(
            f"conc {conc:2d} · {n:2d} req · {level['output_tok_s']:7.2f} tok/s · "
            f"TTFT {ttft_med:7.1f} ms · TPOT {tpot_med:6.2f} ms · {level['request_s']:.2f} req/s",
            flush=True,
        )

    doc = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
        "gpu": gpu_info(),
        "server": {"base_url": args.base_url, "model": args.model, "thinking": bool(args.thinking)},
        "config": {"max_tokens": args.max_tokens, "prompt_chars": args.prompt_chars},
        "levels": levels,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
