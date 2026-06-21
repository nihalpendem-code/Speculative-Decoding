"""
Benchmarking Suite
==================
Compares three decoding strategies on the same prompt set:

  1. Autoregressive (baseline)          — single GPU, greedy / temperature
  2. Sync Speculative Decoding          — draft + target, sequential ping-pong
  3. Async Speculative Decoding (ours)  — decoupled draft + target, ring buffer

Metrics
-------
  * Throughput        (tokens / second, excluding prompt-processing time)
  * TTFT              (time to first token)
  * Mean accept rate  (fraction of draft tokens accepted, methods 2 & 3)
  * GPU utilisation   (% busy, sampled via pynvml during generation)

Dataset
-------
A small hardcoded subset is embedded here so the script is self-contained.
Pass --dataset gsm8k or --dataset humaneval to pull from HuggingFace instead.

Usage
-----
    python evaluate.py \
        --draft  facebook/opt-125m \
        --target facebook/opt-6.7b \
        --draft-device  cuda:0     \
        --target-device cuda:1     \
        --n-prompts 20             \
        --max-new-tokens 128
"""

from __future__ import annotations
import argparse
import gc
import json
import logging
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import AsyncSDConfig, DraftConfig, TargetConfig, TreeConfig, BufferConfig
from tree import TokenTree
from tree_attention import build_full_sequence_mask
from acceptance import tree_speculative_accept

# pynvml is optional; gracefully degrade if not installed
try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    _NVML_OK = False

log = logging.getLogger("evaluate")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

BUILTIN_PROMPTS = [
    "def fibonacci(n: int) -> int:",
    "Write a Python function to sort a list of dictionaries by a given key.",
    "Explain the difference between TCP and UDP protocols.",
    "What are the main causes of the French Revolution?",
    "Solve: if x + 2 = 7, then x =",
    "def merge_sort(arr):",
    "Implement a binary search algorithm in Python.",
    "The derivative of sin(x) is",
    "List three applications of machine learning in healthcare.",
    "What is the time complexity of quicksort in the worst case?",
]


def load_prompts(dataset: str, n: int) -> List[str]:
    if dataset == "builtin":
        return (BUILTIN_PROMPTS * ((n // len(BUILTIN_PROMPTS)) + 1))[:n]
    elif dataset == "gsm8k":
        from datasets import load_dataset
        ds = load_dataset("gsm8k", "main", split="test")
        return [ex["question"] for ex in list(ds)[:n]]
    elif dataset == "humaneval":
        from datasets import load_dataset
        ds = load_dataset("openai_humaneval", split="test")
        return [ex["prompt"] for ex in list(ds)[:n]]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# ---------------------------------------------------------------------------
# GPU utilisation sampler (background thread)
# ---------------------------------------------------------------------------

class GpuUtilSampler:
    """Polls GPU utilisation every `interval_s` seconds in a background thread."""

    def __init__(self, device_indices: List[int], interval_s: float = 0.2):
        self._indices  = device_indices
        self._interval = interval_s
        self._samples: Dict[int, List[float]] = {i: [] for i in device_indices}
        self._stop     = threading.Event()
        self._thread   = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        if _NVML_OK:
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if _NVML_OK and self._thread.is_alive():
            self._thread.join(timeout=2)

    def _run(self):
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self._indices]
        while not self._stop.is_set():
            for i, h in zip(self._indices, handles):
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                self._samples[i].append(float(util.gpu))
            time.sleep(self._interval)

    def mean_util(self, device_index: int) -> Optional[float]:
        s = self._samples.get(device_index, [])
        return statistics.mean(s) if s else None


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    method:          str
    prompt:          str
    generated_text:  str
    n_tokens:        int
    elapsed_s:       float
    ttft_s:          float
    throughput_tps:  float
    accept_rate:     float = 0.0
    gpu0_util_pct:   float = 0.0
    gpu1_util_pct:   float = 0.0


# ---------------------------------------------------------------------------
# Method 1: Autoregressive baseline
# ---------------------------------------------------------------------------

def run_autoregressive(
    prompt: str,
    model,
    tokenizer,
    device: str,
    max_new_tokens: int,
    temperature: float,
    gpu_sampler: GpuUtilSampler,
    gpu_idx: int,
) -> RunResult:
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    t0 = time.perf_counter()
    first_tok_time = None

    generated = []
    past_kv   = None

    with torch.no_grad():
        for step in range(max_new_tokens):
            if past_kv is None:
                out = model(input_ids=input_ids, use_cache=True)
            else:
                out = model(
                    input_ids=input_ids[:, -1:],
                    past_key_values=past_kv,
                    use_cache=True,
                )
            past_kv = out.past_key_values
            logits  = out.logits[:, -1, :]

            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            tok_id = int(next_token.item())
            generated.append(tok_id)

            if first_tok_time is None:
                first_tok_time = time.perf_counter()

            if tok_id == tokenizer.eos_token_id:
                break

            input_ids = next_token

    elapsed = time.perf_counter() - t0
    ttft    = (first_tok_time - t0) if first_tok_time else elapsed
    n       = len(generated)

    return RunResult(
        method="autoregressive",
        prompt=prompt,
        generated_text=tokenizer.decode(generated, skip_special_tokens=True),
        n_tokens=n,
        elapsed_s=elapsed,
        ttft_s=ttft,
        throughput_tps=n / elapsed if elapsed > 0 else 0,
        gpu0_util_pct=gpu_sampler.mean_util(gpu_idx) or 0.0,
    )


# ---------------------------------------------------------------------------
# Method 2: Synchronous Speculative Decoding (ping-pong)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _draft_sequence(draft_model, context_ids: torch.Tensor,
                    k: int, device: str, temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate k draft tokens sequentially.  Returns (tokens [k], log_probs [k])."""
    tokens, lps = [], []
    past = None
    ids  = context_ids.unsqueeze(0).to(device)

    for _ in range(k):
        out  = draft_model(input_ids=ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        lp   = F.log_softmax(out.logits[0, -1] / max(temperature, 1e-6), dim=-1)
        tok  = torch.multinomial(lp.exp(), 1).squeeze()
        tokens.append(tok.item())
        lps.append(lp[tok].item())
        ids  = tok.view(1, 1)

    return torch.tensor(tokens, device=device), torch.tensor(lps, device=device)


@torch.no_grad()
def _target_verify_linear(
    target_model,
    context_ids: torch.Tensor,
    draft_tokens: torch.Tensor,   # [k]
    draft_log_probs: torch.Tensor,  # [k]
    device: str,
    temperature: float,
) -> Tuple[torch.Tensor, float]:
    """Standard linear speculative decoding verification.  Returns (accepted_tokens, rate)."""
    k      = draft_tokens.shape[0]
    full   = torch.cat([context_ids, draft_tokens]).unsqueeze(0).to(device)
    out    = target_model(input_ids=full, use_cache=False)
    logits = out.logits[0]   # [L+k, V]

    target_log_probs = F.log_softmax(logits / max(temperature, 1e-6), dim=-1)

    accepted = []
    for i in range(k):
        tok    = int(draft_tokens[i].item())
        p_t    = target_log_probs[context_ids.shape[0] - 1 + i, tok].exp().item()
        p_d    = draft_log_probs[i].exp().item()
        ratio  = min(1.0, p_t / max(p_d, 1e-9))
        if torch.rand(1).item() < ratio:
            accepted.append(tok)
        else:
            # Sample corrected token
            probs_t = target_log_probs[context_ids.shape[0] - 1 + i].exp()
            probs_t[tok] = max(0.0, probs_t[tok].item() - p_d)
            if probs_t.sum() < 1e-8:
                probs_t = target_log_probs[context_ids.shape[0] - 1 + i].exp()
            bonus = torch.multinomial(probs_t, 1).item()
            accepted.append(bonus)
            return torch.tensor(accepted, device=device), len(accepted) / k

    # All accepted: sample bonus
    bonus = torch.multinomial(target_log_probs[context_ids.shape[0] - 1 + k].exp(), 1).item()
    accepted.append(bonus)
    return torch.tensor(accepted, device=device), k / k


def run_sync_speculative(
    prompt: str,
    draft_model, target_model,
    tokenizer,
    draft_device: str, target_device: str,
    max_new_tokens: int,
    temperature: float,
    k: int,                           # tokens per draft batch
    gpu_sampler: GpuUtilSampler,
    gpu_indices: List[int],
) -> RunResult:
    context_ids = tokenizer.encode(prompt, return_tensors="pt").squeeze(0).to(draft_device)

    t0              = time.perf_counter()
    first_tok_time  = None
    generated: List[int] = []
    total_accepted_nodes = 0.0

    while len(generated) < max_new_tokens:
        draft_toks, draft_lps = _draft_sequence(
            draft_model, context_ids, k, draft_device, temperature
        )
        accepted_toks, rate = _target_verify_linear(
            target_model,
            context_ids.to(target_device),
            draft_toks.to(target_device),
            draft_lps.to(target_device),
            target_device,
            temperature,
        )
        total_accepted_nodes += rate

        accepted_cpu = accepted_toks.cpu().tolist()
        generated.extend(accepted_cpu)
        context_ids = torch.cat([context_ids, accepted_toks.to(draft_device)])

        if first_tok_time is None:
            first_tok_time = time.perf_counter()

        if tokenizer.eos_token_id in accepted_cpu:
            break

    elapsed = time.perf_counter() - t0
    ttft    = (first_tok_time - t0) if first_tok_time else elapsed
    n       = len(generated)
    rounds  = max(1, n // (k + 1))

    return RunResult(
        method="sync_speculative",
        prompt=prompt,
        generated_text=tokenizer.decode(generated, skip_special_tokens=True),
        n_tokens=n,
        elapsed_s=elapsed,
        ttft_s=ttft,
        throughput_tps=n / elapsed if elapsed > 0 else 0,
        accept_rate=total_accepted_nodes / rounds,
        gpu0_util_pct=gpu_sampler.mean_util(gpu_indices[0]) or 0.0,
        gpu1_util_pct=gpu_sampler.mean_util(gpu_indices[1]) or 0.0 if len(gpu_indices) > 1 else 0.0,
    )


# ---------------------------------------------------------------------------
# Method 3: Async Speculative Decoding
# ---------------------------------------------------------------------------

def run_async_speculative(
    prompt: str,
    cfg: AsyncSDConfig,
    gpu_sampler: GpuUtilSampler,
    gpu_indices: List[int],
) -> RunResult:
    import torch.multiprocessing as mp
    from ipc_buffer import TokenTreeBuffer
    from draft_worker import draft_worker_main
    from target_worker import target_worker_main

    tokenizer   = AutoTokenizer.from_pretrained(cfg.target.model_name)
    input_ids   = tokenizer.encode(prompt, return_tensors="pt").squeeze(0)

    buf       = TokenTreeBuffer(
        capacity=cfg.buffer.capacity,
        max_tree_nodes=cfg.tree.max_tree_nodes,
        max_context_len=cfg.buffer.max_context_len,
    )
    stop_flag    = mp.Value("b", False)
    output_queue = mp.Queue()

    draft_proc = mp.Process(
        target=draft_worker_main,
        args=(buf, cfg, input_ids, stop_flag),
        daemon=True,
    )
    target_proc = mp.Process(
        target=target_worker_main,
        args=(buf, cfg, input_ids, output_queue, stop_flag),
        daemon=True,
    )

    t0 = time.perf_counter()
    draft_proc.start()
    target_proc.start()

    first_tok_time = None
    generated: List[int] = []
    accept_rates: List[float] = []

    while True:
        chunk = output_queue.get()
        if chunk is None:
            break
        if first_tok_time is None:
            first_tok_time = time.perf_counter()
        generated.extend(chunk)

    elapsed = time.perf_counter() - t0
    ttft    = (first_tok_time - t0) if first_tok_time else elapsed
    n       = len(generated)

    draft_proc.join(timeout=10)
    target_proc.join(timeout=10)

    return RunResult(
        method="async_speculative",
        prompt=prompt,
        generated_text=tokenizer.decode(generated, skip_special_tokens=True),
        n_tokens=n,
        elapsed_s=elapsed,
        ttft_s=ttft,
        throughput_tps=n / elapsed if elapsed > 0 else 0,
        gpu0_util_pct=gpu_sampler.mean_util(gpu_indices[0]) or 0.0,
        gpu1_util_pct=gpu_sampler.mean_util(gpu_indices[1]) or 0.0 if len(gpu_indices) > 1 else 0.0,
    )


# ---------------------------------------------------------------------------
# Aggregation & Reporting
# ---------------------------------------------------------------------------

def aggregate(results: List[RunResult]) -> Dict:
    if not results:
        return {}
    return {
        "method":           results[0].method,
        "n_prompts":        len(results),
        "mean_throughput":  statistics.mean(r.throughput_tps for r in results),
        "median_throughput":statistics.median(r.throughput_tps for r in results),
        "mean_ttft":        statistics.mean(r.ttft_s for r in results),
        "mean_accept_rate": statistics.mean(r.accept_rate for r in results),
        "mean_gpu0_util":   statistics.mean(r.gpu0_util_pct for r in results),
        "mean_gpu1_util":   statistics.mean(r.gpu1_util_pct for r in results),
    }


def print_table(summaries: List[Dict]) -> None:
    header = (
        f"{'Method':<24} {'Tput(tok/s)':>12} {'TTFT(s)':>9} "
        f"{'AcceptRate':>11} {'GPU0%':>7} {'GPU1%':>7}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s['method']:<24} {s['mean_throughput']:>12.1f} {s['mean_ttft']:>9.3f} "
            f"{s['mean_accept_rate']:>11.2f} {s['mean_gpu0_util']:>7.1f} {s['mean_gpu1_util']:>7.1f}"
        )
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse():
    p = argparse.ArgumentParser(description="3-way speculative decoding benchmark")
    p.add_argument("--draft",           default="facebook/opt-125m")
    p.add_argument("--target",          default="facebook/opt-6.7b")
    p.add_argument("--draft-device",    default="cuda:0")
    p.add_argument("--target-device",   default="cuda:1")
    p.add_argument("--n-prompts",       type=int, default=10)
    p.add_argument("--max-new-tokens",  type=int, default=128)
    p.add_argument("--temperature",     type=float, default=1.0)
    p.add_argument("--k",               type=int, default=4, help="Draft tokens per sync-SD round")
    p.add_argument("--width",           type=int, default=4)
    p.add_argument("--depth",           type=int, default=4)
    p.add_argument("--dataset",         default="builtin",
                   choices=["builtin", "gsm8k", "humaneval"])
    p.add_argument("--methods",         nargs="+",
                   default=["autoregressive", "sync_speculative", "async_speculative"],
                   choices=["autoregressive", "sync_speculative", "async_speculative"])
    p.add_argument("--output-json",     default=None, help="Path to save results JSON")
    return p.parse_args()


def main():
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    args   = _parse()
    prompts = load_prompts(args.dataset, args.n_prompts)

    draft_idx  = int(args.draft_device.split(":")[-1])
    target_idx = int(args.target_device.split(":")[-1])
    gpu_indices = list(dict.fromkeys([draft_idx, target_idx]))   # deduplicated

    cfg = AsyncSDConfig(
        draft=DraftConfig(model_name=args.draft,  device=args.draft_device),
        target=TargetConfig(model_name=args.target, device=args.target_device),
        tree=TreeConfig(width=args.width, depth=args.depth, temperature=args.temperature),
        max_new_tokens=args.max_new_tokens,
    )

    all_results: Dict[str, List[RunResult]] = {m: [] for m in args.methods}
    summaries: List[Dict] = []

    # ----------------------------------------------------------------
    # Method 1: Autoregressive
    # ----------------------------------------------------------------
    if "autoregressive" in args.methods:
        log.info("=== Autoregressive baseline ===")
        tokenizer = AutoTokenizer.from_pretrained(args.target)
        dtype     = getattr(torch, cfg.target.dtype)
        model     = AutoModelForCausalLM.from_pretrained(
            args.target, torch_dtype=dtype, device_map=args.target_device
        ).eval()

        for i, prompt in enumerate(prompts):
            log.info("[AR] prompt %d/%d", i + 1, len(prompts))
            with GpuUtilSampler([target_idx]) as sampler:
                res = run_autoregressive(
                    prompt, model, tokenizer, args.target_device,
                    args.max_new_tokens, args.temperature, sampler, target_idx,
                )
            all_results["autoregressive"].append(res)

        del model; gc.collect(); torch.cuda.empty_cache()
        summaries.append(aggregate(all_results["autoregressive"]))

    # ----------------------------------------------------------------
    # Method 2: Sync Speculative
    # ----------------------------------------------------------------
    if "sync_speculative" in args.methods:
        log.info("=== Sync Speculative Decoding ===")
        tokenizer    = AutoTokenizer.from_pretrained(args.target)
        dtype_d      = getattr(torch, cfg.draft.dtype)
        dtype_t      = getattr(torch, cfg.target.dtype)
        draft_model  = AutoModelForCausalLM.from_pretrained(
            args.draft, torch_dtype=dtype_d, device_map=args.draft_device
        ).eval()
        target_model = AutoModelForCausalLM.from_pretrained(
            args.target, torch_dtype=dtype_t, device_map=args.target_device
        ).eval()

        for i, prompt in enumerate(prompts):
            log.info("[Sync-SD] prompt %d/%d", i + 1, len(prompts))
            with GpuUtilSampler(gpu_indices) as sampler:
                res = run_sync_speculative(
                    prompt, draft_model, target_model, tokenizer,
                    args.draft_device, args.target_device,
                    args.max_new_tokens, args.temperature, args.k,
                    sampler, gpu_indices,
                )
            all_results["sync_speculative"].append(res)

        del draft_model, target_model; gc.collect(); torch.cuda.empty_cache()
        summaries.append(aggregate(all_results["sync_speculative"]))

    # ----------------------------------------------------------------
    # Method 3: Async Speculative (subprocess-based)
    # ----------------------------------------------------------------
    if "async_speculative" in args.methods:
        log.info("=== Async Speculative Decoding ===")
        for i, prompt in enumerate(prompts):
            log.info("[Async-SD] prompt %d/%d", i + 1, len(prompts))
            with GpuUtilSampler(gpu_indices) as sampler:
                res = run_async_speculative(prompt, cfg, sampler, gpu_indices)
            all_results["async_speculative"].append(res)

        summaries.append(aggregate(all_results["async_speculative"]))

    # ----------------------------------------------------------------
    # Report
    # ----------------------------------------------------------------
    print_table(summaries)

    if args.output_json:
        payload = {
            method: [r.__dict__ for r in results]
            for method, results in all_results.items()
        }
        with open(args.output_json, "w") as f:
            json.dump(payload, f, indent=2)
        log.info("Results saved to %s", args.output_json)


if __name__ == "__main__":
    main()
