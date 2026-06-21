"""
Async Speculative Decoding — Orchestrator
==========================================
Launches the draft and target workers as separate processes.

Ring buffer selection
---------------------
  Default:      CPU-pinned shared memory (TokenTreeBuffer) — always works.
  --cuda-ring:  GPU-resident ring buffer (CudaIPCBuffer) — requires the
                compiled CUDA extension (python csrc/setup.py build_ext --inplace)
                and P2P/NVLink capable GPUs.

Usage
-----
    python main.py --prompt "def fibonacci(n):" \\
                   --draft  facebook/opt-125m    \\
                   --target facebook/opt-6.7b    \\
                   --max-new-tokens 200

    # LLaMA models (recommended — full tree attention support)
    python main.py --draft  meta-llama/Llama-3.2-1B \\
                   --target meta-llama/Llama-3.1-8B  \\
                   --draft-device cuda:0 --target-device cuda:1

    # GPU ring buffer (requires built CUDA extension)
    python main.py --cuda-ring ...

    # Single-GPU smoke test (both models on cuda:0)
    python main.py --draft-device cuda:0 --target-device cuda:0
"""

from __future__ import annotations
import argparse
import logging
import time
from typing import List, Optional

import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer

from config import AsyncSDConfig, DraftConfig, TargetConfig, TreeConfig, BufferConfig
from ipc_buffer import TokenTreeBuffer, make_buffer
from draft_worker import draft_worker_main
from target_worker import target_worker_main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Process entry-points (must be module-level for mp.spawn pickle)
# ---------------------------------------------------------------------------

def _draft_entry(rank, buffer, cfg, initial_context, stop_flag):
    draft_worker_main(buffer, cfg, initial_context, stop_flag)


def _target_entry(rank, buffer, cfg, initial_context, output_queue, stop_flag):
    target_worker_main(buffer, cfg, initial_context, output_queue, stop_flag)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_async_sd(prompt: str, cfg: AsyncSDConfig, use_cuda_ring: bool = False) -> str:
    mp.set_start_method("spawn", force=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.target.model_name)
    input_ids = tokenizer.encode(prompt, return_tensors="pt").squeeze(0)

    log.info("Prompt:  %d tokens", input_ids.shape[0])
    log.info("Draft:   %s on %s", cfg.draft.model_name,  cfg.draft.device)
    log.info("Target:  %s on %s", cfg.target.model_name, cfg.target.device)

    # ----------------------------------------------------------------
    # Build ring buffer in the main process.
    # • TokenTreeBuffer: shared CPU pinned tensors — workers use it as-is.
    # • CudaIPCBuffer  : allocates GPU memory here; workers call
    #   init_in_worker() to open the IPC handle in their CUDA context.
    # ----------------------------------------------------------------
    producer_device_idx = int(cfg.draft.device.split(":")[-1])
    buf = make_buffer(
        capacity=cfg.buffer.capacity,
        max_tree_nodes=cfg.tree.max_tree_nodes,
        max_context_len=cfg.buffer.max_context_len,
        producer_device=producer_device_idx,
        force_cpu=not use_cuda_ring,
    )
    log.info("Buffer:  %s", type(buf).__name__)

    stop_flag    = mp.Value("b", False)
    output_queue: mp.Queue = mp.Queue()

    draft_proc = mp.Process(
        target=_draft_entry,
        args=(0, buf, cfg, input_ids, stop_flag),
        daemon=True,
    )
    target_proc = mp.Process(
        target=_target_entry,
        args=(0, buf, cfg, input_ids, output_queue, stop_flag),
        daemon=True,
    )

    t_start = time.perf_counter()
    draft_proc.start()
    target_proc.start()
    log.info("Workers launched — waiting for tokens …")

    generated_ids: List[int]       = []
    first_token_time: Optional[float] = None

    while True:
        chunk = output_queue.get()
        if chunk is None:
            break
        if first_token_time is None:
            first_token_time = time.perf_counter()
        generated_ids.extend(chunk)
        print(tokenizer.decode(chunk, skip_special_tokens=True), end="", flush=True)

    print()

    elapsed = time.perf_counter() - t_start
    ttft    = (first_token_time - t_start) if first_token_time else elapsed

    log.info("─" * 56)
    log.info("Generated  : %d tokens", len(generated_ids))
    log.info("Wall time  : %.2f s",    elapsed)
    log.info("TTFT       : %.3f s",    ttft)
    log.info("Throughput : %.1f tok/s", len(generated_ids) / elapsed if elapsed else 0)
    log.info("─" * 56)

    draft_proc.join(timeout=10)
    target_proc.join(timeout=10)

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous Async Speculative Decoding")
    p.add_argument("--prompt",         default="def fibonacci(n):")
    p.add_argument("--draft",          default="facebook/opt-125m")
    p.add_argument("--target",         default="facebook/opt-6.7b")
    p.add_argument("--draft-device",   default="cuda:0")
    p.add_argument("--target-device",  default="cuda:1")
    p.add_argument("--max-new-tokens", type=int,   default=200)
    p.add_argument("--width",          type=int,   default=4)
    p.add_argument("--depth",          type=int,   default=4)
    p.add_argument("--temperature",    type=float, default=1.0)
    p.add_argument("--buffer-capacity",type=int,   default=16)
    p.add_argument("--cuda-ring",      action="store_true",
                   help="Use GPU-resident ring buffer (requires compiled CUDA extension + NVLink)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()

    cfg = AsyncSDConfig(
        draft=DraftConfig(model_name=args.draft,  device=args.draft_device),
        target=TargetConfig(model_name=args.target, device=args.target_device),
        tree=TreeConfig(
            width=args.width,
            depth=args.depth,
            temperature=args.temperature,
        ),
        buffer=BufferConfig(capacity=args.buffer_capacity),
        max_new_tokens=args.max_new_tokens,
    )

    run_async_sd(args.prompt, cfg, use_cuda_ring=args.cuda_ring)
