"""
Draft Worker Process
====================
Runs on a secondary GPU (cuda:0 by default).

Loop
----
1. Check acceptance channel for a new verified prefix.
   If one arrived, update our local context and prune / rebuild the KV cache.

2. Build a token TREE by expanding the draft model width-first:
   - One forward pass for the current context → logits → top-K tokens (level 1)
   - Re-use the prefix KV cache for all level-1 tokens, producing level-2 logits
   - Continue for `tree.depth` levels
   Total nodes: width + width² + … + width^depth

3. Push the tree into the ring buffer.
   Block if the buffer is full (back-pressure from the target).

KV-cache reuse
--------------
When the target accepts tokens that extend our current prefix (the common case),
we do NOT need to recompute the full KV cache.  We advance the cached KV state
by running the *newly accepted tokens* through the model instead.

When the accepted prefix diverges (rare: the target rejected the entire tree and
sampled a different token), we recompute from scratch from the accepted prefix
length → just rebuild from the last context we have stored.
"""

from __future__ import annotations
import os
import time
import logging
from typing import Optional, List, Tuple, Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import AsyncSDConfig, TreeConfig
from tree import TokenTree
from ipc_buffer import TokenTreeBuffer

log = logging.getLogger("draft")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_model(cfg: AsyncSDConfig):
    dtype  = getattr(torch, cfg.draft.dtype)
    device = cfg.draft.device
    log.info("Draft: loading %s on %s …", cfg.draft.model_name, device)
    tok = AutoTokenizer.from_pretrained(cfg.draft.model_name)
    mdl = AutoModelForCausalLM.from_pretrained(
        cfg.draft.model_name,
        torch_dtype=dtype,
        device_map=device,
        low_cpu_mem_usage=True,
    )
    mdl.eval()
    return tok, mdl


# ---------------------------------------------------------------------------
# Token tree construction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _build_tree(
    model,
    context_ids: torch.Tensor,       # [L] on the draft device
    prefix_kv: Any,                  # past_key_values for the prefix
    cfg: TreeConfig,
    device: str,
    dtype: torch.dtype,
) -> Tuple[TokenTree, Any]:
    """
    BFS tree expansion.

    Each frontier entry is (node_index, parent_kv).
    We keep the KV cache per node so that extending from depth d to d+1
    costs only one token per node rather than the full prefix.
    """
    width = cfg.width
    depth = cfg.depth
    temp  = max(cfg.temperature, 1e-6)

    token_ids_list:      List[int]   = []
    parent_ids_list:     List[int]   = []
    draft_log_probs_list: List[float] = []

    # ------------------------------------------------------------------
    # Level 0: run the prefix (or reuse cached KV)
    # ------------------------------------------------------------------
    if prefix_kv is None:
        out      = model(
            input_ids=context_ids.unsqueeze(0),
            use_cache=True,
        )
        prefix_kv = out.past_key_values
        logits    = out.logits[0, -1, :]           # [V]
    else:
        # prefix_kv already covers the full context — just take its final logits
        # by running one dummy forward with the last token (cheap: 1-token pass)
        out   = model(
            input_ids=context_ids[-1:].unsqueeze(0),
            past_key_values=_trim_kv(prefix_kv, context_ids.shape[0] - 1),
            use_cache=True,
        )
        logits    = out.logits[0, -1, :]
        prefix_kv = out.past_key_values

    log_probs = F.log_softmax(logits / temp, dim=-1)
    top_lp, top_tok = torch.topk(log_probs, width)

    # Level-1 roots
    frontier: List[Tuple[int, Any]] = []    # (node_idx, kv_after_this_node)
    for k in range(width):
        nidx = len(token_ids_list)
        token_ids_list.append(int(top_tok[k].item()))
        parent_ids_list.append(-1)
        draft_log_probs_list.append(float(top_lp[k].item()))
        frontier.append((nidx, prefix_kv))

    # ------------------------------------------------------------------
    # Levels 1 … depth-1
    # ------------------------------------------------------------------
    for _d in range(1, depth):
        new_frontier: List[Tuple[int, Any]] = []
        for parent_nidx, parent_kv in frontier:
            parent_tok = token_ids_list[parent_nidx]
            out = model(
                input_ids=torch.tensor([[parent_tok]], device=device, dtype=torch.long),
                past_key_values=parent_kv,
                use_cache=True,
            )
            logits  = out.logits[0, -1, :]
            child_kv = out.past_key_values

            log_probs  = F.log_softmax(logits / temp, dim=-1)
            top_lp, top_tok = torch.topk(log_probs, width)

            for k in range(width):
                nidx = len(token_ids_list)
                token_ids_list.append(int(top_tok[k].item()))
                parent_ids_list.append(parent_nidx)
                draft_log_probs_list.append(float(top_lp[k].item()))
                new_frontier.append((nidx, child_kv))

        frontier = new_frontier

    return TokenTree(
        token_ids       = torch.tensor(token_ids_list,       dtype=torch.long,   device=device),
        parent_ids      = torch.tensor(parent_ids_list,      dtype=torch.int32,  device=device),
        draft_log_probs = torch.tensor(draft_log_probs_list, dtype=torch.float32, device=device),
        context_ids     = context_ids.cpu(),
    ), prefix_kv


def _trim_kv(past_kv, seq_len: int):
    """Trim KV cache to the first `seq_len` positions (for prefix reuse)."""
    if past_kv is None:
        return None
    return tuple(
        tuple(t[:, :, :seq_len, :] for t in layer)
        for layer in past_kv
    )


# ---------------------------------------------------------------------------
# Incremental KV cache advancement
# ---------------------------------------------------------------------------

@torch.no_grad()
def _advance_kv(model, current_ids: torch.Tensor, new_ids: torch.Tensor,
                prefix_kv, device: str, dtype: torch.dtype):
    """
    Extend `prefix_kv` by running `new_ids` through the model one token at a time.
    Returns the updated KV cache.
    """
    kv = prefix_kv
    for tok in new_ids:
        out = model(
            input_ids=tok.view(1, 1).to(device),
            past_key_values=kv,
            use_cache=True,
        )
        kv = out.past_key_values
    return kv


# ---------------------------------------------------------------------------
# Main draft loop
# ---------------------------------------------------------------------------

def draft_worker_main(
    buffer: TokenTreeBuffer,
    cfg: AsyncSDConfig,
    initial_context: torch.Tensor,   # [L] CPU tensor
    stop_flag: "mp.Value",           # shared bool: set True to terminate
) -> None:
    """
    Entry point for the draft worker process (called via mp.spawn).
    """
    # Each spawned process must re-establish its CUDA device
    device = cfg.draft.device
    device_idx = int(device.split(":")[-1])
    torch.cuda.set_device(device)
    dtype  = getattr(torch, cfg.draft.dtype)

    logging.basicConfig(level=logging.INFO, format="[draft] %(message)s")

    # Open the GPU IPC ring handle in this process's CUDA context (no-op for CPU buffer)
    buffer.init_in_worker(device_idx)

    tok, model = _load_model(cfg)

    context_ids: torch.Tensor = initial_context.to(device)
    prefix_kv   = None                # KV cache for context_ids

    trees_pushed  = 0
    trees_dropped = 0

    log.info("Draft loop starting — tree width=%d depth=%d",
             cfg.tree.width, cfg.tree.depth)

    while not stop_flag.value:
        # ----------------------------------------------------------------
        # 1. Check for a new verified prefix from the target
        # ----------------------------------------------------------------
        accepted = buffer.recv_acceptance()
        if accepted is not None:
            accepted = accepted.to(device)
            old_len = context_ids.shape[0]
            new_len = accepted.shape[0]

            if new_len > old_len and torch.equal(context_ids, accepted[:old_len]):
                # Fast path: target accepted an extension of our context
                new_toks = accepted[old_len:]
                prefix_kv = _advance_kv(model, context_ids, new_toks,
                                        prefix_kv, device, dtype)
            else:
                # Slow path: diverged — recompute KV from scratch
                prefix_kv = None

            context_ids = accepted

        # Check termination condition
        if context_ids.shape[0] >= cfg.buffer.max_context_len - cfg.tree.depth:
            time.sleep(0.005)
            continue

        # ----------------------------------------------------------------
        # 2. Build the token tree
        # ----------------------------------------------------------------
        t0 = time.perf_counter()
        tree, prefix_kv = _build_tree(
            model, context_ids, prefix_kv, cfg.tree, device, dtype
        )
        build_ms = (time.perf_counter() - t0) * 1000

        # Trim tree to max_tree_nodes
        if tree.num_nodes > cfg.tree.max_tree_nodes:
            tree = TokenTree(
                token_ids       = tree.token_ids[:cfg.tree.max_tree_nodes],
                parent_ids      = tree.parent_ids[:cfg.tree.max_tree_nodes],
                draft_log_probs = tree.draft_log_probs[:cfg.tree.max_tree_nodes],
                context_ids     = tree.context_ids,
            )

        # ----------------------------------------------------------------
        # 3. Push to the ring buffer
        # ----------------------------------------------------------------
        ok = buffer.push(tree.cpu(), timeout=0.5)
        if ok:
            trees_pushed += 1
            if trees_pushed % 50 == 0:
                log.info("Pushed %d trees (dropped %d) | last build %.1f ms | qsize %d",
                         trees_pushed, trees_dropped, build_ms, buffer.qsize())
        else:
            trees_dropped += 1
            time.sleep(0.001)   # buffer full → brief back-off

    log.info("Draft worker exiting. Total pushed=%d dropped=%d",
             trees_pushed, trees_dropped)
