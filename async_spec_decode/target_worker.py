"""
Target Worker Process
=====================

Three verification strategies, picked automatically at load time:

  1. _verify_tree_with_kv      — preferred for LLaMA/Mistral/Qwen etc.
     Runs only the N tree tokens with the prefix KV cache.
     Requires `attn_implementation="eager"` so HuggingFace passes the 4D
     float attention_mask directly to the attention kernel instead of
     converting it to a boolean 2D padding mask.

  2. _verify_tree_full         — fallback for (1) when the model does NOT
     support eager attention (e.g. older OPT, GPT-2, BLOOM).
     Runs the full [prefix ‖ tree] sequence with the tree attention mask.
     Recomputes prefix attention every call — correct but slower.

  3. _verify_tree_via_kv_sharing — always-correct fallback for models that
     reject a 4D float attention_mask entirely (some OPT variants).
     Runs one forward pass per tree node with the exact ancestor KV cache.
     O(N) calls but each is 1-token-with-KV-cache (cheap).

Logit-gathering — the key correctness invariant
-------------------------------------------------
out.logits[j] predicts the NEXT token AFTER position j.
For ACCEPTING tree node i we need the prediction at i's PARENT position:
    • root nodes (parent = -1):   prefix_last_logit   (saved from prefix run)
    • non-root i with parent p:   out.logits[p]       (tree-local index)

The helper _gather_by_parent() implements this mapping for all strategies.
"""

from __future__ import annotations
import logging
import time
from typing import Optional, Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import AsyncSDConfig
from tree import TokenTree, contexts_equal
from tree_attention import build_tree_mask, build_full_sequence_mask
from acceptance import tree_speculative_accept
from ipc_buffer import TokenTreeBuffer

log = logging.getLogger("target")

# Model families that accept a 4D float attention_mask in eager mode
_EAGER_MODEL_TYPES = {
    "llama", "mistral", "qwen2", "qwen2_moe", "falcon", "phi", "phi3",
    "gemma", "gemma2", "cohere", "dbrx", "starcoder2", "yi",
}


# ---------------------------------------------------------------------------
# Model loading — detect 4D-mask support at load time
# ---------------------------------------------------------------------------

def _load_model(cfg: AsyncSDConfig) -> Tuple[Any, bool]:
    """
    Returns (model, supports_4d_mask).
    supports_4d_mask=True → strategy 1 or 2 may be used.
    supports_4d_mask=False → must fall back to strategy 3.
    """
    dtype  = getattr(torch, cfg.target.dtype)
    device = cfg.target.device
    log.info("Target: loading %s on %s …", cfg.target.model_name, device)

    AutoTokenizer.from_pretrained(cfg.target.model_name)  # warm up tokenizer cache

    # Attempt eager attention (required for 4D mask path)
    try:
        mdl = AutoModelForCausalLM.from_pretrained(
            cfg.target.model_name,
            torch_dtype=dtype,
            device_map=device,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
        model_type = getattr(mdl.config, "model_type", "").lower()
        supports_4d = model_type in _EAGER_MODEL_TYPES
        log.info("Loaded with eager attention. 4D mask: %s (model_type=%s)",
                 supports_4d, model_type)
    except (TypeError, ValueError, AttributeError):
        mdl = AutoModelForCausalLM.from_pretrained(
            cfg.target.model_name,
            torch_dtype=dtype,
            device_map=device,
            low_cpu_mem_usage=True,
        )
        supports_4d = False
        log.info("Loaded without eager attention (model does not support it). "
                 "Using KV-sharing fallback.")

    mdl.eval()
    return mdl, supports_4d


# ---------------------------------------------------------------------------
# Prefix KV-cache helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _build_prefix_kv(
    model, context_ids: torch.Tensor, device: str
) -> Tuple[Any, torch.Tensor]:
    """Run the full context, return (past_kv, last_logit [V])."""
    out = model(
        input_ids=context_ids.unsqueeze(0).to(device),
        use_cache=True,
    )
    return out.past_key_values, out.logits[0, -1, :]


@torch.no_grad()
def _extend_prefix_kv(
    model, prefix_kv, new_tokens: torch.Tensor, device: str
) -> Tuple[Any, torch.Tensor]:
    """Extend KV cache with accepted tokens, return (past_kv, last_logit [V])."""
    out = model(
        input_ids=new_tokens.unsqueeze(0).to(device),
        past_key_values=prefix_kv,
        use_cache=True,
    )
    return out.past_key_values, out.logits[0, -1, :]


# ---------------------------------------------------------------------------
# Logit gathering — the core correctness fix
# ---------------------------------------------------------------------------

def _gather_by_parent(
    tree_logits: torch.Tensor,       # [N, V]  logit[i] = prediction AFTER node i
    prefix_last_logit: torch.Tensor, # [V]     prediction after last prefix token
    parent_ids: torch.Tensor,        # [N] int32
) -> torch.Tensor:
    """
    For each node i, return the logit that governs its acceptance:
      parent == -1  →  prefix_last_logit   (target prob of root tokens)
      parent == p   →  tree_logits[p]      (target prob of node i given path to p)
    """
    N      = tree_logits.shape[0]
    device = tree_logits.device
    # Default: every node uses prefix_last_logit (covers all roots)
    result = prefix_last_logit.to(device).unsqueeze(0).expand(N, -1).clone()
    non_root = (parent_ids >= 0)
    if non_root.any():
        result[non_root] = tree_logits[parent_ids[non_root].long()]
    return result   # [N, V]


# ---------------------------------------------------------------------------
# Strategy 1 — KV-cache + 4D tree-attention mask
# ---------------------------------------------------------------------------

@torch.no_grad()
def _verify_tree_with_kv(
    model,
    tree: TokenTree,
    prefix_kv,
    prefix_last_logit: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Fastest path. Runs only the N tree tokens with prefix KV + 4D mask.
    Requires model to accept a 4D float attention_mask additive bias.
    Returns [N, V] acceptance logits (gathered by parent position).
    """
    attn_mask = build_tree_mask(tree, device, dtype=dtype)  # [1,1,N,L+N]

    out = model(
        input_ids=tree.token_ids.to(device).unsqueeze(0),
        past_key_values=prefix_kv,
        attention_mask=attn_mask,
        use_cache=False,
    )
    return _gather_by_parent(out.logits[0], prefix_last_logit, tree.parent_ids.to(device))


# ---------------------------------------------------------------------------
# Strategy 2 — Full sequence + tree attention mask (no KV cache reuse)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _verify_tree_full(
    model,
    tree: TokenTree,
    prefix_last_logit: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Correct for all models that accept a 4D float attention_mask.
    Recomputes the prefix attention every call — slower than strategy 1.
    Returns [N, V] acceptance logits.
    """
    L  = tree.context_len
    N  = tree.num_nodes
    full_ids  = torch.cat([tree.context_ids, tree.token_ids]).to(device).unsqueeze(0)
    attn_mask = build_full_sequence_mask(tree, device, dtype=dtype)

    out = model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)

    # Slice the tree portion: [N, V], where [k] = prediction AFTER tree node k
    tree_logits = out.logits[0, L:L + N, :]
    # Use the prefix portion's last logit directly from the full-sequence output
    prefix_logit = out.logits[0, L - 1, :]

    return _gather_by_parent(tree_logits, prefix_logit, tree.parent_ids.to(device))


# ---------------------------------------------------------------------------
# Strategy 3 — Per-node KV-sharing (always correct, any model)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _verify_tree_via_kv_sharing(
    model,
    tree: TokenTree,
    prefix_kv,
    prefix_last_logit: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Runs one forward pass per tree node (N calls total) with the exact
    ancestor KV cache for that node.  Always correct, works with OPT/GPT-2.

    BFS ordering (parent_ids[i] < i) guarantees parent KV is ready when we
    process child i.

    Returns [N, V] acceptance logits.
    """
    N           = tree.num_nodes
    V           = model.config.vocab_size
    token_ids   = tree.token_ids.to(device)
    parent_ids  = tree.parent_ids.tolist()
    prefix_last = prefix_last_logit.to(device)

    acceptance_logits = torch.empty(N, V, device=device, dtype=dtype)
    # post_logit[i]  = model output AFTER running token i = prior for i's children
    # node_kv[i]     = KV cache AFTER running token i
    post_logits: list = [None] * N
    node_kvs:    list = [None] * N

    for i in range(N):
        p = parent_ids[i]
        if p == -1:
            # Root node: acceptance logit = what target predicts after the prefix
            acceptance_logits[i] = prefix_last
            parent_kv = prefix_kv
        else:
            # Non-root: acceptance logit = parent's output logit
            acceptance_logits[i] = post_logits[p]
            parent_kv = node_kvs[p]

        # Run node i's token through the model to produce its children's prior
        out = model(
            input_ids=token_ids[i].view(1, 1),
            past_key_values=parent_kv,
            use_cache=True,
        )
        node_kvs[i]    = out.past_key_values
        post_logits[i] = out.logits[0, -1, :]

    return acceptance_logits


# ---------------------------------------------------------------------------
# Main target loop
# ---------------------------------------------------------------------------

def target_worker_main(
    buffer: TokenTreeBuffer,
    cfg: AsyncSDConfig,
    initial_context: torch.Tensor,
    output_queue,
    stop_flag,
) -> None:
    device = cfg.target.device
    torch.cuda.set_device(device)
    dtype = getattr(torch, cfg.target.dtype)

    logging.basicConfig(level=logging.INFO, format="[target] %(message)s")

    # Re-open GPU ring in this process's CUDA context (no-op for CPU buffer)
    if hasattr(buffer, "init_in_worker"):
        buffer.init_in_worker(int(device.split(":")[-1]))

    model, supports_4d = _load_model(cfg)

    context_ids: torch.Tensor = initial_context.to(device)
    total_generated      = 0
    total_accepted_depth = 0.0
    total_rounds         = 0

    log.info("Building initial prefix KV cache (%d tokens) …", context_ids.shape[0])
    prefix_kv, prefix_last_logit = _build_prefix_kv(model, context_ids, device)

    log.info("Target loop — max_new_tokens=%d  4D_mask=%s", cfg.max_new_tokens, supports_4d)

    while total_generated < cfg.max_new_tokens and not stop_flag.value:
        # ----------------------------------------------------------------
        # 1. Pull tree
        # ----------------------------------------------------------------
        tree = buffer.pull(timeout=2.0)
        if tree is None:
            continue

        # ----------------------------------------------------------------
        # 2. Stale-tree guard
        # ----------------------------------------------------------------
        if not contexts_equal(tree.context_ids.to(device), context_ids):
            log.debug("Stale tree (ctx_len %d vs %d) — skipping",
                      tree.context_ids.shape[0], context_ids.shape[0])
            continue

        tree = tree.to(device)

        # ----------------------------------------------------------------
        # 3. Verify  (pick strategy based on model support)
        # ----------------------------------------------------------------
        t0 = time.perf_counter()

        target_logits: Optional[torch.Tensor] = None

        if supports_4d:
            try:
                target_logits = _verify_tree_with_kv(
                    model, tree, prefix_kv, prefix_last_logit, device, dtype
                )
            except Exception as e:
                log.warning("Strategy 1 failed (%s) — trying full-sequence", e)
                try:
                    target_logits = _verify_tree_full(
                        model, tree, prefix_last_logit, device, dtype
                    )
                except Exception as e2:
                    log.warning("Strategy 2 failed (%s) — falling back to KV-sharing", e2)

        if target_logits is None:
            target_logits = _verify_tree_via_kv_sharing(
                model, tree, prefix_kv, prefix_last_logit, device, dtype
            )

        verify_ms = (time.perf_counter() - t0) * 1000

        # ----------------------------------------------------------------
        # 4. Accept / reject
        # ----------------------------------------------------------------
        accepted_tokens, accept_rate = tree_speculative_accept(
            tree, target_logits, temperature=cfg.tree.temperature
        )

        # ----------------------------------------------------------------
        # 5. Advance context + KV cache
        # ----------------------------------------------------------------
        n_new = accepted_tokens.shape[0]
        context_ids = torch.cat([context_ids, accepted_tokens])
        total_generated      += n_new
        total_rounds         += 1
        total_accepted_depth += accept_rate * cfg.tree.depth

        prefix_kv, prefix_last_logit = _extend_prefix_kv(
            model, prefix_kv, accepted_tokens, device
        )

        # ----------------------------------------------------------------
        # 6. Signal draft + surface tokens
        # ----------------------------------------------------------------
        buffer.send_acceptance(context_ids.cpu())
        output_queue.put(accepted_tokens.cpu().tolist())

        if total_rounds % 10 == 0:
            log.info(
                "Round %d | generated %d/%d | accept %.2f | verify %.1f ms",
                total_rounds, total_generated, cfg.max_new_tokens,
                total_accepted_depth / max(total_rounds * cfg.tree.depth, 1),
                verify_ms,
            )

    stop_flag.value = True
    output_queue.put(None)
    log.info("Target done — total generated: %d", total_generated)
