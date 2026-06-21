"""
Speculative Sampling Acceptance for Token Trees
================================================

Standard spec-decoding acceptance (Chen et al. 2023) extended to trees:

  For each root-to-leaf path, walk from root to leaf and accept each
  draft token with probability min(1, p_target / p_draft).  If a token
  is rejected at depth d, sample a *corrected* token from:

      p_corrected ∝ max(0, p_target(t) − p_draft_chosen × 𝟙[t == draft_token])

  which approximates the exact correction without storing the full draft
  distribution (we only keep the log-prob of the chosen token).

  The accepted sequence is the LONGEST accepted path across all paths,
  plus one bonus token sampled at the first rejection (or beyond the
  deepest leaf).

Returns
-------
accepted_tokens : [k+1] tensor — k tokens from the best path + 1 bonus
acceptance_rate : float — fraction of depth accepted on the best path
"""

from __future__ import annotations
from typing import List, Tuple
import torch
from tree import TokenTree


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _paths(parent_ids: torch.Tensor) -> List[List[int]]:
    """Return all root-to-leaf paths in BFS-ordered tree."""
    n = parent_ids.shape[0]
    has_child = set()
    for i in range(n):
        p = int(parent_ids[i].item())
        if p >= 0:
            has_child.add(p)
    leaves = [i for i in range(n) if i not in has_child]

    result = []
    for leaf in leaves:
        path: List[int] = []
        cur = leaf
        while cur >= 0:
            path.append(cur)
            cur = int(parent_ids[cur].item())
        path.reverse()
        result.append(path)
    return result


def _corrected_sample(
    target_probs: torch.Tensor,   # [V]
    draft_prob_chosen: float,
    draft_token_id: int,
) -> torch.Tensor:
    """
    Sample from max(0, p_target - p_draft_one_hot) renormalized.
    Falls back to p_target if the correction is degenerate (all zeros).
    """
    correction = target_probs.clone()
    correction[draft_token_id] = max(0.0, correction[draft_token_id].item() - draft_prob_chosen)
    s = correction.sum().item()
    if s < 1e-8:
        correction = target_probs
    return torch.multinomial(correction, num_samples=1).squeeze(0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def tree_speculative_accept(
    tree: TokenTree,
    target_logits: torch.Tensor,  # [N, vocab_size]  — target logits at each node
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """
    Apply speculative-sampling acceptance to a full token tree.

    Parameters
    ----------
    tree          : the draft token tree (on any device)
    target_logits : target model logits for each tree node [N, V]
    temperature   : softmax temperature (must match the draft temperature)

    Returns
    -------
    accepted_tokens : [k+1] int64 tensor  (k path tokens + 1 bonus token)
    acceptance_rate : fraction of tree depth accepted on the winning path
    """
    device = target_logits.device
    N      = tree.num_nodes

    token_ids        = tree.token_ids.to(device)           # [N]
    draft_log_probs  = tree.draft_log_probs.to(device)     # [N]
    draft_probs_tok  = draft_log_probs.exp().clamp(1e-9)   # p_draft(chosen)

    # Target probabilities for every node
    target_probs_all = torch.softmax(
        target_logits / max(temperature, 1e-6), dim=-1
    )  # [N, V]

    # p_target for the specific draft token at each node
    target_probs_tok = target_probs_all[
        torch.arange(N, device=device), token_ids
    ]  # [N]

    # Accept/reject probabilities
    accept_probs = (target_probs_tok / draft_probs_tok).clamp(max=1.0)  # [N]

    # Stochastic acceptance decisions (one sample per node)
    accept_mask = torch.bernoulli(accept_probs).bool()  # [N]

    # Evaluate every root-to-leaf path; keep the longest
    best_path_nodes: List[int] = []
    best_bonus: torch.Tensor   = token_ids[:1]   # fallback

    for path in _paths(tree.parent_ids):
        accepted_nodes: List[int] = []
        bonus: torch.Tensor

        for i, nidx in enumerate(path):
            if accept_mask[nidx].item():
                accepted_nodes.append(nidx)
            else:
                # Rejection: sample corrected token at this position
                bonus = _corrected_sample(
                    target_probs_all[nidx],
                    draft_probs_tok[nidx].item(),
                    int(token_ids[nidx].item()),
                ).to(device)
                break
        else:
            # Full path accepted → sample one extra from the last node's distribution
            bonus = torch.multinomial(target_probs_all[path[-1]], 1).squeeze(0)

        if len(accepted_nodes) > len(best_path_nodes):
            best_path_nodes = accepted_nodes
            best_bonus      = bonus

    # Build the returned sequence
    if best_path_nodes:
        path_tokens     = token_ids[best_path_nodes]
        accepted_tokens = torch.cat([path_tokens, best_bonus.unsqueeze(0)])
    else:
        accepted_tokens = best_bonus.unsqueeze(0)

    all_paths  = _paths(tree.parent_ids)
    max_depth  = max((len(p) for p in all_paths), default=1)
    accept_rate = len(best_path_nodes) / max_depth

    return accepted_tokens, accept_rate
