"""
TokenTree: the unit of work transferred between draft and target processes.

Stored in BFS order so that parent_ids[i] < i for all i > 0.
This invariant lets the Triton ancestor-mask kernel process nodes
in a single bottom-up sweep without synchronisation barriers.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import torch


@dataclass
class TokenTree:
    """
    Flat, BFS-ordered representation of a speculative token tree.

    Fields
    ------
    token_ids      : [N] int64   — token at each node
    parent_ids     : [N] int32   — parent node index; -1 means the node's
                                   parent is the last context token (i.e. it
                                   is a root of the tree)
    draft_log_probs: [N] float32 — log p_draft(token | ancestors) for each node
    context_ids    : [L] int64   — the verified prefix that precedes this tree
    """
    token_ids: torch.Tensor       # [N]
    parent_ids: torch.Tensor      # [N] int32
    draft_log_probs: torch.Tensor # [N] float32
    context_ids: torch.Tensor     # [L]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def num_nodes(self) -> int:
        return self.token_ids.shape[0]

    @property
    def context_len(self) -> int:
        return self.context_ids.shape[0]

    # ------------------------------------------------------------------
    # Path utilities
    # ------------------------------------------------------------------

    def ancestors_of(self, node: int) -> List[int]:
        """Return [root, ..., parent, node] for `node`."""
        path: List[int] = []
        cur = node
        while cur >= 0:
            path.append(cur)
            cur = int(self.parent_ids[cur].item())
        path.reverse()
        return path

    def leaves(self) -> List[int]:
        has_child = set()
        for i in range(self.num_nodes):
            p = int(self.parent_ids[i].item())
            if p >= 0:
                has_child.add(p)
        return [i for i in range(self.num_nodes) if i not in has_child]

    def full_sequence_to(self, node: int) -> torch.Tensor:
        """context_ids + tokens along the path from root to `node`."""
        path_tokens = self.token_ids[self.ancestors_of(node)]
        return torch.cat([self.context_ids, path_tokens])

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------

    def to(self, device: str) -> "TokenTree":
        return TokenTree(
            token_ids=self.token_ids.to(device),
            parent_ids=self.parent_ids.to(device),
            draft_log_probs=self.draft_log_probs.to(device),
            context_ids=self.context_ids.to(device),
        )

    def cpu(self) -> "TokenTree":
        return self.to("cpu")


# ---------------------------------------------------------------------------
# Context-equality helper used by the target worker to detect stale trees
# ---------------------------------------------------------------------------

def contexts_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape:
        return False
    return bool(torch.all(a == b).item())
