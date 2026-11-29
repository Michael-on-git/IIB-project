"""
Explicit k-bounded backward-cone shape hashing — closest-to-paper
implementation among the two shape methods in this package.

Faithful to WordRev §V.1:
- DAG structure preserved via recursive traversal
- Sharing distinguished (AND(a,a) vs AND(a,b) hash differently)
- k-bounded cone, cycles handled by (node, depth) keying
- Hash of the cone, not of labels

Divergences from the paper (documented, intentional):
- Recursive hash instead of string DFS serialization
      (functionally equivalent for equivalence-class purposes)
- Pin names included in the hash (paper says "gate and wire types"
      without specifying pins; included for better discrimination)
- Commutative ports handled via canonical leaf IDs (paper explicitly
      skips this "for efficiency reasons"; the current implementation is
      strictly stronger)
- Constants hashed by value (paper doesn't specify)
- k counts bipartite hops, not gate hops
      (calibrate against the paper by doubling: current k=4 ≈ paper k=2)

Not yet implemented:
- Distance refinement on equivalence classes (§V.1's main
      false-positive filter). See refine_by_distance for the missing
      step; not integrated by default so the with/without comparison
      remains possible.

Contrast with shape.py (WL): WL is a faster approximation that does
not preserve DAG structure or sharing. The paper does not use WL.
"""
from __future__ import annotations

from collections import deque
import hashlib

import networkx as nx

from .graph import Node, in_edges, is_gate, is_net, bit_sort_key

DIGEST_SIZE = 8
NET_LABEL = "net"
CONST_PREFIX = "const:"
GATE_PREFIX = "gate:"
LEAF_PREFIX = "leaf:"
KBOUND_PREFIX = "kbound:"


def compute_all_shape_hashes_unrolled(
    G: nx.MultiDiGraph,
    k: int = 3,
    *,
    include_pins: bool = True,
) -> dict[Node, str]:
    """k-bounded backward-cone hash for every net in G."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    return {
        node: _cone_hash(G, node, k, include_pins)
        for node in G.nodes
        if is_net(node)
    }


def _node_kind(G: nx.MultiDiGraph, node: Node) -> str:
    data = G.nodes[node]
    if data.get("is_constant"):
        return f"{CONST_PREFIX}{data.get('constant_value')}"
    if is_gate(node):
        return f"{GATE_PREFIX}{data.get('cell_type')}"
    return NET_LABEL


def _has_driver(G: nx.MultiDiGraph, net: Node) -> bool:
    return any(is_gate(pred) for pred, _ in in_edges(G, net))


def _cone_hash(
    G: nx.MultiDiGraph,
    start: Node,
    k: int,
    include_pins: bool,
) -> str:
    """Canonical k-bounded cone hash with sharing preserved.

    Two cones that differ only in *which* nets feed them (bit slices)
    hash the same. Two cones that differ in *how many distinct leaves*
    feed a gate (AND(a,a) vs AND(a,b)) hash differently.
    """
    # Pass 1: identify leaves within the cone (primary inputs reachable in k hops)
    leaves: set[Node] = set()
    seen: set[tuple[Node, int]] = {(start, 0)}
    frontier = deque([(start, 0)])
    while frontier:
        node, depth = frontier.popleft()
        if depth >= k:
            continue
        for pred in G.predecessors(node):
            key = (pred, depth + 1)
            if key in seen:
                continue
            seen.add(key)
            frontier.append(key)
            if not is_net(pred):
                continue
            if G.nodes[pred].get("is_constant"):
                continue  # constants hashed by value, not canonical ID
            if not _has_driver(G, pred):
                leaves.add(pred)

    # Pass 2: canonical IDs for leaves
    leaf_ids = {
        leaf: i
        for i, leaf in enumerate(
            sorted(leaves, key=lambda n:bit_sort_key(G, n))
        )
    }

    # Pass 3: recursive hash using leaf IDs
    cache: dict[tuple[Node, int], str] = {}

    def _hash(node: Node, depth: int) -> str:
        if is_net(node):
            data = G.nodes[node]
            if data.get("is_constant"):
                return f"{CONST_PREFIX}{data.get('constant_value')}"
            if node in leaf_ids:
                return f"{LEAF_PREFIX}{leaf_ids[node]}"
        if depth >= k:
            return f"{KBOUND_PREFIX}{_node_kind(G, node)}"
        key = (node, depth)
        if key in cache:
            return cache[key]
        kind = _node_kind(G, node)
        # When hashing a net, its incoming edges have role="output", and the pin
        # is the output pin of the driving gate — which must always be
        # distinguished (Q vs QN). When hashing a gate, the incoming edges have
        # role="input", and the pin is the input pin — which include_pins
        # legitimately toggles.
        child_sigs = sorted(
            (
                attrs.get("pin", "") if (include_pins or is_net(node)) else "",
                attrs.get("role", ""),
                _hash(pred, depth + 1),
            )
            for pred, attrs in in_edges(G, node)
        )
        payload = kind + "|" + "|".join(f"{p}:{r}:{h}" for p, r, h in child_sigs)
        result = hashlib.blake2b(payload.encode(), digest_size=DIGEST_SIZE).hexdigest()
        cache[key] = result
        return result

    return _hash(start, 0)