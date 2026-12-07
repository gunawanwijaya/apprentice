from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
import json
import re
from typing import Any

RE_PLACEHOLDER = re.compile(r"\{\{([^}]+)\}\}")

TENANT_CONCEPTS: dict[str, list[str]] = {
    "ACCOUNT": ["account_lifecycle", "identity_access"],
    "CANCEL": ["contract_termination", "billing_adjustment"],
    "CONTACT": ["support_routing", "sla_channels"],
    "DELIVERY": ["fulfillment_tracking", "logistics_routing"],
    "FEEDBACK": ["customer_sentiment", "quality_loop"],
    "INVOICE": ["billing_ledger", "document_retrieval"],
    "ORDER": ["order_lifecycle", "fulfillment_tracking"],
    "PAYMENT": ["payment_methods", "transaction_health"],
    "REFUND": ["billing_adjustment", "dispute_resolution"],
    "SHIPPING": ["logistics_routing", "address_management"],
    "SUBSCRIPTION": ["contract_termination", "recurring_billing"],
}


@dataclass(frozen=True)
class GovernancePolicy:
    enforce_zone_and_trust: bool
    allowed_zones: set[str]
    exclude_deprecated: bool
    enforce_temporal_validity: bool
    as_of_date: date
    shadow_drift_top_k: int

    @classmethod
    def from_contract(cls, contract: dict[str, Any], as_of: str = "2026-12-07") -> "GovernancePolicy":
        gov = contract.get("governance", {})
        return cls(
            enforce_zone_and_trust=bool(gov.get("enforce_zone_and_trust", True)),
            allowed_zones=set(gov.get("allowed_zones", ["curated", "semantic"])),
            exclude_deprecated=bool(gov.get("exclude_deprecated", True)),
            enforce_temporal_validity=bool(gov.get("enforce_temporal_validity", True)),
            as_of_date=date.fromisoformat(as_of),
            shadow_drift_top_k=int(gov.get("shadow_drift_top_k", 5)),
        )


def enrich_corpus_with_governance(corpus: list[dict[str, Any]], dataset_id: str) -> list[dict[str, Any]]:
    """Attach data-lake zone, trust tier, temporal bounds, lineage, and ontology tags."""
    enriched: list[dict[str, Any]] = []
    for idx, doc in enumerate(corpus):
        text = doc.get("content", "")
        slots = sorted({m.strip() for m in RE_PLACEHOLDER.findall(text) if m.strip()})
        concepts = TENANT_CONCEPTS.get(doc["tenant_id"], [doc["tenant_id"].lower()])

        row = dict(doc)
        row.update({
            "lake_zone": "semantic",
            "trust_tier": "authoritative",
            "data_classification": "internal",
            "effective_from": "2026-01-01",
            "effective_to": None,
            "concepts": concepts,
            "slots": slots,
            "lineage_ref": {
                "source_dataset": dataset_id,
                "record_index": idx,
                "policy_code": doc["policy_code"],
            },
        })
        enriched.append(row)
    return enriched


def filter_governed_docs(docs: list[dict[str, Any]], policy: GovernancePolicy) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pre-retrieval governance admission filter across zone, trust, and effective dates."""
    admitted: list[dict[str, Any]] = []
    excluded = defaultdict(int)

    for doc in docs:
        zone = doc.get("lake_zone", "semantic")
        trust = doc.get("trust_tier", "authoritative")
        eff_from_raw = doc.get("effective_from")
        eff_to_raw = doc.get("effective_to")

        if policy.enforce_zone_and_trust and zone not in policy.allowed_zones:
            excluded["zone_filtered"] += 1
            continue
        if policy.exclude_deprecated and trust == "deprecated":
            excluded["deprecated_filtered"] += 1
            continue
        if policy.enforce_temporal_validity:
            if eff_from_raw and policy.as_of_date < date.fromisoformat(eff_from_raw):
                excluded["not_yet_effective"] += 1
                continue
            if eff_to_raw and policy.as_of_date > date.fromisoformat(eff_to_raw):
                excluded["expired"] += 1
                continue

        admitted.append(doc)

    return admitted, dict(excluded)


def build_ontology_graph(docs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[tuple[str, str, float]]]]:
    """
    Build explicit governed edges between policy chunks sharing concepts or slots.
    Edges are tenant-scoped so expansion never crosses tenant boundaries.
    """
    edges: list[dict[str, Any]] = []
    adj: dict[str, list[tuple[str, str, float]]] = defaultdict(list)

    by_concept: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_slot: dict[tuple[str, str], list[str]] = defaultdict(list)

    for doc in docs:
        cid = doc["chunk_id"]
        tid = doc["tenant_id"]
        for c in sorted(set(doc.get("concepts", []))):
            if cid not in by_concept[(tid, c)]:
                by_concept[(tid, c)].append(cid)
            edges.append({
                "src": cid,
                "dst": f"concept:{c}",
                "relation": "GOVERNS_CONCEPT",
                "tenant_id": tid,
                "weight": 1.0,
            })
        for s in sorted(set(doc.get("slots", []))):
            if cid not in by_slot[(tid, s)]:
                by_slot[(tid, s)].append(cid)
            edges.append({
                "src": cid,
                "dst": f"slot:{s}",
                "relation": "REQUIRES_SLOT",
                "tenant_id": tid,
                "weight": 0.8,
            })

    seen_pairs: set[tuple[str, str, str]] = set()
    for (tid, concept), cids in sorted(by_concept.items()):
        unique_cids = sorted(set(cids))
        for i, src in enumerate(unique_cids):
            for dst in unique_cids[i + 1 :]:
                a, b = sorted((src, dst))
                key = (a, b, f"concept:{concept}")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    edges.append({
                        "src": src,
                        "dst": dst,
                        "relation": "SHARED_CONCEPT",
                        "tenant_id": tid,
                        "weight": 0.65,
                    })
                    adj[src].append((dst, "SHARED_CONCEPT", 0.65))
                    adj[dst].append((src, "SHARED_CONCEPT", 0.65))

    for (tid, slot), cids in sorted(by_slot.items()):
        unique_cids = sorted(set(cids))
        for i, src in enumerate(unique_cids):
            for dst in unique_cids[i + 1 :]:
                a, b = sorted((src, dst))
                key = (a, b, f"slot:{slot}")
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    edges.append({
                        "src": src,
                        "dst": dst,
                        "relation": "SHARED_SLOT",
                        "tenant_id": tid,
                        "weight": 0.55,
                    })
                    adj[src].append((dst, "SHARED_SLOT", 0.55))
                    adj[dst].append((src, "SHARED_SLOT", 0.55))

    return edges, adj


def expand_and_fuse_graphrag(
    base_hits: list[tuple[str, float]],
    adj: dict[str, list[tuple[str, str, float]]],
    max_hops: int = 2,
    graph_top_k: int = 10,
    edge_weight: float = 0.35,
) -> list[tuple[str, float]]:
    """Bounded BFS expansion from top seed hits and additive score boost."""
    if not base_hits or max_hops <= 0:
        return base_hits

    base_map = dict(base_hits)
    seeds = [cid for cid, _ in base_hits[: min(3, len(base_hits))]]
    graph_scores: dict[str, float] = defaultdict(float)

    for seed in seeds:
        seed_score = base_map.get(seed, 0.0)
        visited = {seed}
        q: deque[tuple[str, int, float]] = deque([(seed, 0, seed_score)])

        while q:
            node, hop, acc = q.popleft()
            if hop >= max_hops:
                continue
            for nxt, _, w in adj.get(node, []):
                if nxt in visited:
                    continue
                visited.add(nxt)
                hop_decay = 1.0 / (hop + 1)
                contrib = seed_score * edge_weight * w * hop_decay
                if contrib > graph_scores[nxt]:
                    graph_scores[nxt] = contrib
                q.append((nxt, hop + 1, acc + contrib))

    expanded_only = sorted(graph_scores.items(), key=lambda x: (-x[1], x[0]))[:graph_top_k]
    merged: dict[str, float] = dict(base_hits)
    for cid, gscore in expanded_only:
        merged[cid] = merged.get(cid, 0.0) + gscore

    return sorted(merged.items(), key=lambda x: (-x[1], x[0]))


def compute_shadow_drift(
    baseline_ranked_lists: list[list[str]],
    candidate_ranked_lists: list[list[str]],
    top_k: int = 5,
) -> dict[str, float]:
    """Measure Top-K overlap and Top-1 rank stability between baseline and shadow runs."""
    overlaps: list[float] = []
    top1_unchanged: list[float] = []

    for base_ids, cand_ids in zip(baseline_ranked_lists, candidate_ranked_lists):
        b_top = base_ids[:top_k]
        c_top = cand_ids[:top_k]
        union = set(b_top) | set(c_top)
        overlap = (len(set(b_top) & set(c_top)) / len(union)) if union else 1.0
        overlaps.append(overlap)

        b1 = b_top[0] if b_top else None
        c1 = c_top[0] if c_top else None
        top1_unchanged.append(1.0 if b1 == c1 else 0.0)

    n = max(1, len(baseline_ranked_lists))
    mean_overlap = sum(overlaps) / n
    top1_stability = sum(top1_unchanged) / n
    return {
        f"top_{top_k}_jaccard_overlap": round(mean_overlap, 4),
        f"top_{top_k}_drift_rate": round(1.0 - mean_overlap, 4),
        "top_1_unchanged_rate": round(top1_stability, 4),
    }


def write_jsonl(path: Any, rows: list[dict[str, Any]]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
