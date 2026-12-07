from collections import defaultdict, deque
from dataclasses import dataclass
import json
from typing import Any

from governance import GovernancePolicy, compute_shadow_drift, filter_governed_docs
from train import BM25Index, VectorIndex, fuse_rrf, load_contract


@dataclass(frozen=True)
class MultilateralEdge:
    src: str
    dst: str
    relation: str  # "TRIGGERS_SAFEGUARD" | "REQUIRES_PROCUREMENT" | "SUPERSEDED_BY"
    tenant_id: str
    weight: float = 0.8


SAMPLE_MULTILATERAL_CORPUS: list[dict[str, Any]] = [
    {
        "chunk_id": "PRJ-IDN-402#0",
        "tenant_id": "INFRA_ENERGY",
        "policy_code": "PRJ-IDN-402",
        "intent": "grid_interconnection_appraisal",
        "header": "[Tenant: INFRA_ENERGY | Operation: PRJ-IDN-402 | Topic: grid interconnection]",
        "content": (
            "Java-Sumatra 500kV transmission corridor appraisal covers substation land corridors "
            "and high-voltage right-of-way alignment across provincial segments."
        ),
        "lake_zone": "semantic",
        "trust_tier": "authoritative",
        "data_classification": "internal",
        "effective_from": "2026-01-01",
        "effective_to": None,
        "concepts": ["transmission_corridor", "land_acquisition"],
        "slots": ["Project ID", "Corridor Segment"],
    },
    {
        "chunk_id": "SAF-ESS-02#0",
        "tenant_id": "INFRA_ENERGY",
        "policy_code": "SAF-ESS-02",
        "intent": "involuntary_resettlement_standard",
        "header": "[Tenant: INFRA_ENERGY | Policy: SAF-ESS-02 | Topic: resettlement & land access]",
        "content": (
            "Affected households along transmission rights-of-way require livelihood restoration plans, "
            "cut-off date asset inventories, and grievance redress mechanisms prior to civil works."
        ),
        "lake_zone": "semantic",
        "trust_tier": "authoritative",
        "data_classification": "internal",
        "effective_from": "2026-03-01",
        "effective_to": None,
        "concepts": ["land_acquisition", "resettlement_compliance"],
        "slots": ["Cutoff Date", "Compensation Tier"],
    },
    {
        "chunk_id": "PROC-STD-07#0",
        "tenant_id": "INFRA_ENERGY",
        "policy_code": "PROC-STD-07",
        "intent": "right_of_way_bidding_rules",
        "header": "[Tenant: INFRA_ENERGY | Guideline: PROC-STD-07 | Topic: works & wayleave procurement]",
        "content": (
            "Contractors bidding on tower foundations and wayleave clearance must document environmental "
            "method statements and staged mobilization tied to cleared land parcels."
        ),
        "lake_zone": "semantic",
        "trust_tier": "authoritative",
        "data_classification": "internal",
        "effective_from": "2026-03-01",
        "effective_to": None,
        "concepts": ["resettlement_compliance", "procurement_controls"],
        "slots": ["Lot Number", "Clearance Milestone"],
    },
    {
        "chunk_id": "SAF-ESS-01-OLD#0",
        "tenant_id": "INFRA_ENERGY",
        "policy_code": "SAF-ESS-01-OLD",
        "intent": "legacy_resettlement_memo",
        "header": "[Tenant: INFRA_ENERGY | Policy: SAF-ESS-01-OLD | Topic: legacy land rules]",
        "content": (
            "Legacy 2022 memo allowing post-award retroactive compensation for corridor easements."
        ),
        "lake_zone": "semantic",
        "trust_tier": "deprecated",
        "data_classification": "internal",
        "effective_from": "2022-01-01",
        "effective_to": "2026-02-28",
        "concepts": ["land_acquisition"],
        "slots": ["Easement Memo ID"],
    },
    {
        "chunk_id": "SAF-ESS-02-DRAFT#0",
        "tenant_id": "INFRA_ENERGY",
        "policy_code": "SAF-ESS-02-DRAFT",
        "intent": "draft_field_note",
        "header": "[Tenant: INFRA_ENERGY | Draft: SAF-ESS-02-DRAFT | Topic: unverified tariff waiver]",
        "content": (
            "Unapproved working draft proposing a blanket waiver on resettlement valuation audits."
        ),
        "lake_zone": "raw",
        "trust_tier": "draft",
        "data_classification": "restricted",
        "effective_from": "2026-11-01",
        "effective_to": None,
        "concepts": ["resettlement_compliance"],
        "slots": ["Draft Ref"],
    },
]

SAMPLE_MULTILATERAL_EDGES: list[MultilateralEdge] = [
    MultilateralEdge("PRJ-IDN-402#0", "SAF-ESS-02#0", "TRIGGERS_SAFEGUARD", "INFRA_ENERGY", 0.9),
    MultilateralEdge("SAF-ESS-02#0", "PROC-STD-07#0", "REQUIRES_PROCUREMENT", "INFRA_ENERGY", 0.85),
    MultilateralEdge("SAF-ESS-01-OLD#0", "SAF-ESS-02#0", "SUPERSEDED_BY", "INFRA_ENERGY", 1.0),
]

SAMPLE_MULTI_HOP_QUERIES: list[dict[str, str]] = [
    {
        "query": "Which procurement and mobilization rules apply to wayleave clearance on PRJ-IDN-402?",
        "tenant_id": "INFRA_ENERGY",
        "expected_chunk_id": "PROC-STD-07#0",
        "query_type": "multi_hop",
    },
    {
        "query": "What contractor mobilization rules follow from the Java-Sumatra 500kV appraisal?",
        "tenant_id": "INFRA_ENERGY",
        "expected_chunk_id": "PROC-STD-07#0",
        "query_type": "multi_hop",
    },
]


def build_typed_adjacency(edges: list[MultilateralEdge]) -> dict[str, list[tuple[str, str, float]]]:
    adj: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for e in edges:
        adj[e.src].append((e.dst, e.relation, e.weight))
    return adj


def _with_indexed_text(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for doc in docs:
        row = dict(doc)
        if not row.get("indexed_text"):
            header = row.get("header", "")
            content = row.get("content", "")
            row["indexed_text"] = f"{header}\n{content}".strip()
        prepared.append(row)
    return prepared


def expand_typed_graph(
    base_hits: list[tuple[str, float]],
    adj: dict[str, list[tuple[str, str, float]]],
    admitted_ids: set[str],
    max_hops: int = 2,
    graph_top_k: int = 10,
    edge_weight: float = 0.5,
) -> tuple[list[tuple[str, float]], dict[str, list[str]]]:
    if not base_hits or max_hops <= 0:
        return base_hits, {}

    merged: dict[str, float] = dict(base_hits)
    paths: dict[str, list[str]] = {}
    boosts: dict[str, float] = defaultdict(float)

    seeds = base_hits[: min(3, len(base_hits))]
    for seed_id, seed_score in seeds:
        if seed_id not in admitted_ids:
            continue
        visited = {seed_id}
        q: deque[tuple[str, int, list[str]]] = deque([(seed_id, 0, [seed_id])])

        while q:
            node, hop, path = q.popleft()
            if hop >= max_hops:
                continue
            for nxt, rel, w in adj.get(node, []):
                if nxt not in admitted_ids or nxt in visited:
                    continue
                visited.add(nxt)
                next_path = path + [f"-({rel})->{nxt}"]
                hop_decay = 1.0 / (hop + 1)
                contrib = seed_score * edge_weight * w * hop_decay
                if contrib > boosts[nxt]:
                    boosts[nxt] = contrib
                    paths[nxt] = next_path
                q.append((nxt, hop + 1, next_path))

    top_boosts = sorted(boosts.items(), key=lambda x: (-x[1], x[0]))[:graph_top_k]
    for cid, bscore in top_boosts:
        merged[cid] = merged.get(cid, 0.0) + bscore

    ranked = sorted(merged.items(), key=lambda x: (-x[1], x[0]))
    return ranked, paths


def run_multilateral_demo(as_of: str = "2026-12-07") -> dict[str, Any]:
    contract, schema_hash = load_contract()
    ret = contract["retrieval"]
    graph_cfg = contract.get("graphrag", {})
    gov_cfg = contract.get("governance", {})

    policy = GovernancePolicy.from_contract(contract, as_of=as_of)
    admitted_docs, excluded = filter_governed_docs(SAMPLE_MULTILATERAL_CORPUS, policy)
    admitted_ids = {d["chunk_id"] for d in admitted_docs}
    adj = build_typed_adjacency(SAMPLE_MULTILATERAL_EDGES)

    indexed_docs = _with_indexed_text(admitted_docs)
    bm25 = BM25Index(indexed_docs, k1=ret["bm25_k1"], b=ret["bm25_b"])
    vec = VectorIndex(indexed_docs, dim=ret["embed_dim"])

    top_k = int(gov_cfg.get("shadow_drift_top_k", 5))
    max_hops = int(graph_cfg.get("max_hops", 2))
    graph_top_k = int(graph_cfg.get("graph_top_k", 10))

    rrf_lists: list[list[str]] = []
    graph_lists: list[list[str]] = []
    query_details: list[dict[str, Any]] = []

    for q in SAMPLE_MULTI_HOP_QUERIES:
        b_hits = bm25.search(q["query"], q["tenant_id"], top_k=ret["bm25_top_k"])
        v_hits = vec.search(q["query"], q["tenant_id"], top_k=ret["vector_top_k"])
        rrf_hits = fuse_rrf(b_hits, v_hits, k=ret["rrf_k"])
        graph_hits, paths = expand_typed_graph(
            rrf_hits,
            adj=adj,
            admitted_ids=admitted_ids,
            max_hops=max_hops,
            graph_top_k=graph_top_k,
        )

        r_top = [cid for cid, _ in rrf_hits[:top_k]]
        g_top = [cid for cid, _ in graph_hits[:top_k]]
        rrf_lists.append(r_top)
        graph_lists.append(g_top)

        query_details.append({
            "query": q["query"],
            "expected_chunk_id": q["expected_chunk_id"],
            "hybrid_rrf_top5": r_top,
            "ontology_graphrag_top5": g_top,
            "graph_paths": paths,
        })

    return {
        "schema_hash": schema_hash,
        "as_of": as_of,
        "admitted_count": len(admitted_docs),
        "governance_excluded": excluded,
        "shadow_drift_rrf_vs_graphrag": compute_shadow_drift(rrf_lists, graph_lists, top_k=top_k),
        "queries": query_details,
    }


if __name__ == "__main__":
    print(json.dumps(run_multilateral_demo(), indent=2))