import json
from pathlib import Path
from typing import Any

from build_multilateral_lake import build_two_dataset_lake
from governance import GovernancePolicy, compute_shadow_drift, filter_governed_docs
from multilateral_sim import MultilateralEdge, build_typed_adjacency, expand_typed_graph
from train import BM25Index, VectorIndex, fuse_rrf, load_contract


def _reciprocal_rank(ranked_ids: list[str], target_id: str, k: int = 5) -> float:
    for idx, cid in enumerate(ranked_ids[:k], start=1):
        if cid == target_id:
            return 1.0 / idx
    return 0.0


def _recall_at_k(ranked_ids: list[str], target_id: str, k: int = 5) -> float:
    return 1.0 if target_id in ranked_ids[:k] else 0.0


def load_combined_lake(as_of: str = "2026-12-07") -> tuple[list[dict[str, Any]], list[MultilateralEdge]]:
    artifacts_dir = Path(__file__).resolve().parent.parent / "artifacts"
    bitext_corpus = [
        json.loads(line)
        for line in (artifacts_dir / "corpus.jsonl").read_text().splitlines()
        if line.strip()
    ]

    extra_corpus, extra_edges = build_two_dataset_lake(as_of=as_of)

    # Normalize Bitext chunks so every record shares the same governance & lineage keys
    combined: list[dict[str, Any]] = []
    for row in bitext_corpus:
        item = dict(row)
        item.setdefault("lake_zone", "semantic")
        item.setdefault("trust_tier", "authoritative")
        item.setdefault("data_classification", "internal")
        item.setdefault("effective_from", "2026-01-01")
        item.setdefault("effective_to", None)
        item.setdefault("concepts", [item.get("tenant_id", "general").lower()])
        item.setdefault("slots", [])
        item.setdefault(
            "lineage_ref",
            {
                "source_dataset": "bitext/bitext-gen-ai-chatbot-customer-support-dataset",
                "policy_code": item.get("policy_code", item.get("chunk_id", "")),
            },
        )
        if not item.get("indexed_text"):
            item["indexed_text"] = f"{item.get('header', '')}\n{item.get('content', '')}".strip()
        combined.append(item)

    combined.extend(extra_corpus)

    # Add intra-source + cross-source edges inside MULTILATERAL_LAKE so graph traversal
    # has realistic multi-hop chains and distractors.
    proc_ids = [d["chunk_id"] for d in extra_corpus if d["chunk_id"].startswith("PROC-TND-")]
    clause_ids = [d["chunk_id"] for d in extra_corpus if d["chunk_id"].startswith("CLSE-ACT-")]

    edges = list(extra_edges)
    for i, pid in enumerate(proc_ids[1:], start=1):
        if i < len(clause_ids):
            edges.append(
                MultilateralEdge(
                    src=pid,
                    dst=clause_ids[i],
                    relation="REQUIRES_PROCUREMENT",
                    tenant_id="MULTILATERAL_LAKE",
                    weight=0.9,
                )
            )
    return combined, edges


def build_divergent_queries(corpus: list[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Build queries where the query anchors on a tender/operation node (e.g. PROC-TND-01)
    while the expected answer lives in a linked compliance clause (e.g. CLSE-ACT-01)
    that does not repeat the tender's code/agency terms.
    """
    by_id = {d["chunk_id"]: d for d in corpus}
    queries: list[dict[str, str]] = []

    if "PROC-TND-01#0" in by_id and "CLSE-ACT-01#0" in by_id:
        p0 = by_id["PROC-TND-01#0"]
        queries.append({
            "query_type": "multi_hop_tender_to_clause",
            "tenant_id": "MULTILATERAL_LAKE",
            "query": f"What binding contractual obligations govern execution of {p0['policy_code']}?",
            "expected_chunk_id": "CLSE-ACT-01#0",
        })

    if "PROC-TND-02#0" in by_id and "CLSE-ACT-02#0" in by_id:
        p1 = by_id["PROC-TND-02#0"]
        queries.append({
            "query_type": "multi_hop_second_chain",
            "tenant_id": "MULTILATERAL_LAKE",
            "query": f"Which safeguard or legal clause conditions apply to {p1['policy_code']}?",
            "expected_chunk_id": "CLSE-ACT-02#0",
        })

    if "CLSE-ACT-01#0" in by_id:
        c0 = by_id["CLSE-ACT-01#0"]
        queries.append({
            "query_type": "exact_clause_code",
            "tenant_id": "MULTILATERAL_LAKE",
            "query": f"Explain the requirements under {c0['policy_code']}",
            "expected_chunk_id": "CLSE-ACT-01#0",
        })

    return queries


def run_hybrid_vs_graph_comparison(as_of: str = "2026-12-07") -> dict[str, Any]:
    contract, schema_hash = load_contract()
    ret = contract["retrieval"]
    graph_cfg = contract.get("graphrag", {})

    raw_corpus, edges = load_combined_lake(as_of=as_of)
    policy = GovernancePolicy.from_contract(contract, as_of=as_of)
    admitted_docs, excluded = filter_governed_docs(raw_corpus, policy)
    admitted_ids = {d["chunk_id"] for d in admitted_docs}
    adj = build_typed_adjacency(edges)

    bm25 = BM25Index(admitted_docs, k1=ret["bm25_k1"], b=ret["bm25_b"])
    vec = VectorIndex(admitted_docs, dim=ret["embed_dim"])

    queries = build_divergent_queries(admitted_docs)
    rrf_top5_all: list[list[str]] = []
    graph_top5_all: list[list[str]] = []
    per_query: list[dict[str, Any]] = []

    rrf_rec, rrf_mrr = [], []
    grp_rec, grp_mrr = [], []

    for q in queries:
        b_hits = bm25.search(q["query"], q["tenant_id"], top_k=ret["bm25_top_k"])
        v_hits = vec.search(q["query"], q["tenant_id"], top_k=ret["vector_top_k"])
        rrf_hits = fuse_rrf(b_hits, v_hits, k=ret["rrf_k"])
        graph_hits, paths = expand_typed_graph(
            rrf_hits,
            adj=adj,
            admitted_ids=admitted_ids,
            max_hops=int(graph_cfg.get("max_hops", 2)),
            graph_top_k=int(graph_cfg.get("graph_top_k", 10)),
            edge_weight=0.65,
        )

        r_ids = [cid for cid, _ in rrf_hits[:5]]
        g_ids = [cid for cid, _ in graph_hits[:5]]
        target = q["expected_chunk_id"]

        rrf_rec.append(_recall_at_k(r_ids, target, k=5))
        rrf_mrr.append(_reciprocal_rank(r_ids, target, k=5))
        grp_rec.append(_recall_at_k(g_ids, target, k=5))
        grp_mrr.append(_reciprocal_rank(g_ids, target, k=5))

        rrf_top5_all.append(r_ids)
        graph_top5_all.append(g_ids)

        per_query.append({
            "query_type": q["query_type"],
            "query": q["query"],
            "expected_chunk_id": target,
            "hybrid_rrf_top5": r_ids,
            "ontology_graphrag_top5": g_ids,
            "top1_changed": (r_ids[0] if r_ids else None) != (g_ids[0] if g_ids else None),
            "graph_paths_for_target": paths.get(target, []),
        })

    n = max(1, len(queries))
    return {
        "schema_hash": schema_hash,
        "as_of": as_of,
        "total_records_before_gov": len(raw_corpus),
        "admitted_records": len(admitted_docs),
        "governance_excluded": excluded,
        "metrics": {
            "hybrid_rrf": {"recall_at_5": round(sum(rrf_rec) / n, 4), "mrr_at_5": round(sum(rrf_mrr) / n, 4)},
            "ontology_graphrag": {"recall_at_5": round(sum(grp_rec) / n, 4), "mrr_at_5": round(sum(grp_mrr) / n, 4)},
        },
        "divergence_rrf_vs_graphrag": compute_shadow_drift(rrf_top5_all, graph_top5_all, top_k=5),
        "queries": per_query,
    }


if __name__ == "__main__":
    print(json.dumps(run_hybrid_vs_graph_comparison(), indent=2))
