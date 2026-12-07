import copy
import json
from pathlib import Path
from typing import Any

from governance import (
    GovernancePolicy,
    build_ontology_graph,
    compute_shadow_drift,
    expand_and_fuse_graphrag,
    filter_governed_docs,
)
from train import BM25Index, VectorIndex, fuse_rrf, load_contract


def run_shadow_drift_scenario(
    corpus: list[dict[str, Any]],
    eval_queries: list[dict[str, Any]],
    as_of: str = "2026-12-07",
    exclude_deprecated: bool = True,
    enforce_temporal: bool = True,
    allowed_zones: list[str] | None = None,
) -> dict[str, Any]:
    contract, schema_hash = load_contract()
    ret = contract["retrieval"]
    graph_cfg = contract.get("graphrag", {})
    gov_cfg = contract.get("governance", {})

    # Baseline (unfiltered / permissive shadow reference)
    base_bm25 = BM25Index(corpus, k1=ret["bm25_k1"], b=ret["bm25_b"])
    base_vec = VectorIndex(corpus, dim=ret["embed_dim"])
    _, base_adj = build_ontology_graph(corpus)

    # Candidate (governed active policy)
    shadow_contract = copy.deepcopy(contract)
    shadow_contract["governance"]["exclude_deprecated"] = exclude_deprecated
    shadow_contract["governance"]["enforce_temporal_validity"] = enforce_temporal
    if allowed_zones is not None:
        shadow_contract["governance"]["allowed_zones"] = allowed_zones

    policy = GovernancePolicy.from_contract(shadow_contract, as_of=as_of)
    governed_docs, excluded_counts = filter_governed_docs(corpus, policy)
    _, gov_adj = build_ontology_graph(governed_docs)

    gov_bm25 = BM25Index(governed_docs, k1=ret["bm25_k1"], b=ret["bm25_b"])
    gov_vec = VectorIndex(governed_docs, dim=ret["embed_dim"])

    top_k = int(gov_cfg.get("shadow_drift_top_k", 5))
    max_hops = int(graph_cfg.get("max_hops", 2))
    graph_top_k = int(graph_cfg.get("graph_top_k", 10))
    edge_weight = float(graph_cfg.get("edge_weight", 0.35))

    base_lists: list[list[str]] = []
    cand_lists: list[list[str]] = []
    abstention_shifts = 0

    for q in eval_queries:
        b0 = fuse_rrf(
            base_bm25.search(q["query"], q["tenant_id"], top_k=ret["bm25_top_k"]),
            base_vec.search(q["query"], q["tenant_id"], top_k=ret["vector_top_k"]),
            k=ret["rrf_k"],
        )
        g0 = expand_and_fuse_graphrag(b0, base_adj, max_hops=max_hops, graph_top_k=graph_top_k, edge_weight=edge_weight)
        base_top = [cid for cid, _ in g0[:top_k]]
        base_lists.append(base_top)
        base_abstain = (not g0) or (g0[0][1] < ret["min_relevance_score"])

        b1 = fuse_rrf(
            gov_bm25.search(q["query"], q["tenant_id"], top_k=ret["bm25_top_k"]),
            gov_vec.search(q["query"], q["tenant_id"], top_k=ret["vector_top_k"]),
            k=ret["rrf_k"],
        )
        g1 = expand_and_fuse_graphrag(b1, gov_adj, max_hops=max_hops, graph_top_k=graph_top_k, edge_weight=edge_weight)
        cand_top = [cid for cid, _ in g1[:top_k]]
        cand_lists.append(cand_top)
        cand_abstain = (not g1) or (g1[0][1] < ret["min_relevance_score"])

        if base_abstain != cand_abstain:
            abstention_shifts += 1

    drift = compute_shadow_drift(base_lists, cand_lists, top_k=top_k)
    return {
        "schema_hash": schema_hash,
        "as_of": as_of,
        "corpus_total": len(corpus),
        "corpus_admitted": len(governed_docs),
        "governance_excluded": excluded_counts,
        "abstention_shifts": abstention_shifts,
        "shadow_drift": drift,
    }


def main() -> None:
    artifacts_dir = Path(__file__).resolve().parent.parent / "artifacts"
    corpus = [
        json.loads(line)
        for line in (artifacts_dir / "corpus.jsonl").read_text().splitlines()
        if line.strip()
    ]

    # Mutate an in-memory copy to simulate a deprecated chunk + a future-effective chunk
    sim_corpus = copy.deepcopy(corpus)
    for row in sim_corpus:
        if row["chunk_id"] == "POL-ACCO-02#0":
            row["trust_tier"] = "deprecated"
        elif row["chunk_id"] == "POL-ACCO-03#0":
            row["effective_from"] = "2027-01-01"

    sample_queries = [
        {"query": "Explain the rules and procedure under POL-ACCO-02", "tenant_id": "ACCOUNT"},
        {"query": "Explain the rules and procedure under POL-ACCO-03", "tenant_id": "ACCOUNT"},
        {"query": "closing platinum account", "tenant_id": "ACCOUNT"},
        {"query": "edit account details", "tenant_id": "ACCOUNT"},
        {"query": "open a new account", "tenant_id": "ACCOUNT"},
    ]

    report = run_shadow_drift_scenario(sim_corpus, sample_queries, as_of="2026-12-07")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
