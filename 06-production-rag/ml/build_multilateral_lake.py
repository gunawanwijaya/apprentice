from pathlib import Path
from typing import Any
import kagglehub
import pandas as pd

from governance import GovernancePolicy, filter_governed_docs
from multi_source_loader import normalize_kaggle_source
from multilateral_sim import MultilateralEdge, build_typed_adjacency, expand_typed_graph
from train import BM25Index, VectorIndex, fuse_rrf, load_contract


def _pick_col(csv_path: Path, candidates: list[str]) -> str:
    cols = list(pd.read_csv(csv_path, nrows=1).columns)
    lower_map = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of {candidates} found in {csv_path}; available columns: {cols}")


def _load_sliced_dataset(
    slug: str,
    tenant_id: str,
    code_prefix: str,
    title_candidates: list[str],
    body_candidates: list[str],
    max_rows: int = 10,
    lake_zone: str = "semantic",
    trust_tier: str = "authoritative",
    effective_from: str = "2026-01-01",
    effective_to: str | None = None,
    concepts: list[str] | None = None,
) -> list[dict[str, Any]]:
    ds_dir = Path(kagglehub.dataset_download(slug))
    csv_files = sorted(ds_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {ds_dir}")

    csv_path = csv_files[0]
    title_col = _pick_col(csv_path, title_candidates)
    body_col = _pick_col(csv_path, body_candidates)

    return normalize_kaggle_source(
        dataset_slug=slug,
        tenant_id=tenant_id,
        code_prefix=code_prefix,
        title_col=title_col,
        body_col=body_col,
        lake_zone=lake_zone,
        trust_tier=trust_tier,
        effective_from=effective_from,
        effective_to=effective_to,
        concepts=concepts,
        max_rows=max_rows,
    )


def build_two_dataset_lake(as_of: str = "2026-12-07") -> tuple[list[dict[str, Any]], list[MultilateralEdge]]:
    # 1. Procurement tenders slice
    proc_docs = _load_sliced_dataset(
        slug="shivamb/government-procurement-dataset",
        tenant_id="MULTILATERAL_LAKE",
        code_prefix="PROC-TND",
        title_candidates=["agency", "tender_detail_status", "tender_no."],
        body_candidates=["tender_description", "supplier_name"],
        max_rows=6,
        lake_zone="semantic",
        trust_tier="authoritative",
        effective_from="2026-01-01",
        concepts=["procurement_controls", "tender_execution"],
    )

    # 2. Active compliance clauses slice
    active_clauses = _load_sliced_dataset(
        slug="bahushruth/legalclausedataset",
        tenant_id="MULTILATERAL_LAKE",
        code_prefix="CLSE-ACT",
        title_candidates=["clause_type", "category", "title", "type"],
        body_candidates=["clause_text", "text", "clause", "content"],
        max_rows=5,
        lake_zone="semantic",
        trust_tier="authoritative",
        effective_from="2026-02-01",
        concepts=["safeguard_obligations", "procurement_controls"],
    )

    # 3. Simulate one deprecated clause + one raw draft clause in the same lake
    all_clauses = _load_sliced_dataset(
        slug="bahushruth/legalclausedataset",
        tenant_id="MULTILATERAL_LAKE",
        code_prefix="CLSE-GOV",
        title_candidates=["clause_type", "category", "title", "type"],
        body_candidates=["clause_text", "text", "clause", "content"],
        max_rows=7,
        lake_zone="semantic",
        trust_tier="authoritative",
        effective_from="2025-01-01",
        concepts=["safeguard_obligations"],
    )
    gov_sim_docs: list[dict[str, Any]] = []
    if len(all_clauses) >= 6:
        depr_doc = dict(all_clauses[5])
        depr_doc["trust_tier"] = "deprecated"
        depr_doc["effective_to"] = "2026-01-31"
        gov_sim_docs.append(depr_doc)
    if len(all_clauses) >= 7:
        draft_doc = dict(all_clauses[6])
        draft_doc["lake_zone"] = "raw"
        draft_doc["trust_tier"] = "draft"
        gov_sim_docs.append(draft_doc)

    corpus = proc_docs + active_clauses + gov_sim_docs

    # Cross-record ontology edges linking tenders -> obligations -> superseding clauses
    edges: list[MultilateralEdge] = []
    if proc_docs and active_clauses:
        edges.append(
            MultilateralEdge(
                src=proc_docs[0]["chunk_id"],
                dst=active_clauses[0]["chunk_id"],
                relation="REQUIRES_PROCUREMENT",
                tenant_id="MULTILATERAL_LAKE",
                weight=0.9,
            )
        )
    if len(active_clauses) >= 2:
        edges.append(
            MultilateralEdge(
                src=active_clauses[0]["chunk_id"],
                dst=active_clauses[1]["chunk_id"],
                relation="TRIGGERS_SAFEGUARD",
                tenant_id="MULTILATERAL_LAKE",
                weight=0.85,
            )
        )
    if gov_sim_docs and active_clauses:
        edges.append(
            MultilateralEdge(
                src=gov_sim_docs[0]["chunk_id"],
                dst=active_clauses[0]["chunk_id"],
                relation="SUPERSEDED_BY",
                tenant_id="MULTILATERAL_LAKE",
                weight=1.0,
            )
        )

    return corpus, edges


if __name__ == "__main__":
    contract, schema_hash = load_contract()
    ret = contract["retrieval"]
    corpus, edges = build_two_dataset_lake()

    policy = GovernancePolicy.from_contract(contract, as_of="2026-12-07")
    admitted, excluded = filter_governed_docs(corpus, policy)
    admitted_ids = {d["chunk_id"] for d in admitted}
    adj = build_typed_adjacency(edges)

    bm25 = BM25Index(admitted, k1=ret["bm25_k1"], b=ret["bm25_b"])
    vec = VectorIndex(admitted, dim=ret["embed_dim"])

    sample_q = f"What contractual obligations apply alongside {corpus[0]['policy_code']}?"
    rrf_hits = fuse_rrf(
        bm25.search(sample_q, "MULTILATERAL_LAKE", top_k=ret["bm25_top_k"]),
        vec.search(sample_q, "MULTILATERAL_LAKE", top_k=ret["vector_top_k"]),
        k=ret["rrf_k"],
    )
    graph_hits, paths = expand_typed_graph(rrf_hits, adj, admitted_ids=admitted_ids, max_hops=2)

    print("schema_hash:", schema_hash)
    print("admitted:", len(admitted), "| excluded:", excluded)
    print("rrf_top5:", [cid for cid, _ in rrf_hits[:5]])
    print("graph_top5:", [cid for cid, _ in graph_hits[:5]])
    print("graph_paths:", paths)
