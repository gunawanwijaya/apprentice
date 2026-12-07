# 06 — Production RAG: Hybrid RRF, Ontology GraphRAG & Data-Lake Governance

A production-grade, multi-tenant **Hybrid + Ontology GraphRAG** service pairing an offline Python evaluation & simulation plane (`ml/`) with a pure-Go online serving & governance plane (`go/`), locked together by `feature_contract.json` (`v1.0.0`, schema hash `ac4f68194a7d`).

## What This Module Solves

1. **Exact-token blindness:** Dense embeddings blur exact policy/tender codes (`POL-ORDE-01`, `PROC-TND-01`), SKUs, and clause IDs where lexical BM25 excels.
2. **Multi-hop obligation gaps:** Flat single-chunk retrieval misses cross-record compliance chains (`Project / Tender -> Safeguard Standard -> Procurement Clause`) when target obligations do not repeat upstream identifiers.
3. **Data-lake & lifecycle leakage:** Serving `raw`/`draft` working notes, `deprecated` rules, out-of-window (`effective_from` / `effective_to`) policies, cross-tenant ID collisions, or overlapping active policy amendments.
4. **Silent policy drift & ungrounded answers:** Deploying policy lifecycle updates without quantifying Top-$K$ rank shifts, low-confidence abstention (`min_relevance_score: 0.012`), or citation verification.

---

## Architecture

```text
Offline Evaluation & Simulation Plane (Python)          Online Serving & Governance Plane (Go :8086)
──────────────────────────────────────────────          ────────────────────────────────────────────
Bitext + Kaggle Procurement & Legal Clauses             POST /v1/rag/query  |  POST /v1/rag/ingest
        │                                                                   │
   ml/train.py & lake_eval.py                                  internal/rag/{engine,graph_governance}.go
        ├── Pre-retrieval zone/trust/temporal filter            ├── Write-time 409/422 conflict gate (ValidateIngest)
        ├── artifacts/corpus.jsonl & graph_edges.jsonl ───────► ├── Active governed index + Unfiltered shadow index
        ├── artifacts/golden_fixtures.json                      ├── errgroup: BM25 + Vector (256-dim) + RRF (k=60)
        ├── artifacts/benchmark_summary.json                    ├── Bounded GraphRAG hop expansion + decay
        └── ml/shadow_sim.py (lifecycle drift)                  ├── Live Top-K Jaccard & Top-1 shift telemetry
                    │                                           └── Abstention (< 0.012) & Citation Verifier
                    ▼                                                       │            │              │
      feature_contract.json (ac4f68194a7d) ◄── internal/contract/gen.go     ▼            ▼              ▼
                                                                      pgvector:pg19    RustFS     Grafana LGTM
                                                                      (HNSW + GIN)   (S3 :9000)   (OTLP :4318)
```

---

## Offline Benchmarks & Multi-Source Data-Lake Divergence

### 1. Baseline Policy Corpus (`bitext`, 27 Canonical Chunks / 11 Tenants / 135 Queries)

| Strategy | Recall@5 | MRR@5 | Exact-Code R@5 | Paraphrase R@5 | Shadow Top-5 Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25_only` | `0.9185` | `0.7881` | `1.0000` | `0.8981` | — |
| `vector_only` | `0.9852` | `0.7898` | `0.9630` | `0.9907` | — |
| `hybrid_rrf` (`k=60`) | `0.9926` | `0.8419` | `1.0000` | `0.9907` | baseline |
| **`hybrid_graphrag`** | **`0.9926`** | **`0.8419`** | **`1.0000`** | **`0.9907`** | **`1.0000` (`0.0` drift)** |

### 2. Multi-Source Governed Lake (`Bitext` + `government-procurement-dataset` + `legalclausedataset`)

Evaluated across **40 multi-source records** (**38 admitted**, **1 `deprecated_filtered`**, **1 `zone_filtered` `raw` draft**) with cross-record `REQUIRES_PROCUREMENT`, `TRIGGERS_SAFEGUARD`, and `SUPERSEDED_BY` edges:

| Strategy | Recall@5 | MRR@5 | Top-5 Jaccard Overlap | Top-5 Drift Rate |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid_rrf` | `1.0000` | `0.5833` | baseline | baseline |
| **`ontology_graphrag`** | **`1.0000`** | **`0.8333` (`+0.2500`)** | **`0.8889`** | **`0.1111`** |

### 3. Policy Lifecycle Shadow-Drift Simulation (`as_of = 2026-12-07`)

Deprecating `POL-ACCO-02#0` (`trust_tier="deprecated"`) and scheduling `POL-ACCO-03#0` (`effective_from="2027-01-01"`) excludes both pre-retrieval (`25/27` admitted) and shifts active vs. shadow retrieval to **`0.50` Top-5 Jaccard overlap** (`0.20` Top-1 unchanged), verified identically in Python (`ml/shadow_sim.py`) and Go (`TestPolicyDeprecationAndTemporalShadowDrift`).

![BM25 vs. Vector vs. Hybrid RRF vs. GraphRAG](artifacts/rag_benchmark_summary.png)
![Multi-Source RRF vs. Ontology GraphRAG Divergence](artifacts/rag_multilateral_graph_divergence.png)
![Canonical Policy Chunks per Tenant](artifacts/rag_tenant_distribution.png)
![Top-1 Hybrid RRF Score Distribution](artifacts/rag_rrf_score_distribution.png)

---

## Data-Lake Governance & Write-Time Conflict Gates

* **Read/Boot Admission (`FilterGovernedChunks` & `PGStore.LoadGovernedByTenant`):** Enforces `tenant_id`, `allowed_zones` (`curated`, `semantic`), `exclude_deprecated`, and `[effective_from, effective_to]` bounds in both memory and parameterized SQL.
* **Write-Time Conflict Rejection (`POST /v1/rag/ingest` -> `ValidateIngest`):**
  * `409 Conflict` (`cross_tenant_conflict`): Blocks a tenant from overwriting a `chunk_id` owned by another tenant.
  * `409 Conflict` (`overlapping_policy_window`): Blocks competing `authoritative` versions of the same `policy_code` with intersecting effective windows until the prior rule is expired or deprecated.
  * `422 Unprocessable Entity` (`invalid_temporal_window`): Rejects inverted or malformed `effective_from` / `effective_to` dates.
* **Live Observability (`infra/lgtm/dashboards/06-production-rag.json`):** 4-row Grafana dashboard tracking Grounding KPIs, Top-1 score quantiles/heatmaps, sub-millisecond `bm25` / `vector` / `rrf_retrieve` / `graph` stage p95 latencies, `rag_governance_excluded_total` by reason, live Shadow Top-5 Jaccard overlap, Top-1 shift rate, and trace-correlated Loki audit streams (`rag_ingest_audit`, `rag_query_audit`).

---

## Project Layout

```text
06-production-rag/
├── README.md
├── feature_contract.json                 # Shared Python/Go contract (ac4f68194a7d)
├── artifacts/
│   ├── corpus.jsonl                      # 27 canonical multi-tenant policy chunks
│   ├── graph_edges.jsonl                 # Governed ontology graph edges
│   ├── benchmark_summary.json            # BM25, Vector, Hybrid RRF & GraphRAG metrics
│   ├── golden_fixtures.json              # 12 deterministic Python <-> Go parity cases
│   ├── rag_benchmark_summary.png
│   ├── rag_multilateral_graph_divergence.png
│   ├── rag_tenant_distribution.png
│   └── rag_rrf_score_distribution.png
├── ml/
│   ├── .python-version                   # Python 3.12
│   ├── pyproject.toml & uv.lock
│   ├── train.py                          # Baseline ingestion, GraphRAG eval & artifact export
│   ├── governance.py                     # Zone/trust/temporal admission, ontology & drift metrics
│   ├── shadow_sim.py                     # Policy deprecation & future-window shadow simulation
│   ├── multi_source_loader.py            # Kaggle multi-dataset schema normalizer
│   ├── multilateral_sim.py               # Multi-hop safeguard & procurement traversal engine
│   ├── build_multilateral_lake.py        # Procurement + legal-clause lake builder
│   ├── lake_eval.py                      # Combined 3-dataset RRF vs. GraphRAG evaluation
│   └── notebooks/
│       └── 06_hybrid_graphrag_governance_audit.ipynb
└── go/
    ├── go.mod & go.sum
    ├── parity_test.go                    # Verifies contract hash, RRF/Graph parity & shadow drift
    ├── cmd/server/main.go                # HTTP API (:8086), shadow engine, 409 gates & OTel metrics
    └── internal/
        ├── contract/                     # go:generate codegen (doc.go, gen.go, contract_gen.go)
        ├── rag/
        │   ├── engine.go                 # Parallel errgroup BM25 + Vector + RRF + grounding
        │   ├── graph_governance.go       # Bounded GraphRAG, FilterGovernedChunks & ValidateIngest
        │   └── parity_test.go            # Unit tests for write-time ingest conflict gates
        └── store/store.go                # Governed pgvector (pgx/v5) & RustFS (aws-sdk-go-v2)
```

---

## Quick Start

```bash
# From repository root:
make infra-up
make train MOD=06-production-rag
make notebook MOD=06-production-rag
make generate MOD=06-production-rag
make test MOD=06-production-rag

# Run multi-source RRF vs. Ontology GraphRAG & shadow-drift evaluations:
(cd 06-production-rag/ml && uv run python lake_eval.py)
(cd 06-production-rag/ml && uv run python shadow_sim.py)

# Start Go RAG server wired to pgvector, RustFS, and Grafana LGTM (:3000):
make serve MOD=06-production-rag
```