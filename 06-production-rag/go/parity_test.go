package parity_test

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gunawanwijaya/apprentice/06-production-rag/go/internal/contract"
	"github.com/gunawanwijaya/apprentice/06-production-rag/go/internal/rag"
)

type goldenFile struct {
	SchemaVersion string `json:"schema_version"`
	SchemaHash    string `json:"schema_hash"`
	CorpusSize    int    `json:"corpus_size"`
	GoldenCases   []struct {
		Query           string  `json:"query"`
		TenantID        string  `json:"tenant_id"`
		QueryType       string  `json:"query_type"`
		ExpectedChunkID string  `json:"expected_chunk_id"`
		TopRRFChunkID   string  `json:"top_rrf_chunk_id"`
		TopRRFScore     float64 `json:"top_rrf_score"`
	} `json:"golden_cases"`
}

func loadTestEngine(t *testing.T) (*rag.Engine, goldenFile) {
	t.Helper()
	root := ".."
	c, hash, err := rag.LoadContract(filepath.Join(root, "feature_contract.json"))
	if err != nil {
		t.Fatalf("load contract: %v", err)
	}
	docs, err := rag.LoadCorpusJSONL(filepath.Join(root, "artifacts", "corpus.jsonl"))
	if err != nil {
		t.Fatalf("load corpus: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(root, "artifacts", "golden_fixtures.json"))
	if err != nil {
		t.Fatalf("read golden fixtures: %v", err)
	}
	var g goldenFile
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("unmarshal golden fixtures: %v", err)
	}
	return rag.NewEngine(c, hash, docs), g
}

func TestPythonGoParity(t *testing.T) {
	eng, g := loadTestEngine(t)
	if contract.SchemaHash != eng.SchemaHash {
		t.Fatalf("codegen hash mismatch: codegen=%s runtime=%s", contract.SchemaHash, eng.SchemaHash)
	}
	if eng.SchemaHash != g.SchemaHash {
		t.Fatalf("schema hash mismatch: go=%s python=%s", eng.SchemaHash, g.SchemaHash)
	}
	if eng.CorpusSize() != g.CorpusSize {
		t.Fatalf("corpus size mismatch: go=%d python=%d", eng.CorpusSize(), g.CorpusSize)
	}

	ctx := context.Background()
	for i, tc := range g.GoldenCases {
		hits, err := eng.Retrieve(ctx, tc.Query, tc.TenantID)
		if err != nil {
			t.Fatalf("case %d retrieve error: %v", i, err)
		}
		if len(hits) == 0 {
			t.Fatalf("case %d returned 0 hits for query %q", i, tc.Query)
		}
		if hits[0].Chunk.ChunkID != tc.TopRRFChunkID {
			t.Errorf("case %d (%s) top chunk mismatch: go=%s python=%s",
				i, tc.QueryType, hits[0].Chunk.ChunkID, tc.TopRRFChunkID)
		}
		if math.Abs(hits[0].Score-tc.TopRRFScore) > 1e-5 {
			t.Errorf("case %d (%s) top score mismatch: go=%.6f python=%.6f",
				i, tc.QueryType, hits[0].Score, tc.TopRRFScore)
		}
	}
}

func TestTenantIsolationAndCitations(t *testing.T) {
	eng, _ := loadTestEngine(t)
	ctx := context.Background()

	if _, err := eng.Retrieve(ctx, "cancel my order", ""); err == nil {
		t.Fatalf("expected error when tenant_id is empty")
	}

	hits, err := eng.Retrieve(ctx, "how do I cancel my order", "ORDER")
	if err != nil {
		t.Fatalf("retrieve ORDER: %v", err)
	}
	for _, h := range hits {
		if h.Chunk.TenantID != "ORDER" {
			t.Fatalf("tenant leak detected: got %s, want ORDER", h.Chunk.TenantID)
		}
	}

	goodAnswer := "Follow the policy in [" + hits[0].Chunk.ChunkID + "]."
	if ok, _, inv := rag.VerifyCitations(goodAnswer, hits); !ok || len(inv) > 0 {
		t.Fatalf("expected valid citation, got ok=%v invalid=%v", ok, inv)
	}
	badAnswer := "According to [POL-FAKE-99#0], you get a free car."
	if ok, _, inv := rag.VerifyCitations(badAnswer, hits); ok || len(inv) != 1 {
		t.Fatalf("expected invalid citation detection, got ok=%v invalid=%v", ok, inv)
	}
}

func TestGovernedGraphRAG(t *testing.T) {
	eng, _ := loadTestEngine(t)
	gi, err := rag.LoadGraphEdgesJSONL("../artifacts/graph_edges.jsonl")
	if err != nil {
		t.Fatalf("load graph edges: %v", err)
	}
	hits, err := eng.RetrieveWithGraph(context.Background(), "open new account", "ACCOUNT", gi)
	if err != nil {
		t.Fatalf("retrieve with graph: %v", err)
	}
	if len(hits) == 0 {
		t.Fatalf("expected hits from graph-augmented retrieval")
	}
	for _, h := range hits {
		if h.Chunk.TenantID != "ACCOUNT" {
			t.Fatalf("tenant leak in graph expansion: got %s, want ACCOUNT", h.Chunk.TenantID)
		}
	}
}

func TestGovernanceAdmissionFilters(t *testing.T) {
	asOf := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	futureFrom := "2027-01-01"
	pastTo := "2025-12-31"
	activeTo := "2027-06-01"

	docs := []rag.Chunk{
		{
			ChunkID:  "POL-RAW-01#0",
			TenantID: "ACCOUNT",
			GovernanceMeta: rag.GovernanceMeta{
				LakeZone:      "raw",
				TrustTier:     "authoritative",
				EffectiveFrom: "2026-01-01",
			},
		},
		{
			ChunkID:  "POL-DEPR-01#0",
			TenantID: "ACCOUNT",
			GovernanceMeta: rag.GovernanceMeta{
				LakeZone:      "semantic",
				TrustTier:     "deprecated",
				EffectiveFrom: "2026-01-01",
			},
		},
		{
			ChunkID:  "POL-FUTURE-01#0",
			TenantID: "ACCOUNT",
			GovernanceMeta: rag.GovernanceMeta{
				LakeZone:      "semantic",
				TrustTier:     "authoritative",
				EffectiveFrom: futureFrom,
			},
		},
		{
			ChunkID:  "POL-EXPIRED-01#0",
			TenantID: "ACCOUNT",
			GovernanceMeta: rag.GovernanceMeta{
				LakeZone:      "semantic",
				TrustTier:     "authoritative",
				EffectiveFrom: "2020-01-01",
				EffectiveTo:   &pastTo,
			},
		},
		{
			ChunkID:  "POL-VALID-01#0",
			TenantID: "ACCOUNT",
			GovernanceMeta: rag.GovernanceMeta{
				LakeZone:      "semantic",
				TrustTier:     "authoritative",
				EffectiveFrom: "2026-01-01",
				EffectiveTo:   &activeTo,
			},
		},
	}

	admitted, excluded := rag.FilterGovernedChunks(
		docs,
		asOf,
		true,
		true,
		true,
		[]string{"curated", "semantic"},
	)

	if len(admitted) != 1 || admitted[0].ChunkID != "POL-VALID-01#0" {
		t.Fatalf("expected only POL-VALID-01#0 admitted, got %+v", admitted)
	}
	if excluded["zone_filtered"] != 1 {
		t.Errorf("expected zone_filtered=1, got %d", excluded["zone_filtered"])
	}
	if excluded["deprecated_filtered"] != 1 {
		t.Errorf("expected deprecated_filtered=1, got %d", excluded["deprecated_filtered"])
	}
	if excluded["not_yet_effective"] != 1 {
		t.Errorf("expected not_yet_effective=1, got %d", excluded["not_yet_effective"])
	}
	if excluded["expired"] != 1 {
		t.Errorf("expected expired=1, got %d", excluded["expired"])
	}
}

func TestGraphRAGNilSafeAndZeroHopFallback(t *testing.T) {
	eng, _ := loadTestEngine(t)
	ctx := context.Background()

	baseHits, err := eng.Retrieve(ctx, "open new account", "ACCOUNT")
	if err != nil {
		t.Fatalf("base retrieve failed: %v", err)
	}

	// Nil GraphIndex should safely fall back to base retrieval without panicking.
	nilGraphHits, err := eng.RetrieveWithGraph(ctx, "open new account", "ACCOUNT", nil)
	if err != nil {
		t.Fatalf("nil graph retrieve failed: %v", err)
	}
	if len(nilGraphHits) != len(baseHits) {
		t.Fatalf("expected %d hits on nil graph fallback, got %d", len(baseHits), len(nilGraphHits))
	}

	// Zero max_hops with GraphRAG enabled should return base retrieval order.
	zeroHopEng := rag.NewEngine(eng.Contract, eng.SchemaHash, nil)
	docs, err := rag.LoadCorpusJSONL("../artifacts/corpus.jsonl")
	if err != nil {
		t.Fatalf("reload corpus: %v", err)
	}
	c0 := eng.Contract
	c0.GraphRAG.Enabled = true
	c0.GraphRAG.MaxHops = 0
	zeroHopEng = rag.NewEngine(c0, eng.SchemaHash, docs)

	gi, err := rag.LoadGraphEdgesJSONL("../artifacts/graph_edges.jsonl")
	if err != nil {
		t.Fatalf("load graph edges: %v", err)
	}
	zHits, err := zeroHopEng.RetrieveWithGraph(ctx, "open new account", "ACCOUNT", gi)
	if err != nil {
		t.Fatalf("zero-hop retrieve failed: %v", err)
	}
	if len(zHits) == 0 || zHits[0].Chunk.ChunkID != baseHits[0].Chunk.ChunkID {
		t.Fatalf("expected top hit %s on 0-hop graph run, got %+v", baseHits[0].Chunk.ChunkID, zHits)
	}
}

func TestAbstentionAndEmptyQueryEdgeCases(t *testing.T) {
	eng, _ := loadTestEngine(t)
	ctx := context.Background()

	// Empty hits should trigger abstention.
	if !eng.ShouldAbstain(nil) {
		t.Fatalf("expected ShouldAbstain(nil) == true")
	}

	// Below min_relevance_score should trigger abstention; at or above should not.
	lowScore := []rag.ScoredChunk{{Score: eng.Contract.Retrieval.MinRelevanceScore * 0.5}}
	if !eng.ShouldAbstain(lowScore) {
		t.Fatalf("expected abstention below min_relevance_score")
	}
	okScore := []rag.ScoredChunk{{Score: eng.Contract.Retrieval.MinRelevanceScore}}
	if eng.ShouldAbstain(okScore) {
		t.Fatalf("did not expect abstention at exact min_relevance_score")
	}

	// Whitespace-only query on valid tenant should not error.
	hits, err := eng.Retrieve(ctx, "   ", "ACCOUNT")
	if err != nil {
		t.Fatalf("whitespace query returned unexpected error: %v", err)
	}
	if len(hits) != 0 {
		t.Fatalf("expected 0 hits for whitespace query, got %d", len(hits))
	}

	// Missing citations or duplicate valid citations should behave deterministically.
	if ok, _, _ := rag.VerifyCitations("No brackets here.", okScore); ok {
		t.Fatalf("expected false when no citations are present")
	}
}

func topKJaccard(a, b []rag.ScoredChunk, k int) float64 {
	setA := make(map[string]struct{}, k)
	for i := 0; i < len(a) && i < k; i++ {
		setA[a[i].Chunk.ChunkID] = struct{}{}
	}
	setB := make(map[string]struct{}, k)
	for i := 0; i < len(b) && i < k; i++ {
		setB[b[i].Chunk.ChunkID] = struct{}{}
	}
	if len(setA) == 0 && len(setB) == 0 {
		return 1.0
	}
	union := make(map[string]struct{}, len(setA)+len(setB))
	for id := range setA {
		union[id] = struct{}{}
	}
	inter := 0
	for id := range setB {
		union[id] = struct{}{}
		if _, ok := setA[id]; ok {
			inter++
		}
	}
	return float64(inter) / float64(len(union))
}

func TestPolicyDeprecationAndTemporalShadowDrift(t *testing.T) {
	baseEng, _ := loadTestEngine(t)
	rawDocs, err := rag.LoadCorpusJSONL("../artifacts/corpus.jsonl")
	if err != nil {
		t.Fatalf("load corpus: %v", err)
	}
	gi, err := rag.LoadGraphEdgesJSONL("../artifacts/graph_edges.jsonl")
	if err != nil {
		t.Fatalf("load graph edges: %v", err)
	}

	// Simulate an in-memory policy lifecycle event:
	// - POL-ACCO-02#0 becomes deprecated
	// - POL-ACCO-03#0 is not yet effective until 2027-01-01
	simDocs := make([]rag.Chunk, len(rawDocs))
	copy(simDocs, rawDocs)
	for i := range simDocs {
		switch simDocs[i].ChunkID {
		case "POL-ACCO-02#0":
			simDocs[i].TrustTier = "deprecated"
		case "POL-ACCO-03#0":
			simDocs[i].EffectiveFrom = "2027-01-01"
		}
	}

	asOf := time.Date(2026, 12, 7, 0, 0, 0, 0, time.UTC)
	allowedZones := baseEng.Contract.Governance.AllowedZones
	if len(allowedZones) == 0 {
		allowedZones = []string{"curated", "semantic"}
	}

	admittedDocs, excluded := rag.FilterGovernedChunks(
		simDocs,
		asOf,
		true,
		true,
		true,
		allowedZones,
	)
	if len(admittedDocs) != len(simDocs)-2 {
		t.Fatalf("expected %d admitted docs after excluding 2 policies, got %d", len(simDocs)-2, len(admittedDocs))
	}
	if excluded["deprecated_filtered"] != 1 || excluded["not_yet_effective"] != 1 {
		t.Fatalf("unexpected exclusion counts: %+v", excluded)
	}

	// Shadow reference uses the permissive/unfiltered simulation corpus;
	// governed engine uses only admittedDocs.
	shadowEng := rag.NewEngine(baseEng.Contract, baseEng.SchemaHash, simDocs)
	govEng := rag.NewEngine(baseEng.Contract, baseEng.SchemaHash, admittedDocs)

	ctx := context.Background()
	queries := []string{
		"Explain the rules and procedure under POL-ACCO-02",
		"Explain the rules and procedure under POL-ACCO-03",
		"closing platinum account",
		"edit account details",
		"open a new account",
	}

	var overlapSum float64
	driftedCount := 0
	for _, q := range queries {
		sHits, err := shadowEng.RetrieveWithGraph(ctx, q, "ACCOUNT", gi)
		if err != nil {
			t.Fatalf("shadow retrieve %q: %v", q, err)
		}
		gHits, err := govEng.RetrieveWithGraph(ctx, q, "ACCOUNT", gi)
		if err != nil {
			t.Fatalf("governed retrieve %q: %v", q, err)
		}

		// Excluded chunks must never appear in governed results.
		for _, h := range gHits {
			if h.Chunk.ChunkID == "POL-ACCO-02#0" || h.Chunk.ChunkID == "POL-ACCO-03#0" {
				t.Fatalf("excluded policy %s leaked into governed hits for query %q", h.Chunk.ChunkID, q)
			}
		}

		ov := topKJaccard(sHits, gHits, 5)
		overlapSum += ov
		if ov < 1.0 {
			driftedCount++
		}
	}

	meanOverlap := overlapSum / float64(len(queries))
	if driftedCount == 0 || meanOverlap >= 1.0 {
		t.Fatalf("expected measurable shadow drift when deprecating POL-ACCO-02#0 and deferring POL-ACCO-03#0, got meanOverlap=%.4f drifted=%d", meanOverlap, driftedCount)
	}
}
