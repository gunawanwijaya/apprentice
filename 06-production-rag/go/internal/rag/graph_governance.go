package rag

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"strings"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
)

type LineageRef struct {
	SourceDataset string `json:"source_dataset,omitempty"`
	RecordIndex   int    `json:"record_index,omitempty"`
	PolicyCode    string `json:"policy_code,omitempty"`
}

type GovernanceMeta struct {
	LakeZone           string      `json:"lake_zone,omitempty"`
	TrustTier          string      `json:"trust_tier,omitempty"`
	DataClassification string      `json:"data_classification,omitempty"`
	EffectiveFrom      string      `json:"effective_from,omitempty"`
	EffectiveTo        *string     `json:"effective_to,omitempty"`
	Concepts           []string    `json:"concepts,omitempty"`
	Slots              []string    `json:"slots,omitempty"`
	LineageRef         *LineageRef `json:"lineage_ref,omitempty"`
}

type GraphEdge struct {
	Src      string  `json:"src"`
	Dst      string  `json:"dst"`
	Relation string  `json:"relation"`
	TenantID string  `json:"tenant_id"`
	Weight   float64 `json:"weight"`
}

type GraphIndex struct {
	adj       map[string][]GraphEdge
	edgeCount int
}

func (gi *GraphIndex) EdgeCount() int {
	if gi == nil {
		return 0
	}
	return gi.edgeCount
}

func LoadGraphEdgesJSONL(path string) (*GraphIndex, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	gi := &GraphIndex{adj: make(map[string][]GraphEdge)}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var e GraphEdge
		if err := json.Unmarshal([]byte(line), &e); err != nil {
			return nil, err
		}
		switch e.Relation {
		case "SHARED_CONCEPT", "SHARED_SLOT":
			gi.adj[e.Src] = append(gi.adj[e.Src], e)
			rev := e
			rev.Src, rev.Dst = e.Dst, e.Src
			gi.adj[rev.Src] = append(gi.adj[rev.Src], rev)
			gi.edgeCount++
		case "TRIGGERS_SAFEGUARD", "REQUIRES_PROCUREMENT", "SUPERSEDED_BY":
			gi.adj[e.Src] = append(gi.adj[e.Src], e)
			gi.edgeCount++
		}
	}
	return gi, sc.Err()
}

// RemoveChunk evicts a chunk from the active serving index when a live policy
// update marks it deprecated, raw/draft, or outside the effective window.
func (e *Engine) RemoveChunk(chunkID string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	next := make([]Chunk, 0, len(e.docs))
	removed := false
	for _, d := range e.docs {
		if d.ChunkID == chunkID {
			removed = true
			continue
		}
		next = append(next, d)
	}
	if removed {
		e.rebuildLocked(next)
	}
	return removed
}

func FilterGovernedChunks(docs []Chunk, asOf time.Time, enforceZoneTrust, excludeDeprecated, enforceTemporal bool, allowedZones []string) ([]Chunk, map[string]int) {
	allowed := make(map[string]struct{}, len(allowedZones))
	for _, z := range allowedZones {
		allowed[z] = struct{}{}
	}
	day := time.Date(asOf.Year(), asOf.Month(), asOf.Day(), 0, 0, 0, 0, time.UTC)

	out := make([]Chunk, 0, len(docs))
	excluded := make(map[string]int)

	for _, d := range docs {
		zone := d.LakeZone
		if zone == "" {
			zone = "semantic"
		}
		trust := d.TrustTier
		if trust == "" {
			trust = "authoritative"
		}

		if enforceZoneTrust {
			if _, ok := allowed[zone]; !ok {
				excluded["zone_filtered"]++
				continue
			}
		}
		if excludeDeprecated && trust == "deprecated" {
			excluded["deprecated_filtered"]++
			continue
		}
		if enforceTemporal {
			if d.EffectiveFrom != "" {
				if effFrom, err := time.Parse("2006-01-02", d.EffectiveFrom); err == nil && day.Before(effFrom) {
					excluded["not_yet_effective"]++
					continue
				}
			}
			if d.EffectiveTo != nil && *d.EffectiveTo != "" {
				if effTo, err := time.Parse("2006-01-02", *d.EffectiveTo); err == nil && day.After(effTo) {
					excluded["expired"]++
					continue
				}
			}
		}
		out = append(out, d)
	}
	return out, excluded
}

func (e *Engine) RetrieveWithGraph(ctx context.Context, query, tenantID string, gi *GraphIndex) ([]ScoredChunk, error) {
	base, err := e.Retrieve(ctx, query, tenantID)
	if err != nil || !e.Contract.GraphRAG.Enabled || gi == nil || len(base) == 0 {
		return base, err
	}

	start := time.Now()
	ctx, span := tracer.Start(ctx, "rag.graphrag")
	defer func() {
		stageDur.Record(ctx, time.Since(start).Seconds(), metric.WithAttributes(attribute.String("stage", "graph")))
		span.End()
	}()

	maxHops := e.Contract.GraphRAG.MaxHops
	graphTopK := e.Contract.GraphRAG.GraphTopK
	edgeWeight := e.Contract.GraphRAG.EdgeWeight

	scores := make(map[string]float64, len(base))
	for _, b := range base {
		scores[b.Chunk.ChunkID] = b.Score
	}

	type qNode struct {
		id  string
		hop int
		acc float64
	}

	seedLimit := 3
	if len(base) < seedLimit {
		seedLimit = len(base)
	}

	graphBoosts := make(map[string]float64)
	for i := 0; i < seedLimit; i++ {
		seedID := base[i].Chunk.ChunkID
		seedScore := base[i].Score
		visited := map[string]struct{}{seedID: {}}
		queue := []qNode{{id: seedID, hop: 0, acc: seedScore}}

		for len(queue) > 0 {
			curr := queue[0]
			queue = queue[1:]
			if curr.hop >= maxHops {
				continue
			}
			for _, edge := range gi.adj[curr.id] {
				if edge.TenantID != tenantID {
					continue
				}
				if _, seen := visited[edge.Dst]; seen {
					continue
				}
				visited[edge.Dst] = struct{}{}
				hopDecay := 1.0 / float64(curr.hop+1)
				contrib := seedScore * edgeWeight * edge.Weight * hopDecay
				if contrib > graphBoosts[edge.Dst] {
					graphBoosts[edge.Dst] = contrib
				}
				queue = append(queue, qNode{id: edge.Dst, hop: curr.hop + 1, acc: curr.acc + contrib})
			}
		}
	}

	boostHits := make([]hit, 0, len(graphBoosts))
	for id, sc := range graphBoosts {
		boostHits = append(boostHits, hit{id: id, score: sc})
	}
	boostHits = sortHits(boostHits, graphTopK)
	for _, bh := range boostHits {
		scores[bh.id] += bh.score
	}
	span.SetAttributes(attribute.Int("rag.graph_boosted", len(boostHits)))

	merged := make([]hit, 0, len(scores))
	for id, sc := range scores {
		merged = append(merged, hit{id: id, score: sc})
	}
	merged = sortHits(merged, e.Contract.Retrieval.RerankTopK)

	e.mu.RLock()
	defer e.mu.RUnlock()
	out := make([]ScoredChunk, 0, len(merged))
	for _, h := range merged {
		if ch, ok := e.docByID[h.id]; ok && ch.TenantID == tenantID {
			out = append(out, ScoredChunk{Chunk: ch, Score: h.score})
		}
	}
	return out, nil
}

// ValidateIngest enforces write-time governance conflicts before storage mutation:
// 1. Valid YYYY-MM-DD ordering (effective_from <= effective_to)
// 2. Cross-tenant chunk_id ownership lock across active and shadow stores
// 3. No overlapping effective windows for two authoritative versions of the same policy_code
func ValidateIngest(incoming Chunk, activeEngine, shadowEngine *Engine) (string, error) {
	inFrom := strings.TrimSpace(incoming.EffectiveFrom)
	if inFrom == "" {
		inFrom = "2026-01-01"
	}
	tFrom, err := time.Parse("2006-01-02", inFrom)
	if err != nil {
		return "invalid_temporal_window", err
	}

	tTo := time.Date(9999, 12, 31, 0, 0, 0, 0, time.UTC)
	if incoming.EffectiveTo != nil && strings.TrimSpace(*incoming.EffectiveTo) != "" {
		parsedTo, err := time.Parse("2006-01-02", strings.TrimSpace(*incoming.EffectiveTo))
		if err != nil {
			return "invalid_temporal_window", err
		}
		if parsedTo.Before(tFrom) {
			return "invalid_temporal_window", os.ErrInvalid
		}
		tTo = parsedTo
	}

	// 1. Cross-tenant primary-key collision check across all known chunks (active + archived/shadow).
	for _, eng := range []*Engine{shadowEngine, activeEngine} {
		if eng == nil {
			continue
		}
		eng.mu.RLock()
		existing, exists := eng.docByID[incoming.ChunkID]
		eng.mu.RUnlock()
		if exists && !strings.EqualFold(existing.TenantID, incoming.TenantID) {
			return "cross_tenant_conflict", os.ErrPermission
		}
	}

	// 2. Overlapping authoritative policy version check within the same tenant.
	inTrust := strings.TrimSpace(incoming.TrustTier)
	if inTrust == "" {
		inTrust = "authoritative"
	}
	inZone := strings.TrimSpace(incoming.LakeZone)
	if inZone == "" {
		inZone = "semantic"
	}
	if activeEngine == nil || inTrust != "authoritative" || inZone == "raw" || strings.TrimSpace(incoming.PolicyCode) == "" {
		return "", nil
	}

	activeEngine.mu.RLock()
	defer activeEngine.mu.RUnlock()

	for _, d := range activeEngine.docs {
		if d.TenantID != incoming.TenantID || d.PolicyCode != incoming.PolicyCode || d.ChunkID == incoming.ChunkID {
			continue
		}
		dTrust := strings.TrimSpace(d.TrustTier)
		if dTrust == "" {
			dTrust = "authoritative"
		}
		if dTrust != "authoritative" {
			continue
		}
		dFromStr := strings.TrimSpace(d.EffectiveFrom)
		if dFromStr == "" {
			dFromStr = "2026-01-01"
		}
		// Allow multi-chunk siblings (#0, #1) belonging to the exact same release date.
		if dFromStr == inFrom {
			continue
		}
		dFrom, err := time.Parse("2006-01-02", dFromStr)
		if err != nil {
			continue
		}
		dTo := time.Date(9999, 12, 31, 0, 0, 0, 0, time.UTC)
		if d.EffectiveTo != nil && strings.TrimSpace(*d.EffectiveTo) != "" {
			if parsed, err := time.Parse("2006-01-02", strings.TrimSpace(*d.EffectiveTo)); err == nil {
				dTo = parsed
			}
		}
		// Closed interval overlap: [tFrom, tTo] intersects [dFrom, dTo]
		if !tFrom.After(dTo) && !dFrom.After(tTo) {
			return "overlapping_policy_window", os.ErrExist
		}
	}
	return "", nil
}
