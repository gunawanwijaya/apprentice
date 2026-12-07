package rag

import (
	"testing"
	"time"
)

func TestValidateIngestConflicts(t *testing.T) {
	strPtr := func(s string) *string { return &s }

	c := Contract{}
	c.Retrieval.EmbedDim = 256
	baseDoc := Chunk{
		ChunkID:    "POL-ACCO-01#0",
		TenantID:   "ACCOUNT",
		PolicyCode: "POL-ACCO-01",
		Header:     "[Tenant: ACCOUNT | Policy: POL-ACCO-01]",
		Content:    "Active account policy.",
		GovernanceMeta: GovernanceMeta{
			LakeZone:      "semantic",
			TrustTier:     "authoritative",
			EffectiveFrom: "2026-01-01",
		},
	}
	activeEng := NewEngine(c, "ac4f68194a7d", []Chunk{baseDoc})
	shadowEng := NewEngine(c, "ac4f68194a7d", []Chunk{baseDoc})

	cases := []struct {
		name       string
		incoming   Chunk
		wantReason string
	}{
		{
			name: "cross_tenant_hijack_rejected",
			incoming: Chunk{
				ChunkID:    "POL-ACCO-01#0",
				TenantID:   "ORDER",
				PolicyCode: "POL-ACCO-01",
				Content:    "hijack",
			},
			wantReason: "cross_tenant_conflict",
		},
		{
			name: "overlapping_active_policy_rejected",
			incoming: Chunk{
				ChunkID:    "POL-ACCO-01-V2#0",
				TenantID:   "ACCOUNT",
				PolicyCode: "POL-ACCO-01",
				Content:    "competing active version",
				GovernanceMeta: GovernanceMeta{
					LakeZone:      "semantic",
					TrustTier:     "authoritative",
					EffectiveFrom: "2026-06-01",
				},
			},
			wantReason: "overlapping_policy_window",
		},
		{
			name: "inverted_temporal_window_rejected",
			incoming: Chunk{
				ChunkID:    "POL-ACCO-99#0",
				TenantID:   "ACCOUNT",
				PolicyCode: "POL-ACCO-99",
				Content:    "bad dates",
				GovernanceMeta: GovernanceMeta{
					EffectiveFrom: "2026-06-01",
					EffectiveTo:   strPtr("2026-01-01"),
				},
			},
			wantReason: "invalid_temporal_window",
		},
		{
			name: "draft_amendment_allowed_in_raw_zone",
			incoming: Chunk{
				ChunkID:    "POL-ACCO-01-DRAFT#0",
				TenantID:   "ACCOUNT",
				PolicyCode: "POL-ACCO-01",
				Content:    "working draft amendment",
				GovernanceMeta: GovernanceMeta{
					LakeZone:      "raw",
					TrustTier:     "draft",
					EffectiveFrom: "2026-06-01",
				},
			},
			wantReason: "",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotReason, err := ValidateIngest(tc.incoming, activeEng, shadowEng)
			if gotReason != tc.wantReason {
				t.Fatalf("got reason %q (err=%v), want %q", gotReason, err, tc.wantReason)
			}
			if tc.wantReason != "" && err == nil {
				t.Fatalf("expected non-nil error for conflict %q", tc.wantReason)
			}
		})
	}
	_ = time.UTC
}
