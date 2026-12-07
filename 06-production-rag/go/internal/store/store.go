package store

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/gunawanwijaya/apprentice/06-production-rag/go/internal/rag"
	"github.com/jackc/pgx/v5/pgxpool"
)

type PGStore struct {
	pool     *pgxpool.Pool
	embedDim int
}

func NewPGStore(ctx context.Context, dsn string, embedDim int) (*PGStore, error) {
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		return nil, err
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		return nil, err
	}
	s := &PGStore{pool: pool, embedDim: embedDim}
	if err := s.migrate(ctx); err != nil {
		pool.Close()
		return nil, err
	}
	return s, nil
}

func (s *PGStore) Close() { s.pool.Close() }

func (s *PGStore) migrate(ctx context.Context) error {
	// embedDim is an internal integer contract setting, not user input;
	// all runtime data values below are passed via bound $1..$N parameters.
	ddl := fmt.Sprintf(`
		CREATE EXTENSION IF NOT EXISTS vector;
		CREATE TABLE IF NOT EXISTS rag_chunks (
			chunk_id            TEXT PRIMARY KEY,
			tenant_id           TEXT NOT NULL,
			policy_code         TEXT NOT NULL,
			intent              TEXT NOT NULL,
			header              TEXT NOT NULL,
			content             TEXT NOT NULL,
			indexed_text        TEXT NOT NULL,
			lake_zone           TEXT NOT NULL DEFAULT 'semantic',
			trust_tier          TEXT NOT NULL DEFAULT 'authoritative',
			data_classification TEXT NOT NULL DEFAULT 'internal',
			effective_from      TEXT NOT NULL DEFAULT '2026-01-01',
			effective_to        TEXT,
			concepts_json       TEXT NOT NULL DEFAULT '[]',
			slots_json          TEXT NOT NULL DEFAULT '[]',
			lineage_json        TEXT NOT NULL DEFAULT '{}',
			embedding           vector(%d) NOT NULL,
			tsv                 tsvector GENERATED ALWAYS AS (to_tsvector('english', indexed_text)) STORED,
			updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
		);
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS lake_zone TEXT NOT NULL DEFAULT 'semantic';
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS trust_tier TEXT NOT NULL DEFAULT 'authoritative';
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS data_classification TEXT NOT NULL DEFAULT 'internal';
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS effective_from TEXT NOT NULL DEFAULT '2026-01-01';
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS effective_to TEXT;
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS concepts_json TEXT NOT NULL DEFAULT '[]';
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS slots_json TEXT NOT NULL DEFAULT '[]';
		ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS lineage_json TEXT NOT NULL DEFAULT '{}';
		CREATE INDEX IF NOT EXISTS idx_rag_chunks_tenant ON rag_chunks (tenant_id);
		CREATE INDEX IF NOT EXISTS idx_rag_chunks_gov ON rag_chunks (tenant_id, lake_zone, trust_tier);
		CREATE INDEX IF NOT EXISTS idx_rag_chunks_tsv ON rag_chunks USING GIN (tsv);
		CREATE INDEX IF NOT EXISTS idx_rag_chunks_hnsw ON rag_chunks USING hnsw (embedding vector_cosine_ops);
	`, s.embedDim)
	_, err := s.pool.Exec(ctx, ddl)
	return err
}

func normalizeGovernanceFields(c rag.Chunk) (zone, trust, classif, effFrom string, effTo *string, conceptsJSON, slotsJSON, lineageJSON string, err error) {
	zone = strings.TrimSpace(c.LakeZone)
	if zone == "" {
		zone = "semantic"
	}
	trust = strings.TrimSpace(c.TrustTier)
	if trust == "" {
		trust = "authoritative"
	}
	classif = strings.TrimSpace(c.DataClassification)
	if classif == "" {
		classif = "internal"
	}
	effFrom = strings.TrimSpace(c.EffectiveFrom)
	if effFrom == "" {
		effFrom = "2026-01-01"
	}
	if c.EffectiveTo != nil && strings.TrimSpace(*c.EffectiveTo) != "" {
		v := strings.TrimSpace(*c.EffectiveTo)
		effTo = &v
	}

	rawConcepts, err := json.Marshal(nonNilSlice(c.Concepts))
	if err != nil {
		return "", "", "", "", nil, "", "", "", err
	}
	rawSlots, err := json.Marshal(nonNilSlice(c.Slots))
	if err != nil {
		return "", "", "", "", nil, "", "", "", err
	}
	var rawLineage []byte
	if c.LineageRef != nil {
		rawLineage, err = json.Marshal(c.LineageRef)
	} else {
		rawLineage, err = json.Marshal(map[string]any{})
	}
	if err != nil {
		return "", "", "", "", nil, "", "", "", err
	}

	return zone, trust, classif, effFrom, effTo, string(rawConcepts), string(rawSlots), string(rawLineage), nil
}

func nonNilSlice(in []string) []string {
	if len(in) == 0 {
		return []string{}
	}
	return in
}

func (s *PGStore) UpsertChunk(ctx context.Context, c rag.Chunk) error {
	if c.IndexedText == "" {
		c.IndexedText = c.Header + "\n" + c.Content
	}
	zone, trust, classif, effFrom, effTo, conceptsJSON, slotsJSON, lineageJSON, err := normalizeGovernanceFields(c)
	if err != nil {
		return err
	}

	vec := rag.EmbedText(c.IndexedText, s.embedDim)
	_, err = s.pool.Exec(ctx, `
		INSERT INTO rag_chunks (
			chunk_id, tenant_id, policy_code, intent, header, content, indexed_text,
			lake_zone, trust_tier, data_classification, effective_from, effective_to,
			concepts_json, slots_json, lineage_json, embedding
		)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16::vector)
		ON CONFLICT (chunk_id) DO UPDATE SET
			tenant_id           = EXCLUDED.tenant_id,
			policy_code         = EXCLUDED.policy_code,
			intent              = EXCLUDED.intent,
			header              = EXCLUDED.header,
			content             = EXCLUDED.content,
			indexed_text        = EXCLUDED.indexed_text,
			lake_zone           = EXCLUDED.lake_zone,
			trust_tier          = EXCLUDED.trust_tier,
			data_classification = EXCLUDED.data_classification,
			effective_from      = EXCLUDED.effective_from,
			effective_to        = EXCLUDED.effective_to,
			concepts_json       = EXCLUDED.concepts_json,
			slots_json          = EXCLUDED.slots_json,
			lineage_json        = EXCLUDED.lineage_json,
			embedding           = EXCLUDED.embedding,
			updated_at          = now()
	`,
		c.ChunkID, c.TenantID, c.PolicyCode, c.Intent, c.Header, c.Content, c.IndexedText,
		zone, trust, classif, effFrom, effTo,
		conceptsJSON, slotsJSON, lineageJSON, formatVector(vec),
	)
	return err
}

func scanGovernedRows(rows interface {
	Next() bool
	Scan(dest ...any) error
	Err() error
}) ([]rag.Chunk, error) {
	var out []rag.Chunk
	for rows.Next() {
		var c rag.Chunk
		var effTo *string
		var conceptsJSON, slotsJSON, lineageJSON string
		if err := rows.Scan(
			&c.ChunkID, &c.TenantID, &c.PolicyCode, &c.Intent, &c.Header, &c.Content, &c.IndexedText,
			&c.LakeZone, &c.TrustTier, &c.DataClassification, &c.EffectiveFrom, &effTo,
			&conceptsJSON, &slotsJSON, &lineageJSON,
		); err != nil {
			return nil, err
		}
		c.EffectiveTo = effTo
		_ = json.Unmarshal([]byte(conceptsJSON), &c.Concepts)
		_ = json.Unmarshal([]byte(slotsJSON), &c.Slots)
		var lin rag.LineageRef
		if err := json.Unmarshal([]byte(lineageJSON), &lin); err == nil && (lin.SourceDataset != "" || lin.PolicyCode != "") {
			c.LineageRef = &lin
		}
		out = append(out, c)
	}
	return out, rows.Err()
}

func (s *PGStore) LoadAll(ctx context.Context) ([]rag.Chunk, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT
			chunk_id, tenant_id, policy_code, intent, header, content, indexed_text,
			lake_zone, trust_tier, data_classification, effective_from, effective_to,
			concepts_json, slots_json, lineage_json
		FROM rag_chunks
		ORDER BY chunk_id
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	return scanGovernedRows(rows)
}

// LoadGovernedByTenant queries a single tenant using parameterized filters so
// admission predicates are enforced at the SQL layer as well as in memory.
func (s *PGStore) LoadGovernedByTenant(ctx context.Context, tenantID string, allowedZones []string, excludeDeprecated bool, asOfDate string) ([]rag.Chunk, error) {
	if len(allowedZones) == 0 {
		allowedZones = []string{"curated", "semantic"}
	}
	rows, err := s.pool.Query(ctx, `
		SELECT
			chunk_id, tenant_id, policy_code, intent, header, content, indexed_text,
			lake_zone, trust_tier, data_classification, effective_from, effective_to,
			concepts_json, slots_json, lineage_json
		FROM rag_chunks
		WHERE tenant_id = $1
		  AND lake_zone = ANY($2::text[])
		  AND (NOT $3::bool OR trust_tier <> 'deprecated')
		  AND ($4::text = '' OR effective_from <= $4::text)
		  AND ($4::text = '' OR effective_to IS NULL OR effective_to = '' OR effective_to >= $4::text)
		ORDER BY chunk_id
	`, tenantID, allowedZones, excludeDeprecated, asOfDate)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	return scanGovernedRows(rows)
}

func formatVector(v []float64) string {
	var b strings.Builder
	b.WriteByte('[')
	for i, x := range v {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatFloat(x, 'f', 6, 64))
	}
	b.WriteByte(']')
	return b.String()
}

type S3Store struct {
	client *s3.Client
	bucket string
}

func NewS3Store(ctx context.Context, endpoint, accessKey, secretKey, bucket string) (*S3Store, error) {
	cfg, err := awsconfig.LoadDefaultConfig(ctx,
		awsconfig.WithRegion("us-east-1"),
		awsconfig.WithCredentialsProvider(credentials.NewStaticCredentialsProvider(accessKey, secretKey, "")),
	)
	if err != nil {
		return nil, err
	}
	client := s3.NewFromConfig(cfg, func(o *s3.Options) {
		o.BaseEndpoint = aws.String(endpoint)
		o.UsePathStyle = true
	})
	_, _ = client.CreateBucket(ctx, &s3.CreateBucketInput{Bucket: aws.String(bucket)})
	return &S3Store{client: client, bucket: bucket}, nil
}

func (s *S3Store) ArchiveChunk(ctx context.Context, c rag.Chunk) error {
	raw, err := json.Marshal(c)
	if err != nil {
		return err
	}
	key := fmt.Sprintf("tenants/%s/%s.json", strings.ToUpper(c.TenantID), c.ChunkID)
	_, err = s.client.PutObject(ctx, &s3.PutObjectInput{
		Bucket:      aws.String(s.bucket),
		Key:         aws.String(key),
		Body:        bytes.NewReader(raw),
		ContentType: aws.String("application/json"),
	})
	return err
}
