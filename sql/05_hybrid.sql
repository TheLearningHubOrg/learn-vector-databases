-- Stage 5: hybrid search in one SQL statement: full-text (tsvector) + vectors, fused with RRF.
-- Run: psql -v ON_ERROR_STOP=1 -f sql/05_hybrid.sql
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS kb;
CREATE TABLE kb (
    id        int  PRIMARY KEY,
    body      text NOT NULL,
    body_tsv  tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED,
    embedding vector(4) NOT NULL
);
CREATE INDEX kb_tsv ON kb USING gin (body_tsv);
CREATE INDEX kb_vec ON kb USING hnsw (embedding vector_cosine_ops);

-- Hand-made 4-d "embeddings": axis 1 = security, 2 = remote access, 3 = certificates, 4 = billing.
INSERT INTO kb (id, body, embedding) VALUES
 (1, 'Patch for CVE-2024-38077 in the remote desktop licensing service', '[0.6, 0.7, 0.0, 0.0]'),
 (2, 'Hardening remote desktop gateways against memory corruption',     '[0.8, 0.6, 0.0, 0.0]'),
 (3, 'Rotate TLS certificates on the load balancer',                     '[0.3, 0.0, 0.9, 0.0]'),
 (4, 'Heap overflow mitigations for Windows services',                   '[0.9, 0.2, 0.0, 0.0]'),
 (5, 'Download invoices from the billing portal',                        '[0.0, 0.0, 0.0, 1.0]');

-- Query text: 'CVE-2024-38077 or overflow'. Query embedding: mostly security.
-- RRF score = sum over the two lists of 1 / (60 + rank). Rows missing from a list add nothing.
DROP VIEW IF EXISTS kb_hybrid;
CREATE VIEW kb_hybrid AS
WITH lexical AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(body_tsv, q) DESC, id) AS r
    FROM kb, websearch_to_tsquery('english', 'CVE-2024-38077 or overflow') AS q
    WHERE body_tsv @@ q
    ORDER BY r LIMIT 20
),
semantic AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> '[0.9, 0.4, 0.0, 0.0]', id) AS r
    FROM kb
    ORDER BY r LIMIT 20
)
SELECT id,
       coalesce(1.0 / (60 + l.r), 0) + coalesce(1.0 / (60 + s.r), 0) AS rrf,
       l.r AS lexical_rank,
       s.r AS semantic_rank
FROM lexical l
FULL OUTER JOIN semantic s USING (id);

SELECT id, round(rrf, 5) AS rrf, lexical_rank, semantic_rank
FROM kb_hybrid
ORDER BY rrf DESC, id;

-- Row 1 is only third semantically; the lexical hit on the identifier lifts it.
DO $$
DECLARE fused_rank int; sem_rank int;
BEGIN
    SELECT r, semantic_rank INTO fused_rank, sem_rank FROM (
        SELECT id, semantic_rank, row_number() OVER (ORDER BY rrf DESC, id) AS r FROM kb_hybrid
    ) t WHERE id = 1;
    RAISE NOTICE 'row 1: semantic rank %, fused rank %', sem_rank, fused_rank;
    IF fused_rank >= sem_rank THEN
        RAISE EXCEPTION 'expected fusion to lift row 1 above semantic rank %, got %', sem_rank, fused_rank;
    END IF;
END $$;

-- PostgreSQL's parser splits the identifier and reads "-2024" as a signed integer.
-- Check tokenisation before you rely on exact-match recall for codes, SKUs or CVE ids.
SELECT to_tsvector('english', 'CVE-2024-38077') AS tokens,
       websearch_to_tsquery('english', 'CVE-2024-38077') AS query;
