-- Stage 6: operating pgvector: build settings, index size, usage, and an atomic blue/green switch.
-- Run after 04_filtering.sql (reuses the tickets table).
SET maintenance_work_mem = '256MB';            -- an HNSW build that fits in memory is much faster
SET max_parallel_maintenance_workers = 2;      -- parallel HNSW builds (pgvector 0.6.0+)

-- Rebuild without blocking writes. Watch progress from another session with:
--   SELECT phase, blocks_done, blocks_total, tuples_done FROM pg_stat_progress_create_index;
REINDEX INDEX CONCURRENTLY tickets_hnsw;

-- Index size next to table size: the graph is often a large share of the footprint.
SELECT c.relname,
       pg_size_pretty(pg_relation_size(c.oid)) AS size
FROM pg_class c
WHERE c.relname IN ('tickets', 'tickets_hnsw', 'tickets_hnsw_t1', 'tickets_tenant')
ORDER BY pg_relation_size(c.oid) DESC;

-- Which indexes queries actually use (idx_scan stays 0 for an index nobody hits).
SELECT indexrelname, idx_scan
FROM pg_stat_user_indexes
WHERE relname = 'tickets'
ORDER BY indexrelname;

-- Blue/green re-embedding: build the new table beside the old one, then swap a view in one
-- transaction. PostgreSQL DDL is transactional, so readers see either version, never neither.
DROP VIEW IF EXISTS tickets_live;
DROP TABLE IF EXISTS tickets_v2;
CREATE VIEW tickets_live AS SELECT id, tenant_id, embedding::text AS embedding_text FROM tickets;

CREATE TABLE tickets_v2 (
    id        bigint PRIMARY KEY,
    tenant_id int    NOT NULL,
    embedding vector(8) NOT NULL                -- new model, new dimension
);
INSERT INTO tickets_v2
SELECT id, tenant_id, subvector(embedding, 1, 8)::vector(8)  -- stand-in for re-embedding with a new model
FROM tickets;
CREATE INDEX tickets_v2_hnsw ON tickets_v2 USING hnsw (embedding vector_cosine_ops);

BEGIN;
DROP VIEW tickets_live;
CREATE VIEW tickets_live AS SELECT id, tenant_id, embedding::text AS embedding_text FROM tickets_v2;
COMMIT;

DO $$
DECLARE dims int;
BEGIN
    SELECT vector_dims(embedding_text::vector) INTO dims FROM tickets_live LIMIT 1;
    IF dims <> 8 THEN
        RAISE EXCEPTION 'view still points at the old table (dims=%)', dims;
    END IF;
END $$;
