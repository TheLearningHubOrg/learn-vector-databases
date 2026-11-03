-- Stage 2: approximate indexes in pgvector (HNSW and IVFFlat).
-- Run after 01_quickstart.sql.
DROP TABLE IF EXISTS docs;
CREATE TABLE docs (
    id        bigint PRIMARY KEY,
    tenant    int    NOT NULL,
    embedding vector(16) NOT NULL
);

-- 5,000 random unit vectors spread over 50 tenants.
INSERT INTO docs
SELECT i, i % 50, l2_normalize(array_agg(random() - 0.5)::vector(16))
FROM generate_series(1, 5000) AS i, generate_series(1, 16) AS d
GROUP BY i;

-- HNSW: m = max edges per node on upper layers, ef_construction = build beam width.
CREATE INDEX docs_hnsw ON docs USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
ANALYZE docs;

-- Query-time beam width; must be >= LIMIT to return LIMIT rows.
SET hnsw.ef_search = 40;

-- Check that the planner uses the index (needs ORDER BY <op> ... LIMIT).
DO $$
DECLARE plan text := '';
        line text;
BEGIN
    FOR line IN EXECUTE
        'EXPLAIN SELECT id FROM docs ORDER BY embedding <=> (SELECT embedding FROM docs WHERE id = 1) LIMIT 10'
    LOOP
        plan := plan || line || ' ';
    END LOOP;
    IF plan NOT LIKE '%docs_hnsw%' THEN
        RAISE EXCEPTION 'HNSW index not used: %', plan;
    END IF;
END $$;

-- Recall@10 of the index against an exact scan for one query.
CREATE TEMP TABLE q AS SELECT embedding AS v FROM docs WHERE id = 42;
CREATE TEMP TABLE approx AS
    SELECT id FROM docs ORDER BY embedding <=> (SELECT v FROM q) LIMIT 10;
SET enable_indexscan = off;
CREATE TEMP TABLE exact AS
    SELECT id FROM docs ORDER BY embedding <=> (SELECT v FROM q) LIMIT 10;
RESET enable_indexscan;
SELECT count(*) AS recall_at_10_hits FROM approx JOIN exact USING (id);

-- Filtered search: with a 2% filter the index scan may return too few rows.
-- pgvector 0.8 added iterative scans that keep walking the graph until LIMIT is met.
SET hnsw.iterative_scan = relaxed_order;
DO $$
DECLARE n int;
BEGIN
    SELECT count(*) INTO n FROM (
        SELECT id FROM docs WHERE tenant = 7
        ORDER BY embedding <=> (SELECT v FROM q) LIMIT 10
    ) s;
    IF n <> 10 THEN
        RAISE EXCEPTION 'iterative scan returned % rows', n;
    END IF;
END $$;
RESET hnsw.iterative_scan;

-- IVFFlat: k-means lists, trained from the rows present at CREATE INDEX time.
DROP INDEX docs_hnsw;
CREATE INDEX docs_ivf ON docs USING ivfflat (embedding vector_cosine_ops) WITH (lists = 70);
SET ivfflat.probes = 7;
SELECT id FROM docs ORDER BY embedding <=> (SELECT v FROM q) LIMIT 5;
