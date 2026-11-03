-- Stage 5: filtered vector search in pgvector, iterative index scans (0.8.0+) and partial indexes.
-- Run: psql -v ON_ERROR_STOP=1 -f sql/04_filtering.sql
CREATE EXTENSION IF NOT EXISTS vector;
SELECT setseed(0.42);

DROP TABLE IF EXISTS tickets CASCADE;
CREATE TABLE tickets (
    id        bigint PRIMARY KEY,
    tenant_id int    NOT NULL,
    status    text   NOT NULL,
    embedding vector(16) NOT NULL
);

-- 20,000 rows. Tenant 1 owns 40% of them; tenants 2..98 share the rest (about 0.6% each).
INSERT INTO tickets
SELECT g,
       CASE WHEN g % 5 < 2 THEN 1 ELSE 2 + (g % 97) END,
       CASE WHEN g % 4 = 0 THEN 'closed' ELSE 'open' END,
       (SELECT array_agg(random() - 0.5) FROM generate_series(1, 16) WHERE g > 0)::vector
FROM generate_series(1, 20000) AS g;

CREATE INDEX tickets_hnsw ON tickets USING hnsw (embedding vector_cosine_ops);
ANALYZE tickets;

-- Force the vector index so the effect is visible on a small table.
SET enable_seqscan = off;
SET hnsw.ef_search = 20;

-- 1. Without iterative scans the index hands back ef_search = 20 candidates, then the
--    WHERE clause removes almost all of them: fewer rows than LIMIT, silently.
DO $$
DECLARE n int;
BEGIN
    SET LOCAL hnsw.iterative_scan = off;
    SELECT count(*) INTO n FROM (
        SELECT id FROM tickets WHERE tenant_id = 37
        ORDER BY embedding <=> (SELECT embedding FROM tickets WHERE id = 1) LIMIT 10
    ) t;
    RAISE NOTICE 'iterative_scan=off returned % of 10 rows', n;
    IF n >= 10 THEN
        RAISE EXCEPTION 'expected the filter to starve the result, got % rows', n;
    END IF;
END $$;

-- 2. relaxed_order keeps walking the graph until LIMIT rows pass the filter
--    (or hnsw.max_scan_tuples is reached).
DO $$
DECLARE n int;
BEGIN
    SET LOCAL hnsw.iterative_scan = relaxed_order;
    SET LOCAL hnsw.max_scan_tuples = 20000;
    SELECT count(*) INTO n FROM (
        SELECT id FROM tickets WHERE tenant_id = 37
        ORDER BY embedding <=> (SELECT embedding FROM tickets WHERE id = 1) LIMIT 10
    ) t;
    RAISE NOTICE 'iterative_scan=relaxed_order returned % of 10 rows', n;
    IF n <> 10 THEN
        RAISE EXCEPTION 'expected 10 rows, got %', n;
    END IF;
END $$;

-- relaxed_order can return rows slightly out of order; re-sort in an outer query when order matters.
SET hnsw.iterative_scan = relaxed_order;
WITH q AS (SELECT embedding AS v FROM tickets WHERE id = 1)
SELECT id, round(dist::numeric, 4) AS cosine
FROM (
    SELECT id, embedding <=> (SELECT v FROM q) AS dist
    FROM tickets
    WHERE tenant_id = 37
    ORDER BY embedding <=> (SELECT v FROM q)
    LIMIT 10
) t
ORDER BY dist;

-- 3. Compare with the exact answer (no vector index) to measure recall of the filtered query.
DO $$
DECLARE overlap int;
BEGIN
    SET LOCAL hnsw.iterative_scan = relaxed_order;
    CREATE TEMP TABLE approx ON COMMIT DROP AS
        SELECT id FROM tickets WHERE tenant_id = 37
        ORDER BY embedding <=> (SELECT embedding FROM tickets WHERE id = 1) LIMIT 10;
    SET LOCAL enable_indexscan = off;
    SET LOCAL enable_seqscan = on;
    CREATE TEMP TABLE exact ON COMMIT DROP AS
        SELECT id FROM tickets WHERE tenant_id = 37
        ORDER BY embedding <=> (SELECT embedding FROM tickets WHERE id = 1) LIMIT 10;
    SELECT count(*) INTO overlap FROM approx JOIN exact USING (id);
    RAISE NOTICE 'filtered recall@10 = %', overlap / 10.0;
    IF overlap < 8 THEN
        RAISE EXCEPTION 'filtered recall too low: %/10', overlap;
    END IF;
END $$;

-- 4. A partial index for the one large tenant: its queries walk a graph that holds only its rows.
CREATE INDEX tickets_hnsw_t1 ON tickets USING hnsw (embedding vector_cosine_ops) WHERE tenant_id = 1;
ANALYZE tickets;

DO $$
DECLARE plan text := ''; line text;
BEGIN
    FOR line IN EXECUTE 'EXPLAIN (COSTS OFF) SELECT id FROM tickets WHERE tenant_id = 1
             ORDER BY embedding <=> ''[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1]'' LIMIT 5' LOOP
        plan := plan || line || ' ';
    END LOOP;
    RAISE NOTICE 'plan: %', plan;
    IF plan NOT LIKE '%tickets_hnsw_t1%' THEN
        RAISE EXCEPTION 'partial index not used: %', plan;
    END IF;
END $$;

-- 5. Small tenants are cheaper with a B-tree on the filter column plus an exact sort:
--    a few hundred rows scored exactly beat a graph walk that keeps discarding neighbours.
CREATE INDEX tickets_tenant ON tickets (tenant_id);
RESET enable_seqscan;
ANALYZE tickets;
EXPLAIN (COSTS OFF)
SELECT id FROM tickets WHERE tenant_id = 37
ORDER BY embedding <=> (SELECT embedding FROM tickets WHERE id = 1) LIMIT 10;

RESET hnsw.iterative_scan;
RESET hnsw.ef_search;
