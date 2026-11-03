-- Masterclass M4: Matryoshka-style funnel in pgvector: shortlist on a normalised prefix, re-rank in full.
-- Run: psql -v ON_ERROR_STOP=1 -f sql/07_funnel.sql
CREATE EXTENSION IF NOT EXISTS vector;
SELECT setseed(0.7);

-- 5,000 16-dim vectors whose variance decays across dimensions, the property an MRL-trained
-- model has: the first dimensions carry most of the signal.
DROP TABLE IF EXISTS docs_mrl;
CREATE TABLE docs_mrl (id bigint PRIMARY KEY, embedding vector(16) NOT NULL);
INSERT INTO docs_mrl
SELECT i, l2_normalize(array_agg((random() - 0.5) / (1 + (d - 1) / 2.0) ORDER BY d)::vector(16))
FROM generate_series(1, 5000) AS i, generate_series(1, 16) AS d
GROUP BY i;

CREATE INDEX docs_mrl_full ON docs_mrl USING hnsw (embedding vector_cosine_ops);
-- subvector and l2_normalize need pgvector 0.7.0+. This index stores only the 8-dim prefixes.
CREATE INDEX docs_mrl_prefix ON docs_mrl
    USING hnsw ((l2_normalize(subvector(embedding, 1, 8))::vector(8)) vector_cosine_ops);
ANALYZE docs_mrl;

-- The ORDER BY expression must match the index expression exactly, cast included.
WITH q AS (SELECT embedding AS v FROM docs_mrl WHERE id = 42),
shortlist AS (
    SELECT id, embedding
    FROM docs_mrl
    ORDER BY l2_normalize(subvector(embedding, 1, 8))::vector(8)
             <=> l2_normalize(subvector((SELECT v FROM q), 1, 8))::vector(8)
    LIMIT 100
)
SELECT id, round((embedding <=> (SELECT v FROM q))::numeric, 4) AS cosine
FROM shortlist
ORDER BY embedding <=> (SELECT v FROM q)
LIMIT 10;

DO $$
DECLARE plan text := ''; line text; overlap int;
BEGIN
    FOR line IN EXECUTE 'EXPLAIN (COSTS OFF)
        SELECT id FROM docs_mrl
        ORDER BY l2_normalize(subvector(embedding, 1, 8))::vector(8)
                 <=> l2_normalize(subvector((SELECT embedding FROM docs_mrl WHERE id = 42), 1, 8))::vector(8)
        LIMIT 100' LOOP
        plan := plan || line || ' ';
    END LOOP;
    IF plan NOT LIKE '%docs_mrl_prefix%' THEN
        RAISE EXCEPTION 'prefix index not used: %', plan;
    END IF;

    -- Funnel recall@10 against the exact full-dimension answer.
    WITH q AS (SELECT embedding AS v FROM docs_mrl WHERE id = 42),
    funnel AS (
        SELECT id FROM (
            SELECT id, embedding FROM docs_mrl
            ORDER BY l2_normalize(subvector(embedding, 1, 8))::vector(8)
                     <=> l2_normalize(subvector((SELECT v FROM q), 1, 8))::vector(8)
            LIMIT 100
        ) s ORDER BY embedding <=> (SELECT v FROM q) LIMIT 10
    ),
    exact AS (
        SELECT id FROM docs_mrl ORDER BY (embedding <=> (SELECT v FROM q)) + 0 LIMIT 10   -- "+ 0" defeats the index
    )
    SELECT count(*) INTO overlap FROM funnel JOIN exact USING (id);
    RAISE NOTICE 'funnel recall@10 = %/10', overlap;
    IF overlap < 8 THEN
        RAISE EXCEPTION 'funnel recall too low: %/10', overlap;
    END IF;
END $$;
