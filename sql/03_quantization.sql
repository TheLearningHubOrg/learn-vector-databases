-- Stage 3: halfvec (FP16) and binary quantization with re-ranking in pgvector 0.7+.
-- Run after 02_indexes.sql (reuses the docs table).
DROP INDEX IF EXISTS docs_ivf;

-- FP16 index: half the index memory, the table keeps full precision.
CREATE INDEX docs_half ON docs USING hnsw ((embedding::halfvec(16)) halfvec_cosine_ops);

SELECT id
FROM docs
ORDER BY embedding::halfvec(16) <=> (SELECT embedding FROM docs WHERE id = 42)::halfvec(16)
LIMIT 5;

-- 1-bit index: binary_quantize keeps the sign of each dimension; <~> is Hamming distance.
CREATE INDEX docs_bits ON docs USING hnsw ((binary_quantize(embedding)::bit(16)) bit_hamming_ops);

-- Oversample on bits (40 candidates), then re-rank the shortlist with exact cosine.
WITH q AS (SELECT embedding AS v FROM docs WHERE id = 42),
shortlist AS (
    SELECT id, embedding
    FROM docs
    ORDER BY binary_quantize(embedding)::bit(16) <~> binary_quantize((SELECT v FROM q))
    LIMIT 40
)
SELECT id, round((embedding <=> (SELECT v FROM q))::numeric, 4) AS cosine
FROM shortlist
ORDER BY embedding <=> (SELECT v FROM q)
LIMIT 5;

DO $$
DECLARE first_id bigint;
BEGIN
    WITH q AS (SELECT embedding AS v FROM docs WHERE id = 42),
    shortlist AS (
        SELECT id, embedding FROM docs
        ORDER BY binary_quantize(embedding)::bit(16) <~> binary_quantize((SELECT v FROM q))
        LIMIT 40
    )
    SELECT id INTO first_id FROM shortlist ORDER BY embedding <=> (SELECT v FROM q) LIMIT 1;
    IF first_id <> 42 THEN
        RAISE EXCEPTION 'expected the query row first, got %', first_id;
    END IF;
END $$;

-- Storage per vector: vector = 4*d + 8 bytes, halfvec = 2*d + 8, bit = d/8 + 8 (approx.).
SELECT pg_column_size('[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'::vector(16))  AS vector_bytes,
       pg_column_size('[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'::halfvec(16)) AS halfvec_bytes,
       pg_column_size(binary_quantize('[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'::vector(16))) AS bit_bytes;
