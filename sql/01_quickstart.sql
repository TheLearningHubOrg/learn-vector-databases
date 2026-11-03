-- Stage 1: first vector table and the four distance operators.
-- Run: psql -v ON_ERROR_STOP=1 -f sql/01_quickstart.sql
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS items;
CREATE TABLE items (
    id        bigint PRIMARY KEY,
    title     text   NOT NULL,
    category  text   NOT NULL,
    embedding vector(3) NOT NULL          -- fixed dimension, checked on insert
);

INSERT INTO items (id, title, category, embedding) VALUES
    (1, 'cat',    'animal',  '[0.90, 0.10, 0.00]'),
    (2, 'kitten', 'animal',  '[0.85, 0.20, 0.05]'),
    (3, 'tiger',  'animal',  '[0.70, 0.05, 0.30]'),
    (4, 'car',    'vehicle', '[0.05, 0.10, 0.95]'),
    (5, 'truck',  'vehicle', '[0.10, 0.05, 0.90]');

-- <-> L2 distance, <=> cosine distance, <#> negative inner product, <+> L1 distance
SELECT title,
       round((embedding <-> '[1, 0.1, 0]')::numeric, 4) AS l2,
       round((embedding <=> '[1, 0.1, 0]')::numeric, 4) AS cosine,
       round((embedding <#> '[1, 0.1, 0]')::numeric, 4) AS neg_ip,
       round((embedding <+> '[1, 0.1, 0]')::numeric, 4) AS l1
FROM items
ORDER BY embedding <=> '[1, 0.1, 0]'
LIMIT 3;

-- A filter and a vector order in one statement.
DO $$
DECLARE top text;
BEGIN
    SELECT title INTO top FROM items
    WHERE category = 'vehicle'
    ORDER BY embedding <=> '[0, 0, 1]'
    LIMIT 1;
    IF top <> 'car' THEN
        RAISE EXCEPTION 'expected car, got %', top;
    END IF;
END $$;

-- A wrong dimension is rejected at write time.
DO $$
BEGIN
    INSERT INTO items VALUES (6, 'bad', 'x', '[1, 2]');
    RAISE EXCEPTION 'dimension check did not fire';
EXCEPTION WHEN data_exception THEN
    RAISE NOTICE 'rejected as expected: %', SQLERRM;
END $$;
