# Learn Vector Databases 🧭

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![pgvector Version](https://img.shields.io/badge/pgvector-0.8+-4169E1.svg?logo=postgresql)](https://github.com/pgvector/pgvector)
[![CI](https://github.com/TheLearningHubOrg/learn-vector-databases/actions/workflows/ci.yml/badge.svg)](https://github.com/TheLearningHubOrg/learn-vector-databases/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/TheLearningHubOrg/learn-vector-databases)](https://github.com/TheLearningHubOrg/learn-vector-databases/releases)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.x-DC244C.svg?logo=qdrant)](https://qdrant.tech/documentation/)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB.svg?logo=python)](https://docs.python.org/3/)

**From your first cosine distance to staff-level vector search architecture: metrics, ANN indexes, quantization, filtering, multi-tenancy and distributed operations.**  
HNSW, IVF, DiskANN, SQ8, PQ and binary quantization, pgvector, Qdrant, Milvus, Weaviate and Pinecone, hybrid search with RRF, sharding, WAL and compaction.

[Getting Started](#1-stage-1-vector-foundations-metrics--first-queries) • [ANN Indexing](#2-stage-2-approximate-nearest-neighbor-indexing) • [Quantization](#3-stage-3-quantization--memory-compression) • [Engines](#4-stage-4-database-landscape--architecture) • [Filtering & Hybrid](#5-stage-5-filtering-multi-tenancy--hybrid-search) • [Distributed Ops](#6-stage-6-distributed-scaling--production-operations) • [Interview Prep](#7-stage-7-staff-vector-database-engineer-interview-handbook--cheatsheet)

<br/>

<a href="https://www.buymeacoffee.com/manthanank">
  <img src="public/bmc-button.svg" alt="Buy Me A Coffee" width="180">
</a>

</div>

---

## 🗺️ 7-Stage Pedagogical Roadmap

```mermaid
flowchart LR
    S1["Stage 1: Vectors & Metrics"] --> S2["Stage 2: ANN Indexing"]
    S2 --> S3["Stage 3: Quantization"]
    S3 --> S4["Stage 4: Engines"]
    S4 --> S5["Stage 5: Filtering & Hybrid"]
    S5 --> S6["Stage 6: Distributed Ops"]
    S6 --> M["Masterclasses M1-M2"]
    M --> S7["Stage 7: Staff Interview Handbook"]
```

| Stage | Focus Domain | Core Concepts & Engineering Outcomes |
| :--- | :--- | :--- |
| **Stage 1** | **Vector Foundations, Metrics & First Queries** | Embeddings and dimensions, L2 / cosine / inner product / L1 / Hamming, `l2_normalize`, the curse of dimensionality, dense vs sparse vectors. Run pgvector's `<->`, `<=>`, `<#>`, `<+>` operators and the starter FastAPI service; reason about which metric an embedding model expects. |
| **Stage 2** | **Approximate Nearest Neighbor Indexing** | Exact kNN as ground truth, `recall_at_k`, IVF (`nlist`, `nprobe`, `ivfflat.probes`), HNSW (`m`, `ef_construction`, `hnsw.ef_search`, layer assignment, the neighbour heuristic), deletes and tombstones, LSH and Annoy, DiskANN/Vamana, ScaNN. Pick and tune an index and prove its recall. |
| **Stage 3** | **Quantization & Memory Compression** | RAM sizing for vectors and graphs, SQ8 with quantile clipping, `halfvec` FP16, PQ codebooks and ADC lookup tables, 1-bit `binary_quantize` with `<~>` Hamming, oversampling and rescoring. Cut memory 4-32x and measure what it costs in recall. |
| **Stage 4** | **Database Landscape & Architecture** | Purpose-built engines vs extensions, Qdrant / Milvus / Weaviate / Pinecone / Chroma internals, pgvector, Redis, OpenSearch, in-memory vs mmap vs quantized-plus-disk storage. |
| **Stage 5** | **Filtering, Multi-Tenancy & Hybrid Search** | Post-filter recall collapse, filter-aware HNSW, roaring bitmaps, tenant isolation patterns, sparse plus dense hybrid search, Reciprocal Rank Fusion. |
| **Stage 6** | **Distributed Scaling & Production Operations** | Scatter-gather sharding, Raft metadata, WAL and segment compaction, SIMD, snapshots and alias swaps, Kafka ingestion, page-cache tuning. |
| **Masterclasses** | **Benchmarking, Production Blueprint** | Recall@K vs QPS methodology; a multi-tenant Qdrant service with SQ8, payload indexes and tuned HNSW. |
| **Stage 7** | **Staff Interview Handbook** | 53 interview Q&As across concepts, internals, architecture and scenarios, plus a one-page cheatsheet. |

### Which languages this guide uses, and why

Vector databases are language-neutral servers, so each topic is shown in the tool's own interface first: **SQL** for pgvector (the scripts in [`sql/`](sql/)), the **REST API** with `curl` for Qdrant, and engine config files where they exist. Client code is **Python**, because the embedding and RAG ecosystem and the official clients for Qdrant, Milvus, Weaviate and Chroma all lead with Python, and every embedding model ships a Python SDK first. The starter project is a small FastAPI service over a pure-Python index ([`src/learn_vector_databases/`](src/learn_vector_databases/)), written to be read side by side with Stages 1-3 rather than to compete with FAISS or hnswlib.

---

## 🆕 Vector Database Versions, What's New & Migration

There is no single "vector database" release train. This guide tracks the engines it uses: **pgvector** (the SQL examples and CI), **Qdrant** (the REST and Python examples), and **Milvus** and **Weaviate** where Stages 4-5 compare them. Where a version number is not certain, the guide says "current stable".

### V.1 Release Timeline

```mermaid
timeline
    title Releases that changed how vector search is built
    section 2023
      pgvector 0.5.0 : HNSW index type next to IVFFlat
    section 2024
      pgvector 0.6.0 : parallel HNSW builds
      pgvector 0.7.0 : halfvec, sparsevec, bit types, binary_quantize, L1 and Hamming operators
      Qdrant 1.10 : universal Query API with prefetch and RRF fusion, multivectors
      Milvus 2.4 : sparse vectors, multi-vector hybrid search, GPU CAGRA index
      pgvector 0.8.0 : iterative index scans for filtered queries
      Milvus 2.5 : built-in BM25 full-text search
    section 2025
      Qdrant 1.13 : GPU-accelerated HNSW indexing
      Milvus 2.6 : RaBitQ 1-bit quantization, Woodpecker WAL, tiered storage
    section Current stable
      pgvector 0.8.x : the version the SQL scripts and CI target
      Qdrant 1.x : Query API is the main search entry point
```

### V.2 Compatibility Matrix

| Engine | Version this guide targets | Runs on | Client used here | Notes |
| --- | --- | --- | --- | --- |
| pgvector | 0.8.x (current stable) | PostgreSQL 13 or newer | `psql`, any Postgres driver | CI uses the `pgvector/pgvector:pg17` image. HNSW needs 0.5.0+, `halfvec`/`bit`/`binary_quantize` need 0.7.0+, iterative scans need 0.8.0+. |
| Qdrant | 1.10 or newer (current stable 1.x) | Linux container, Qdrant Cloud | REST, `qdrant-client` for Python | `query_points` replaces the older `search`, `search_batch` and `recommend` calls. |
| Milvus | 2.5 or newer | Kubernetes, Docker, Milvus Lite for local tests | `pymilvus` (`MilvusClient`) | 2.5 adds BM25 full-text search; 2.6 adds RaBitQ and a new WAL. |
| Weaviate | 1.x, client v4 | Container, Weaviate Cloud | `weaviate-client` v4 | v4 Python client talks gRPC; the v3 client is deprecated. |
| Starter project | 1.0.0 | Python 3.12 or 3.13 | FastAPI, uvicorn | Pure Python index, no NumPy needed. |

### V.3 What's New in Current Stable

#### pgvector 0.7: smaller types and binary quantization in SQL

Before 0.7 every vector was `vector` (4 bytes per dimension) and the HNSW index was capped at 2,000 dimensions. 0.7 added `halfvec` (2 bytes per dimension, indexable up to 4,000 dimensions), `bit` with `binary_quantize`, and `sparsevec`, so quantization can live in an expression index while the table keeps full precision.

```sql
-- Before: full-precision index only
CREATE INDEX ON docs USING hnsw (embedding vector_cosine_ops);

-- After: FP16 index over a full-precision column
CREATE INDEX ON docs USING hnsw ((embedding::halfvec(16)) halfvec_cosine_ops);
-- queries must use the same expression to hit the index
SELECT id FROM docs ORDER BY embedding::halfvec(16) <=> $1::halfvec(16) LIMIT 10;
```

#### pgvector 0.8: iterative index scans

An HNSW scan returns at most `hnsw.ef_search` candidates. With a selective `WHERE` clause most of them are filtered out and the query can return fewer rows than `LIMIT`. 0.8 lets the scan keep walking the graph until enough rows pass the filter.

```sql
-- Before: a 2% filter could return 1 row for LIMIT 10
SELECT id FROM docs WHERE tenant = 7 ORDER BY embedding <=> $1 LIMIT 10;

-- After: keep scanning until LIMIT is met (or max_scan_tuples is reached)
SET hnsw.iterative_scan = relaxed_order;
SELECT id FROM docs WHERE tenant = 7 ORDER BY embedding <=> $1 LIMIT 10;
```

`relaxed_order` may return rows slightly out of distance order; `strict_order` keeps exact order at a higher cost. Wrap the query in a subquery and re-sort if order matters.

#### Qdrant 1.10: the Query API

`query_points` replaces separate `search`, `recommend` and `discover` calls and adds server-side multi-stage queries: prefetch candidates with one vector (or a quantized one), then fuse or rescore.

```python
from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://localhost:6333")

# Before (deprecated): client.search(collection_name="docs", query_vector=vec, limit=5)
# After:
hits = client.query_points(collection_name="docs", query=[0.1, 0.9, 0.2, 0.0], limit=5).points
```

### V.4 Migration Guide (pgvector 0.6 to 0.8, Qdrant client to the Query API)

```bash
# 1. pgvector: upgrade the extension package (image tag or OS package), then in each database:
psql "$DATABASE_URL" -c "ALTER EXTENSION vector UPDATE;"
psql "$DATABASE_URL" -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"

# 2. Rebuild IVFFlat indexes after large data changes (lists are trained at build time):
psql "$DATABASE_URL" -c "REINDEX INDEX CONCURRENTLY docs_ivf;"

# 3. Qdrant Python client: upgrade, then replace search() with query_points()
pip install --upgrade qdrant-client
grep -rn "\.search(" --include="*.py" .
```

### V.5 Deprecations & Breaking Changes

| Version | Deprecated / removed | Replacement | What breaks and how to fix it |
| --- | --- | --- | --- |
| pgvector 0.7.0 | HNSW limited to 2,000-dim `vector` | `halfvec` index (up to 4,000 dims) or `binary_quantize` expression index | 3,072-dim models (for example `text-embedding-3-large`) could not be indexed. Index `embedding::halfvec(3072)` instead. |
| pgvector 0.8.0 | Relying on `hnsw.ef_search` alone for filtered queries | `hnsw.iterative_scan` | Filtered queries silently returned fewer rows than `LIMIT`. Turn on iterative scans and set `hnsw.max_scan_tuples`. |
| Qdrant client 1.10+ | `search`, `search_batch`, `recommend`, `discover` | `query_points`, `query_batch_points` | Old methods emit deprecation warnings and are dropped in newer clients. Results move to `.points`. |
| Weaviate client v4 | v3 Python client (`weaviate.Client`) | `weaviate.connect_to_local()` / `connect_to_weaviate_cloud()` | Different object model and gRPC port 50051 must be reachable. |
| Weaviate (current stable 1.x) | Tenant states `HOT` / `COLD` | `ACTIVE` / `INACTIVE` / `OFFLOADED` | Old names still map, but new code should use the new enum values. |

---

## 📋 Table of Contents

- [🆕 Versions, What's New & Migration](#-vector-database-versions-whats-new--migration)
- [1. Stage 1: Vector Foundations, Metrics & First Queries](#1-stage-1-vector-foundations-metrics--first-queries)
  - [1.1 What a Vector Database Is and the Problem It Solves](#11-what-a-vector-database-is-and-the-problem-it-solves)
  - [1.2 Embeddings: Where Vectors Come From](#12-embeddings-where-vectors-come-from)
  - [1.3 Installation & First Run](#13-installation--first-run)
  - [1.4 First Queries with pgvector](#14-first-queries-with-pgvector)
  - [1.5 Distance Metrics: Euclidean, Squared L2, Inner Product, Cosine, Manhattan, Hamming](#15-distance-metrics-euclidean-squared-l2-inner-product-cosine-manhattan-hamming)
  - [1.6 Metric Equivalence & Why L2 Normalisation Matters](#16-metric-equivalence--why-l2-normalisation-matters)
  - [1.7 The Curse of Dimensionality & Why B-Trees and k-d Trees Fail](#17-the-curse-of-dimensionality--why-b-trees-and-k-d-trees-fail)
  - [1.8 Dense, Sparse & Hybrid Representations](#18-dense-sparse--hybrid-representations)
  - [1.9 Line-by-Line Breakdown of the Starter API](#19-line-by-line-breakdown-of-the-starter-api)
  - [1.10 Pitfalls](#110-pitfalls)
  - [1.11 Best Practices](#111-best-practices)
  - [1.12 Hands-on Exercise](#112-hands-on-exercise)
- [2. Stage 2: Approximate Nearest Neighbor Indexing](#2-stage-2-approximate-nearest-neighbor-indexing)
  - [2.1 Exact kNN vs Approximate Nearest Neighbor & Recall@K](#21-exact-knn-vs-approximate-nearest-neighbor--recallk)
  - [2.2 Inverted File (IVF) Indexes & Voronoi Cell Partitioning](#22-inverted-file-ivf-indexes--voronoi-cell-partitioning)
  - [2.3 Hierarchical Navigable Small World (HNSW) Graphs](#23-hierarchical-navigable-small-world-hnsw-graphs)
  - [2.4 HNSW Insert & Search, Step by Step in Code](#24-hnsw-insert--search-step-by-step-in-code)
  - [2.5 HNSW Hyperparameters: `M`, `ef_construction` and `ef_search`](#25-hnsw-hyperparameters-m-ef_construction-and-ef_search)
  - [2.6 Deletes, Updates & Graph Maintenance](#26-deletes-updates--graph-maintenance)
  - [2.7 Tree-Based Indexes (Annoy) & Locality-Sensitive Hashing (LSH)](#27-tree-based-indexes-annoy--locality-sensitive-hashing-lsh)
  - [2.8 DiskANN & the Vamana Graph](#28-diskann--the-vamana-graph)
  - [2.9 Google ScaNN & Anisotropic Vector Quantization](#29-google-scann--anisotropic-vector-quantization)
  - [2.10 Choosing an Index](#210-choosing-an-index)
  - [2.11 Pitfalls](#211-pitfalls)
  - [2.12 Best Practices](#212-best-practices)
  - [2.13 Hands-on Exercise](#213-hands-on-exercise)
- [3. Stage 3: Quantization & Memory Compression](#3-stage-3-quantization--memory-compression)
  - [3.1 Sizing Memory: Vectors, Graph and Overhead](#31-sizing-memory-vectors-graph-and-overhead)
  - [3.2 Scalar Quantization (SQ8): float32 to int8](#32-scalar-quantization-sq8-float32-to-int8)
  - [3.3 Half Precision: float16, bfloat16 and pgvector `halfvec`](#33-half-precision-float16-bfloat16-and-pgvector-halfvec)
  - [3.4 Product Quantization (PQ): Sub-Vector Codebooks](#34-product-quantization-pq-sub-vector-codebooks)
  - [3.5 Asymmetric vs Symmetric Distance Computation (ADC vs SDC)](#35-asymmetric-vs-symmetric-distance-computation-adc-vs-sdc)
  - [3.6 Production Product Quantizer with NumPy](#36-production-product-quantizer-with-numpy)
  - [3.7 Binary Quantization (BQ): One Bit per Dimension](#37-binary-quantization-bq-one-bit-per-dimension)
  - [3.8 Oversampling & Rescoring](#38-oversampling--rescoring)
  - [3.9 Quantization Trade-off Matrix](#39-quantization-trade-off-matrix)
  - [3.10 Pitfalls](#310-pitfalls)
  - [3.11 Best Practices](#311-best-practices)
  - [3.12 Hands-on Exercise](#312-hands-on-exercise)
- [4. Stage 4: Database Landscape & Architecture](#4-stage-4-database-landscape--architecture)
  - [4.1 Dedicated Specialized Vector DBs vs Vector-Extended Databases](#41-dedicated-specialized-vector-dbs-vs-vector-extended-databases)
  - [4.2 Architectural Breakdown: Qdrant, Pinecone, Milvus, Weaviate, ChromaDB](#42-architectural-breakdown-qdrant-pinecone-milvus-weaviate-chromadb)
  - [4.3 Relational & Document Extensions: PostgreSQL `pgvector`, Redis, OpenSearch](#43-relational--document-extensions-postgresql-pgvector-redis-opensearch)
  - [4.4 Storage Engine Layouts: In-Memory vs MMAP Disk-Backed vs Quantized RAM plus SSD](#44-storage-engine-layouts-in-memory-vs-mmap-disk-backed-vs-quantized-ram-plus-ssd)
  - [4.5 Deep Dive into Pinecone Serverless Architecture](#45-deep-dive-into-pinecone-serverless-architecture)
  - [4.6 Exhaustive Head-to-Head Engine Comparison](#46-exhaustive-head-to-head-engine-comparison)
- [5. Stage 5: Filtering, Multi-Tenancy & Hybrid Search](#5-stage-5-filtering-multi-tenancy--hybrid-search)
  - [5.1 The Filtering Dilemma: Post-Filtering vs Pre-Filtering Recall Collapse](#51-the-filtering-dilemma-post-filtering-vs-pre-filtering-recall-collapse)
  - [5.2 Single-Stage Payload-Filtered HNSW Graph Traversal](#52-single-stage-payload-filtered-hnsw-graph-traversal)
  - [5.3 Multi-Tenancy Isolation Patterns: Namespaces vs Collections vs Partition Keys](#53-multi-tenancy-isolation-patterns-namespaces-vs-collections-vs-partition-keys)
  - [5.4 Hybrid Search: Fusing Vector Proximity with Inverted Text Indexes](#54-hybrid-search-fusing-vector-proximity-with-inverted-text-indexes)
  - [5.5 Dynamic Tenant Rebalancing & Mitigating "Noisy Neighbors"](#55-dynamic-tenant-rebalancing--mitigating-noisy-neighbors)
  - [5.6 Filter Optimization with Roaring Bitmaps](#56-filter-optimization-with-roaring-bitmaps)
  - [5.7 Enterprise Multi-Tenancy in Milvus & Weaviate](#57-enterprise-multi-tenancy-in-milvus--weaviate)
  - [5.8 Custom Hybrid Ranker: Reciprocal Rank Fusion (RRF) & Cross-Encoder](#58-custom-hybrid-ranker-reciprocal-rank-fusion-rrf--cross-encoder)
- [6. Stage 6: Distributed Scaling & Production Operations](#6-stage-6-distributed-scaling--production-operations)
  - [6.1 Distributed Topologies: Coordinators, Shard Replicas & Raft Consensus](#61-distributed-topologies-coordinators-shard-replicas--raft-consensus)
  - [6.2 High-Throughput Write Pipelines: WAL, Segment Immutability & Compaction](#62-high-throughput-write-pipelines-wal-segment-immutability--compaction)
  - [6.3 Hardware Acceleration: SIMD, AVX-512, and ARM Neon Vectorization](#63-hardware-acceleration-simd-avx-512-and-arm-neon-vectorization)
  - [6.4 Snapshot Backups, Recovery & Zero-Downtime Index Rebuilding](#64-snapshot-backups-recovery--zero-downtime-index-rebuilding)
  - [6.5 High-Throughput Stream Ingestion with Apache Kafka](#65-high-throughput-stream-ingestion-with-apache-kafka)
  - [6.6 Linux OS Page Cache Tuning for On-Disk Vector Storage](#66-linux-os-page-cache-tuning-for-on-disk-vector-storage)
- [M1. Masterclass: Benchmarking Vector Search](#m1-masterclass-benchmarking-vector-search)
  - [M1.1 The ANN-Benchmarks Methodology: Recall@K vs QPS vs Build Cost](#m11-the-ann-benchmarks-methodology-recallk-vs-qps-vs-build-cost)
  - [M1.2 Worked Example: A Recall/Latency Sweep](#m12-worked-example-a-recalllatency-sweep)
  - [M1.3 Production Checklist](#m13-production-checklist)
- [M2. Masterclass: Production Blueprint, a Multi-Tenant Qdrant Service](#m2-masterclass-production-blueprint-a-multi-tenant-qdrant-service)
  - [M2.1 The Service Class](#m21-the-service-class)
- [7. Stage 7: Staff Vector Database Engineer Interview Handbook & Cheatsheet](#7-stage-7-staff-vector-database-engineer-interview-handbook--cheatsheet)
  - [7.1 Core Concepts (Q1-Q10)](#71-core-concepts-q1-q10)
  - [7.2 Internals & Performance (Q11-Q30)](#72-internals--performance-q11-q30)
  - [7.3 Architecture & Design (Q31-Q50)](#73-architecture--design-q31-q50)
  - [7.4 Scenario & Debugging Questions (Q51-Q53)](#74-scenario--debugging-questions-q51-q53)
  - [7.5 Staff Cheatsheet](#75-staff-cheatsheet)
- [🧪 Example Projects](#-example-projects)
- [📝 Cheat Sheets](#-cheat-sheets)
- [📚 Resources](#-resources)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)
- [🌐 Connect with me](#-connect-with-me)
- [☕ Support](#-support)

---

## 1. Stage 1: Vector Foundations, Metrics & First Queries

This stage covers what a vector database stores, where the vectors come from, and how "similar" is measured. You need basic Python and SQL, and Docker if you want to run pgvector or Qdrant locally. At the end you can load embeddings into pgvector and the starter API, choose the right distance metric for a model, and explain why ordinary B-tree indexes cannot answer nearest-neighbour queries.

```mermaid
flowchart LR
    A["Raw content: text, images, code"] --> B["Embedding model"]
    B --> C["Dense vector, e.g. 768 floats"]
    C --> D["Normalise, choose a metric"]
    D --> E[("Vector store: pgvector, Qdrant, starter API")]
    Q["User query"] --> B
    E --> F["Top-k nearest items + payload"]
```

### 1.1 What a Vector Database Is and the Problem It Solves

Relational databases (PostgreSQL, MySQL) and NoSQL stores (MongoDB, Cassandra) are built to query structured scalar data with exact equality (`WHERE id = 101`) or range comparisons (`WHERE age BETWEEN 21 AND 65`). Full-text engines add token matching. None of them can answer "which of these 10 million paragraphs means roughly the same as this question?", because two paragraphs with the same meaning can share no words at all, and two photos of the same dog share no bytes.

A **vector database** stores high-dimensional vectors produced by embedding models, together with an id and a payload (metadata), and answers **k-nearest-neighbour (kNN) queries**: return the `k` stored vectors closest to a query vector under a distance function. Because exact kNN over millions of vectors is too slow, it builds **approximate nearest neighbour (ANN)** indexes that trade a little recall for orders of magnitude less work (Stage 2), and compresses vectors so they fit in memory (Stage 3).

```mermaid
graph TD
    RawData["Unstructured data: text, image, audio, code"] --> Model["Embedding model, e.g. CLIP or text-embedding-3-small"]
    Model --> Vector["Float vector in R^1536"]
    Vector --> VDB[("Vector database: HNSW graph or IVF index")]
    Query["Query: 'golden retriever in snow'"] --> Model
    Model --> QueryVector["Query vector"]
    QueryVector --> VDB
    VDB --> TopK["Top-k semantically nearest items"]
```

| Question you ask | Best tool | Index it uses | Why a vector index does not replace it |
| --- | --- | --- | --- |
| "Order 1042, please" | Relational DB | B-tree on the key | Exact lookups are O(log N) and never approximate. |
| "Docs containing `CVE-2024-3094`" | Full-text engine | Inverted index (BM25) | Rare tokens, ids and codes are matched exactly; embeddings blur them. |
| "Docs that mean the same as this question" | Vector DB | HNSW, IVF, DiskANN | No tokens need to overlap; similarity lives in embedding space. |
| "Both, restricted to tenant 7" | Vector DB with payload filters and sparse vectors | HNSW + payload index + inverted index | Stage 5 combines all three. |

A vector database is therefore three things glued together: a **vector index** for similarity, a **payload store and index** for filters, and the **usual database machinery** (WAL, snapshots, replication, access control) that makes the first two safe to run in production.

### 1.2 Embeddings: Where Vectors Come From

A vector $\mathbf{v} \in \mathbb{R}^D$ is an ordered list of $D$ real numbers. An **embedding model** is a neural network trained (usually with a contrastive objective) so that inputs with related meaning land close together in that space. Individual dimensions have no human meaning; only distances between vectors do.

$$\mathbf{v} = [v_1, v_2, \dots, v_D] \in \mathbb{R}^D$$

| Model family (examples) | Dimensions | Output normalised? | Metric the model expects | Notes |
| --- | --- | --- | --- | --- |
| `all-MiniLM-L6-v2` (sentence-transformers) | 384 | Yes, with the default pipeline | Cosine | Small and fast; good for prototypes. |
| `bge-base-en-v1.5` | 768 | Yes when `normalize_embeddings=True` | Cosine / inner product | Wants an instruction prefix on queries for retrieval. |
| `text-embedding-3-small` (OpenAI) | 1536, shortenable | Yes | Cosine (= inner product on unit vectors) | Supports a `dimensions` parameter (Matryoshka-style truncation). |
| `text-embedding-3-large` (OpenAI) | 3072, shortenable | Yes | Cosine | Above pgvector's 2,000-dim `vector` index limit; index as `halfvec`. |
| CLIP ViT-B/32 | 512 | No (normalise yourself) | Cosine | Text and images share one space. |
| SPLADE, BM25 | vocabulary size (30k+) | n/a | Sparse dot product | Sparse vectors, see 1.8. |

Three rules follow from how embeddings are produced:

1. **One model per vector field.** Vectors from different models (or different versions of one model) live in unrelated spaces. Comparing them returns numbers, not errors, and the results are meaningless.
2. **Use the metric the model was trained with.** A model trained with cosine similarity encodes meaning in angle, not length.
3. **Some models are asymmetric.** E5 and BGE expect a prefix such as `query: ` or an instruction on the query side and none (or `passage: `) on the document side. Forgetting it lowers recall without any visible error.

Truncating a Matryoshka-style embedding (for example keeping the first 512 of 1536 dimensions) keeps most of its quality, but the shortened vector is no longer unit length. Re-normalise it before storing it in a cosine or dot-product collection.

### 1.3 Installation & First Run

You can follow every stage with the starter project alone (pure Python, no database). pgvector and Qdrant are optional and run in Docker.

```bash
# 1. Starter project (Python 3.12 or 3.13)
git clone https://github.com/TheLearningHubOrg/learn-vector-databases.git
cd learn-vector-databases
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -q                            # all tests should pass
python -m src.learn_vector_databases.main   # prints a demo for each stage
uvicorn app.main:app --port 8000     # starter API on http://localhost:8000

# 2. PostgreSQL with pgvector
docker run -d --name pgvector -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres
bash sql/run-all.sh                  # runs sql/01..03 and asserts their results

# 3. Qdrant (REST on 6333, gRPC on 6334)
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage qdrant/qdrant
curl -s http://localhost:6333/healthz
```

The starter image is the same service, built by the multi-stage [`Dockerfile`](Dockerfile):

```bash
docker build -t learn-vector-databases .
docker run --rm -p 8000:8000 learn-vector-databases
curl -s http://localhost:8000/health     # {"status":"ok"}
```

| Piece | Where | What it teaches |
| --- | --- | --- |
| `src/learn_vector_databases/vectordb.py` | Pure-Python engine | Metrics, exact kNN, IVF, HNSW, SQ8, PQ, BQ, rescoring. |
| `src/learn_vector_databases/geometry.py` | Exercise helpers | Curse of dimensionality, LSH, memory estimates. |
| `app/main.py` | FastAPI service | Collections, inserts, filtered search over the engine. |
| `sql/01_quickstart.sql` … `03_quantization.sql` | pgvector scripts | The same ideas in SQL, self-checking with `RAISE EXCEPTION`. |
| `tests/` | pytest | Executable claims from the README (recall, degree limits, compression). |

### 1.4 First Queries with pgvector

pgvector adds a `vector(n)` column type, distance operators, and two index types (`hnsw`, `ivfflat`) to PostgreSQL. The first script, [`sql/01_quickstart.sql`](sql/01_quickstart.sql), creates a five-row table of 3-dimensional toy embeddings and queries it.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE items (
    id        bigint PRIMARY KEY,
    title     text   NOT NULL,
    category  text   NOT NULL,
    embedding vector(3) NOT NULL
);

INSERT INTO items (id, title, category, embedding) VALUES
    (1, 'cat',    'animal',  '[0.90, 0.10, 0.00]'),
    (2, 'kitten', 'animal',  '[0.85, 0.20, 0.05]'),
    (3, 'tiger',  'animal',  '[0.70, 0.05, 0.30]'),
    (4, 'car',    'vehicle', '[0.05, 0.10, 0.95]'),
    (5, 'truck',  'vehicle', '[0.10, 0.05, 0.90]');

SELECT title,
       round((embedding <-> '[1, 0.1, 0]')::numeric, 4) AS l2,
       round((embedding <=> '[1, 0.1, 0]')::numeric, 4) AS cosine,
       round((embedding <#> '[1, 0.1, 0]')::numeric, 4) AS neg_ip,
       round((embedding <+> '[1, 0.1, 0]')::numeric, 4) AS l1
FROM items
ORDER BY embedding <=> '[1, 0.1, 0]'
LIMIT 3;
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `CREATE EXTENSION vector` | Loads pgvector into this database | Registers the `vector`, `halfvec`, `sparsevec` types, operators and index access methods. Needed once per database, not per server. |
| `vector(3)` | Fixed-dimension column | Every insert is checked; `[1, 2]` fails with `expected 3 dimensions, not 2`. Storage is `4 * dims + 8` bytes per value. |
| `'[0.90, 0.10, 0.00]'` | Text literal cast to `vector` | Parsed as float4. Drivers can also send arrays or the binary format. |
| `<->` | Euclidean (L2) distance | Lower is closer. Index opclass `vector_l2_ops`. |
| `<=>` | Cosine distance, `1 - cos` | Range 0 to 2. Opclass `vector_cosine_ops`. |
| `<#>` | **Negative** inner product | Negated so that `ORDER BY ... ASC` still means "most similar first". Multiply by -1 to display the real dot product. Opclass `vector_ip_ops`. |
| `<+>` | L1 (Manhattan) distance | Added in 0.7.0. Opclass `vector_l1_ops`. |
| `ORDER BY embedding <=> q LIMIT k` | The kNN query shape | With an index and this exact shape the planner can use an index scan; without `LIMIT` it cannot. |

The same script then proves two behaviours with `DO` blocks: a `WHERE category = 'vehicle'` filter combined with vector ordering returns `car` first, and inserting a 2-dimensional vector raises `data_exception`. Filters and vector ordering compose in plain SQL, which is pgvector's main advantage over a separate vector service (Stage 4).

The equivalent first steps in Qdrant use its REST API. Collections fix the vector size and distance at creation time:

```bash
curl -X PUT http://localhost:6333/collections/items \
  -H 'Content-Type: application/json' \
  -d '{"vectors": {"size": 3, "distance": "Cosine"}}'

curl -X PUT 'http://localhost:6333/collections/items/points?wait=true' \
  -H 'Content-Type: application/json' \
  -d '{"points": [
        {"id": 1, "vector": [0.90, 0.10, 0.00], "payload": {"title": "cat",   "category": "animal"}},
        {"id": 4, "vector": [0.05, 0.10, 0.95], "payload": {"title": "car",   "category": "vehicle"}},
        {"id": 5, "vector": [0.10, 0.05, 0.90], "payload": {"title": "truck", "category": "vehicle"}}
      ]}'

curl -X POST http://localhost:6333/collections/items/points/query \
  -H 'Content-Type: application/json' \
  -d '{"query": [0, 0, 1], "limit": 2, "with_payload": true,
       "filter": {"must": [{"key": "category", "match": {"value": "vehicle"}}]}}'
```

Qdrant returns a **score**, not a distance: for `Cosine` and `Dot` higher is better, for `Euclid` and `Manhattan` lower is better. pgvector always returns a distance where lower is better. Mixing the two conventions is a common bug when code moves between engines.

### 1.5 Distance Metrics: Euclidean, Squared L2, Inner Product, Cosine, Manhattan, Hamming

```mermaid
graph TD
    Metrics["Which metric?"]
    L2["Euclidean L2: straight-line distance"]
    IP["Inner product: angle and length"]
    COS["Cosine: angle only"]
    L1["Manhattan L1: sum of absolute differences"]
    HAM["Hamming: differing bits"]
    Metrics --> L2
    Metrics --> IP
    Metrics --> COS
    Metrics --> L1
    Metrics --> HAM
    COS -->|"vectors are unit length"| IP
    IP -->|"vectors are unit length"| L2
```

| Distance Metric | Formula | Value Range | Properties & Primary Use Cases |
| :--- | :--- | :--- | :--- |
| **Euclidean ($L_2$)** | $d(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^D (u_i - v_i)^2}$ | $[0, \infty)$ | Straight-line distance. Lower is closer. Sensitive to magnitude. Image features, clustering. |
| **Squared Euclidean** | $d^2(\mathbf{u}, \mathbf{v}) = \sum_{i=1}^D (u_i - v_i)^2$ | $[0, \infty)$ | Skips the square root. Same ranking as $L_2$ because $\sqrt{x}$ is monotonic, so engines use it internally. |
| **Inner / Dot Product (IP)** | $\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^D u_i v_i$ | $(-\infty, \infty)$ | Higher is closer. Mixes angle and length. Recommendation models (matrix factorisation) often rely on length meaning "popularity". |
| **Cosine Distance** | $1 - \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$ | $[0, 2]$ | Pure angle. Scale-invariant. The default for text embeddings. Undefined for the zero vector. |
| **Manhattan ($L_1$)** | $\sum_{i=1}^D \|u_i - v_i\|$ | $[0, \infty)$ | Sum of absolute differences. Less dominated by one large coordinate than $L_2$. |
| **Hamming** | $\sum_{i=1}^D (u_i \oplus v_i)$ | $[0, D]$ | Counts differing bits of binary vectors. Computed as XOR plus population count, a handful of instructions per 64 dimensions. |

The starter implements all of them in one function. Every metric is expressed as a distance where **lower is closer**, so indexes never need to know which direction to sort:

```python
from src.learn_vector_databases.vectordb import DistanceMetric, calculate_distance

a, b = [1.0, 0.0, 1.0], [0.5, 0.5, 1.0]
for metric in DistanceMetric:
    print(f"{metric.value:18} {calculate_distance(a, b, metric):.4f}")
```

```text
EUCLIDEAN          0.7071
SQUARED_EUCLIDEAN  0.5000
COSINE             0.1340
DOT_PRODUCT        -1.5000
MANHATTAN          1.0000
HAMMING            1.0000
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `DistanceMetric` | `str` enum | Values double as API strings (`"COSINE"`), so FastAPI validates them for free. |
| `len(a) != len(b)` check | Guard | Raises `ValueError("Dimension mismatch: 3 != 2")`, the same class of error pgvector raises. |
| `COSINE` branch | `1 - dot / (norm_a * norm_b)` | Clamps the similarity to `[-1, 1]` to absorb float rounding; returns `1.0` for a zero vector instead of NaN. |
| `DOT_PRODUCT` branch | `-dot(a, b)` | Negated, exactly like pgvector's `<#>`. |
| `HAMMING` branch | Threshold at 0.5, count mismatches | Treats inputs as 0/1 vectors; Stage 3's `BinaryQuantizer` does the packed-bits version. |

How the metric names map across engines:

| Metric | Starter | pgvector operator / opclass | Qdrant | Milvus `metric_type` | Weaviate `distance` |
| --- | --- | --- | --- | --- | --- |
| L2 | `EUCLIDEAN` | `<->` / `vector_l2_ops` | `Euclid` | `L2` | `l2-squared` |
| Inner product | `DOT_PRODUCT` | `<#>` / `vector_ip_ops` | `Dot` | `IP` | `dot` |
| Cosine | `COSINE` | `<=>` / `vector_cosine_ops` | `Cosine` (normalises on insert) | `COSINE` | `cosine` |
| L1 | `MANHATTAN` | `<+>` / `vector_l1_ops` | `Manhattan` | n/a | `manhattan` |
| Hamming | `HAMMING` | `<~>` / `bit_hamming_ops` | via binary quantization | `HAMMING` | `hamming` |

### 1.6 Metric Equivalence & Why L2 Normalisation Matters

A vector is **unit normalised** when its Euclidean norm is 1:

$$\|\mathbf{v}\|_2 = \sqrt{\sum_{i=1}^D v_i^2} = 1 \quad\Longrightarrow\quad \mathbf{v}_{\text{norm}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$

For two unit vectors the squared L2 distance expands to:

$$\|\mathbf{u} - \mathbf{v}\|^2 = \|\mathbf{u}\|^2 + \|\mathbf{v}\|^2 - 2(\mathbf{u} \cdot \mathbf{v}) = 2 - 2(\mathbf{u} \cdot \mathbf{v}) = 2 \cdot d_{\cos}(\mathbf{u}, \mathbf{v})$$

So on normalised data **cosine distance, inner product and L2 produce the same ranking**. This has three practical consequences:

1. Normalise once at write time and the engine can use the cheapest kernel (an inner product) instead of computing two norms and a division for every candidate. Qdrant does this automatically for `Cosine` collections; the starter API does it in `Collection.prepare`.
2. You can move a cosine workload to an index that only supports L2 (some IVF and PQ implementations) without changing results.
3. If your vectors are **not** normalised, these metrics disagree, and choosing the wrong one changes the results (see 1.10).

The starter test suite checks the identity numerically ([`tests/test_stages.py`](tests/test_stages.py)):

```python
import math, random
from src.learn_vector_databases.vectordb import DistanceMetric, calculate_distance, l2_normalize

rng = random.Random(0)
u = l2_normalize([rng.gauss(0, 1) for _ in range(64)])
v = l2_normalize([rng.gauss(0, 1) for _ in range(64)])

sq_l2 = calculate_distance(u, v, DistanceMetric.SQUARED_EUCLIDEAN)
cos = calculate_distance(u, v, DistanceMetric.COSINE)
assert math.isclose(sq_l2, 2 * cos, rel_tol=1e-9)
print(round(sq_l2, 6), round(2 * cos, 6))
```

And the effect of skipping normalisation, in two dimensions:

```python
from src.learn_vector_databases.vectordb import DistanceMetric, calculate_distance

query = [1.0, 0.0]
short_on_topic = [0.9, 0.1]     # nearly the same direction
long_off_topic = [5.0, 5.0]     # 45 degrees away, but long

for name, doc in [("short_on_topic", short_on_topic), ("long_off_topic", long_off_topic)]:
    print(name,
          "cos", round(calculate_distance(query, doc, DistanceMetric.COSINE), 3),
          "dot", round(calculate_distance(query, doc, DistanceMetric.DOT_PRODUCT), 3))
```

```text
short_on_topic cos 0.006 dot -0.9
long_off_topic cos 0.293 dot -5.0
```

Cosine ranks the on-topic document first; inner product ranks the long one first because its length dominates. For text search that is a bug; for a recommender where length encodes popularity it may be the intent.

In SQL, pgvector 0.7+ has `l2_normalize()`, which you can apply on insert:

```sql
INSERT INTO items (id, title, category, embedding)
VALUES (6, 'lion', 'animal', l2_normalize('[3, 0.4, 1.2]'::vector));
```

### 1.7 The Curse of Dimensionality & Why B-Trees and k-d Trees Fail

Engineers often ask why vector coordinates cannot be indexed with B-trees, k-d trees or R-trees. In two or three dimensions they can: a k-d tree splits space into boxes and a nearest-neighbour query prunes every box that is farther away than the best match so far, giving roughly $O(\log N)$ work.

As $D$ grows, high-dimensional geometry stops cooperating:

1. **Volume concentrates in the shell.** Almost all of the volume of a high-dimensional ball lies in a thin shell near its surface, so random points are almost all "far" from the centre and from each other.
2. **Distances concentrate.** The gap between the nearest and the farthest neighbour shrinks relative to the nearest distance:
   $$\lim_{D \rightarrow \infty} \frac{\text{dist}_{\max} - \text{dist}_{\min}}{\text{dist}_{\min}} \rightarrow 0$$
3. **Pruning stops working.** When every box is about as close as every other, a k-d tree or R-tree query must open nearly all branches and degrades to an $O(N)$ scan with extra pointer chasing on top.

`geometry.distance_contrast` measures point 2 on uniform random data (500 points, one query):

```python
from src.learn_vector_databases.geometry import distance_contrast

for d in (2, 8, 32, 128, 512, 1536):
    print(f"D={d:5}  (max - min) / min = {distance_contrast(d):.3f}")
```

```text
D=    2  (max - min) / min = 20.134
D=    8  (max - min) / min = 2.571
D=   32  (max - min) / min = 0.805
D=  128  (max - min) / min = 0.467
D=  512  (max - min) / min = 0.154
D= 1536  (max - min) / min = 0.082
```

At 1,536 dimensions the farthest random point is only about 8% farther than the nearest. Real embeddings are not uniform noise (they lie near a much lower-dimensional manifold, which is why ANN works at all), but tree pruning still collapses. Vector databases therefore use **proximity graphs (HNSW, Vamana)**, **clustering (IVF)** and **compression (PQ, BQ)** instead of space-partitioning trees.

```mermaid
flowchart TD
    Low["D = 2 or 3"] --> KD["k-d tree prunes most boxes"]
    KD --> Fast["About log N node visits"]
    High["D = 768 or more"] --> Conc["Distances concentrate"]
    Conc --> Overlap["Every box overlaps the search ball"]
    Overlap --> Scan["Tree visits almost every leaf: O(N)"]
    Scan --> ANN["Use graphs, clusters, quantization instead"]
```

### 1.8 Dense, Sparse & Hybrid Representations

Vector engines handle two complementary formats:

| Property | Dense vectors (e.g. OpenAI, BGE) | Sparse vectors (e.g. BM25, SPLADE) |
| :--- | :--- | :--- |
| **Dimensionality** | Fixed, typically 256 to 3,072 | Vocabulary-sized, 30,000 to 100,000+ |
| **Non-zero values** | Essentially all of them | Typically 50 to 200 per document |
| **What it captures** | Meaning, paraphrase, synonyms | Exact tokens, ids, acronyms, rare terms |
| **Storage** | Contiguous float arrays | Posting lists: `term_id -> [(doc_id, weight)]` |
| **Index** | HNSW, IVF, PQ | Inverted index, WAND / block-max pruning |
| **pgvector type** | `vector`, `halfvec` | `sparsevec` (0.7+) |

A sparse vector is stored as `{dimension: weight}`. Its dot product only touches dimensions present in both vectors, so cost depends on the number of non-zeros, not the vocabulary size:

```python
from src.learn_vector_databases.vectordb import sparse_dot

doc = {1042: 0.8, 77: 0.3, 9001: 1.2}      # token ids -> weights
query = {9001: 1.0, 5: 0.4}
print(sparse_dot(query, doc))               # 1.2: only token 9001 overlaps
```

```sql
-- pgvector sparse literal: {index:value,...}/dimensions (indices start at 1)
SELECT '{1:0.8,3:1.2}/5'::sparsevec <#> '{3:1.0,5:0.4}/5'::sparsevec AS neg_ip;   -- -1.2
```

Hybrid search keeps both representations for each document and fuses their result lists, usually with Reciprocal Rank Fusion. Stage 5 builds it; for now the point is that dense vectors miss exact identifiers (`CVE-2024-3094`, SKU numbers, function names) and sparse vectors miss paraphrases, so production retrieval often needs both.

### 1.9 Line-by-Line Breakdown of the Starter API

[`app/main.py`](app/main.py) exposes the pure-Python engine over HTTP. It is deliberately close to the shape of a real vector database API: collections with a fixed dimension and metric, batch inserts with payloads, and top-k search with a filter.

```python
class CollectionConfig(BaseModel):
    dimensions: int = Field(gt=0, le=4096)
    metric: DistanceMetric = DistanceMetric.COSINE
    index: Literal["flat", "hnsw"] = "hnsw"
    m: int = Field(default=16, ge=2, le=64)
    ef_construction: int = Field(default=64, ge=8, le=512)

class Collection:
    def __init__(self, config: CollectionConfig) -> None:
        self.config = config
        self.lock = threading.Lock()
        if config.index == "flat":
            self.index = ExactKNNIndex(metric=config.metric)
        else:
            self.index = HNSWIndex(dimensions=config.dimensions, metric=config.metric,
                                   M=config.m, ef_construction=config.ef_construction)

    def prepare(self, vector: List[float]) -> List[float]:
        if len(vector) != self.config.dimensions:
            raise HTTPException(422, f"expected {self.config.dimensions} dimensions, got {len(vector)}")
        return l2_normalize(vector) if self.config.metric == DistanceMetric.COSINE else vector
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `dimensions: int = Field(gt=0, le=4096)` | Schema validation | A collection's dimension is fixed forever, like `vector(n)` or Qdrant's `size`. |
| `index: Literal["flat", "hnsw"]` | Index choice | `flat` is exact kNN (Stage 2.1); `hnsw` is the graph from Stage 2.3. |
| `threading.Lock()` | Write serialisation | HNSW inserts mutate shared neighbour lists; real engines use finer-grained locks or immutable segments (Stage 6). |
| `prepare()` | Write-time check and normalisation | Wrong dimensions return HTTP 422; cosine collections store unit vectors so ranking matches 1.6. |
| `PUT /collections/{name}/points` | Batch insert | Validates the whole batch (duplicate ids, existing ids, dimensions) before inserting anything, so a bad point cannot leave half a batch behind. |
| `POST /collections/{name}/search` | Top-k query | Passes a payload predicate into the index, so filtering happens during traversal, not after (Stage 5). |
| `GET /collections/{name}` | Introspection | Reports a memory estimate: `points * dims * 4` bytes for vectors and `points * 2 * m * 4` for the layer-0 graph (Stage 3.1). |

Try it:

```bash
uvicorn app.main:app --port 8000 &

curl -s -X PUT localhost:8000/collections/docs -H 'Content-Type: application/json' \
  -d '{"dimensions": 3, "metric": "COSINE", "index": "hnsw"}'

curl -s -X PUT localhost:8000/collections/docs/points -H 'Content-Type: application/json' \
  -d '{"points": [
        {"id": "cat",    "vector": [1.0, 0.1, 0.0], "payload": {"lang": "en"}},
        {"id": "kitten", "vector": [0.9, 0.2, 0.0], "payload": {"lang": "fr"}},
        {"id": "car",    "vector": [0.0, 0.1, 1.0], "payload": {"lang": "en"}}]}'

curl -s -X POST localhost:8000/collections/docs/search -H 'Content-Type: application/json' \
  -d '{"vector": [1.0, 0.15, 0.0], "k": 2, "filter": {"lang": "en"}}'
# [{"id":"cat",...},{"id":"car",...}]  the filter skips "kitten" even though it is closer
```

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI app
    participant Col as Collection
    participant Idx as HNSWIndex
    C->>API: POST /collections/docs/search
    API->>Col: prepare(vector)
    Col-->>API: unit vector or 422
    API->>Idx: search(query, k, ef_search, filter_predicate)
    Idx-->>API: list of (VectorItem, distance)
    API-->>C: JSON hits with id, distance, payload
```

### 1.10 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Forgetting `CREATE EXTENSION vector` in a new database | `ERROR: type "vector" does not exist` | Run `CREATE EXTENSION IF NOT EXISTS vector;` in every database (migrations, test databases too). |
| Inserting a vector with the wrong length | pgvector: `ERROR: expected 3 dimensions, not 2`; Qdrant: `Wrong input: Vector dimension error: expected dim: 3, got 2`; starter API: HTTP 422 | Pin the model and dimension in config; validate at the edge; truncate Matryoshka vectors on purpose, not by accident. |
| Comparing vectors from two different models | No error, results look random | One model per vector field; store `model` and `model_version` in the payload; re-embed everything when the model changes. |
| Reading `<#>` as a similarity | Scores are negative and "bigger is worse" | `<#>` is the negative inner product; display `-(a <#> b)` or `1 - (a <=> b)` for cosine similarity. |
| Using inner product on unnormalised text embeddings | Long documents win every query (see 1.6) | Normalise on write, or use cosine. |
| Zero vectors in a cosine collection | pgvector returns `NaN` distance; rows sort unpredictably | Reject empty or zero embeddings at ingestion (an empty string often embeds to a near-constant vector). |
| Missing query prefix on asymmetric models (E5, BGE) | Recall drops by several points with no error | Apply the model's documented query and passage prefixes in one shared embedding function. |
| Sorting Qdrant scores ascending | Worst matches first for `Cosine`/`Dot` | Qdrant returns scores (higher is better for Cosine/Dot); pgvector returns distances (lower is better). |
| Re-normalising after truncation is skipped | Cosine collection works, dot collection ranks wrongly | Call `l2_normalize` after cutting dimensions. |

### 1.11 Best Practices

- **Record the embedding model with the data**: a `model` field in the payload lets you find and re-embed stale vectors after an upgrade.
- **Normalise at write time when the model expects cosine**: it lets the engine use the cheaper inner-product kernel and makes L2, IP and cosine agree.
- **Fix the dimension in the schema**: `vector(768)` or a collection `size` catches pipeline bugs at insert time rather than at query time.
- **Keep the embedding call in one function used by both ingestion and queries**: prefixes, truncation and normalisation then cannot drift apart.
- **Test with tiny, hand-checkable vectors first**: three-dimensional examples like `sql/01_quickstart.sql` make metric and sort-order bugs obvious.
- **Treat distances as relative, not absolute**: a cosine distance of 0.3 means different things for different models; tune thresholds per model with labelled examples.

### 1.12 Hands-on Exercise

1. Run `python -c "from src.learn_vector_databases.geometry import distance_contrast; print([round(distance_contrast(d), 3) for d in (2, 32, 512)])"`. **Expected:** a strictly decreasing list, roughly `[20.134, 0.805, 0.154]`.
2. In psql, add a sixth row `'lion'` with an unnormalised vector `[3, 0.4, 1.2]`, then run the `ORDER BY embedding <#> '[1, 0.1, 0]'` and `ORDER BY embedding <=> '[1, 0.1, 0]'` queries. **Expected:** `lion` ranks first by inner product (its length is about 3.3) but only third by cosine. Then run `UPDATE items SET embedding = l2_normalize(embedding);` and repeat both queries. **Expected:** the two orders are now identical.
3. Through the starter API, create a `DOT_PRODUCT` collection and a `COSINE` collection, insert the 2-D vectors from 1.6 into both, and query `[1, 0]`. **Expected:** `long_off_topic` wins in the dot collection, `short_on_topic` in the cosine one.

Solutions: `distance_contrast` in [`src/learn_vector_databases/geometry.py`](src/learn_vector_databases/geometry.py) with its test in [`tests/test_geometry.py`](tests/test_geometry.py); the normalisation identity in [`tests/test_stages.py`](tests/test_stages.py); the SQL patterns in [`sql/01_quickstart.sql`](sql/01_quickstart.sql).

[Back to top ⤴️](#-table-of-contents)

---

## 2. Stage 2: Approximate Nearest Neighbor Indexing

This stage explains how vector indexes avoid scanning every vector: clustering (IVF), proximity graphs (HNSW, Vamana), hashing (LSH) and trees (Annoy). It assumes Stage 1's metrics. Afterwards you can choose an index for a workload, set `m`, `ef_construction`, `ef_search`, `lists` and `probes` from evidence, and prove the result with a recall measurement instead of trusting defaults.

```mermaid
flowchart TD
    Q["Query vector"] --> Choice{"Index type"}
    Choice -->|"flat"| Flat["Scan all N vectors: exact"]
    Choice -->|"IVF"| IVF["Score nlist centroids, scan nprobe lists"]
    Choice -->|"HNSW"| HNSW["Greedy descent, beam search on layer 0"]
    Choice -->|"DiskANN"| Disk["Compressed routing in RAM, full vectors on SSD"]
    Flat --> R["Top-k"]
    IVF --> R
    HNSW --> R
    Disk --> R
    R --> Rec["Compare with exact top-k: recall@k"]
```

### 2.1 Exact kNN vs Approximate Nearest Neighbor & Recall@K

Exact (flat, brute-force) kNN computes the distance from the query to every stored vector and keeps the `k` smallest. It costs $O(N \cdot D)$ per query, needs no build step and always returns the true answer. ANN indexes do much less work per query but may miss some true neighbours. The standard way to express that loss is **recall@k**: the fraction of the true top-k that the ANN search returned.

$$\text{Recall@K} = \frac{1}{|Q|} \sum_{q \in Q} \frac{|A_q \cap G_q|}{K}$$

```mermaid
graph LR
    subgraph ExactPros["Exact kNN (flat)"]
        E1["100% recall by definition"]
        E2["No build or training step"]
        E3["O(N x D) work per query"]
    end
    subgraph ANNPros["ANN (HNSW / IVF)"]
        A1["Typically 95-99% recall when tuned"]
        A2["Build or training step required"]
        A3["Visits a small fraction of N"]
    end
    ExactPros -->|"N grows past ~100k"| ANNPros
```

The starter's flat index and recall function are short enough to read in full:

```python
import heapq
from src.learn_vector_databases.vectordb import calculate_distance

class ExactKNNIndex:
    def __init__(self, metric):
        self.metric = metric
        self.items = {}

    def add(self, item):
        self.items[item.id] = item

    def search(self, query, k=5, filter_predicate=None):
        scored = (
            (item, calculate_distance(query, item.vector, self.metric))
            for item in self.items.values()
            if filter_predicate is None or filter_predicate(item.payload)
        )
        return heapq.nsmallest(k, scored, key=lambda pair: pair[1])

def recall_at_k(approximate, exact, k):
    truth = {item.id for item, _ in exact[:k]}
    found = {item.id for item, _ in approximate[:k]}
    return len(truth & found) / len(truth) if truth else 1.0
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| generator `scored` | Lazy scoring | Distances are computed one at a time; nothing is materialised for all N. |
| `heapq.nsmallest(k, ...)` | Bounded heap | Keeps a heap of size k: $O(N \log k)$ instead of sorting all N. Engines do the same with SIMD distance kernels. |
| `filter_predicate` | Pre-filter | For flat search, filtering first is always correct and cheap. Stage 5 shows why graphs are harder. |
| `recall_at_k` | Quality metric | Set intersection of ids. It ignores order inside the top-k; use nDCG or MRR when order matters. |

When exact search is the right choice:

- The collection is small. A flat scan of 50,000 768-dimensional float32 vectors reads about 150 MB of memory; with SIMD that is low tens of milliseconds on one core, often fine for internal tools.
- Each query only touches a small subset, for example one tenant's 2,000 documents behind a filter. Qdrant switches to a full scan automatically when the filtered set is below `full_scan_threshold`; pgvector does the same when the planner estimates a sequential scan is cheaper.
- You need ground truth to measure an ANN index (always).
- Recall errors are unacceptable (deduplication audits, legal discovery) and latency budgets allow it.

### 2.2 Inverted File (IVF) Indexes & Voronoi Cell Partitioning

An **IVF** index runs k-means over the data to find `nlist` centroids, then stores each vector in the posting list of its nearest centroid. Each list is a Voronoi cell. A query scores all centroids, picks the `nprobe` nearest, and scans only their lists.

```mermaid
flowchart TD
    Build["Build: run k-means on a sample"] --> Centroids["nlist centroids, e.g. 1024"]
    Centroids --> Lists["Assign every vector to its nearest centroid list"]
    Query["Query q"] --> Probe["Distance from q to all nlist centroids"]
    Probe --> Top["Keep nprobe closest centroids, e.g. 16"]
    Top --> Scan["Scan only those posting lists"]
    Lists --> Scan
    Scan --> Result["Top-k"]
```

The starter's `IVFIndex.search` is the whole algorithm:

```python
def search(self, query, k=5, nprobe=None, filter_predicate=None):
    probes = max(1, min(nprobe or self.nprobe, len(self.centroids)))
    ranked = sorted(range(len(self.centroids)),
                    key=lambda c: calculate_distance(query, self.centroids[c], self.metric))
    scored = (
        (item, calculate_distance(query, item.vector, self.metric))
        for c in ranked[:probes]
        for item in self.inverted_lists.get(c, [])
        if filter_predicate is None or filter_predicate(item.payload)
    )
    return heapq.nsmallest(k, scored, key=lambda pair: pair[1])
```

Work per query is roughly $nlist + nprobe \cdot N / nlist$ distance computations. With $N = 10^6$, $nlist = 1000$ and $nprobe = 10$ that is about 11,000 distances instead of a million.

| Parameter | Rule of thumb | Effect of raising it |
| --- | --- | --- |
| `nlist` (FAISS), `lists` (pgvector) | pgvector docs suggest `rows / 1000` up to 1M rows and `sqrt(rows)` above; FAISS users often pick $4\sqrt{N}$ to $16\sqrt{N}$ | Smaller lists, faster scans per probe, but more centroids to score and more boundary misses at a fixed `nprobe`. |
| `nprobe` (FAISS), `ivfflat.probes` (pgvector) | Start near `sqrt(lists)`; typical range 8 to 64 | Higher recall, linearly more work. `nprobe = nlist` is an exact search. |

Measured on the starter (3,000 clustered 32-dimensional vectors, `nlist = 55`, recall@10 over 50 queries):

| `nprobe` | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| recall@10 | 0.626 | 0.886 | 0.998 | 1.000 | 1.000 |

The cliff between `nprobe = 1` and `2` is the **boundary effect**: a query near the edge of a Voronoi cell has true neighbours in the next cell, which a single probe never opens.

In pgvector, IVFFlat is trained from the rows present when the index is built, so build it **after** loading data:

```sql
CREATE INDEX docs_ivf ON docs USING ivfflat (embedding vector_cosine_ops) WITH (lists = 70);
SET ivfflat.probes = 7;          -- per session or per transaction (SET LOCAL)
SELECT id FROM docs ORDER BY embedding <=> $1 LIMIT 5;
```

Creating it on an empty or tiny table prints `NOTICE: ivfflat index created with little data` and later queries have poor recall, because the centroids came from almost nothing. If the data distribution drifts (new topics, a new tenant), rebuild with `REINDEX INDEX CONCURRENTLY`.

### 2.3 Hierarchical Navigable Small World (HNSW) Graphs

**HNSW** (Malkov and Yashunin, 2016) is the default in-memory index of almost every vector database: pgvector, Qdrant, Weaviate, Milvus, Elasticsearch/OpenSearch, Redis and Chroma all ship it. It combines two ideas:

- A **navigable small-world graph**: each vector is a node linked to a few near neighbours plus some longer links, so greedy "move to the neighbour closest to the query" reaches the target region in few hops.
- A **skip-list hierarchy**: every node lives on layer 0, and a geometrically shrinking random subset is promoted to layers 1, 2, 3… Upper layers are sparse express lanes; lower layers refine.

```mermaid
graph TD
    subgraph Layer2["Layer 2: a few nodes, long links"]
        L2_A["A"] === L2_F["F"]
    end
    subgraph Layer1["Layer 1: more nodes"]
        L1_A["A"] --- L1_C["C"]
        L1_C --- L1_F["F"]
        L1_F --- L1_I["I"]
    end
    subgraph Layer0["Layer 0: every node, short links"]
        L0_A["A"] --- L0_B["B"]
        L0_B --- L0_C["C"]
        L0_C --- L0_D["D"]
        L0_D --- L0_E["E"]
        L0_E --- L0_F["F"]
        L0_F --- L0_G["G"]
        L0_G --- L0_H["H"]
        L0_H --- L0_I["I"]
    end
    Query["Query q"] -.->|"enter at the top"| L2_A
    L2_A ==>|"greedy step"| L2_F
    L2_F -.->|"drop down"| L1_F
    L1_F ==>|"greedy step"| L1_I
    L1_I -.->|"drop down"| L0_I
    L0_I ==>|"beam search with ef candidates"| L0_H
```

**Layer assignment.** Each new node draws its top layer as

$$\ell = \lfloor -\ln(U) \cdot m_L \rfloor, \quad U \sim \text{Uniform}(0, 1], \quad m_L = \frac{1}{\ln M}$$

so $P(\ell \ge l) = M^{-l}$. With $M = 16$, about 1 in 16 nodes reaches layer 1, 1 in 256 reaches layer 2, and a million-node graph has around five layers. The starter's `_random_level` is exactly this formula, capped at 16 layers.

**Search, layer by layer:**

1. Start at the global entry point (the node with the highest layer).
2. On each upper layer, walk greedily: move to any neighbour closer to the query, stop at a local minimum. This is a beam of width 1.
3. Drop to the next layer, starting from that local minimum.
4. On layer 0, run a **beam search** that keeps the best `ef_search` candidates, expanding the closest unexpanded candidate until none can improve the result set. Return the best `k`.

Search cost grows roughly logarithmically with N in practice, and linearly with `ef_search` and `M`.

### 2.4 HNSW Insert & Search, Step by Step in Code

Insertion uses the same search to find neighbours for the new node, layer by layer, then connects it. The core routine is the layer-0 beam search, `_search_layer` in [`vectordb.py`](src/learn_vector_databases/vectordb.py):

```python
def _search_layer(self, query, entry_points, ef, level, accept=None):
    visited = set(entry_points)
    candidates = []            # min-heap: (distance, node) still to expand
    results = []               # max-heap via negation: best ef accepted nodes
    for ep in entry_points:
        d = self._distance(query, ep)
        heapq.heappush(candidates, (d, ep))
        if accept is None or accept(ep):
            heapq.heappush(results, (-d, ep))

    while candidates:
        dist, node = heapq.heappop(candidates)
        if len(results) >= ef and dist > -results[0][0]:
            break                                  # nothing left can improve the results
        for neighbour in self.graph.get(level, {}).get(node, []):
            if neighbour in visited:
                continue
            visited.add(neighbour)
            d = self._distance(query, neighbour)
            if len(results) < ef or d < -results[0][0]:
                heapq.heappush(candidates, (d, neighbour))
                if accept is None or accept(neighbour):
                    heapq.heappush(results, (-d, neighbour))
                    if len(results) > ef:
                        heapq.heappop(results)     # drop the current worst
    return sorted((-neg, n) for neg, n in results)
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `visited` set | Avoid revisits | Each node's distance is computed at most once per query. Engines use a reusable bitset or generation-counter array instead of a hash set. |
| `candidates` min-heap | Frontier | Always expands the closest unexpanded node next (best-first search). |
| `results` max-heap of size `ef` | Current best | `-results[0][0]` is the worst distance still kept; it is the stopping bound. |
| `break` condition | Termination | Once the closest frontier node is worse than the worst result, no expansion can help. Larger `ef` delays this, exploring more. |
| `accept(neighbour)` | Filter hook | A node that fails the filter is still pushed to `candidates`, so it acts as a bridge but never takes a result slot (Stage 5.2). |

Choosing which neighbours to link uses the **diversity heuristic** from the paper. A naive index links the M closest candidates; if they are all in one tight cluster, the new node has M edges pointing the same way. The heuristic keeps a candidate only if it is closer to the new node than to every neighbour already kept:

```python
def _select_neighbours(self, candidates, m):
    selected, skipped = [], []
    for dist, cand in candidates:                     # sorted by distance to the new node
        if len(selected) >= m:
            break
        cand_vec = self.items[cand].vector
        if all(dist < self._distance(cand_vec, kept) for kept in selected):
            selected.append(cand)                     # covers a new direction
        else:
            skipped.append(cand)                      # redundant with a kept neighbour
    for cand in skipped:                              # fill up so sparse regions get m edges
        if len(selected) >= m:
            break
        selected.append(cand)
    return selected
```

```mermaid
sequenceDiagram
    participant New as New node x
    participant Up as Upper layers
    participant L as Current layer
    participant Nb as Chosen neighbours
    New->>New: level = floor(-ln(U) * mL)
    New->>Up: greedy descent from entry point to layer level+1
    Up-->>New: closest node found so far
    loop each layer from min(level, top) down to 0
        New->>L: beam search with ef_construction
        L-->>New: ef closest candidates
        New->>New: diversity heuristic keeps M
        New->>Nb: add edges both ways
        Nb->>Nb: prune to M (2M on layer 0) with the same heuristic
    end
    New->>New: becomes entry point if level > top
```

The starter's tests check the invariants that real engines also maintain: no node exceeds `M` links on upper layers or `M0 = 2M` on layer 0 (`test_hnsw_degree_never_exceeds_limits`), and recall on random data stays high (`test_hnsw_recall_is_high_on_random_data`).

### 2.5 HNSW Hyperparameters: `M`, `ef_construction` and `ef_search`

| Hyperparameter | Scope | Typical default | Effect and trade-off |
| :--- | :--- | :---: | :--- |
| **`M`** (`m` in pgvector and Qdrant) | Build | 16 | Max links per node on upper layers; layer 0 allows `2M`. Higher `M` (32, 48, 64) helps high-dimensional or hard datasets reach high recall, but graph memory and build time grow linearly. |
| **`ef_construction`** (`ef_construct` in Qdrant) | Build | 64 (pgvector), 100 (Qdrant) | Beam width while inserting. Higher builds a better-connected graph (higher recall ceiling) at slower ingestion. Must be at least `2 * m` in pgvector. |
| **`ef_search`** (`hnsw.ef_search`, `hnsw_ef`, `ef`) | Query | 40 (pgvector) | Beam width at query time. Must be at least `k`. Tunable per query: raise it for recall, lower it for throughput. |

Measured on the starter (3,000 clustered 32-dim vectors, `M = 16`, `ef_construction = 64`, recall@10 over 50 queries; pure Python, so only the relative latencies matter):

| `ef_search` | 10 | 20 | 40 | 80 | 160 | exact scan |
| --- | --- | --- | --- | --- | --- | --- |
| recall@10 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ms per query | 6.4 | 8.2 | 8.8 | 9.3 | 15.3 | 107.1 |

Easy, clustered data saturates early. On real 768- or 1536-dimensional embeddings with millions of points, curves are flatter: going from 95% to 99% recall often costs 2-4x the query time. Always measure on a sample of your own data and queries.

Setting the same parameters in three engines:

```sql
-- pgvector
CREATE INDEX docs_hnsw ON docs USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
SET maintenance_work_mem = '2GB';            -- build the graph in memory; otherwise it spills and slows down
SET max_parallel_maintenance_workers = 4;    -- parallel builds (pgvector 0.6+)
SET hnsw.ef_search = 100;                    -- per session; use SET LOCAL inside a transaction
```

```bash
# Qdrant: collection-level defaults, per-query override
curl -X PUT http://localhost:6333/collections/docs -H 'Content-Type: application/json' \
  -d '{"vectors": {"size": 768, "distance": "Cosine"},
       "hnsw_config": {"m": 16, "ef_construct": 128}}'

curl -X POST http://localhost:6333/collections/docs/points/query -H 'Content-Type: application/json' \
  -d '{"query": [0.1, 0.2, 0.3], "limit": 10, "params": {"hnsw_ef": 128}}'
```

```python
# Milvus (pymilvus MilvusClient)
from pymilvus import MilvusClient

client = MilvusClient("http://localhost:19530")
index_params = client.prepare_index_params()
index_params.add_index(field_name="embedding", index_type="HNSW", metric_type="COSINE",
                       params={"M": 16, "efConstruction": 128})
client.create_index("docs", index_params)
hits = client.search("docs", data=[[0.1] * 768], limit=10, search_params={"params": {"ef": 128}})
```

A practical tuning loop: fix `M = 16` and `ef_construction = 128`, sweep `ef_search` until recall@10 meets the target on held-out queries, and only raise `M` if recall plateaus below the target at high `ef_search`.

### 2.6 Deletes, Updates & Graph Maintenance

Graph indexes are append-friendly and delete-hostile. Removing a node breaks the paths that ran through it, and repairing every incoming edge immediately is expensive. Engines therefore use **tombstones**: a deleted node is marked in a bitmap, skipped in results, but can still be traversed until a background job rebuilds or repairs the affected segment.

| Engine | Delete behaviour | Update behaviour | Maintenance you must plan for |
| --- | --- | --- | --- |
| pgvector | `DELETE` marks heap tuples dead; index entries stay until `VACUUM` removes them and repairs neighbour lists | `UPDATE` writes a new tuple version and a new index entry | `VACUUM` on HNSW indexes is slow for heavily updated tables; `REINDEX CONCURRENTLY` is often faster after bulk churn. |
| Qdrant | Points marked deleted in the segment; optimizers vacuum segments once `deleted_threshold` is crossed | Upsert = delete + insert into the mutable segment | Watch `optimizer_status` and segment counts after large deletes. |
| Milvus | Delete records in the log; compaction drops them | Upsert = delete + insert | Compaction must keep up, or queries filter many dead rows. |
| Starter | No delete; `add` rejects duplicate ids | Not supported | Mirrors the core limitation: HNSW has no in-place update. |

The starter makes the "no in-place update" rule explicit:

```python
from src.learn_vector_databases.vectordb import HNSWIndex, VectorItem

idx = HNSWIndex(dimensions=2)
idx.add(VectorItem("a", [0.0, 1.0]))
idx.add(VectorItem("a", [1.0, 0.0]))
# ValueError: Duplicate id 'a'; delete it first (HNSW has no in-place update)
```

Graph quality also degrades if `M` is too small for multi-modal data: the graph can split into components that greedy search cannot cross, and queries that enter on the wrong side silently miss their neighbours. Keep `M >= 8` (16 is the common default) and monitor recall over time, not only at launch.

### 2.7 Tree-Based Indexes (Annoy) & Locality-Sensitive Hashing (LSH)

**Annoy** (Spotify) builds a forest of random-projection trees: each node splits space with a hyperplane between two sampled points. Queries descend every tree with a priority queue and scan the union of candidate leaves.

- Strength: an index is one read-only file that can be memory-mapped, so many processes share it through the page cache.
- Weakness: static. Adding vectors means rebuilding the forest. Annoy is now mostly found in older recommendation systems; HNSW libraries (hnswlib, FAISS) replaced it for new work.

**LSH for cosine (random hyperplanes, also called SimHash)** hashes each vector to a bit signature: bit `i` is 1 if the vector is on the positive side of random hyperplane `i`. Two vectors at angle $\theta$ agree on each bit with probability $1 - \theta / \pi$, so similar vectors tend to land in the same bucket. Using several hash tables raises recall.

```python
from src.learn_vector_databases.geometry import RandomHyperplaneLSH

lsh = RandomHyperplaneLSH(dimensions=3, bits=8, seed=1)
lsh.add("cat", [0.9, 0.1, 0.0])
lsh.add("kitten", [0.85, 0.2, 0.05])
lsh.add("car", [0.05, 0.1, 0.95])
print(lsh.candidates([1.0, 0.1, 0.0]))     # likely ['cat', 'kitten']; 'car' sits in another bucket
print(RandomHyperplaneLSH.collision_probability(0.2))   # per-bit agreement for a 0.2 rad angle: ~0.936
```

| Index family | Build | Inserts | Memory | Recall/latency on dense embeddings | Where it still wins |
| --- | --- | --- | --- | --- | --- |
| LSH | Instant, data-independent | Trivial | Many tables needed for high recall | Behind HNSW and IVF | Near-duplicate detection, MinHash for Jaccard on sets, streaming dedup |
| Annoy | Moderate | Rebuild | Low, mmap-friendly | Behind HNSW | Read-only shared indexes |
| IVF | k-means training | Append to lists | Low | Good with enough probes; pairs with PQ | Very large, memory-constrained corpora |
| HNSW | Slowest per vector | Incremental | Highest (graph links) | Best in-memory trade-off | Default for most workloads |

### 2.8 DiskANN & the Vamana Graph

HNSW keeps the graph and the vectors in RAM. A billion 768-dimensional float32 vectors are about 3 TB before the graph, which is a lot of memory to rent. **DiskANN** (Subramanya et al., Microsoft Research, NeurIPS 2019) serves billion-scale search from one machine with an NVMe SSD:

```mermaid
graph TD
    subgraph DiskANNDiag["DiskANN memory layout"]
        RAM["RAM: tens of GB"] --> PQ["PQ-compressed copy of every vector"]
        RAM --> EntryPoint["Entry node(s)"]
        SSD["NVMe SSD: TBs"] --> VamanaGraph["Vamana graph: neighbour list + full vector per node"]
    end
    Query["Query q"] --> RouteRAM["Route with PQ distances in RAM"]
    RouteRAM --> FetchSSD["Batch async reads of candidate nodes"]
    FetchSSD --> VamanaGraph
    VamanaGraph --> FinalTopK["Re-rank with full vectors, return top-k"]
```

What makes Vamana different from HNSW:

1. **One flat layer.** No hierarchy; a well-chosen entry point (the medoid) plus long-range edges do the job of upper layers.
2. **The α parameter.** During pruning, a candidate is dropped only if an already-kept neighbour is closer to it by a factor of α (typically 1.2). α > 1 keeps more long edges, so searches cross the dataset in fewer hops, which means fewer SSD reads.
3. **Sector-aligned layout.** Each node's neighbour list and full vector are stored together in a 4 KB-aligned block, so one random read fetches both.

DiskANN-style indexes are available in Milvus (`DISKANN` index type), in Azure database services, and in PostgreSQL through the `pgvectorscale` extension (StreamingDiskANN). Expect a few milliseconds per query instead of sub-millisecond, at a fraction of the RAM.

### 2.9 Google ScaNN & Anisotropic Vector Quantization

Classic quantization minimises reconstruction error $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$. For **maximum inner product search** what matters is ranking error, and errors parallel to the data vector change inner products much more than perpendicular ones. **ScaNN** (Guo et al., ICML 2020) uses an **anisotropic loss** that weights those components differently:

$$\mathcal{L}(\mathbf{x}, \tilde{\mathbf{x}}) = h_{\parallel} \|\mathbf{r}_{\parallel}(\mathbf{x}, \tilde{\mathbf{x}})\|^2 + h_{\perp} \|\mathbf{r}_{\perp}(\mathbf{x}, \tilde{\mathbf{x}})\|^2, \quad h_{\parallel} \ge h_{\perp}$$

where $\mathbf{r}_{\parallel}$ and $\mathbf{r}_{\perp}$ are the parts of the residual parallel and perpendicular to $\mathbf{x}$. In the paper's benchmarks this beat the other libraries tested on glove-100 at equal recall. ScaNN ships as an open-source library and powers Google's managed vector search (Vertex AI Vector Search, and the ScaNN index in AlloyDB). The lesson carries beyond ScaNN: **optimise the quantizer for the score you rank by**, not for pretty reconstructions.

### 2.10 Choosing an Index

```mermaid
flowchart TD
    Start["How many vectors per searchable set?"] -->|"under ~50k, or tiny filtered subsets"| Flat["Flat / exact"]
    Start -->|"50k to tens of millions"| Mem{"Does vectors + graph fit in RAM?"}
    Mem -->|"yes"| HNSW["HNSW, tune ef_search"]
    Mem -->|"no"| Q["HNSW + quantization (Stage 3)"]
    Start -->|"hundreds of millions+"| Big{"RAM budget"}
    Big -->|"tight"| Disk["DiskANN / IVF-PQ"]
    Big -->|"generous"| Shard["Sharded HNSW (Stage 6)"]
    HNSW --> Churn{"Heavy deletes or rebuilds?"}
    Churn -->|"yes"| Ops["Plan vacuum / compaction / reindex"]
```

| Need | Index | Settings to start with | Watch out for |
| --- | --- | --- | --- |
| Small collection, exact answers | Flat | none | Latency grows linearly with N. |
| General in-memory search | HNSW | `m=16`, `ef_construction=128`, sweep `ef_search` | Graph memory, slow builds, delete churn. |
| Fast builds, bulk loads, lower memory | IVFFlat / IVF | `lists ≈ rows/1000`, `probes ≈ sqrt(lists)` | Build after loading; retrain on drift. |
| Billions, limited RAM | DiskANN or IVF-PQ | Engine defaults, then tune search list size | Higher latency, SSD IOPS. |
| Read-only shared index file | Annoy or an mmap'd HNSW | n/a | Rebuild to add data. |

### 2.11 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Building IVFFlat before loading data | `NOTICE: ivfflat index created with little data`, then low recall | Load (or sample) data first, then `CREATE INDEX`; `REINDEX CONCURRENTLY` after big changes. |
| `hnsw.ef_search` lower than `LIMIT` | Query returns fewer rows than `LIMIT` | Keep `ef_search >= LIMIT`; use `SET LOCAL hnsw.ef_search = ...` for large k. |
| Query shape the planner cannot index | `EXPLAIN` shows `Seq Scan` and `Sort`; latency grows with table size | Use `ORDER BY embedding <=> $1 LIMIT k` with the operator that matches the index opclass (`vector_cosine_ops` needs `<=>`). |
| Opclass and operator mismatch | Index exists but is never used | Create the index with the opclass for the operator you query with, or one index per metric. |
| HNSW build spilling to disk | `NOTICE: hnsw graph no longer fits into maintenance_work_mem after N tuples`; builds take hours | Raise `maintenance_work_mem` for the build session; use parallel workers. |
| Qdrant collection below the indexing threshold | Queries are exact full scans; latency rises as data grows until the optimizer kicks in | Expected for small segments; check `indexed_vectors_count` in collection info and tune `optimizers_config.indexing_threshold` for tests. |
| Trusting recall at launch | Recall slips over months of deletes and inserts | Track recall@k against exact search on a fixed query sample in CI or a nightly job. |
| Tuning on random vectors | Parameters too low for real embeddings | Tune on a sample of real data and real queries. |

### 2.12 Best Practices

- **Measure recall with your own data**: exact search over a few thousand sampled queries is cheap and gives ground truth.
- **Tune `ef_search` first, `M` second**: `ef_search` is a runtime knob; changing `M` means a rebuild.
- **Keep build-time and query-time settings in config, not in code**: you will change them after looking at recall curves.
- **Load first, index second for bulk imports**: one bulk HNSW or IVF build is far faster than millions of incremental inserts.
- **Use `EXPLAIN` on every vector query you ship in pgvector**: a missing index scan is the most common silent performance bug.
- **Plan for deletes from day one**: decide who runs `VACUUM`, `REINDEX` or compaction and how you will know it is falling behind.

### 2.13 Hands-on Exercise

Run the recall sweep and find the smallest `ef_search` and `nprobe` that reach recall@10 of 0.99:

```bash
python -m src.learn_vector_databases.sweep --points 1000 --dims 32
```

**Expected:** HNSW already reports recall@10 = 1.000 at `ef_search=10` on this clustered data; IVF climbs from about 0.86 at `nprobe=1` to 1.000 at `nprobe=4` (out of 31 lists), and latency roughly doubles each time `nprobe` doubles. Then rerun with `--dims 128` and note how the numbers move. For the SQL half, run `sql/02_indexes.sql` and change `SET hnsw.ef_search = 40` to `10`, then compare the `recall_at_10_hits` value.

Solutions: [`src/learn_vector_databases/sweep.py`](src/learn_vector_databases/sweep.py), its test in [`tests/test_geometry.py`](tests/test_geometry.py), and [`sql/02_indexes.sql`](sql/02_indexes.sql).

[Back to top ⤴️](#-table-of-contents)

---

## 3. Stage 3: Quantization & Memory Compression

Vectors are big, and ANN indexes are fast only when the data they touch sits in RAM. This stage sizes that memory, then shrinks it with scalar quantization, half precision, product quantization and binary quantization, and recovers the lost accuracy with oversampling and rescoring. It builds on Stage 2's recall measurements. Afterwards you can estimate a cluster's RAM from first principles, pick a quantization scheme, and configure it in pgvector and Qdrant with a measured recall cost.

```mermaid
flowchart LR
    FP32["float32: 4 B/dim"] --> FP16["halfvec / float16: 2 B/dim"]
    FP16 --> SQ8["SQ8 int8: 1 B/dim"]
    SQ8 --> PQ["PQ: m bytes per vector"]
    PQ --> BQ["Binary: 1 bit/dim"]
    BQ --> Rescore["Oversample, then rescore with originals"]
    Rescore --> Recall["Recall back near float32"]
```

### 3.1 Sizing Memory: Vectors, Graph and Overhead

For `N` vectors of `D` float32 dimensions:

$$\text{Vector bytes} = N \times D \times 4$$

$$\text{HNSW layer-0 links} \approx N \times 2M \times b_{id}$$

where $b_{id}$ is the size of a neighbour id (4 bytes in most engines, 8 when ids are 64-bit). Upper layers add about $1/(M-1)$ more links, which is small. Real engines add per-node headers, payloads, visited-list buffers, allocator slack and segment duplication during optimisation, so in practice **budget 1.3-1.5x the raw vector size**.

```python
from src.learn_vector_databases.geometry import estimate_memory

for n in (1_000_000, 10_000_000, 100_000_000):
    est = estimate_memory(n, 1536, m=16)
    print(f"{n:>11,} x 1536: vectors {est.vectors_bytes / 1e9:7.1f} GB, "
          f"graph {est.graph_bytes / 1e9:5.2f} GB, budget ~{est.total_bytes * 1.35 / 1e9:6.0f} GB")
```

```text
  1,000,000 x 1536: vectors     6.1 GB, graph  0.13 GB, budget ~     8 GB
 10,000,000 x 1536: vectors    61.4 GB, graph  1.28 GB, budget ~    85 GB
100,000,000 x 1536: vectors   614.4 GB, graph 12.80 GB, budget ~   847 GB
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `estimate_memory(n, dims, m)` | Sizing helper | Returns raw vector bytes and layer-0 link bytes (`2 * m * 4` per vector). |
| `dtype="int8"` / `"float16"` / `"binary"` | Quantized sizes | 1, 2 or 1/8 bytes per dimension; used in 3.2-3.6. |
| `* 1.35` | Overhead factor | Rule-of-thumb headroom; measure the real number on your engine with a 1% sample. |

Two observations drive everything else in this stage. First, **vectors dominate**: at 1,536 dimensions the graph is about 2% of the total, so compressing vectors is where the savings are. Second, **memory, not CPU, sets the bill**: 100 million OpenAI-sized vectors need several large-memory machines in float32, but fit on one or two with 4-32x compression.

### 3.2 Scalar Quantization (SQ8): float32 to int8

**SQ8** maps each dimension's value range onto 256 integer buckets, cutting vector memory by 4x:

$$q_i = \operatorname{round}\left( 255 \times \frac{v_i - \text{low}_i}{\text{high}_i - \text{low}_i} \right), \quad q_i \in [0, 255]$$

```mermaid
flowchart LR
    Float["float32: 0.4128 (4 bytes)"] --> Range["Learned range for this dimension: low, high"]
    Range --> Scale["round((x - low) / (high - low) * 255), clamp to 0..255"]
    Scale --> Int8["uint8: 184 (1 byte)"]
    Int8 --> Back["Dequantize: low + q * (high - low) / 255"]
```

The range can be the per-dimension minimum and maximum, but one outlier then wastes most buckets. Production engines clip to a **quantile**: with `quantile = 0.99` the range spans the 0.5th to the 99.5th percentile and the rare values outside are clamped.

```python
from src.learn_vector_databases.vectordb import ScalarQuantizer

# 20 ordinary training vectors plus one outlier (9.0) in the first dimension
train = [[0.10 + 0.01 * i, -0.2 + 0.02 * i] for i in range(20)] + [[9.0, 0.1]]
sq_minmax = ScalarQuantizer(quantile=1.0)
sq_clip = ScalarQuantizer(quantile=0.9)      # small sample, so a lower quantile than production's 0.99
sq_minmax.fit(train)
sq_clip.fit(train)

v = [0.15, 0.0]
for sq in (sq_minmax, sq_clip):
    codes = sq.quantize(v)
    print(codes, [round(x, 4) for x in sq.dequantize(codes)])
```

```text
[1, 134] [0.1349, -0.0003]
[57, 135] [0.1502, -0.0]
```

With min-max scaling, the first dimension's range is 0.1 to 9.0, so all twenty ordinary values (0.10 to 0.29) share the first six buckets and 0.15 comes back as 0.1349. With quantile clipping, the range is 0.11 to 0.29, the ordinary values spread over all 256 buckets, and 0.15 comes back as 0.1502. The outlier itself is clamped to 255, which costs that one value some accuracy and saves everyone else's.

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `ScalarQuantizer(quantile)` | Configuration | `1.0` is min-max; `0.99` is the common production setting (Qdrant's `quantile`). |
| `fit(vectors)` | Training | Sorts each column of a sample and reads two percentiles. Seconds, not minutes, even for millions of vectors. |
| `quantize` | Encode | Scales, rounds and clamps to `0..255`. |
| `dequantize` | Decode | Bucket centre; the error per dimension is at most half a bucket width inside the range. |

Engines do not dequantize at query time. They compute distances directly on int8 codes using integer SIMD (for example AVX-512 VNNI or ARM dot-product instructions), which processes several times more dimensions per instruction than float32 arithmetic. On the starter's clustered 64-dim benchmark (3.8), SQ8 kept **recall@10 = 0.956** without any rescoring. On typical 768-1536-dim text embeddings the loss is usually around one point or less, which is why SQ8 is the usual first step.

### 3.3 Half Precision: float16, bfloat16 and pgvector `halfvec`

Halving precision halves memory with almost no effect on ranking, because neighbour order depends on relative distances, not on the seventh significant digit.

| Format | Bits (sign / exponent / mantissa) | Range | Typical use |
| --- | --- | --- | --- |
| float32 | 1 / 8 / 23 | about 1e-38 to 3e38 | Default storage, ground truth. |
| float16 | 1 / 5 / 10 | about 6e-5 to 65,504 | Vector storage and indexes; fine for unit vectors. |
| bfloat16 | 1 / 8 / 7 | Same as float32 | GPU training and inference; coarser mantissa, no overflow worries. |

pgvector's `halfvec` (0.7+) stores 2 bytes per dimension and indexes up to 4,000 dimensions, which is how you index 3,072-dimension models that exceed the 2,000-dimension limit of `vector`. You can keep the column in full precision and quantize only the index with an expression:

```sql
-- index stores float16, table keeps float32
CREATE INDEX docs_half ON docs USING hnsw ((embedding::halfvec(16)) halfvec_cosine_ops);

-- the query must repeat the same expression or the index is not used
SELECT id
FROM docs
ORDER BY embedding::halfvec(16) <=> (SELECT embedding FROM docs WHERE id = 42)::halfvec(16)
LIMIT 5;

-- storage per value
SELECT pg_column_size('[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'::vector(16))  AS vector_bytes,   -- 72
       pg_column_size('[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'::halfvec(16)) AS halfvec_bytes;  -- 40
```

`vector(n)` takes `4n + 8` bytes and `halfvec(n)` takes `2n + 8`. For raw vectors that never leave unit length, float16's limited range is not a concern; for unnormalised features with large magnitudes (above 65,504) it overflows to infinity, so check your data or use bfloat16 where the engine supports it.

### 3.4 Product Quantization (PQ): Sub-Vector Codebooks

When 2-4x is not enough, **product quantization** (Jégou, Douze and Schmid, 2011) reaches 16-64x. It splits each vector into `m` sub-vectors and runs k-means separately in each sub-space:

```mermaid
graph TD
    Vec["1536-dim float32 vector: 6,144 bytes"]
    Sub1["Sub-vector 1: dims 1-16"]
    Sub2["Sub-vector 2: dims 17-32"]
    SubM["Sub-vector 96: dims 1521-1536"]
    Vec --> Sub1
    Vec --> Sub2
    Vec --> SubM
    Sub1 --> Code1["nearest of 256 centroids: code 42"]
    Sub2 --> Code2["code 189"]
    SubM --> CodeM["code 12"]
    PQVec["PQ code: 96 bytes, 64x smaller"]
    Code1 --> PQVec
    Code2 --> PQVec
    CodeM --> PQVec
```

1. Split a `D`-dim vector into `m` sub-vectors of `D/m` dimensions (1536 / 96 = 16).
2. In each sub-space, train k-means with `ks = 256` centroids, so one code fits in a byte.
3. Encode a vector as the `m` indices of its nearest sub-centroids: 96 bytes instead of 6,144.
4. The codebooks themselves are tiny: `m * ks * (D/m) * 4 = ks * D * 4` bytes (about 1.5 MB here), shared by all vectors.

The starter's version is a few dozen lines:

```python
from src.learn_vector_databases.vectordb import ProductQuantizer
import random

rng = random.Random(0)
train = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(300)]

pq = ProductQuantizer(dimensions=8, m=4, ks=16)   # 4 sub-vectors of 2 dims, 16 centroids each
pq.fit(train)
code = pq.encode(train[0])
print(list(code), len(code), "bytes")              # 4 codes in 0..15, 4 bytes vs 32 for float32
print([round(x, 2) for x in pq.decode(code)])      # lossy reconstruction of train[0]
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `ProductQuantizer(dimensions, m, ks)` | Shape | Rejects `dimensions % m != 0` and `ks > 256` (a code must fit in a byte). |
| `fit(train)` | Training | One k-means per sub-space. Needs at least `ks` training vectors; real systems use 50k-250k samples. |
| `encode(v)` | Compression | `m` nearest-centroid lookups, returned as `bytes`. |
| `decode(code)` | Reconstruction | Concatenates the chosen centroids. Used for debugging and SDC, not for ADC search. |

PQ is lossy enough that ranking by PQ codes alone loses noticeable recall. It shines combined with IVF (IVF-PQ: coarse clusters plus compressed residuals), in DiskANN (PQ codes in RAM for routing, full vectors on SSD), and with rescoring (3.8).

### 3.5 Asymmetric vs Symmetric Distance Computation (ADC vs SDC)

How do you compare an uncompressed query with millions of PQ codes quickly?

```mermaid
sequenceDiagram
    autonumber
    actor Query as Query q (float32)
    participant Table as Distance table m x 256
    participant Corpus as PQ codes
    Note over Query,Table: once per query
    Query->>Table: distance from each query sub-vector to every centroid of its sub-space
    Note over Table,Corpus: per candidate, no multiplications
    Table->>Corpus: read the candidate's m codes
    Corpus->>Corpus: sum table[j][code_j] over j
    Corpus-->>Query: approximate distances, keep top-k
```

- **SDC (symmetric)**: quantize the query too and look up centroid-to-centroid distances. Both sides carry quantization error.
- **ADC (asymmetric)**: keep the query exact; only the database side is quantized. The query builds an `m x ks` table of exact sub-distances once, then each candidate costs `m` table lookups and additions. ADC has half the noise of SDC at the same speed, so it is the default everywhere.

```python
table = pq.distance_table(train[1])        # m x ks squared distances, built once per query
approx = pq.adc_distance(table, pq.encode(train[2]))
exact = sum((a - b) ** 2 for a, b in zip(train[1], train[2]))
print(round(approx, 3), round(exact, 3))   # 19.503 22.051: same neighbourhood, not exact
```

The table for `m = 96, ks = 256` is 96 KB of float32, which fits in L2 cache, so the inner loop is cache-resident lookups. FAISS goes further with 4-bit codes and SIMD shuffles ("fast-scan" PQ) to do the lookups inside registers.

### 3.6 Production Product Quantizer with NumPy

The pure-Python starter shows the algorithm; vectorised NumPy shows how it is done in practice. This version needs `numpy` and `scikit-learn` (`pip install numpy scikit-learn`), which the starter does not install by default:

```python
import numpy as np
from sklearn.cluster import MiniBatchKMeans

class NumpyProductQuantizer:
    """PQ with asymmetric distance computation (ADC), vectorised with NumPy."""

    def __init__(self, d: int, m: int, k_sub: int = 256):
        assert d % m == 0, f"Dimension {d} must be divisible by m={m}"
        self.d, self.m, self.k_sub = d, m, k_sub
        self.d_sub = d // m
        self.codebooks = None                     # shape (m, k_sub, d_sub)

    def fit(self, training_vectors: np.ndarray) -> None:
        books = []
        for j in range(self.m):
            sub = training_vectors[:, j * self.d_sub:(j + 1) * self.d_sub]
            km = MiniBatchKMeans(n_clusters=self.k_sub, batch_size=2048, random_state=42, n_init="auto")
            km.fit(sub)
            books.append(km.cluster_centers_)
        self.codebooks = np.asarray(books, dtype=np.float32)

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        codes = np.empty((vectors.shape[0], self.m), dtype=np.uint8)
        for j in range(self.m):
            sub = vectors[:, j * self.d_sub:(j + 1) * self.d_sub]            # (n, d_sub)
            dists = ((sub[:, None, :] - self.codebooks[j]) ** 2).sum(axis=2)  # (n, k_sub)
            codes[:, j] = dists.argmin(axis=1)
        return codes

    def search_adc(self, query: np.ndarray, codes: np.ndarray, top_k: int = 5):
        q = query.reshape(self.m, self.d_sub)
        table = ((self.codebooks - q[:, None, :]) ** 2).sum(axis=2)          # (m, k_sub)
        dists = table[np.arange(self.m), codes].sum(axis=1)                  # gather + sum: (n,)
        top = np.argpartition(dists, top_k)[:top_k]
        top = top[np.argsort(dists[top])]
        return top, dists[top]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    data = rng.standard_normal((20_000, 128)).astype(np.float32)
    pq = NumpyProductQuantizer(d=128, m=16)
    pq.fit(data[:10_000])
    codes = pq.encode(data)                                  # 20,000 x 16 bytes
    ids, dists = pq.search_adc(data[123], codes, top_k=5)
    print(ids, dists.round(2))                               # id 123 should be first
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `MiniBatchKMeans(n_init="auto")` | Codebook training | Mini-batches keep training fast on large samples. |
| `sub[:, None, :] - codebooks[j]` | Broadcasting | Builds an `(n, k_sub, d_sub)` difference tensor; batch `encode` calls for very large `n` to bound memory. |
| `table[np.arange(m), codes]` | ADC gather | Fancy indexing picks `table[j, codes[i, j]]` for every vector and sub-space in one call. |
| `np.argpartition` | Top-k | $O(n)$ selection instead of a full sort. |

### 3.7 Binary Quantization (BQ): One Bit per Dimension

**Binary quantization** keeps only the sign of each dimension:

$$b_i = \begin{cases} 1 & \text{if } v_i \ge 0 \\ 0 & \text{if } v_i < 0 \end{cases}$$

A 1,536-dimension vector shrinks from 6,144 bytes to 192 bytes (32x). Distance becomes Hamming distance: XOR the two bit strings and count the ones. Each 64-bit word takes one XOR and one population-count instruction, and SIMD versions handle 512 bits at a time.

```c
#include <stdint.h>

int hamming_distance(const uint64_t *u, const uint64_t *v, int words) {
    int dist = 0;
    for (int i = 0; i < words; ++i) {
        dist += __builtin_popcountll(u[i] ^ v[i]);   /* XOR, then count set bits */
    }
    return dist;
}
```

The starter packs bits into a Python integer; `int.bit_count()` is the population count:

```python
from src.learn_vector_databases.vectordb import BinaryQuantizer

bq = BinaryQuantizer(dimensions=8)
a = bq.quantize_to_bits([0.3, -0.1, 0.8, -0.5, 0.2, 0.0, -0.9, 0.4])
b = bq.quantize_to_bits([0.2, 0.1, 0.7, -0.4, -0.3, 0.1, -0.8, 0.5])
print(bin(a), bin(b), bq.hamming_distance(a, b))       # 2 bits differ (dims 1 and 4)
print(BinaryQuantizer.calculate_ram_savings(1_000_000, 1536))
# {'fp32_mb': 5859.38, 'bq_mb': 183.11, 'compression_ratio': 32.0, 'savings_percentage': 96.9}
```

BQ works when there is enough redundancy across dimensions: it is usually acceptable at 1,024+ dimensions on models whose values are centred around zero, and poor at low dimensions. On the starter's 64-dim benchmark, Hamming-only ranking reached just **recall@10 = 0.214**. Some embedding providers train models to tolerate binary output (Cohere's embed v3 family, for example, offers binary embeddings directly), and newer schemes (RaBitQ in Milvus 2.6, Elasticsearch's BBQ, multi-bit variants in recent Qdrant releases) add a correction term or a few extra bits to cut the error. With any of them, rescoring (next section) is not optional.

In pgvector, `binary_quantize` turns a `vector` into a `bit` string and `<~>` is Hamming distance:

```sql
CREATE INDEX docs_bits ON docs USING hnsw ((binary_quantize(embedding)::bit(16)) bit_hamming_ops);
```

### 3.8 Oversampling & Rescoring

Every quantizer above makes ranking noisier. The standard fix is a **two-phase search**: rank cheaply with compressed codes, keep `k * oversampling` candidates, then rescore only that shortlist with the original vectors (from RAM, mmap or disk) and return the best `k`.

```mermaid
flowchart LR
    Q["Query q"] --> Phase1["Phase 1: search compressed codes in RAM"]
    Phase1 --> Short["Shortlist of k x oversampling ids"]
    Short --> Fetch["Fetch original float32 vectors (RAM, mmap or SSD)"]
    Fetch --> Phase2["Phase 2: exact distance on the shortlist"]
    Phase2 --> Top["Final top-k"]
```

```python
def binary_search_with_rescore(items, query, k, oversampling=4.0, metric=DistanceMetric.COSINE):
    bq = BinaryQuantizer(len(query))
    q_bits = bq.quantize_to_bits(query)
    shortlist_size = max(k, int(math.ceil(k * oversampling)))
    shortlist = heapq.nsmallest(
        shortlist_size, items,
        key=lambda it: bq.hamming_distance(q_bits, bq.quantize_to_bits(it.vector)),
    )
    rescored = ((it, calculate_distance(query, it.vector, metric)) for it in shortlist)
    return heapq.nsmallest(k, rescored, key=lambda pair: pair[1])
```

Measured with `python -m src.learn_vector_databases.sweep --quantization --points 2000 --dims 64` (2,000 clustered 64-dim vectors, 50 queries, recall@10 against exact cosine):

| Method | Bytes per vector | Recall@10 |
| --- | --- | --- |
| float32 (exact) | 256 | 1.000 |
| SQ8, no rescoring | 64 | 0.956 |
| PQ (`m=16`, `ks=32`), ADC only | 16 (10 with 5-bit packing) | 0.272 |
| PQ, rescore 4x | 16 | 0.710 |
| BQ, Hamming only | 8 | 0.214 |
| BQ, rescore 4x | 8 | 0.638 |
| BQ, rescore 8x | 8 | 0.930 |
| BQ, rescore 16x | 8 | 1.000 |

This dataset is deliberately hard for coarse codes (tight clusters, only 64 dimensions), which makes the rescoring effect easy to see. The shape of the result holds generally: **compressed codes find the neighbourhood, originals pick the winners**, and the oversampling factor is the knob that trades extra reads for recall.

Configuring it in engines:

```sql
-- pgvector: oversample 40 on bits, re-rank with exact cosine (from sql/03_quantization.sql)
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
```

```bash
# Qdrant: binary codes in RAM, originals on disk, rescoring with 3x oversampling at query time
curl -X PUT http://localhost:6333/collections/docs_bq -H 'Content-Type: application/json' \
  -d '{"vectors": {"size": 1536, "distance": "Cosine", "on_disk": true},
       "quantization_config": {"binary": {"always_ram": true}}}'

curl -X POST http://localhost:6333/collections/docs_bq/points/query -H 'Content-Type: application/json' \
  -d '{"query": [0.01, 0.02, 0.03], "limit": 10,
       "params": {"quantization": {"rescore": true, "oversampling": 3.0}}}'
```

```bash
# Qdrant: SQ8 and PQ use the same switch
curl -X PUT http://localhost:6333/collections/docs_sq -H 'Content-Type: application/json' \
  -d '{"vectors": {"size": 768, "distance": "Cosine", "on_disk": true},
       "quantization_config": {"scalar": {"type": "int8", "quantile": 0.99, "always_ram": true}}}'

curl -X PUT http://localhost:6333/collections/docs_pq -H 'Content-Type: application/json' \
  -d '{"vectors": {"size": 768, "distance": "Cosine", "on_disk": true},
       "quantization_config": {"product": {"compression": "x16", "always_ram": true}}}'
```

`on_disk: true` with `always_ram: true` is the key combination: compressed codes stay in RAM for phase 1, full vectors live in mmap'd files and are read only for the shortlist.

### 3.9 Quantization Trade-off Matrix

Typical ranges for 768-1,536-dim text embeddings; your model and data decide the real numbers, so measure them.

| Quantization Method | Memory vs float32 | Typical Recall@10 loss (before rescoring) | Training | Query speed | Best suited for |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **None (float32)** | 1x | 0 | none | baseline | Small corpora, ground truth, rescoring source. |
| **float16 / bfloat16** | 2x smaller | well under 0.1 points | none | similar or faster (less memory traffic) | Default when RAM allows; pgvector `halfvec`. |
| **SQ8 (int8)** | 4x | around 1 point | percentiles from a sample | faster with int8 SIMD | The usual first step for production RAG. |
| **PQ** | 16-64x | several points, more at high compression | k-means per sub-space | fast ADC; needs rescoring | Very large corpora, IVF-PQ, DiskANN routing. |
| **BQ (1-bit)** | 32x | large unless the model suits it | none | fastest (XOR + popcount) | High-dim models built for it, always with rescoring. |

### 3.10 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Min-max SQ8 on data with outliers | Recall far below the expected ~1 point loss | Use a quantile (`0.99`) range; inspect per-dimension min/max on a sample. |
| BQ on low-dimensional or off-centre embeddings | Recall collapses (0.214 in 3.8) | Use SQ8 instead, or BQ only with large oversampling; check the model's guidance. |
| Rescoring disabled or originals unavailable | Results "close but wrong" in order; recall stuck | Keep originals (on disk is fine) and enable `rescore` / an exact re-rank step. |
| `on_disk` originals on slow network storage | p99 latency spikes when rescoring | Put originals on local NVMe; size oversampling to the IOPS budget. |
| Querying a `halfvec` expression index without the cast | `EXPLAIN` shows a sequential scan | Repeat the exact expression (`embedding::halfvec(n)`) in `ORDER BY`. |
| Training PQ on too few or unrepresentative vectors | `need at least ks training vectors` (starter) or poor codebooks | Train on 50k-250k vectors sampled across tenants and time; retrain after model changes. |
| float16 overflow on unnormalised features | `inf` values, NaN distances | Normalise or scale before casting; use bfloat16 where supported. |
| Comparing compression ratios without overhead | Real memory saving smaller than the table says | Include graph links, payload indexes and the originals (if in RAM). |

### 3.11 Best Practices

- **Start with SQ8 plus rescoring**: it gives a 4x cut with little recall loss and almost no tuning.
- **Quantize the index, keep the originals**: an expression index or `on_disk` originals let you change schemes later without re-embedding.
- **Tune oversampling against a recall target**: treat it like `ef_search`, a runtime knob measured on real queries.
- **Measure memory on a sample, then extrapolate**: load 1% of the data and read the engine's own memory metrics.
- **Keep quantization training data representative**: a codebook trained on one tenant or one month's data degrades on the rest.
- **Retest quantization when you change embedding models**: a model that suits BQ may be replaced by one that does not.

### 3.12 Hands-on Exercise

1. Use `estimate_memory` to size 50 million 768-dim vectors with `m=16` in float32, int8 and binary. **Expected:** about 154 GB, 38 GB and 4.8 GB of raw vectors, plus 6.4 GB of layer-0 links in every case, which shows the graph becoming the larger part at 1 bit per dimension.
2. Run `python -m src.learn_vector_databases.sweep --quantization --points 2000 --dims 64` and reproduce the table in 3.8. Then edit `quantization_report` to try `oversampling` 2 and 32 for BQ and find the smallest factor that reaches 0.95.
3. In pgvector, after `sql/03_quantization.sql`, take row 7 as the query, compute its exact top-5 neighbours with `ORDER BY embedding <=> q LIMIT 5` (excluding `id = 7`), and count how many of them the bit-shortlist query returns for shortlist sizes 5, 40 and 200. **Expected:** the overlap grows with the shortlist size. With only 16 dimensions the bit codes are coarse, so a small shortlist misses most true neighbours, which is the low-dimension BQ failure from 3.7 seen in SQL.

Solutions: [`src/learn_vector_databases/geometry.py`](src/learn_vector_databases/geometry.py) (`estimate_memory`), [`src/learn_vector_databases/sweep.py`](src/learn_vector_databases/sweep.py) (`quantization_report`), [`tests/test_geometry.py`](tests/test_geometry.py), [`sql/03_quantization.sql`](sql/03_quantization.sql).

[Back to top ⤴️](#-table-of-contents)

---

## 4. Stage 4: Database Landscape & Architecture

This stage compares the engines that implement Stages 1-3: purpose-built vector databases and the vector features of general-purpose databases. It assumes you know HNSW and quantization. Afterwards you can explain how each engine stores data and pick one for a given scale, team and consistency requirement.

### 4.1 Dedicated Specialized Vector DBs vs Vector-Extended Databases

The enterprise database market is divided into two distinct philosophies:

```mermaid
graph TD
    Market["Vector Search Landscape"]
    
    subgraph Dedicated["1. Purpose-Built Native Vector Databases"]
        Qdrant["Qdrant (Rust, Memory-Efficient, On-Disk Vectors)"]
        Pinecone["Pinecone (Managed Serverless, Proprietary Multi-Tenant)"]
        Milvus["Milvus (Distributed C++, Cloud-Native Microservices)"]
        Weaviate["Weaviate (Go, Schema-First, GraphQL & REST)"]
        Chroma["Chroma (embedded or client-server, prototyping and edge)"]
    end

    subgraph Extended["2. Vector-Extended Traditional Databases"]
        PG["PostgreSQL + pgvector (ACID, Relational Joins, Mature SQL)"]
        Redis["Redis Query Engine (in-memory, low latency)"]
        ES["Elasticsearch / OpenSearch (Lucene HNSW + Full-Text Search)"]
        ClickHouse["ClickHouse (Analytical OLAP + Vector Distance Functions)"]
    end

    Market --> Dedicated
    Market --> Extended
```

#### Decision Matrix: When to Pick Which Category

| Architectural Requirement | Optimal Architectural Choice | Rationale |
| :--- | :--- | :--- |
| **Existing PostgreSQL Stack & <1M Vectors** | **PostgreSQL (`pgvector`)** | Zero new infrastructure to operate; ACID transactions; direct relational joins between vectors and user tables. |
| **Scale > 50M Vectors & High Write Throughput** | **Qdrant / Milvus** | Specialized SIMD vectorization; decoupled storage/compute; on-disk vector compression. |
| **Zero-Ops Serverless Cloud Deployment** | **Pinecone Serverless** | Managed consumption-based pricing; auto-scaling; zero manual cluster maintenance. |
| **Ultra-Low Latency Cache (<1ms SLA)** | **Redis (Query Engine vector fields)** | In-memory RAM storage; ideal for real-time fraud detection and recommendation session personalization. |
| **Rich Full-Text Hybrid Search & Log Analysis** | **Elasticsearch / OpenSearch** | Combines mature BM25 Lucene inverted index with HNSW vector fields. |

### 4.2 Architectural Breakdown: Qdrant, Pinecone, Milvus, Weaviate, ChromaDB

#### 1. Qdrant (Rust, Production Enterprise Standard)
- **Engine Architecture**: Written in pure Rust for thread-safe concurrency and zero garbage collection pauses.
- **Payload-First Design**: Metadata (payloads) are stored alongside vectors with dedicated B-Tree, Geo, and Keyword indexes.
- **On-Disk MMAP Storage**: Can store vectors on NVMe SSD using memory-mapped files (`mmap`), loading vectors into RAM on-demand while keeping only HNSW graph edges in memory. Reduces RAM costs by up to **80%**!
- **Protocols**: Native high-speed gRPC and REST APIs.

#### 2. Pinecone (Proprietary Managed Serverless)
- **Engine Architecture**: Cloud-native managed SaaS. Separates reads and writes through blob storage (AWS S3) and local SSD caching nodes.
- **Serverless Tier**: Pay-per-query pricing model with automatic partitioning and index management.
- **Limitation**: Closed source and available only as a managed service, so data residency, private networking and exit costs need checking against the current deployment options.

#### 3. Milvus (Distributed Cloud-Native C++)
- **Engine Architecture**: Microservices: a proxy, coordinators and worker nodes (query, data and index roles) with etcd for metadata, a log service for the write-ahead log (Pulsar or Kafka historically; Milvus 2.6 adds its own Woodpecker WAL and a streaming node), and MinIO/S3 for segment storage. The exact roles change between releases.
- **Scale**: Designed for massive clusters handling **1 billion to 100 billion vectors**.
- **Operational Complexity**: High deployment footprint; requires Kubernetes and deep cloud infrastructure maintenance.

#### 4. Weaviate (Go, GraphQL & Hybrid)
- **Engine Architecture**: Written in Go. Schema-centric, with optional vectorizer modules that call OpenAI, Hugging Face, Cohere and other model providers at import and query time.
- **Interface**: GraphQL and REST, plus gRPC used by the v4 clients. Vector, BM25 keyword and hybrid search are first-class query types.

#### 5. Chroma (Local Prototyping & Edge)
- **Engine Architecture**: Runs embedded in a Python or JavaScript process or as a server. Early versions used DuckDB; current releases have a Rust core, persist metadata in SQLite and keep HNSW index files alongside.
- **Best Used For**: Local developer development, unit testing in CI, and embedded desktop applications.

### 4.3 Relational & Document Extensions: PostgreSQL `pgvector`, Redis, OpenSearch

#### 1. PostgreSQL with `pgvector`
`pgvector` turns standard PostgreSQL into a full-featured vector database:
- **Indexing Options**:
  - `hnsw`: multi-layer graph index (pgvector 0.5.0+, on any supported PostgreSQL version).
  - `ivfflat`: faster builds and lower memory, but lists are trained once, so recall drifts on changing tables.
- **Distance Operators**:
  - `<->`: Euclidean distance ($L_2$).
  - `<#>`: Negative dot product (Inner Product).
  - `<=>`: Cosine distance.
  - `<+>`: L1 distance; `<~>` Hamming and `<%>` Jaccard on `bit` (0.7.0+).
- **Superpower**: Perform complex SQL relational joins and security filters directly in the same query:

```sql
SELECT p.title, p.price, 1 - (v.embedding <=> $1) AS similarity
FROM product_vectors v
JOIN products p ON v.product_id = p.id
JOIN merchant_stores m ON p.store_id = m.id
WHERE m.is_active = true
  AND p.price <= 100.00
ORDER BY v.embedding <=> $1   -- order by the operator itself so an HNSW index can be used
LIMIT 10;
```

#### 2. Redis (Query Engine vector fields)
- Vectors stored inside Redis hashes or JSON documents.
- HNSW and FLAT indexes defined with `FT.CREATE` (the Query Engine, formerly RediSearch); Redis 8 also adds a native vector set data type.
- Sub-millisecond latency for real-time recommendation feeds.

### 4.4 Storage Engine Layouts: In-Memory vs MMAP Disk-Backed vs Quantized RAM plus SSD

How vector databases store vectors dictates cost and latency:

```mermaid
graph TD
    StorageModel["Vector Storage Topologies"]
    
    subgraph PureRAM["1. Pure In-Memory (Redis, Milvus Default)"]
        M1["Vectors & HNSW Graph in RAM"]
        M2["Ultra-Low Latency (<2ms)"]
        M3["Extreme Infrastructure Cost ($$$$)"]
    end

    subgraph MMAP["2. Memory-Mapped Files (Qdrant, Annoy)"]
        O1["HNSW Graph Edges in RAM"]
        O2["Uncompressed Vectors on NVMe SSD via mmap()"]
        O3["OS Page Cache manages hot vector memory"]
        O4["Balanced Latency (5-10ms) & 75% Cost Reduction"]
    end

    subgraph QuantizedDisk["3. Quantized In-Memory + Disk Re-Score"]
        Q1["Compressed PQ/SQ8 Vectors in RAM for ANN Search"]
        Q2["Exact FP32 Vectors fetched from NVMe for Top-100 Re-Scoring"]
        Q3["Handles Billions of Vectors on Modest Hardware"]
    end

    StorageModel --> PureRAM
    StorageModel --> MMAP
    StorageModel --> QuantizedDisk
```

### 4.5 Deep Dive into Pinecone Serverless Architecture

Pinecone's **Serverless Architecture** decouples compute from storage to achieve multi-tenant cost efficiency:

```mermaid
sequenceDiagram
    autonumber
    actor Client as API Client
    participant Router as Global Edge Router
    participant Worker as Ephemeral Read Worker (Stateless)
    participant NVMe as Local NVMe Cache
    participant S3 as Object Storage (AWS S3)

    Client->>Router: Query Vector Q + Namespace
    Router->>Worker: Route request to active worker
    Worker->>NVMe: Check if index partitions reside in local NVMe cache
    alt Cache Miss
        Worker->>S3: Stream compressed vector chunks from S3
        S3-->>Worker: Streamed bytes
        Worker->>NVMe: Warm local SSD cache
    end
    Worker->>Worker: Compute ANN search over cached partition
    Worker-->>Client: Return Top-K Neighbors (<25ms)
```

- **Separation of Storage & Compute**: Indexes are stored durably in cloud object storage (S3/GCS), cutting idle storage costs by over **90%** compared to provisioning dedicated EC2 instances with persistent RAM.
- **Dynamic Worker Rehydration**: Query workers pull index slices onto fast local NVMe drives on-demand.
- **Trade-off**: Cold starts on infrequently queried namespaces incur a **50ms–200ms** latency spike on initial access while data warms from S3.

### 4.6 Exhaustive Head-to-Head Engine Comparison

| Feature / Metric | PostgreSQL (`pgvector`) | Qdrant | Pinecone Serverless | Milvus | Weaviate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Language** | C | **Rust** | Proprietary | C++ / Go | Go |
| **Open Source?** | Yes (PostgreSQL License)| **Yes (Apache 2.0)** | No (Proprietary SaaS) | Yes (Apache 2.0) | Yes (BSD-3) |
| **Max Practical Scale** | 10M–50M vectors | **100M–500M+ per node** | Billions (Managed) | Billions (Distributed) | 100M+ |
| **Vector Storage** | Table pages on disk | **NVMe MMAP / RAM** | S3 + Local NVMe | MinIO / S3 Chunks | RAM / Virtual Mem |
| **HNSW Implementation**| Multi-layer HNSW (plus IVFFlat) | **Multi-layer HNSW** | Proprietary Graph | Knowhere / Faiss | Custom HNSW |
| **Payload Filtering** | Full SQL (`WHERE`) | **Single-Stage Filter**| Metadata Pre-filter | Boolean Expression | Inverted Index |
| **ACID Guarantees** | **Full Relational ACID**| Eventual / WAL | Eventual Consistency | Eventual / Log-based | Eventual Consistency|
| **Quantization** | `halfvec` (FP16), `bit` + `binary_quantize` | **INT8 SQ, PQ, BQ** | Automatic Managed | SQ8, PQ, BQ | SQ8, PQ |
| **Deployment Footprint**| Standard Postgres | **Single lightweight binary** | Zero-Ops API | Multi-pod Kubernetes | Container cluster |

[Back to top ⤴️](#-table-of-contents)

---

## 5. Stage 5: Filtering, Multi-Tenancy & Hybrid Search

Real queries carry business constraints: a tenant, a permission, a date range, an exact keyword. This stage shows why naive filtering breaks ANN recall, how engines filter inside the graph, how to isolate tenants, and how to fuse dense and sparse results.

### 5.1 The Filtering Dilemma: Post-Filtering vs Pre-Filtering Recall Collapse

In production applications, vector queries almost never search the entire database in isolation. They are constrained by **business metadata**:
- *"Find similar documents created by User #42 in the year 2026."*
- *"Find matching products in the 'Electronics' category with price under $200."*

Combining metadata filters with vector search presents a major algorithmic dilemma:

```mermaid
flowchart TD
    subgraph PostFilter["1. Post-Filtering (Filter After Search) - FAILS ON HIGH SELECTIVITY"]
        P1["ANN Vector Search retrieves Global Top 10 Nearest Vectors"]
        P1 --> P2["Apply Metadata Filter: WHERE category = 'Electronics'"]
        P2 --> P3["Result: 9 out of 10 rejected! Only 1 or 0 results returned! (Recall Collapse)"]
    end

    subgraph PreFilter["2. Naive Pre-Filtering (Filter Before Search) - SLOW"]
        R1["Evaluate Metadata Index: Collect 50,000 matching IDs"]
        R1 --> R2["Brute-force exact kNN scan on those 50,000 vectors"]
        R2 --> R3["Result: Slower Query Latency (Cannot leverage HNSW graph)"]
    end
```

1. **Post-Filtering**: Runs standard HNSW search first to fetch the Top-$K$ neighbors, then discards candidates that do not match the filter.
   - **The Collapse**: If only 0.5% of documents match the filter condition, the top-10 nearest neighbors from HNSW will likely contain **zero** matching items, returning an empty result set!
2. **Naive Pre-Filtering**: Queries the metadata index first to find all matching document IDs, then performs a brute-force exact scan on those IDs.
   - **The Bottleneck**: Bypasses the HNSW graph, causing high query latency when the matching candidate set is large (e.g. 100,000 items).

### 5.2 Single-Stage Payload-Filtered HNSW Graph Traversal

Modern vector engines (pioneered by **Qdrant**) solve the filtering dilemma with **Single-Stage Filtered Graph Traversal**:

```mermaid
flowchart TD
    Query["Query Q with Filter: [tenant_id = 'acme' AND price < 500]"] --> Entry["Enter HNSW Top Layer at Node A"]
    
    Entry --> Step1{"Evaluate Neighbor Node B"}
    Step1 --> Check{"Does Node B pass metadata filter?"}
    
    Check -- Yes --> Traverse["Add Node B to Candidate Queue & Move Forward"]
    Check -- No --> Passthrough["DO NOT add Node B to results, BUT USE its graph edges to bridge to Node C!"]
    
    Passthrough --> Step2["Reach Node C (Passes filter!)"]
    Traverse & Step2 --> FinalResults["Top-K Filtered Results with 100% Precision and Fast Graph Speed!"]
```

#### How Single-Stage Filtered HNSW Works:
1. The search algorithm navigates the HNSW graph as normal.
2. At each node evaluation, the engine checks the payload condition using a secondary payload index (e.g. in-memory boolean bitmap or roaring bitmap).
3. **If a node fails the filter**, it is **not** added to the top-$K$ candidate result set, **but the search algorithm is allowed to hop through it** as a navigational bridge to reach valid nodes further in the graph!
4. Graph connectivity is preserved, completely preventing both recall collapse and brute-force degradations.

### 5.3 Multi-Tenancy Isolation Patterns: Namespaces vs Collections vs Partition Keys

When building multi-tenant B2B SaaS platforms hosting thousands of enterprise customers, isolating tenant data is critical:

| Pattern | Architectural Mechanism | Pros | Cons / Scaling Limits |
| :--- | :--- | :--- | :--- |
| **Collection-Per-Tenant** | Each tenant gets an independent HNSW index / collection. | 100% hard physical isolation. Trivial tenant deletion. | **Horrible scaling**. 10,000 tenants creates 10,000 distinct HNSW graphs in RAM, crashing cluster memory. Fails when $T > 100$. |
| **Namespace Isolation** | Partitioned logical namespaces within a single collection (e.g. Pinecone). | Clean logical separation; easier management than collections. | Still allocates metadata overhead per namespace. |
| **Single Shared Collection with Partition Key Index (Recommended)** | All tenants share one collection. Every vector includes `tenant_id` in its payload. | **Maximum resource efficiency**. Supports millions of tenants on modest hardware. | Requires mandatory payload filtering on every query to prevent data leaks. |

#### Production Multi-Tenant Query in Qdrant (Python client)

```python
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

client = QdrantClient(host="localhost", port=6333)

# Search strictly within Tenant Acme Corp's private data boundary
search_results = client.query_points(
    collection_name="enterprise_knowledge",
    query=[0.012, -0.045, 0.219, 0.812],
    query_filter=Filter(
        must=[
            # Hard Multi-Tenant Isolation
            FieldCondition(
                key="tenant_id",
                match=MatchValue(value="tenant_acme_corp")
            ),
            # Business Permission Filter
            FieldCondition(
                key="is_confidential",
                match=MatchValue(value=False)
            )
        ]
    ),
    limit=5
).points
```

### 5.4 Hybrid Search: Fusing Vector Proximity with Inverted Text Indexes

Modern vector databases (Qdrant, Milvus, Weaviate) embed native inverted indexes directly into the vector engine, allowing unified **Hybrid Search** with a single API call:

```python
# Unified Hybrid Search with Reciprocal Rank Fusion in Qdrant v1.10+
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector

results = client.query_points(
    collection_name="all_documents",
    prefetch=[
        # Sub-query 1: Dense Vector Search
        Prefetch(
            query=[0.012, -0.045, 0.111, 0.999],
            using="dense_vector",
            limit=25
        ),
        # Sub-query 2: Sparse SPLADE / BM25 Lexical Search
        Prefetch(
            # token ids and weights from your sparse encoder (SPLADE, BM25) for "CVE-2024-38077 buffer overflow"
            query=SparseVector(indices=[1012, 4471, 20977], values=[2.1, 0.7, 1.3]),
            using="sparse_lexical",
            limit=25
        )
    ],
    # Fuse candidate lists using Reciprocal Rank Fusion in real-time
    query=FusionQuery(fusion=Fusion.RRF),
    limit=10
)
```

### 5.5 Dynamic Tenant Rebalancing & Mitigating "Noisy Neighbors"

In multi-tenant SaaS systems, vector sizes and query volumes vary wildly:
- 95% of tenants have $<10,000$ vectors and query 5 times/day.
- 5% of enterprise "whale" tenants have $50,000,000$ vectors and query 200 times/second.

#### The Noisy Neighbor Problem
If a whale tenant triggers massive background batch insertions, HNSW graph construction consumes 100% of CPU cores on the shared node, causing query latencies for all smaller tenants on that node to spike from $5\text{ms}$ to $500\text{ms}$!

#### Architectural Cures:
1. **Tiered Sharding Strategy**: Small tenants share a dense multi-tenant pool. Whale tenants are automatically detected and partitioned onto dedicated physical worker nodes.
2. **Per-Tenant Rate Limiting & CPU Cgroups**: Linux cgroups and application token-bucket rate limiters throttle indexing threads per tenant.
3. **Partition Key Routing**: Directs queries for a specific tenant directly to the specific shard hosting that tenant, avoiding global cluster scatter-gather operations.

### 5.6 Filter Optimization with Roaring Bitmaps

To evaluate metadata conditions at microsecond speeds during HNSW graph hops, vector engines do not run SQL parsers; they use **Roaring Bitmaps**:

```mermaid
graph LR
    Bitset["Roaring Bitmap: In-Memory Compressed Bit Array"]
    
    subgraph Operations["Microsecond Set Operations"]
        A["Bitmap A (tenant = 'acme')"]
        B["Bitmap B (created_year = 2026)"]
        
        A & B --> AND["AND Operation (Bitwise &)"]
        AND --> Res["Result Bitmap: IDs matching both conditions!"]
    end
```

- **Compression**: Roaring Bitmaps automatically adapt between dense bitsets, arrays of 16-bit integers, and run-length encoded (RLE) runs.
- **Speed**: Evaluating whether vector ID #492,014 belongs to Tenant Acme requires a single bitwise shift and mask operation, executing in $<2\text{ nanoseconds}$!

### 5.7 Enterprise Multi-Tenancy in Milvus & Weaviate

#### A. Milvus Partition Keys
Milvus (2.2.9 and later) provides native `partition_key` support. When a field is designated as the partition key, Milvus automatically computes a hash and routes vectors directly to dedicated physical partitions:

```python
from pymilvus import DataType, MilvusClient

client = MilvusClient("http://localhost:19530")

# Schema with tenant_id as the partition key
schema = MilvusClient.create_schema(auto_id=True)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("tenant_id", DataType.VARCHAR, max_length=64, is_partition_key=True)
schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=1536)

index_params = client.prepare_index_params()
index_params.add_index(field_name="embedding", index_type="HNSW", metric_type="COSINE",
                       params={"M": 16, "efConstruction": 128})
client.create_collection("tenant_documents", schema=schema, index_params=index_params)

# The partition-key filter routes the search to the partitions that hold tenant_acme
res = client.search(
    "tenant_documents",
    data=[[0.05] * 1536],
    anns_field="embedding",
    filter='tenant_id == "tenant_acme"',
    limit=5,
    search_params={"params": {"ef": 64}},
)
```

#### B. Weaviate Tenant Activity States (Active, Inactive, Offloaded)
Weaviate allows collections to declare `multi_tenancy_config(enabled=True)`. Each tenant's index can dynamically transition between:
- **`ACTIVE`** (formerly `HOT`): loaded and queryable.
- **`INACTIVE`** (formerly `COLD`): kept on local disk, not loaded, uses no query memory.
- **`OFFLOADED`**: moved to cloud object storage through the offload module, freeing local disk for dormant accounts.

```python
import weaviate
import weaviate.classes.config as wvc
from weaviate.classes.tenants import Tenant, TenantActivityStatus

client = weaviate.connect_to_local()

# Enable native multi-tenancy on collection
client.collections.create(
    name="SaaSKnowledge",
    multi_tenancy_config=wvc.Configure.multi_tenancy(enabled=True),
    properties=[wvc.Property(name="content", data_type=wvc.DataType.TEXT)]
)

# Manage tenant lifecycle dynamically
col = client.collections.get("SaaSKnowledge")
col.tenants.create([
    Tenant(name="active_client_1", activity_status=TenantActivityStatus.ACTIVE),
    Tenant(name="dormant_client_9", activity_status=TenantActivityStatus.INACTIVE)
])
client.close()
```

### 5.8 Custom Hybrid Ranker: Reciprocal Rank Fusion (RRF) & Cross-Encoder

In high-accuracy enterprise RAG systems, fusing dense semantic candidates with sparse lexical candidates using **Reciprocal Rank Fusion (RRF)**, followed by a **Cross-Encoder Reranker**, achieves peak Recall@5:

```python
from typing import List, Dict, Any

def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]], 
    sparse_results: List[Dict[str, Any]], 
    k: int = 60
) -> List[Dict[str, Any]]:
    '''
    Fuses two ranked lists using Reciprocal Rank Fusion:
    RRF_score(d) = sum(1 / (k + rank_i(d)))
    '''
    scores: Dict[str, float] = {}
    doc_lookup: Dict[str, Dict[str, Any]] = {}

    for rank, doc in enumerate(dense_results):
        doc_id = doc["id"]
        doc_lookup[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank + 1))

    for rank, doc in enumerate(sparse_results):
        doc_id = doc["id"]
        doc_lookup[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank + 1))

    # Sort documents by accumulated RRF score descending
    sorted_doc_ids = sorted(scores.keys(), key=lambda did: scores[did], reverse=True)
    fused_results = []
    for doc_id in sorted_doc_ids:
        doc = doc_lookup[doc_id].copy()
        doc["rrf_score"] = scores[doc_id]
        fused_results.append(doc)
    return fused_results
```

[Back to top ⤴️](#-table-of-contents)

---

## 6. Stage 6: Distributed Scaling & Production Operations

One machine eventually runs out of RAM, CPU or write throughput. This stage covers how vector databases shard and replicate, how their write path stays fast, and the operational routines (snapshots, alias swaps, ingestion pipelines, kernel tuning) that keep them healthy.

### 6.1 Distributed Topologies: Coordinators, Shard Replicas & Raft Consensus

When scaling past hundreds of millions of vectors, a single machine's RAM and CPU core capacity is exhausted. Distributed vector databases (such as **Qdrant Distributed**, **Milvus Distributed**, and **Pinecone**) adopt clustered architectures:

```mermaid
graph TD
    Client["Client Traffic (gRPC / REST)"] --> LoadBalancer["Layer 4/7 Load Balancer"]
    
    subgraph Cluster["Distributed Vector Cluster"]
        LoadBalancer --> Coord1["Coordinator Node 1"]
        LoadBalancer --> Coord2["Coordinator Node 2"]

        Raft["Raft Consensus Engine (Cluster State, Schema, Shard Map)"]
        Coord1 <===> Raft
        Coord2 <===> Raft

        subgraph Shard1["Shard 1 (Vectors 0 - 33M)"]
            S1_Primary["Primary Replica (Worker A)"] <--> S1_Replica["Sync Replica (Worker B)"]
        end

        subgraph Shard2["Shard 2 (Vectors 33M - 66M)"]
            S2_Primary["Primary Replica (Worker C)"] <--> S2_Replica["Sync Replica (Worker D)"]
        end

        subgraph Shard3["Shard 3 (Vectors 66M - 100M)"]
            S3_Primary["Primary Replica (Worker E)"] <--> S3_Replica["Sync Replica (Worker F)"]
        end

        Coord1 --> Shard1
        Coord1 --> Shard2
        Coord1 --> Shard3
    end
```

#### How Clustered Vector Search Works:
1. **Scatter-Gather Execution**: The client sends a query to any Coordinator Node.
2. The Coordinator hashes the filter / partition key to determine target shards. If unpartitioned, it **scatters** the query vector in parallel to all active shard primaries.
3. Each shard independently traverses its local HNSW index to retrieve its local Top-$K$ candidates.
4. Shards return their candidate lists to the Coordinator, which **gathers**, deduplicates, sorts by distance, and returns the global Top-$K$ result set to the client.

### 6.2 High-Throughput Write Pipelines: WAL, Segment Immutability & Compaction

Inserting vectors into an active HNSW graph requires updating hundreds of graph pointers, causing lock contention and high latency.

Modern vector engines adopt **LSM-Tree-inspired Segmented Storage**:

```mermaid
flowchart TD
    Insert["Batch Insert: 10,000 Vectors"] --> WAL["1. Append to Write-Ahead Log (WAL) on NVMe (Guarantees Durability)"]
    WAL --> MemSegment["2. Write to In-Memory Volatile Buffer Segment (Flat Index, Searchable)"]

    MemSegment --> Condition{"Is MemSegment Full? (e.g. >100,000 vectors)"}
    Condition -- Yes --> Freeze["3. Freeze Segment: Mark as Read-Only Immutable"]
    
    Freeze --> BuildWorker["4. Background Index Worker: Builds HNSW Graph / Quantization"]
    BuildWorker --> DiskSegment["5. Flush Immutable Segment to NVMe Disk (MMAP)"]
    
    DiskSegment --> Compaction{"Background Compactor: Merge multiple small segments into 1 large segment"}
```

- **Zero Write Blocking**: Real-time inserts append to the in-memory buffer segment in microseconds without blocking active queries on immutable segments.
- **Background Graph Building**: Heavy HNSW graph edge updates run asynchronously on background worker threads.
- **Segment Compaction**: As vectors are deleted or updated, background garbage collectors vacuum obsolete points and merge fragmented segments into compact, optimized HNSW graphs.

### 6.3 Hardware Acceleration: SIMD, AVX-512, and ARM Neon Vectorization

Computing dot products and Euclidean distances across thousands of 1536-dimensional vectors is the primary CPU bottleneck of vector databases.

Modern vector engines use **SIMD (Single Instruction, Multiple Data)** hardware vector registers:

```mermaid
graph TD
    subgraph Scalar["Scalar CPU: 1 Operation Per Clock Cycle"]
        S1["Multiply a[0] * b[0]"] --> S2["Multiply a[1] * b[1]"] --> S3["Multiply a[2] * b[2]"]
    end

    subgraph SIMD["AVX-512 SIMD: 16 Operations in a SINGLE Clock Cycle!"]
        V512["512-bit Vector Register (16 Float32 Numbers Loaded Simultaneously)"]
        V512 --> FMA["_mm512_fmadd_ps: 16 Fused Multiply-Adds Executed in Parallel!"]
    end
```

#### Hardware Instruction Sets Supported:
- **x86_64 Intel/AMD**: AVX-2 (256-bit: 8 floats/cycle), AVX-512 (512-bit: 16 floats/cycle), and AVX-512 VNNI (INT8 quantization acceleration).
- **Apple Silicon / AWS Graviton (ARM64)**: ARM Neon (128-bit: 4 floats/cycle) and SVE (Scalable Vector Extensions).

Hand-vectorised distance kernels typically run several times faster than scalar code; the exact gain depends on dimension, data type and whether the data is already in cache.

### 6.4 Snapshot Backups, Recovery & Zero-Downtime Index Rebuilding

#### 1. Consistent Point-in-Time Snapshots
Vector databases create snapshots without pausing search queries by freezing active segment files and leveraging filesystem copy-on-write (COW) hard links:

```bash
# Create consistent cluster snapshot via Qdrant REST API
curl -X POST "http://localhost:6333/collections/enterprise_docs/snapshots"
```

#### 2. Zero-Downtime Index Rebuilding (Blue-Green Collections)
When upgrading an embedding model ($D=768 \rightarrow D=1536$) or altering HNSW hyperparameters ($M=16 \rightarrow M=32$):
1. Create a shadow collection: `enterprise_docs_v2`.
2. Ingest and build the new HNSW index in the background without affecting production queries.
3. Atomic Collection Alias Swap: Switch client traffic instantly with zero downtime:
   ```bash
   curl -X POST "http://localhost:6333/collections/aliases" \
     -H "Content-Type: application/json" \
     -d '{
       "actions": [
         { "change_alias": { "alias_name": "production_docs", "collection_name": "enterprise_docs_v2" } }
       ]
     }'
   ```

### 6.5 High-Throughput Stream Ingestion with Apache Kafka

Inserting vectors point-by-point over individual HTTP REST calls degrades ingestion throughput. An enterprise streaming pipeline buffers and micro-batches vectors:

```mermaid
flowchart LR
    IngestWorkers["Embedding Workers (Document Parsing & GPU Embeddings)"] --> KafkaTopic["Apache Kafka / AWS Kinesis (Buffered Vector Stream)"]
    KafkaTopic --> Consumer["Vector Ingestion Microservice"]
    Consumer --> MicroBatch["Micro-Batch: 2,000 Points"]
    MicroBatch --> VDB["Bulk Batch Upsert into Vector DB (gRPC)"]
```

- **Backpressure Protection**: If the vector database is performing segment compaction, Kafka absorbs ingestion spikes without dropping data or overwhelming database workers.
- **Batch Size Optimization**: Micro-batches of $1,000$ to $5,000$ vectors maximize disk IOPS and network throughput.

### 6.6 Linux OS Page Cache Tuning for On-Disk Vector Storage

When running on-disk vector databases using `mmap()` (like Qdrant or Milvus), Linux kernel virtual memory settings directly impact query latency:

```bash
# Production Linux sysctl tuning for Vector Databases (/etc/sysctl.conf)

# 1. Reduce aggressive swapping; keep vector memory in RAM
vm.swappiness = 1

# 2. Control dirty memory writeback to prevent NVMe I/O lockups during background writes
vm.dirty_background_ratio = 5
vm.dirty_ratio = 10

# 3. Increase maximum memory-mapped file count for large segment indexes
vm.max_map_count = 1048576

# 4. Retain dentries and inodes in page cache for fast segment lookup
vm.vfs_cache_pressure = 50
```

[Back to top ⤴️](#-table-of-contents)

---

## M1. Masterclass: Benchmarking Vector Search

Every tuning decision in this guide ends with "measure it". This masterclass is how: what to measure, how to build ground truth, and how to read a recall/throughput curve without fooling yourself.

### M1.1 The ANN-Benchmarks Methodology: Recall@K vs QPS vs Build Cost

In production vector search evaluations, marketing claims like *"10x faster"* are meaningless without standardized benchmarking metrics. The common reference is the **ANN-Benchmarks** methodology (Aumüller, Bernhardsson and Faithfull), which reports four quantities together:

```mermaid
graph LR
    subgraph Metrics["The 4 Dimensional Vector Benchmark Framework"]
        M1["1. Recall@K: % of true ground-truth nearest neighbors found"]
        M2["2. Queries Per Second (QPS): System query throughput under load"]
        M3["3. Index Build Time & Ingestion Rate: Vectors indexed per second"]
        M4["4. Memory Saturation: RAM & Disk footprint in bytes per vector"]
    end
```

#### How to Measure True Recall@K:
1. **Compute Ground Truth**: Run an exact brute-force linear scan (Flat index) to find the absolute true $K$ nearest neighbors for 10,000 test queries: $G_q$.
2. **Execute ANN Query**: Run the identical 10,000 queries against the approximate index (HNSW / IVF) to retrieve candidate set: $A_q$.
3. **Compute Set Intersection**:
   $$\text{Recall@K} = \frac{1}{|Q|} \sum_{q \in Q} \frac{|A_q \cap G_q|}{K}$$

Many production retrieval systems set a target such as recall@10 of 0.95-0.98 at a fixed p99 latency, then find the cheapest configuration that meets it. Report recall and latency together: either number alone is meaningless, because any index can be made perfect (scan everything) or fast (return anything).

### M1.2 Worked Example: A Recall/Latency Sweep

[`src/learn_vector_databases/sweep.py`](src/learn_vector_databases/sweep.py) implements the method end to end on the starter indexes: generate clustered data, compute exact ground truth, build HNSW and IVF, then sweep the query-time knob and record mean recall@10 and latency per setting.

```bash
python -m src.learn_vector_databases.sweep --points 1000 --dims 32
python -m src.learn_vector_databases.sweep --quantization --points 2000 --dims 64
```

```python
from src.learn_vector_databases.sweep import run_sweep

res = run_sweep(points=1000, dims=32, ef_values=(10, 40, 160), nprobe_values=(1, 4, 16))
for ef, recall, ms in res["hnsw"]:
    print(f"ef_search={ef:<4} recall@10={recall:.3f} {ms:.2f} ms")
```

Each `(setting, recall, latency)` triple is one point on the Pareto curve. The configuration to ship is the cheapest point at or above your recall target.

### M1.3 Production Checklist

- Ground truth comes from exact search over the same data and metric, on queries sampled from real traffic (not from the indexed vectors themselves).
- Report recall@k, p50/p99 latency, QPS at a fixed concurrency, build time and memory together.
- Warm caches before measuring, and measure again cold if restarts matter to you.
- Benchmark with filters and tenant distributions that match production; unfiltered numbers flatter every engine.
- Re-run the benchmark when the embedding model, the data volume or the engine version changes.

[Back to top ⤴️](#-table-of-contents)

---

## M2. Masterclass: Production Blueprint, a Multi-Tenant Qdrant Service

This blueprint combines Stages 2-5 in one service: tuned HNSW, SQ8 with originals on disk, payload indexes for tenant isolation, batched upserts and filtered queries with a per-query `hnsw_ef`.

### M2.1 The Service Class

The code uses `qdrant-client` 1.10 or newer (`pip install qdrant-client`) against a local Qdrant started as in Stage 1.3.

```python
# vector_service.py: standalone example, needs qdrant-client and a running Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    HnswConfigDiff,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    PayloadSchemaType,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Range,
    SearchParams,
)
import uuid

class EnterpriseVectorStore:
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = "enterprise_knowledge_base"

    def initialize_collection(self):
        '''Create the collection with tuned HNSW, SQ8 codes in RAM and originals on disk.'''
        if self.client.collection_exists(self.collection_name):
            print(f"Collection {self.collection_name} already exists.")
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            # Vector configuration: 1536 dims, Cosine similarity, On-Disk storage
            vectors_config=VectorParams(
                size=1536,
                distance=Distance.COSINE,
                on_disk=True # Store uncompressed vectors on NVMe to slash RAM!
            ),
            # HNSW Graph Hyperparameters
            hnsw_config=HnswConfigDiff(
                m=16,                # 16 edges per node (balanced RAM vs recall)
                ef_construct=128,    # High construction queue for optimal graph connectivity
                full_scan_threshold=10000,
                on_disk=False        # Keep HNSW graph edges in RAM for maximum search speed
            ),
            # Enable 8-bit Scalar Quantization (SQ8: 4x RAM reduction)
            quantization_config=ScalarQuantization(
                scalar=ScalarQuantizationConfig(
                    type=ScalarType.INT8,
                    quantile=0.99,   # Exclude 1% extreme outliers for better quantization scaling
                    always_ram=True  # Keep compressed quantized vectors in RAM for fast search
                )
            )
        )

        # Keyword payload index for tenant isolation
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="tenant_id",
            field_schema=PayloadSchemaType.KEYWORD
        )

        # Create payload index for numerical range filtering
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="created_timestamp",
            field_schema=PayloadSchemaType.INTEGER
        )
        print("Collection and payload indexes initialized successfully.")

    def batch_upsert_documents(self, tenant_id: str, documents: list[dict]):
        '''Batches vector insertions with structured business metadata.'''
        points = []
        for doc in documents:
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=doc["embedding"], # 1536 float list
                    payload={
                        "tenant_id": tenant_id,
                        "document_id": doc["document_id"],
                        "content": doc["content"],
                        "created_timestamp": doc["created_timestamp"],
                        "is_active": True
                    }
                )
            )

        # Execute high-throughput batch insert
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True # Wait for WAL durability
        )
        print(f"Upserted {len(points)} vectors for tenant {tenant_id}.")

    def search_tenant_documents(self, tenant_id: str, query_vector: list[float], top_k: int = 5):
        '''Single-stage payload-filtered HNSW query.'''
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=Filter(
                must=[
                    FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)),
                    FieldCondition(key="is_active", match=MatchValue(value=True))
                ]
            ),
            limit=top_k,
            search_params=SearchParams(hnsw_ef=64),  # per-query ef_search
        )
        return results.points
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `VectorParams(on_disk=True)` | Originals on disk | Full float32 vectors live in mmap'd files; only rescoring reads them. |
| `HnswConfigDiff(m=16, ef_construct=128)` | Graph settings | Stage 2.5 defaults with a higher build beam for a better graph. |
| `ScalarQuantization(..., always_ram=True)` | SQ8 codes in RAM | 4x smaller vectors for traversal (Stage 3.2). |
| `create_payload_index("tenant_id", KEYWORD)` | Filter index | Lets the filter run inside graph traversal instead of after it (Stage 5.2). |
| `upsert(..., wait=True)` | Durable write | Returns after the WAL write is applied, so a following read sees it. |
| `query_points(..., query_filter=...)` | Filtered search | `must` conditions are ANDed; tenant isolation is a mandatory filter. |

[Back to top ⤴️](#-table-of-contents)

---

## 7. Stage 7: Staff Vector Database Engineer Interview Handbook & Cheatsheet

The questions run from definitions to production scenarios. Definitions get a paragraph; design and scenario questions get the reasoning an interviewer is listening for: trade-offs, failure modes and how you would verify the fix.

### 7.1 Core Concepts (Q1-Q10)

#### Q1. What causes the Curse of Dimensionality in vector spaces, and how does it affect distance distributions?
In high dimensions ($D > 100$), the ratio of volume between an inscribed hypersphere and a bounding hypercube approaches zero: $\lim_{D \rightarrow \infty} \frac{V_{\text{sphere}}}{V_{\text{cube}}} = 0$. Furthermore, the variance of pairwise distances between points decreases relative to the mean distance: $\lim_{D \rightarrow \infty} \frac{\sigma_{\text{dist}}}{\mu_{\text{dist}}} = 0$. This distance concentration phenomenon means that all points in the dataset become approximately equidistant from the query point. Consequently, partitioning structures like k-d trees and B-trees must inspect almost every partition, degrading to $O(N)$ linear scans.

#### Q2. Why is Squared Euclidean Distance preferred over standard Euclidean Distance during vector indexing?
Euclidean distance is $\sqrt{\sum (u_i - v_i)^2}$. The square root function ($\sqrt{\cdot}$) is strictly monotonic: for all $a, b \ge 0$, $a < b \iff \sqrt{a} < \sqrt{b}$. Computing the square root on modern CPUs requires multiple clock cycles and cannot be vectorized as efficiently as fused multiply-add (FMA). Omitting the square root yields identical distance rankings while significantly reducing CPU instruction overhead.

#### Q3. Why do cosine similarity and dot product produce identical rankings on $L_2$-normalized vectors?
The Euclidean distance squared between two unit-normalized vectors ($\|\mathbf{u}\| = \|\mathbf{v}\| = 1$) expands to:
$$\|\mathbf{u} - \mathbf{v}\|^2 = \|\mathbf{u}\|^2 + \|\mathbf{v}\|^2 - 2(\mathbf{u} \cdot \mathbf{v}) = 1 + 1 - 2(\mathbf{u} \cdot \mathbf{v}) = 2 - 2(\mathbf{u} \cdot \mathbf{v})$$
Because $\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|} = \mathbf{u} \cdot \mathbf{v}$, we have:
$$d_{L_2}^2(\mathbf{u}, \mathbf{v}) = 2(1 - \cos(\theta))$$
Maximizing Cosine Similarity is algebraically identical to maximizing the Dot Product and minimizing Euclidean Distance.

#### Q4. What is Manhattan Distance ($L_1$), and when is it preferred over Euclidean Distance ($L_2$)?
Manhattan distance is the sum of absolute coordinate differences: $\sum |u_i - v_i|$. As proven by *Aggarwal et al.*, for high-dimensional applications, $L_p$ norms with lower values of $p$ (like $L_1$) preserve distance contrast significantly better than higher norms ($L_2$ or $L_\infty$) as dimensionality increases. It is also less sensitive to extreme outliers along individual feature dimensions.

#### Q5. What is Hamming distance, and how do modern CPUs accelerate it in hardware?
Hamming distance measures the number of bit positions in which two binary vectors differ. Modern x86_64 and ARM CPUs provide dedicated assembly instructions: the bitwise `XOR` instruction followed by `POPCNT` (Population Count). A 512-dimensional binary vector fits in an AVX-512 register; its Hamming distance takes a few instructions (XOR, population count, reduce).

#### Q6. How does vector magnitude affect Dot Product similarity compared to Cosine Similarity?
Dot Product ($\mathbf{u} \cdot \mathbf{v} = \|\mathbf{u}\| \|\mathbf{v}\| \cos(\theta)$) scales linearly with vector magnitude. If a document vector has an artificially large norm, its dot product with the query will be massive, even if their directional angle is wide. Cosine similarity divides by vector norms, isolating pure angular direction regardless of document length or feature scale.

#### Q7. What is the Hubness Problem in high-dimensional nearest-neighbor graphs?
In high dimensions, certain data points (called "hubs") become the nearest neighbors to an abnormally large number of other points across the dataset, regardless of semantic meaning. In graph-based indexes (like NSW), hubs create routing bottlenecks and degrade navigation diversity. HNSW mitigates this via heuristic edge selection that enforces spatial diversity.

#### Q8. What is the difference between dense and sparse vector spaces in terms of linear algebra?
Dense vectors exist in continuous low-dimensional spaces ($D \sim 10^3$) where coordinates are non-zero real numbers; operations rely on matrix multiplications (BLAS/LAPACK). Sparse vectors exist in extremely high-dimensional spaces ($D \sim 10^5$) where $>99.9\%$ of coordinates are zero; operations rely on inverted posting lists and sparse dot products (evaluating only the intersection of non-zero indices).

#### Q9. Can you store both dense and sparse vectors in the same database point in Qdrant or Milvus?
Yes. Modern engines support **Named Vectors** (multivector support), allowing a single document point to store both a 1536-dimensional dense embedding (for conceptual semantic search) and a 30,000-dimensional sparse vector (for exact BM25 keyword matching).

#### Q10. How does floating-point precision (FP32 vs FP16 vs BF16) affect vector similarity accuracy?
FP32 uses 1 sign bit, 8 exponent bits, and 23 mantissa bits. FP16 uses 1 sign, 5 exponent, and 10 mantissa bits. In vector similarity, the relative ordering of distances is remarkably resilient to slight precision degradation; switching from FP32 to FP16 reduces memory by 50% with $<0.1\%$ difference in Recall@10.

### 7.2 Internals & Performance (Q11-Q30)

#### Q11. What is the mathematical intuition behind HNSW's skip-list hierarchy?
In a standard 1D Skip-List, elements are randomly promoted to higher layers with probability $p$, creating express lanes that enable $O(\log N)$ search over linked lists. HNSW generalizes this to graphs: each node is assigned a maximum layer $l = \lfloor -\ln(\text{uniform}(0, 1)) \cdot m_L \rfloor$. The top layer contains a very sparse graph with long-range edges for coarse, rapid exploration across the entire metric space. As search descends to Layer 0, the graph becomes dense with short-range edges for fine-grained local clustering.

#### Q12. What does the parameter $M$ in HNSW control, and what is the rule for Layer 0?
$M$ defines the maximum number of bidirectional connections (edges) each node can maintain in layers $> 0$. On the ground layer (Layer 0), the maximum degree is configured as $M_0 = 2M$. Because Layer 0 holds 100% of all vectors, doubling its connectivity ensures dense local clustering and prevents graph disconnections.

#### Q13. What is the purpose of $efConstruction$ vs $efSearch$ in HNSW?
Both control the size of the dynamic priority queue of candidate neighbors during search. $efConstruction$ is used when inserting a new vector into the graph during index build; higher values build a higher-quality graph with better global connectivity. $efSearch$ is used at query time; it controls how extensively the search algorithm explores the neighborhood on Layer 0 before returning the Top-$K$ results.

#### Q14. How does HNSW's Heuristic Edge Selection prevent redundant graph clusters?
A naive algorithm connects a new node to its $M$ nearest neighbors. However, if those neighbors are all tightly clustered together, they provide redundant routing directions. HNSW's heuristic selects a neighbor only if it is closer to the base node than to any already-selected neighbor. This enforces **directional diversity**, ensuring edges fan out like spokes on a wheel in all directions.

#### Q15. In an Inverted File (IVF) index, why does increasing $nprobe$ improve recall but lower QPS?
IVF partitions vectors into `nlist` Voronoi cells. At query time, `nprobe` dictates how many of the closest centroid cells to scan. If $\text{nprobe} = 1$, only 1 cell is scanned; vectors belonging to the query that fell across a cell boundary are missed. Increasing $\text{nprobe}$ scans more cells, capturing boundary vectors and improving recall, but linearly increases the number of distance calculations, reducing throughput (QPS).

#### Q16. How do you choose the optimal `nlist` parameter for an IVF index?
Standard empirical rule: $\text{nlist} \approx 4\sqrt{N}$ to $16\sqrt{N}$, where $N$ is total vectors. For $1,000,000$ vectors, $\sqrt{N} = 1,000$, yielding an optimal `nlist` between $4,000$ and $16,000$.

#### Q17. What is the primary operational drawback of tree-based Annoy indexes compared to HNSW?
Annoy builds static, immutable binary tree forests. Once built, the index cannot accept incremental inserts or deletions. Adding a single new vector requires re-clustering and rebuilding the entire forest from scratch. In contrast, HNSW supports dynamic real-time inserts and deletions.

#### Q18. What is Graph Disconnection in HNSW and how can it occur?
If vectors are deleted from an HNSW graph without repairing neighbor edges, or if $M$ is configured too small ($M < 4$) on disconnected multi-modal data, the graph can fracture into isolated sub-graphs. A query entering the graph in one component can never reach the other component, resulting in severe recall collapse.

#### Q19. How does HNSW handle node deletions in production engines?
Deleting a node directly from an in-memory graph is expensive because all incoming edges must be redirected. Modern engines (like Qdrant) use **Tombstoning**: the node is marked as deleted in a bitmap (ignored during queries), and background compaction routines rebuild clean graph segments asynchronously.

#### Q20. What is the time complexity of an HNSW query with respect to dataset size $N$?
Search complexity in HNSW scales logarithmically: **$O(\log N)$**. Each layer traversal takes $O(1)$ greedy steps, and the number of layers scales as $O(\log N)$.

#### Q21. How does Product Quantization (PQ) decompose a high-dimensional metric space?
PQ decomposes a $D$-dimensional space into a Cartesian product of $M$ orthogonal low-dimensional subspaces: $\mathbb{R}^D = \mathbb{R}^{D^*} \times \dots \times \mathbb{R}^{D^*}$, where $D^* = D / M$. For each subspace, k-means clusters sub-vectors into $K^* = 256$ centroids. Any vector is represented by $M$ centroid indices (each fitting in 1 byte).

#### Q22. What is the difference between ADC (Asymmetric Distance Computation) and SDC (Symmetric Distance Computation) in PQ?
- **SDC**: Both the database vectors and the query vector are quantized. Distance is computed between centroid codebooks.
- **ADC**: The query vector is left uncompressed; only database vectors are quantized. The query computes exact distances to the 256 centroids per subspace once, storing them in an $M \times 256$ lookup table. ADC is far more accurate than SDC with identical search time.

#### Q23. Why does Product Quantization require an initial "training" phase?
PQ must learn the optimal centroid codebooks for each subspace via k-means clustering. This requires running training iterations across a representative sample (typically 50,000 to 250,000 vectors) to minimize quantization distortion error before encoding database vectors.

#### Q24. What is Scalar Quantization (SQ8) dynamic range clipping via quantiles?
If a dataset has extreme outliers (e.g. one dimension with a value of $+12.0$ while $99.9\%$ of values fall between $-0.5$ and $+0.5$), naive min-max scaling will compress the entire meaningful range into a tiny fraction of the 256 integer buckets. Quantile clipping sets bounds at statistical quantiles (e.g. 0.005 and 0.995 or $\mu \pm 3\sigma$), clamping outliers and preserving resolution for $99\%$ of the data.

#### Q25. How does 1-bit Binary Quantization (BQ) achieve a $32\times$ memory compression?
Standard FP32 uses 32 bits (4 bytes) per dimension. BQ compresses each dimension into a single binary bit ($0$ or $1$) based on $v_i \ge 0$. A 1536-dimensional vector requires $1536 \text{ bits} = 192\text{ bytes}$, down from $6,144\text{ bytes}$ ($6144 / 192 = 32$).

#### Q26. When does Binary Quantization (BQ) fail to preserve search recall?
BQ fails on embedding models that are not trained with isotropic representations or where angular distributions are concentrated in a narrow cone. BQ works best on models specifically trained for binary quantization (like `cohere-embed-v3`) or high-dimensional embeddings ($D \ge 1024$) where high dimensions compensate for 1-bit coordinate loss.

#### Q27. What is Residual Vector Quantization (RVQ)?
RVQ applies quantization recursively: a primary quantizer encodes the vector, and a second quantizer encodes the *quantization residual error* (the difference between the original vector and the first centroid). This provides higher fidelity than standard PQ at slightly higher codebook storage.

#### Q28. How does Quantization affect HNSW graph construction vs query search?
During graph construction, computing exact FP32 distances builds the highest-quality graph topology. In production, engines often use uncompressed FP32 vectors during index build, but compress the vectors using SQ8 or PQ in RAM for query-time distance calculations.

#### Q29. What is Over-Sampling (Re-scoring) in quantized vector search?
When querying a quantized index, the engine retrieves an expanded candidate set (e.g. Top-$4K$ candidates using fast quantized ADC or Hamming distance), then fetches the uncompressed FP32 vectors from NVMe disk for only those $4K$ candidates to compute exact distances and return the final Top-$K$ items.

#### Q30. What is the throughput advantage of computing distance using an ADC lookup table over raw float dot products?
In ADC, computing similarity requires zero multiplications or floating-point operations in the inner loop. The CPU merely executes $M$ array lookups into cache-resident memory tables and accumulates the looked-up values, which is several times cheaper per candidate than a full-dimension dot product.

### 7.3 Architecture & Design (Q31-Q50)

#### Q31. Why does post-filtering cause recall collapse when metadata selectivity is high?
If only 1 out of 1,000 vectors matches a filter condition (0.1% selectivity), an ANN index searching globally for Top-10 neighbors will almost certainly retrieve 10 non-matching vectors. Discarding non-matching items leaves the client with zero results, even though thousands of matching vectors exist in the corpus.

#### Q32. How does Qdrant's single-stage filtered HNSW traversal work?
During HNSW graph exploration, the search algorithm evaluates neighbor nodes against an in-memory payload index. If a neighbor node fails the filter, it is excluded from the candidate queue (cannot be returned in search results), but its outgoing graph edges are still traversed as a valid bridge to reach other nodes that may pass the filter.

#### Q33. How does Roaring Bitmaps accelerate metadata filtering in vector databases?
Roaring Bitmaps compress boolean arrays representing which document IDs match specific filter conditions. They provide $O(1)$ set intersection (`AND`), union (`OR`), and difference (`NOT`) using CPU bitwise instructions, allowing instantaneous metadata checks during vector graph traversal.

#### Q34. What is the multi-tenancy risk of using a "Collection-per-Tenant" model at scale?
Each collection allocates independent HNSW graphs, thread pools, file descriptors, and buffer caches. At 10,000 tenants, the cluster exhausts OS file handles, encounters severe memory fragmentation, and crashes from metadata overhead.

#### Q35. How does the "Shared Collection with Partition Key" pattern achieve scalable multi-tenancy?
All tenants reside within a single shared collection. Vectors are assigned a `tenant_id` payload field backed by a payload index. When a tenant queries, the engine uses payload-filtered HNSW traversal to restrict graph search strictly to that tenant's vectors, allowing millions of tenants on modest cluster footprints.

#### Q36. What is Reciprocal Rank Fusion (RRF) and why is it preferred over weighted score combination in hybrid search?
In hybrid search, dense vector scores (cosine similarity bounded in $[-1, 1]$) and sparse lexical scores (BM25 unbounded in $[0, \infty)$) have completely different mathematical distributions. Normalizing them requires fragile min-max scaling that drifts as data changes. RRF bypasses score calibration entirely by evaluating only ordinal rank positions.

#### Q37. How do you implement vector search with hard security boundaries (e.g. GDPR right-to-be-forgotten)?
Isolate personal data in relational stores with strict encryption. Store only anonymized embeddings and UUIDs in the vector store. When a user exercises their right-to-be-forgotten, delete their relational identity and trigger an immediate point deletion in the vector database via its primary ID index.

#### Q38. Can vector databases filter on geo-spatial coordinates?
Yes. Engines like Qdrant and Weaviate maintain dedicated Geo-payload indexes (GeoHash/R-Tree) supporting bounding box and radius queries (e.g. `geo_distance(lat, lon) < 10km`) evaluated concurrently during vector search.

#### Q39. What is pre-filtering index estimation?
Before traversing an HNSW graph, the query planner estimates the selectivity of the metadata filter. If the filter matches $<1\%$ of data, it uses filtered HNSW traversal. If the filter matches $>95\%$ of data, it uses standard HNSW with light post-filtering. If the filter matches $<100$ total points, it bypasses the graph entirely and performs a brute-force SIMD scan.

#### Q40. How does payload index memory compare to vector embedding memory?
Payload indexes (keyword hash maps, boolean bitmaps) are orders of magnitude smaller than high-dimensional vectors, typically consuming $<5\%$ of total database RAM.

#### Q41. How does a distributed vector database handle query scatter-gather?
A coordinator node receives the query and broadcasts it to all relevant shards across the cluster. Each shard independently scans its local HNSW index to retrieve its Top-$K$ items. The coordinator collects all shard responses (total $S \times K$ candidates), merges and deduplicates them, sorts them by distance, and returns the global Top-$K$ to the client.

#### Q42. What is the function of the Write-Ahead Log (WAL) in vector databases?
The WAL guarantees durability (ACID 'D'). Incoming vector insertions are appended sequentially to a disk log on NVMe before being indexed into volatile in-memory buffer segments. If a server loses power, the database replays the WAL on restart to restore all pending points without data loss.

#### Q43. How does segment compaction prevent disk fragmentation in Qdrant and Milvus?
As vectors are updated or deleted, segments become filled with dead space and tombstoned points. Background compaction merges multiple smaller immutable segments into a single consolidated segment, building a fresh, optimized HNSW graph with zero dead points and reclaiming disk space.

#### Q44. What are the trade-offs of storing vectors on NVMe SSD via `mmap()` versus storing them in RAM?
- **RAM**: Search latency is sub-millisecond ($1$–$3\text{ms}$); maximum QPS; highest infrastructure cost.
- **MMAP on NVMe SSD**: 75% cheaper RAM footprint; search latency is $5$–$12\text{ms}$; throughput bounded by NVMe IOPS. The OS automatically manages the page cache, keeping frequently queried hot vectors in memory while paging cold vectors from SSD.

#### Q45. What is the role of Raft consensus in a distributed vector database cluster?
Raft maintains cluster-wide consistency for metadata operations: collection creation, schema modifications, shard assignment maps, node membership, and replica synchronization states.

#### Q46. How do you achieve zero-downtime re-indexing when changing vector dimensionality or distance metrics?
Use the **Blue-Green Collection Alias Pattern**:
1. Create a new collection (`index_v2`) with the new parameters.
2. Ingest vectors and build the index in the background.
3. Atomically update the production collection alias from `index_v1` to `index_v2`.
4. Delete `index_v1` once traffic transitions.

#### Q47. What causes CPU throttling during heavy vector ingestion in containerized environments (Kubernetes)?
Building HNSW graphs is intensely CPU-bound (multi-threaded distance calculations). If Kubernetes CPU limits (`resources.limits.cpu`) are set without accommodating thread pools, the Linux CFS (Completely Fair Scheduler) throttles the container, causing ingestion latencies to spike exponentially. Set CPU requests equal to limits or run dedicated vector worker nodes.

#### Q48. How does SIMD AVX-512 Fused Multiply-Add (FMA) accelerate dot product calculations?
The instruction `_mm512_fmadd_ps(a, b, c)` takes three 512-bit registers containing 16 single-precision floats each, multiplies $a \times b$ and adds $c$ with a single rounding step. Cores with two FMA units can issue two of these per cycle, so 32 float32 multiply-adds per cycle at best, before memory bandwidth becomes the limit.

#### Q49. What is Index Warmup and how do you prevent cold-cache query latency spikes after a restart?
After an engine restarts, the HNSW graph edges and vectors reside on disk and are not yet cached in the OS page cache. Production deployment scripts execute a warmup suite of 1,000 synthetic vector queries against all collections before adding the node back to the load balancer pool.

#### Q50. How do you measure the Pareto frontier of a vector database configuration?
By plotting **Recall@10** on the x-axis against **Queries Per Second (QPS)** on the y-axis while varying query-time parameters ($efSearch$ or $nprobe$). The curve establishes the optimal trade-off frontier for your specific latency and accuracy SLAs.

### 7.4 Scenario & Debugging Questions (Q51-Q53)

#### Q51. Recall on your RAG system dropped from 0.96 to 0.80 after a weekend deploy, with no errors. How do you investigate?

Start by separating the retrieval change from everything else. Re-run the offline recall benchmark (exact search vs the production index on a fixed query sample). If offline recall is still 0.96, the problem is upstream: compare the embedding call before and after the deploy. The usual causes are a changed model or model version, a dropped query prefix for an asymmetric model, a new truncation of Matryoshka embeddings without re-normalisation, or a different text pre-processing step. Embed the same ten queries with the old and new code and compare the vectors directly.

If offline recall also fell, look at the index: was it rebuilt with different `m` or `ef_construction`, did a config change lower `ef_search`, or did a large delete leave many tombstones (Stage 2.6)? `EXPLAIN` in pgvector or the collection info in Qdrant will show whether the index is used and whether optimisation is still running.

Fix the root cause, then prevent a repeat: pin the embedding model and version in config, store it in each point's payload, and run the recall benchmark in CI so a drop fails the deploy instead of surfacing in user complaints.

#### Q52. A pgvector query with `WHERE tenant_id = $1 ORDER BY embedding <=> $2 LIMIT 10` sometimes returns 2 rows for small tenants. Why, and what do you do?

The HNSW index scan returns at most `hnsw.ef_search` candidates (40 by default) in distance order, and PostgreSQL applies the `tenant_id` filter afterwards. For a tenant that owns 0.1% of the rows, most of those 40 candidates belong to other tenants, so only a couple survive. This is post-filtering recall collapse (Stage 5.1) inside the planner.

Options, in order of preference: enable iterative index scans (`SET hnsw.iterative_scan = relaxed_order`, pgvector 0.8+) so the scan keeps going until `LIMIT` rows pass; for very small tenants, let the planner use a B-tree on `tenant_id` and an exact scan of that tenant's rows (often faster than the graph anyway); for a few very large tenants, use partial indexes (`WHERE tenant_id = 42`) or list partitioning by tenant so each partition has its own HNSW index. Raising `ef_search` alone helps but costs every query.

Prevent a repeat with a test that asserts `count(*) = LIMIT` for the smallest tenant in a staging dataset; `sql/02_indexes.sql` contains exactly that check.

#### Q53. Qdrant memory usage keeps growing after you enabled scalar quantization. What is happening?

Check three things. First, whether the originals are still in RAM: quantization adds int8 codes, it does not remove float32 vectors, so without `on_disk: true` on the vector config memory goes up, not down. Second, whether optimisation is in progress: while segments are rebuilt with quantization, old and new segments coexist and memory temporarily doubles for those segments. Third, the OS page cache: mmap'd originals read during rescoring show up as cached memory, which the kernel reclaims under pressure, so look at the process RSS and the cgroup's working set separately from cache.

The fix is usually `on_disk: true` for originals with `always_ram: true` for quantized codes, then waiting for the optimizer to finish. Prevent surprises by sizing with Stage 3.1's formula plus headroom for one segment rebuild, and alert on optimizer status rather than raw memory alone.

### 7.5 Staff Cheatsheet

| Need | Vector database answer | Gotcha |
| --- | --- | --- |
| Text embeddings, which metric? | Cosine, or dot product on normalised vectors | Dot product on unnormalised vectors ranks long vectors first. |
| Small collection or tiny filtered set | Exact (flat) scan | Scales linearly; set a size threshold. |
| General in-memory ANN | HNSW, `m=16`, `ef_construction=128`, sweep `ef_search` | `ef_search` must be at least `k`. |
| Bulk load into pgvector | Load first, then `CREATE INDEX`, raise `maintenance_work_mem` | Building IVFFlat on an empty table ruins recall. |
| Memory too high | SQ8 codes in RAM, originals on disk, rescoring on | Quantization without `on_disk` adds memory. |
| 3,072-dim model in pgvector | Index `embedding::halfvec(3072)` | Queries must use the same cast. |
| Filtered queries return too few rows | Filter during traversal (payload index, iterative scans) | Post-filtering collapses at high selectivity. |
| Many tenants | Shared collection plus mandatory `tenant_id` filter | A missing filter is a data leak. |
| Exact identifiers matter | Hybrid dense plus sparse with RRF | Score scales differ; fuse ranks, not scores. |
| Change model or index settings | New collection, backfill, alias swap | Never mix models in one vector field. |

#### Vector Database Core Architecture Comparison

| Feature / Metric | PostgreSQL (`pgvector`) | Qdrant | Pinecone (Serverless) | Milvus | Weaviate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Language** | C (PostgreSQL Extension) | **Rust** | Proprietary Cloud | C++ / Go | Go |
| **Deployment Model** | Self-hosted / Managed RDS | Self-hosted / Cloud | Managed SaaS Only | Self-hosted / Cloud | Self-hosted / Cloud |
| **Primary ANN Index** | HNSW, IVFFlat | **HNSW** | Proprietary HNSW | HNSW, IVF, SCaNN | HNSW |
| **On-Disk Vector Storage**| Table pages on disk | **Native MMAP on SSD** | S3 + Local SSD Cache | MinIO / S3 Chunks | Virtual memory |
| **Quantization Support** | Half-vec (FP16), Bit (BQ) | **SQ8, PQ, BQ** | Automatic Managed | SQ8, PQ | SQ8, PQ |
| **Payload Filtering** | Full SQL (`WHERE`) | **Single-Stage Filtered HNSW** | Metadata Pre-filter | Boolean Expression Filter | Inverted Index Filter |
| **Multi-Tenancy** | Schema, Table, RLS | **Tenant ID Partitioning** | Namespaces | Partition Keys | Multi-Tenancy Class |

#### Essential RAM Sizing Rules of Thumb

- **Raw FP32 Vectors**: $\text{RAM (GB)} = \frac{N \times D \times 4}{10^9}$
- **HNSW Graph Overhead**: Add **$25\% - 40\%$** to raw vector RAM.
- **Scalar Quantization (SQ8)**: Divide vector RAM by **$4\times$**.
- **Product Quantization (PQ)**: Divide vector RAM by **$16\times - 64\times$**.
- **Qdrant On-Disk Vectors**: Only keep HNSW graph in RAM ($\sim 1.5\text{ KB}$ per vector regardless of dimension $D$).

[Back to top ⤴️](#-table-of-contents)

---

## 🧪 Example Projects

| Project | Builds on | What you practise | Stretch goal |
| --- | --- | --- | --- |
| [Starter project](./src/learn_vector_databases/) and [API](./app/main.py) (in this repo) | [Stage 1](#1-stage-1-vector-foundations-metrics--first-queries) to [Stage 3](#3-stage-3-quantization--memory-compression) | Metrics, flat/IVF/HNSW indexes, SQ8/PQ/BQ, filtered search over HTTP | Add a `DELETE /points/{id}` endpoint with tombstones and a background rebuild. |
| Semantic search over your notes | [1.2](#12-embeddings-where-vectors-come-from), [1.4](#14-first-queries-with-pgvector), [2.5](#25-hnsw-hyperparameters-m-ef_construction-and-ef_search) | Chunking, embedding, pgvector HNSW, `EXPLAIN` | Add a recall@10 regression test against exact search. |
| Recall/latency benchmark harness | [2.1](#21-exact-knn-vs-approximate-nearest-neighbor--recallk), [M1](#m1-masterclass-benchmarking-vector-search) | Ground truth, sweeps, Pareto curves | Run the same harness against pgvector and Qdrant on one dataset and plot both. |
| Memory-budget planner | [3.1](#31-sizing-memory-vectors-graph-and-overhead), [3.9](#39-quantization-trade-off-matrix) | Sizing formulas, compression ratios | Read real memory from Qdrant's telemetry and compare it with the estimate. |
| Image similarity with CLIP | [1.2](#12-embeddings-where-vectors-come-from), [3.7](#37-binary-quantization-bq-one-bit-per-dimension) | Multimodal embeddings, cosine, BQ with rescoring | Text-to-image queries in the same collection. |
| Multi-tenant document search | [5.3](#53-multi-tenancy-isolation-patterns-namespaces-vs-collections-vs-partition-keys), [M2](#m2-masterclass-production-blueprint-a-multi-tenant-qdrant-service) | Payload indexes, mandatory tenant filters | A test that fails if any query is sent without a tenant filter. |
| Hybrid search for technical docs | [1.8](#18-dense-sparse--hybrid-representations), [5.4](#54-hybrid-search-fusing-vector-proximity-with-inverted-text-indexes), [5.8](#58-custom-hybrid-ranker-reciprocal-rank-fusion-rrf--cross-encoder) | Sparse plus dense vectors, RRF | Add a cross-encoder re-ranker and measure the gain. |
| Zero-downtime model migration | [6.4](#64-snapshot-backups-recovery--zero-downtime-index-rebuilding) | Shadow collection, backfill, alias swap | Dual-write during backfill and compare result overlap before switching. |

## 📝 Cheat Sheets

### CLI / Commands

```bash
# Local engines
docker run -d --name pgvector -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant

# pgvector
psql "$DATABASE_URL" -c "CREATE EXTENSION IF NOT EXISTS vector;"
psql "$DATABASE_URL" -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
psql "$DATABASE_URL" -c "ALTER EXTENSION vector UPDATE;"
bash sql/run-all.sh

# Qdrant REST
curl -s localhost:6333/collections                          # list collections
curl -s localhost:6333/collections/docs                     # status, indexed_vectors_count, config
curl -s -X POST localhost:6333/collections/docs/snapshots   # snapshot
curl -s localhost:6333/metrics                              # Prometheus metrics

# Starter project
pytest -q
python -m src.learn_vector_databases.main
python -m src.learn_vector_databases.sweep --points 1000 --dims 32
python -m src.learn_vector_databases.sweep --quantization --points 2000 --dims 64
uvicorn app.main:app --port 8000
```

### pgvector Quick Reference

| Task | Code |
| --- | --- |
| Column types | `vector(768)`, `halfvec(3072)`, `bit(1024)`, `sparsevec(30000)` |
| L2 / cosine / negative inner product / L1 | `a <-> b`, `a <=> b`, `a <#> b`, `a <+> b` |
| Hamming / Jaccard on bits | `a <~> b`, `a <%> b` |
| Cosine similarity for display | `1 - (a <=> b)` |
| HNSW index | `CREATE INDEX ON t USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);` |
| IVFFlat index | `CREATE INDEX ON t USING ivfflat (embedding vector_cosine_ops) WITH (lists = 1000);` |
| Query-time knobs | `SET hnsw.ef_search = 100;` `SET ivfflat.probes = 10;` |
| Filtered queries that must fill `LIMIT` | `SET hnsw.iterative_scan = relaxed_order;` |
| FP16 expression index | `CREATE INDEX ON t USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops);` |
| Binary index | `CREATE INDEX ON t USING hnsw ((binary_quantize(embedding)::bit(1536)) bit_hamming_ops);` |
| Normalise | `l2_normalize(embedding)` |
| Faster index builds | `SET maintenance_work_mem = '4GB'; SET max_parallel_maintenance_workers = 7;` |

### Qdrant Quick Reference

| Task | REST body or call |
| --- | --- |
| Create collection | `PUT /collections/docs {"vectors": {"size": 768, "distance": "Cosine"}}` |
| HNSW settings | `"hnsw_config": {"m": 16, "ef_construct": 128}` |
| SQ8 codes in RAM, originals on disk | `"vectors": {..., "on_disk": true}, "quantization_config": {"scalar": {"type": "int8", "quantile": 0.99, "always_ram": true}}` |
| Upsert | `PUT /collections/docs/points?wait=true {"points": [{"id": 1, "vector": [...], "payload": {...}}]}` |
| Query | `POST /collections/docs/points/query {"query": [...], "limit": 10, "with_payload": true}` |
| Filter | `"filter": {"must": [{"key": "tenant_id", "match": {"value": "acme"}}]}` |
| Per-query `ef` and rescoring | `"params": {"hnsw_ef": 128, "quantization": {"rescore": true, "oversampling": 2.0}}` |
| Payload index | `PUT /collections/docs/index {"field_name": "tenant_id", "field_schema": "keyword"}` |
| Alias swap | `POST /collections/aliases {"actions": [{"create_alias": {"collection_name": "docs_v2", "alias_name": "docs"}}]}` |

## 📚 Resources

- [pgvector repository and documentation](https://github.com/pgvector/pgvector)
- [pgvector changelog](https://github.com/pgvector/pgvector/blob/master/CHANGELOG.md)
- [PostgreSQL documentation](https://www.postgresql.org/docs/current/)
- [Qdrant documentation](https://qdrant.tech/documentation/)
- [Qdrant releases](https://github.com/qdrant/qdrant/releases)
- [Milvus documentation](https://milvus.io/docs)
- [Weaviate documentation](https://weaviate.io/developers/weaviate)
- [Pinecone documentation](https://docs.pinecone.io/)
- [Chroma documentation](https://docs.trychroma.com/)
- [FAISS repository and wiki](https://github.com/facebookresearch/faiss)
- [ANN-Benchmarks](https://ann-benchmarks.com/)
- [HNSW paper: Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"](https://arxiv.org/abs/1603.09320)
- [Product quantization paper: Jégou, Douze and Schmid](https://ieeexplore.ieee.org/document/5432202)
- [DiskANN repository (Microsoft Research)](https://github.com/microsoft/DiskANN)
- [ScaNN paper: Accelerating Large-Scale Inference with Anisotropic Vector Quantization](https://arxiv.org/abs/1908.10396)

## 🤝 Contributing

Contributions are welcome. Read the [contributing guide](https://github.com/TheLearningHubOrg/.github/blob/main/CONTRIBUTING.md) and the [code of conduct](https://github.com/TheLearningHubOrg/.github/blob/main/CODE_OF_CONDUCT.md) before you open a pull request. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), which drive the automated changelog.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [pgvector](https://github.com/pgvector/pgvector) and the [PostgreSQL](https://www.postgresql.org/) project
- [Qdrant](https://qdrant.tech/), [Milvus](https://milvus.io/), [Weaviate](https://weaviate.io/), [Chroma](https://www.trychroma.com/) and [Pinecone](https://www.pinecone.io/) for documenting their engines in depth
- [FAISS](https://github.com/facebookresearch/faiss) and [ANN-Benchmarks](https://ann-benchmarks.com/) for the reference implementations and benchmarks the field relies on
- [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [pytest](https://docs.pytest.org/) and [Ruff](https://docs.astral.sh/ruff/), which the starter project uses

## 🌐 Connect with me

- [Twitter](https://twitter.com/manthan_ank)
- [LinkedIn](https://www.linkedin.com/in/manthanank)
- [Facebook](https://www.facebook.com/manthanank/)
- [Instagram](https://www.instagram.com/manthan_ank/)
- [YouTube](https://www.youtube.com/@manthanank)
- [GitHub](https://github.com/manthanank)

## ☕ Support

If you like this learning repository and find it useful, consider buying me a coffee or sponsoring me through GitHub Sponsors. Your support helps me keep these guides up to date. Thank you!

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-donate-FFDD00?logo=buymeacoffee&logoColor=000)](https://www.buymeacoffee.com/manthanank)

[![Sponsor Me](https://img.shields.io/badge/Sponsor-GitHub-green?logo=github)](https://github.com/sponsors/manthanank)

---

Show your support by 🌟 the repository.
