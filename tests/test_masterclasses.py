"""Tests for the masterclass code: multi-vector, Matryoshka funnels, migration and the blueprint."""

import pytest

from src.learn_vector_databases.blueprint import KnowledgeService, hashing_embedder
from src.learn_vector_databases.matryoshka import exact_top, funnel_search, matryoshka_like, truncate
from src.learn_vector_databases.migration import AliasRegistry, Backfill, DualWriter, overlap_at_k, shadow_compare
from src.learn_vector_databases.multivector import MultiVectorIndex, maxsim, synthetic_corpus
from src.learn_vector_databases.vectordb import l2_norm

# ---- M3: multi-vector ----------------------------------------------------------------------


def test_maxsim_sums_the_best_match_per_query_token():
    q = [[1.0, 0.0], [0.0, 1.0]]
    d = [[1.0, 0.0], [0.6, 0.8]]
    assert maxsim(q, d) == pytest.approx(1.0 + 0.8)
    assert maxsim([], d) == 0.0


def test_token_level_candidates_beat_a_pooled_shortlist():
    corpus, queries = synthetic_corpus(docs=120, dims=16, topics=20, seed=5)
    index = MultiVectorIndex()
    for doc_id, tokens in corpus.items():
        index.add(doc_id, tokens)

    def recall(search):
        total = 0.0
        for q in queries[:8]:
            truth = {d for d, _ in index.search_exact(q, 5)}
            total += len(truth & {d for d, _ in search(q)}) / 5
        return total / 8

    pooled = recall(lambda q: index.search(q, 5, candidates=10))
    token = recall(lambda q: index.search_token_candidates(q, 5, per_token=30))
    assert token >= pooled
    assert token >= 0.9
    floats = index.storage_floats()
    assert floats["token_vectors"] > 5 * floats["pooled_vectors"]


# ---- M4: Matryoshka -----------------------------------------------------------------------


def test_truncate_renormalises():
    v = truncate([3.0, 4.0, 12.0], 2)
    assert v == pytest.approx([0.6, 0.8])
    assert l2_norm(v) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        truncate([1.0], 2)


def test_funnel_recovers_recall_at_a_fraction_of_the_cost():
    data = matryoshka_like(830, dims=64, seed=2)
    corpus, queries = data[:800], data[800:]
    short = [truncate(v, 16) for v in corpus]
    prefix_only, funnel, cost = 0.0, 0.0, 0
    for q in queries:
        truth = set(exact_top(corpus, q, 10))
        prefix_only += len(truth & set(exact_top(short, truncate(q, 16), 10))) / 10
        ids, cost = funnel_search(corpus, short, q, 10, shortlist=60)
        funnel += len(truth & set(ids)) / 10
    assert funnel / len(queries) > prefix_only / len(queries)
    assert funnel / len(queries) >= 0.9
    assert cost < 0.4 * len(corpus) * 64


# ---- M5: migration ------------------------------------------------------------------------


class ListTarget:
    def __init__(self, fail_on=()):
        self.items = {}
        self.fail_on = set(fail_on)

    def upsert(self, item, log=True):
        if item[0] in self.fail_on:
            raise RuntimeError("v2 unavailable")
        self.items[item[0]] = item[1]


def make_item(doc_id, vec, payload):
    return (doc_id, vec)


def test_alias_swap_and_rollback():
    reg = AliasRegistry()
    reg.point("docs", "v1")
    assert reg.point("docs", "v2") == "v1"
    assert reg.resolve("docs") == "v2"
    assert reg.rollback("docs") == "v1"
    with pytest.raises(KeyError):
        reg.resolve("missing")


def test_dual_writer_never_fails_the_live_path():
    old, new = ListTarget(), ListTarget(fail_on={"d2"})
    writer = DualWriter(old, lambda t: [1.0], new, lambda t: [2.0, 2.0])
    for i in range(3):
        writer.write(f"d{i}", "text", {}, make_item)
    assert len(old.items) == 3 and len(new.items) == 2
    assert writer.failures == ["d2"]


def test_backfill_resumes_from_checkpoint():
    docs = [(f"d{i}", "t", {}) for i in range(25)]
    target, bf = ListTarget(), Backfill(batch_size=10)
    assert bf.run(docs, target, lambda t: [0.0], make_item, max_batches=1) == 10
    assert bf.run(docs, target, lambda t: [0.0], make_item) == 25
    assert len(target.items) == 25


def test_shadow_compare_reports_the_worst_queries():
    old = {"a": ["1", "2", "3"], "b": ["4", "5", "6"]}
    new = {"a": ["1", "2", "3"], "b": ["7", "8", "6"]}
    report = shadow_compare(["a", "b"], old.get, new.get, k=3, worst=1)
    assert report["mean_overlap"] == pytest.approx((1 + 1 / 3) / 2, abs=1e-3)
    assert report["worst"][0][1] == "b"
    assert overlap_at_k(["x"], ["y"], 1) == 0.0


# ---- M6: blueprint ------------------------------------------------------------------------


@pytest.fixture
def service():
    svc = KnowledgeService(hashing_embedder(64), dims=64, seal_threshold=4)
    docs = [
        "Reset a forgotten password from the sign-in page",
        "Rotate API keys every 90 days",
        "Error E1042 means the upload exceeded the 25 MB limit",
        "Enable single sign-on with SAML",
        "Export invoices as CSV from billing",
        "Invite teammates from the members page",
    ]
    for i, text in enumerate(docs):
        svc.ingest("acme", f"a{i}", text, lang="en")
    svc.ingest("globex", "g0", "Error E1042 at Globex means a billing hold")
    return svc


def test_blueprint_hybrid_finds_exact_identifier(service):
    hits = service.search("acme", "what does E1042 mean", k=3)
    assert hits[0]["doc_id"] == "a2"


def test_blueprint_enforces_tenant_isolation(service):
    assert {h["doc_id"] for h in service.search("globex", "E1042 upload password")} == {"g0"}
    with pytest.raises(ValueError):
        service.search("", "anything")


def test_blueprint_delete_and_reembed(service):
    assert service.delete("acme", "a2")
    assert all(h["doc_id"] != "a2" for h in service.search("acme", "E1042", k=5))
    assert service.reembed(hashing_embedder(32), 32) == "kb_v2"
    assert service.aliases.resolve("kb") == "kb_v2"
    hits = service.search("acme", "rotate API keys", k=1)
    assert hits[0]["doc_id"] == "a1"
    assert all(h["doc_id"] != "a2" for h in service.search("acme", "E1042", k=5))
