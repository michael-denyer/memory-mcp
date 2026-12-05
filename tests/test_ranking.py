from datetime import datetime, timedelta, timezone

import pytest
from click.testing import CliRunner

from memory_mcp.cli import cli
from memory_mcp.embeddings import CachedEmbeddingProvider, MockEmbeddingProvider
from memory_mcp.helpers import _compute_decayed_trust, _get_confidence_label
from memory_mcp.scope import Scope
from memory_mcp.storage import MemoryType, Storage


def test_zero_trust_and_configured_decay(temp_settings):
    temp_settings.trust_decay_project_days = 30
    s = Storage(temp_settings)
    mid, _ = s.store_memory("a constraint", MemoryType.PROJECT, category="constraint")
    age = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)
    with s.transaction() as conn:
        conn.execute("UPDATE memories SET created_at=? WHERE id=?", (age.isoformat(), mid))
    assert _compute_decayed_trust(s.get_memory(mid)) == pytest.approx(0.5, abs=0.001)
    s.weaken_trust(mid, penalty=1.0)
    s.update_access(mid)
    s.check_auto_promote(mid)
    assert not s.get_memory(mid).is_pinned
    assert _get_confidence_label(s.get_memory(mid)) == "low"
    s.close()


def test_read_only_pages_use_complete_rows_and_batch_tags(temp_settings):
    temp_settings.default_confidence_threshold = 0.0
    s = Storage(temp_settings)
    for n in range(15):
        s.store_memory(f"record {n}", MemoryType.PROJECT, tags=["x,y"])
    s.mark_retrieval_used(1)
    before = s.get_memory(1)
    queries = []
    with s._connection() as conn:
        conn.set_trace_callback(queries.append)
        page, total = s.search_page("record 0", Scope(), 5)
        conn.set_trace_callback(None)
    assert total == 15 and len(page) == 5
    assert sum("FROM memory_tags" in q for q in queries) == 1
    hit = next(m for m in page if m.id == 1)
    assert hit.used_count == before.used_count
    assert hit.importance_score == before.importance_score
    assert hit.tags == ["x,y"]
    assert s.get_memory(1).access_count == before.access_count
    next_page, _ = s.search_page("record 0", Scope(), 5, 5)
    assert not {m.id for m in next_page} & {m.id for m in page}
    s.close()


def test_classifier_and_cli_share_threshold_and_provider_space(temp_settings, monkeypatch):
    temp_settings.ml_classification_threshold = 0
    s = Storage(temp_settings)
    small = Storage(temp_settings, provider=MockEmbeddingProvider(128))
    text = "blue lanterns shimmer by the coast"
    mid, _ = s.store_memory(text, MemoryType.PROJECT)
    before = s.get_memory(mid).category
    assert before and small.classify_category(text)
    monkeypatch.setenv("MEMORY_MCP_DB_PATH", str(s.db_path))
    monkeypatch.setenv("MEMORY_MCP_ML_CLASSIFICATION_THRESHOLD", "0")
    assert CliRunner().invoke(cli, ["recategorize", "--all"]).exit_code == 0
    assert s.get_memory(mid).category == before
    s.close()


def test_batch_cache_has_one_entry_per_key():
    cached = CachedEmbeddingProvider(MockEmbeddingProvider(16), cache_size=2)
    a, b, c = cached.embed_batch(["a", "b", "a"])
    assert a is c and a is not b
    cached.embed("d")
    assert cached.embed("a") is a


def test_concurrent_classification_builds_one_complete_prototype_set():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from time import sleep

    import numpy as np

    from memory_mcp.ml_classification import CATEGORY_PROTOTYPES, EmbeddingClassifier

    class Provider:
        calls = 0

        def embed_batch(self, phrases):
            self.calls += 1
            sleep(0.001)
            return np.ones((len(phrases), 2))

    provider = Provider()
    classifier = EmbeddingClassifier(provider)
    ready = Barrier(8)

    def scores(_):
        ready.wait(timeout=5)
        return classifier.get_category_scores(np.ones(2))

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(set(row) == set(CATEGORY_PROTOTYPES) for row in pool.map(scores, range(8)))
    assert provider.calls == len(CATEGORY_PROTOTYPES)
