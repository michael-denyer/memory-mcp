from memory_mcp.project import _normalize_git_url, local_project_id, sanitize_remote
from memory_mcp.scope import memory_key
from memory_mcp.storage import MemoryType, Storage


def test_consolidation_keeps_foreign_and_pinned_members(temp_settings):
    store = Storage(temp_settings)
    for owner in ["A", "B", None]:
        mid, created = store.store_memory(
            "shared policy", MemoryType.PROJECT, project_id=owner, tags=[owner or "global"]
        )
        assert created
        store.promote_to_hot(mid, pin=owner == "B")
    store.update_access(1)
    assert store.run_consolidation()["memories_deleted"] == 0
    assert store.get_memory(2).is_pinned
    assert store.get_memory(1).tags == ["A"]
    assert not store.get_related(3)
    store.close()


def test_historical_duplicates_survive_and_stale_merge_is_rejected(temp_settings):
    store = Storage(temp_settings)
    old = "user:dummy@github.com/team/repo"
    owner = "github/team/repo"
    for project in [owner, old]:
        store.store_memory("the same fact", MemoryType.PROJECT, project_id=project)
    with store.transaction() as conn:
        conn.execute("UPDATE schema_version SET version=19 WHERE version>19")
    store.close()
    assert [m.project_id for m in store.list_memories()] == [owner, owner]
    assert store.get_memory(1).content_hash == memory_key(owner, "the same fact")
    (cluster,) = store.find_consolidation_clusters()
    store.promote_to_hot(2, pin=True)
    assert not store.consolidate_cluster(cluster)["success"]
    assert store.get_memory(2).is_pinned
    store.close()


def test_sanitized_project_identifiers(tmp_path):
    url = "https://user:dummy@github.com/team/repo.git?dummy#dummy"
    assert sanitize_remote(url) == "https://github.com/team/repo.git"
    assert _normalize_git_url(url) == "github/team/repo"
    assert local_project_id(str(tmp_path / "a" / "repo")) != local_project_id(
        str(tmp_path / "b" / "repo")
    )
    assert memory_key(None, "A:text") != memory_key("A", "text")
