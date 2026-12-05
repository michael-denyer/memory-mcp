"""Stable method API for operations on a database."""

from memory_mcp.storage import (
    audit,
    bootstrap,
    consolidation,
    hot_cache,
    injection_tracking,
    memory_crud,
    predictions,
    reader,
    relationships,
    retrieval,
    search,
    sessions,
    trust,
)
from memory_mcp.storage import (
    maintenance as upkeep,
)
from memory_mcp.storage.core import Database


class Storage(Database):
    """Bind database operations without implicit dependencies between services."""

    cleanup_old_audit_logs = audit.cleanup_old_audit_logs

    bootstrap_from_files = bootstrap.bootstrap_from_files

    find_consolidation_clusters = consolidation.find_consolidation_clusters
    consolidate_cluster = consolidation.consolidate_cluster
    preview_consolidation = consolidation.preview_consolidation
    run_consolidation = consolidation.run_consolidation

    cache_scope = hot_cache.cache_scope
    get_promoted_memories = hot_cache.get_promoted_memories
    get_hot_memories = hot_cache.get_hot_memories
    get_embeddings_for_memories = hot_cache.get_embeddings_for_memories
    record_hot_cache_hit = hot_cache.record_hot_cache_hit
    record_hot_cache_miss = hot_cache.record_hot_cache_miss
    get_hot_cache_metrics = hot_cache.get_hot_cache_metrics
    get_promoted_stats = hot_cache.get_promoted_stats
    get_hot_cache_stats = hot_cache.get_hot_cache_stats
    promote_to_hot = hot_cache.promote_to_hot
    demote_from_hot = hot_cache.demote_from_hot
    demote_stale_hot_memories = hot_cache.demote_stale_hot_memories
    pin_memory = hot_cache.pin_memory
    unpin_memory = hot_cache.unpin_memory

    log_injection = injection_tracking.log_injection
    log_injections_batch = injection_tracking.log_injections_batch
    get_recent_injections = injection_tracking.get_recent_injections
    was_recently_injected = injection_tracking.was_recently_injected
    get_injection_count = injection_tracking.get_injection_count
    get_injection_stats = injection_tracking.get_injection_stats
    cleanup_old_injections = injection_tracking.cleanup_old_injections
    analyze_injection_patterns = injection_tracking.analyze_injection_patterns
    improve_hot_cache_from_injections = injection_tracking.improve_hot_cache_from_injections
    mark_used_memories = injection_tracking.mark_used_memories
    get_injection_overview = injection_tracking.get_injection_overview
    count_injections = injection_tracking.count_injections
    list_injections = injection_tracking.list_injections

    vacuum = upkeep.vacuum
    analyze = upkeep.analyze
    cleanup_old_injection_stamps = upkeep.cleanup_old_injection_stamps
    run_periodic_hook_maintenance = upkeep.run_periodic_hook_maintenance
    maintenance = upkeep.maintenance
    _get_retention_days = upkeep._get_retention_days
    cleanup_stale_memories = upkeep.cleanup_stale_memories
    get_embedding_model_info = upkeep.get_embedding_model_info
    set_embedding_model_info = upkeep.set_embedding_model_info
    clear_vectors = upkeep.clear_vectors
    rebuild_vectors = upkeep.rebuild_vectors
    penalize_low_utility_memories = upkeep.penalize_low_utility_memories

    classify_category = memory_crud.classify_category
    recategorize = memory_crud.recategorize
    store_memory = memory_crud.store_memory
    update_memory = memory_crud.update_memory
    delete_memory = memory_crud.delete_memory
    update_access = memory_crud.update_access
    get_stats = memory_crud.get_stats

    record_access_sequence = predictions.record_access_sequence
    get_access_patterns = predictions.get_access_patterns
    predict_next_memories = predictions.predict_next_memories
    warm_predicted_cache = predictions.warm_predicted_cache
    decay_old_sequences = predictions.decay_old_sequences

    get_memory = reader.get_memory
    get_memory_by_hash = reader.get_memory_by_hash
    get_memories_by_source_log = reader.get_memories_by_source_log
    list_scope = reader.list_scope
    list_memories = reader.list_memories
    count_memories = reader.count_memories
    get_memory_history = reader.get_memory_history
    get_distinct_projects = reader.get_distinct_projects
    _get_trust_decay_halflife = reader._get_trust_decay_halflife

    link_memories = relationships.link_memories
    unlink_memories = relationships.unlink_memories
    get_related = relationships.get_related
    get_relationship = relationships.get_relationship
    get_relationship_stats = relationships.get_relationship_stats
    get_memory_relationships_summary = relationships.get_memory_relationships_summary
    get_graph_data = relationships.get_graph_data

    record_retrieval_event = retrieval.record_retrieval_event
    mark_retrieval_used = retrieval.mark_retrieval_used
    cleanup_old_retrieval_events = retrieval.cleanup_old_retrieval_events
    get_recent_recalls = retrieval.get_recent_recalls
    get_hot_cache = retrieval.get_hot_cache

    get_recall_mode_config = search.get_recall_mode_config
    _compute_recency_score = search._compute_recency_score
    search_page = search.search_page
    recall = search.recall
    expand_via_relations = search.expand_via_relations

    _update_session_activity = sessions._update_session_activity
    create_or_get_session = sessions.create_or_get_session
    get_session = sessions.get_session
    list_sessions_summary = sessions.list_sessions_summary
    get_session_summary = sessions.get_session_summary
    get_session_memory_rows = sessions.get_session_memory_rows
    get_session_memories = sessions.get_session_memories
    get_cross_session_patterns = sessions.get_cross_session_patterns
    end_session = sessions.end_session

    adjust_trust = trust.adjust_trust
    weaken_trust = trust.weaken_trust
    get_trust_history = trust.get_trust_history
    check_auto_promote = trust.check_auto_promote
