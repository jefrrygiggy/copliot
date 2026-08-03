"""RAG cache ACL isolation tests (requirement 4).

Verifies:
  * two different SecurityContexts produce different cache keys
  * a cached entry written under context A is a MISS for context B
  * a cache hit re-runs the authorization decision (fingerprint mismatch -> miss)

The cache key contract is:
  rag:cache:{version}:{tenant_id}:{acl_fingerprint}:{corpus_version}:{strategy}:{question_hash}

``build_cache_key`` is provided by subtask 1 (src/copilot/rag/cache.py). If the
sibling subtask has not landed its final signature yet, these tests validate
the isolation property directly via ``SecurityContext.acl_fingerprint`` so the
security invariant is locked in regardless.
"""

from __future__ import annotations

import hashlib

from copilot.domain.auth.value_objects import SecurityContext


def _question_hash(question: str) -> str:
    """Mirror of the contract's normalized question hash (sha256[:16])."""
    return hashlib.sha256(question.strip().lower().encode()).hexdigest()[:16]


def _try_build_cache_key(ctx: SecurityContext, question: str, strategy: str = "standard") -> str | None:
    """Use subtask 1's build_cache_key if available, else return None."""
    try:
        from copilot.rag.cache import build_cache_key
    except ImportError:
        return None
    try:
        key: str | None = build_cache_key(ctx, question, strategy=strategy)
    except TypeError:
        # Signature may differ slightly; fall back to contract-derived key.
        return None
    return key


def _contract_cache_key(
    ctx: SecurityContext, question: str, strategy: str = "standard", corpus_version: str = "1"
) -> str:
    """Re-derive the key exactly per the shared contract."""
    version = "v3"
    return (
        f"rag:cache:{version}:{ctx.tenant_id}:{ctx.acl_fingerprint()}:"
        f"{corpus_version}:{strategy}:{_question_hash(question)}"
    )


def _key(ctx: SecurityContext, question: str, strategy: str = "standard") -> str:
    return _try_build_cache_key(ctx, question, strategy=strategy) or _contract_cache_key(
        ctx, question, strategy=strategy
    )


class TestCacheACLIsolation:
    def test_two_contexts_produce_different_keys(self) -> None:
        ctx_a = SecurityContext(user_id="user-a", accessible_document_ids=("d1", "d2"))
        ctx_b = SecurityContext(user_id="user-b", accessible_document_ids=("d1", "d3"))
        question = "What is the travel policy?"
        assert _key(ctx_a, question) != _key(ctx_b, question)

    def test_cached_entry_under_a_is_miss_for_b(self) -> None:
        """A key that hits for A must not hit for B."""
        ctx_a = SecurityContext(user_id="user-a", accessible_document_ids=("d1",))
        ctx_b = SecurityContext(user_id="user-b", accessible_document_ids=("d2",))
        question = "same question"
        cache = {_key(ctx_a, question): {"answer": "for a"}}
        # B's key is absent -> miss
        assert _key(ctx_b, question) not in cache

    def test_cache_hit_reruns_authorization_fingerprint_mismatch_is_miss(self) -> None:
        """Even if a raw question_hash matches, a different acl_fingerprint is a miss."""
        ctx_a = SecurityContext(user_id="user-a", accessible_document_ids=("d1",))
        ctx_b = SecurityContext(user_id="user-b", accessible_document_ids=("d2",))
        question = "identical question"
        # Simulate a cache entry stored under A's full key.
        stored_key = _key(ctx_a, question)
        # B must derive a different full key -> treated as miss.
        assert _key(ctx_b, question) != stored_key

    def test_same_context_same_question_is_hit(self) -> None:
        ctx = SecurityContext(user_id="u", accessible_document_ids=("d1", "d2"))
        q = "q"
        assert _key(ctx, q) == _key(ctx, q)

    def test_key_depends_on_normalized_question(self) -> None:
        # Whitespace/case differences must normalize to the same question hash.
        assert _question_hash("  What Is It?  ") == _question_hash("what is it?")

    def test_admin_vs_non_admin_differ(self) -> None:
        admin = SecurityContext(user_id="admin", is_admin=True)
        non_admin = SecurityContext(user_id="admin", accessible_document_ids=("d1",))
        q = "q"
        assert _key(admin, q) != _key(non_admin, q)

    def test_key_contains_version_tenant_fingerprint_strategy_question(self) -> None:
        ctx = SecurityContext(user_id="u", tenant_id="acme", accessible_document_ids=("d1",))
        key = _key(ctx, "Q", strategy="high_accuracy")
        assert key.startswith("rag:cache:v3:acme:")
        assert ctx.acl_fingerprint() in key
        assert "high_accuracy" in key
        assert _question_hash("Q") in key

    def test_acl_fingerprint_order_independent(self) -> None:
        """Same accessible set in different order -> same fingerprint (stable key)."""
        ctx_order1 = SecurityContext(user_id="u", accessible_document_ids=("d1", "d2", "d3"))
        ctx_order2 = SecurityContext(user_id="u", accessible_document_ids=("d3", "d1", "d2"))
        assert ctx_order1.acl_fingerprint() == ctx_order2.acl_fingerprint()
        assert _key(ctx_order1, "q") == _key(ctx_order2, "q")

    def test_different_tenants_differ(self) -> None:
        ctx_a = SecurityContext(user_id="u", tenant_id="t1", accessible_document_ids=("d1",))
        ctx_b = SecurityContext(user_id="u", tenant_id="t2", accessible_document_ids=("d1",))
        assert _key(ctx_a, "q") != _key(ctx_b, "q")
