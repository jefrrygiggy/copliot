"""Unit tests for quant_eval.py experiment metadata (P1-4).

Loads the script module by path (``scripts/`` is not a package) and exercises
``_experiment_metadata`` + ``_git_provenance``. A slice is only comparable
across runs if the code (git_sha), config (rag_config) and models
(model_versions) that produced it are recorded.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "quant_eval.py"


@pytest.fixture(scope="module")
def quant_eval_mod():
    """Load scripts/quant_eval.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("quant_eval", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestGitProvenance:
    def test_returns_sha_and_dirty(self, quant_eval_mod):
        prov = quant_eval_mod._git_provenance()
        assert "sha" in prov
        assert "dirty" in prov
        assert isinstance(prov["dirty"], bool)
        # In the project repo the sha is a 40-char hex; in a non-repo it's "unknown".
        assert prov["sha"] != ""

    def test_never_raises(self, quant_eval_mod, monkeypatch):
        """If git is unavailable / not a repo, provenance degrades gracefully."""
        import subprocess

        def _boom(*a, **k):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr(subprocess, "run", _boom)
        prov = quant_eval_mod._git_provenance()
        assert prov["sha"] == "unknown"
        assert prov["dirty"] is True  # conservative: treat as non-reproducible


class TestExperimentMetadata:
    def test_has_required_top_level_keys(self, quant_eval_mod):
        exp = quant_eval_mod._experiment_metadata("standard")
        for key in (
            "git_sha",
            "git_dirty",
            "ran_at",
            "dataset",
            "rag_config",
            "model_versions",
        ):
            assert key in exp, f"missing experiment key: {key}"

    def test_rag_config_captures_retrieval_knobs(self, quant_eval_mod):
        rc = quant_eval_mod._experiment_metadata("deep_research")["rag_config"]
        assert rc["strategy"] == "deep_research"
        # hybrid flag is the key ablation switch (BC-014) - must be recorded.
        assert "hybrid_retrieval_enabled" in rc
        assert "rag_corpus_version" in rc
        # RRF k is what fuses Milvus + ES; recording its value pins the fusion.
        assert rc["rrf_k"] == 60.0
        assert rc["similarity_top_k"] == 40
        assert rc["rerank_top_k"] == 15
        assert rc["max_chunks_per_document"] == 2
        assert rc["chunk_strategy"] == "heading_aware_parent_child"
        assert rc["parent_max_tokens"] == 1000
        assert rc["child_target_tokens"] == 360
        assert rc["child_hard_max_tokens"] == 480
        assert rc["chunk_overlap_tokens"] == 60
        assert rc["chunk_tokenizer"] == "BAAI/bge-large-zh-v1.5"

    def test_dataset_provenance_pins_same_35_questions(self, quant_eval_mod):
        dataset = quant_eval_mod._experiment_metadata("standard")["dataset"]
        assert dataset["case_count"] == 35
        assert dataset["case_ids"] == [f"eval-{index:03d}" for index in range(1, 36)]
        assert len(dataset["sha256"]) == 64

    def test_model_versions_captures_all_three_models(self, quant_eval_mod):
        mv = quant_eval_mod._experiment_metadata("standard")["model_versions"]
        # generation LLM, embedding, rerank - all three must be pinned or a slice
        # with identical numbers could have come from different models.
        for key in ("llm_provider", "llm_model", "embedding_provider",
                    "embedding_model", "embedding_dimensions",
                    "rerank_provider", "rerank_model"):
            assert key in mv, f"missing model_versions key: {key}"
        assert mv["embedding_dimensions"] == 1024

    def test_ran_at_is_iso_timestamp(self, quant_eval_mod):
        from datetime import datetime

        ran_at = quant_eval_mod._experiment_metadata("standard")["ran_at"]
        # Must parse as ISO 8601 (with tz) so cross-run times are unambiguous.
        parsed = datetime.fromisoformat(ran_at)
        assert parsed.tzinfo is not None  # must carry timezone (UTC)

    def test_strategy_recorded_in_rag_config(self, quant_eval_mod):
        for strat in ("fast_faq", "standard", "deep_research"):
            assert quant_eval_mod._experiment_metadata(strat)["rag_config"]["strategy"] == strat


@pytest.mark.asyncio
async def test_run_one_surfaces_generation_error_and_runtime_reranker(quant_eval_mod):
    class FakeEngine:
        async def query(self, **kwargs):
            del kwargs
            return SimpleNamespace(
                answer="抱歉，生成回答时出现错误。",
                sources=[
                    {
                        "filename": "policy.md",
                        "content": "policy",
                        "rerank_backend": "rrf_fallback",
                    }
                ],
                faithfulness_score=0.0,
                metadata={
                    "generation_error": {
                        "type": "APIStatusError",
                        "message": "rate limited",
                    }
                },
            )

    record = await quant_eval_mod.run_one(
        FakeEngine(),
        {
            "id": "eval-x",
            "question": "policy?",
            "expected_documents": ["policy"],
        },
        "standard",
        "user-x",
    )

    assert record["error"] == "APIStatusError: rate limited"
    assert record["rerank_backends"] == ["rrf_fallback"]


@pytest.mark.asyncio
async def test_run_one_records_correct_refusal(quant_eval_mod):
    class FakeEngine:
        async def query(self, **kwargs):
            del kwargs
            return SimpleNamespace(
                answer="当前知识库未覆盖该政策，无法根据现有资料回答。",
                sources=[],
                faithfulness_score=1.0,
                metadata={"intent": "knowledge"},
            )

    record = await quant_eval_mod.run_one(
        FakeEngine(),
        {
            "id": "oos-1",
            "topic_id": "oos-topic",
            "question": "宠物能带进办公室吗？",
            "expected_documents": [],
            "expected_response_mode": "refuse",
            "expected_answerability": False,
        },
        "standard",
        "user-x",
    )
    assert record["response_mode_evaluation"]["correct"] is True
    assert record["expected_answerability"] is False
