from __future__ import annotations

from copilot.application.evaluation.chunk_metrics import (
    evidence_mrr_at_k,
    evidence_precision_at_k,
    evidence_recall_at_k,
    evidence_text_coverage_at_k,
)
from copilot.rag.engines.langgraph_engine import _retrieved_document_to_source


def test_langgraph_source_preserves_structure_and_complete_content() -> None:
    content = "证据" * 150
    source = _retrieved_document_to_source(
        {
            "id": "chunk-1",
            "content": content,
            "filename": "policy.pdf",
            "heading_path": ["制度", "标准"],
            "element_ids": ["table-1"],
            "element_types": ["table"],
            "page_start": 2,
            "page_end": 2,
            "parser": "layout-parser",
            "rerank_backend": "dashscope",
        }
    )

    assert source["content"] == content
    assert len(source["content"]) > 200
    assert source["heading_path"] == ["制度", "标准"]
    assert source["element_ids"] == ["table-1"]
    assert source["element_types"] == ["table"]
    assert source["page_start"] == 2
    assert source["page_end"] == 2
    assert source["parser"] == "layout-parser"
    assert source["rerank_backend"] == "dashscope"


def test_evidence_metrics_use_stable_locators_not_chunk_ids() -> None:
    evidence = [
        {
            "document_key": "travel_policy",
            "heading_path": ["差旅制度", "住宿标准"],
            "required_text": ["P7-P8", "800 元/晚"],
        }
    ]
    sources = [
        {
            "id": "volatile-new-chunk-id",
            "filename": "unrelated.md",
            "content": "其他内容",
            "heading_path": ["其他"],
        },
        {
            "id": "another-new-id",
            "filename": "travel_policy.pdf",
            "content": "P7-P8 | 一等座 | 800 元/晚",
            "heading_path": ["差旅制度", "住宿标准"],
            "element_ids": ["e000012"],
            "page_start": 3,
            "page_end": 3,
        },
    ]
    assert evidence_recall_at_k(sources, evidence) == 1.0
    assert evidence_text_coverage_at_k(sources, evidence) == 1.0
    assert evidence_mrr_at_k(sources, evidence) == 0.5
    assert evidence_precision_at_k(sources, evidence) == 0.5


def test_evidence_recall_requires_all_required_phrases_across_matching_chunks() -> None:
    evidence = [{"document_key": "policy", "required_text": ["提前5天", "飞书审批"]}]
    partial = [{"filename": "policy.md", "content": "需要提前5天"}]
    complete = [*partial, {"filename": "policy.md", "content": "通过飞书审批"}]
    assert evidence_recall_at_k(partial, evidence) == 0.0
    assert evidence_recall_at_k(complete, evidence) == 1.0


def test_heading_locator_does_not_credit_chunk_without_required_text() -> None:
    evidence = [
        {
            "document_key": "policy",
            "heading_path": ["差旅制度", "住宿"],
            "required_text": ["上海上浮 20%"],
        }
    ]
    sources = [
        {
            "filename": "policy.pdf",
            "content": "北京住宿标准为600元。",
            "heading_path": ["差旅制度", "住宿"],
        }
    ]

    assert evidence_recall_at_k(sources, evidence) == 0.0
    assert evidence_precision_at_k(sources, evidence) == 0.0


def test_evidence_text_ignores_formatting_whitespace() -> None:
    evidence = [{"document_key": "policy", "required_text": ["上浮 20 %"]}]
    sources = [{"filename": "policy.pdf", "content": "上海地区可上浮20%。"}]

    assert evidence_recall_at_k(sources, evidence) == 1.0


def test_heading_locator_ignores_full_width_punctuation() -> None:
    sources = [
        {
            "filename": "onboarding_guide.md",
            "heading_path": ["新员工入职指南(技术团队)", "Jira 工作流"],
            "content": "每张卡片需挂 Sprint 和 Story Point，并每日更新进度备注。",
        }
    ]
    evidence = [
        {
            "document_key": "onboarding_guide",
            "heading_path": ["新员工入职指南（技术团队）", "Jira 工作流"],
            "required_text": ["Sprint", "Story Point", "每日更新进度备注"],
        }
    ]

    assert evidence_recall_at_k(sources, evidence) == 1.0
