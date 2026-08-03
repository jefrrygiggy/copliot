from __future__ import annotations

from copilot.application.document.chunker import build_chunk_specs, split_text


def test_split_text_short_text() -> None:
    assert split_text("hello") == ["hello"]


def test_split_text_paragraph_overlap() -> None:
    text = "\n\n".join([f"paragraph {i} " + "x" * 80 for i in range(6)])
    chunks = split_text(text, chunk_size=180, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 220 for chunk in chunks)
    assert "paragraph 0" in chunks[0]


def test_split_text_long_paragraph() -> None:
    chunks = split_text("x" * 450, chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 5
    assert all(chunk for chunk in chunks)


def test_parent_child_semantic_plan_embeds_only_children() -> None:
    text = "# 财务制度\n\n" + "预算审批与成本中心规则。" * 35 + "\n\n# 安全制度\n\n" + "账号权限与事件响应规则。" * 35
    specs = build_chunk_specs(text, parent_size=500, child_size=140, child_overlap=20)
    parents = [spec for spec in specs if spec.chunk_type == "parent"]
    children = [spec for spec in specs if spec.chunk_type == "child"]
    assert len(parents) >= 2
    assert children
    assert all(child.parent_group is not None for child in children)
    assert {parent.parent_group for parent in parents} >= {child.parent_group for child in children}
    assert all(child.strategy == "parent_child_semantic" for child in children)


def test_semantic_strategy_separates_heading_topics_without_parent_rows() -> None:
    text = (
        "第一章 财务规则\n\n预算、报销、发票和成本中心。" * 12
        + "\n\n第二章 安全规则\n\n账号、漏洞、告警和事件响应。" * 12
    )
    specs = build_chunk_specs(text, strategy="semantic", parent_size=420, child_size=180)
    assert specs
    assert all(spec.chunk_type == "child" for spec in specs)
    assert all(spec.parent_group is None for spec in specs)


def test_unknown_chunk_strategy_fails_closed() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unknown"):
        build_chunk_specs("content", strategy="magic")
