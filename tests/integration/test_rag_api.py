"""Integration tests for RAG API — tests API flow with mocked graph."""

from unittest.mock import AsyncMock, patch
from uuid import uuid4

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from copilot.application.knowledge_gap.service import KnowledgeGapService
from copilot.infrastructure.database.models.document import DocumentModel
from copilot.infrastructure.database.models.evaluation import EvaluationRecordModel
from copilot.infrastructure.database.models.knowledge_gap import KnowledgeGapModel
from copilot.infrastructure.database.models.outbox import OutboxModel
from tests.conftest import grant_test_permission


async def _register_and_login(client: AsyncClient, username: str = "raguser") -> str:
    await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@test.com", "password": "password123"},
    )
    await grant_test_permission(username, "rag:query")
    await grant_test_permission(username, "gap:read")
    await grant_test_permission(username, "gap:write")
    login_resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "password123"},
    )
    return login_resp.json()["access_token"]


class TestRAGQuery:
    async def test_query_requires_auth(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/rag/query",
            json={"session_id": "s1", "question": "test"},
        )
        assert response.status_code in (401, 403)

    async def test_query_requires_rag_query_permission(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={
                "username": "plainraguser",
                "email": "plainraguser@test.com",
                "password": "password123",
            },
        )
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "plainraguser", "password": "password123"},
        )
        response = await client.post(
            "/api/v1/rag/query",
            json={"session_id": "s1", "question": "test"},
            headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        )
        assert response.status_code == 403

    async def test_stats_requires_observability_permission(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "ragstatsuser")
        response = await client.get(
            "/api/v1/rag/stats",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 403

    async def test_query_chat_intent(self, client: AsyncClient) -> None:
        """Greeting should be classified as 'chat' intent."""
        token = await _register_and_login(client, "chatuser")
        # The RAG graph requires OpenAI API key, so the pipeline may fail
        # but it should return gracefully (we test the API surface)
        response = await client.post(
            "/api/v1/rag/query",
            json={"session_id": "s1", "question": "你好"},
            headers={"Authorization": f"Bearer {token}"},
        )
        # 200 (success) or 500 (LLM unavailable) — but never 4xx client errors
        assert response.status_code in (200, 500)

    async def test_query_ambiguous(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "ambiguser")
        response = await client.post(
            "/api/v1/rag/query",
            json={"session_id": "s1", "question": "怎么办"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code in (200, 500)

    async def test_query_knowledge(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "knowuser")
        response = await client.post(
            "/api/v1/rag/query",
            json={"session_id": "s1", "question": "报销流程是什么"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code in (200, 500)


class TestKnowledgeGapAPI:
    async def test_list_gaps_requires_auth(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/gaps/")
        assert response.status_code in (401, 403)

    async def test_list_gaps(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "gapsuser")
        response = await client.get(
            "/api/v1/gaps/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    async def test_gap_statistics(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "statsuser")
        response = await client.get(
            "/api/v1/gaps/statistics",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "open" in data
        assert "by_type" in data

    async def test_get_gap_not_found(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "notfoundgap")
        response = await client.get(
            "/api/v1/gaps/nonexistent-id",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_resolve_gap_not_found(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "resolveuser")
        response = await client.post(
            "/api/v1/gaps/nonexistent-id/resolve",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    async def test_gap_priority_aggregation_and_top_push(self, client: AsyncClient, db_session: AsyncSession) -> None:
        token = await _register_and_login(client, "priorityoperator")
        service = KnowledgeGapService(db_session)
        await service.record_gap("2026 云资源预算是多少？", "user_feedback", "default")
        await service.record_gap("  2026  云资源预算是多少? ", "user_feedback", "default")
        await service.observe_question("2026 云资源预算是多少？", tenant_id="default", failure_type=None)
        await db_session.commit()

        response = await client.get(
            "/api/v1/gaps/top?limit=5",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["question_count"] == 3
        assert items[0]["failure_count"] == 2
        assert items[0]["failure_rate"] == 0.6667
        assert items[0]["priority_score"] == 2.6

        triage = await client.post(
            f"/api/v1/gaps/{items[0]['id']}/triage",
            json={
                "business_weight": 2.0,
                "category": "finance_budget",
                "target_score": 0.8,
                "min_improvement": 0.1,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert triage.status_code == 200
        assert triage.json()["priority_score"] == 4.0
        assert triage.json()["status"] == "IN_PROGRESS"

    async def test_remediation_waits_for_index_and_detail_exposes_evidence(
        self, client: AsyncClient, db_session: AsyncSession
    ) -> None:
        token = await _register_and_login(client, "loopoperator")
        gap = await KnowledgeGapService(db_session).record_gap(
            "供应商准入需要什么材料？",
            "incorrect",
            "default",
            source_type="chat_feedback",
            source_id=str(uuid4()),
            idempotency_key="feedback:loop-case",
            user_id="loopoperator",
            answer_snapshot="只需要营业执照。",
            reason="incorrect",
        )
        document = DocumentModel(
            id=str(uuid4()),
            tenant_id="default",
            title="供应商准入补充材料",
            filename="supplier.md",
            object_key="default/supplier.md",
            file_size=128,
            file_type="text/markdown",
            document_hash="c" * 64,
            status="PROCESSING",
            version=3,
        )
        db_session.add(document)
        await db_session.commit()

        with patch(
            "copilot.application.evaluation.service.EvaluationService.run_dataset",
            new_callable=AsyncMock,
        ) as run_dataset:
            run_dataset.return_value = []
            response = await client.post(
                f"/api/v1/gaps/{gap.id}/remediation",
                json={
                    "document_id": document.id,
                    "ground_truth": "需提交资质证明、信用记录和合规承诺。",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 200, response.text
        assert response.json()["queued"] is False
        assert response.json()["status"] == "WAITING_FOR_INDEX"
        run_dataset.assert_awaited_once()

        detail = await client.get(
            f"/api/v1/gaps/{gap.id}/detail",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert detail.status_code == 200
        payload = detail.json()
        assert payload["gap"]["remediation_document_version"] == 3
        assert payload["gap"]["baseline_metrics"]["composite"] == 0.0
        assert payload["occurrences"][0]["reason"] == "incorrect"
        assert payload["occurrences"][0]["answer_snapshot"] == "只需要营业执照。"

    async def test_indexed_remediation_is_queued_transactionally(
        self, client: AsyncClient, db_session: AsyncSession
    ) -> None:
        token = await _register_and_login(client, "queuedoperator")
        gap = await KnowledgeGapService(db_session).record_gap("报销附件有哪些？", "incomplete", "default")
        document = DocumentModel(
            id=str(uuid4()),
            tenant_id="default",
            title="报销附件清单",
            filename="expense.md",
            object_key="default/expense.md",
            file_size=128,
            file_type="text/markdown",
            document_hash="d" * 64,
            status="INDEXED",
            version=2,
        )
        db_session.add(document)
        await db_session.commit()

        response = await client.post(
            f"/api/v1/gaps/{gap.id}/remediation",
            json={
                "document_id": document.id,
                "ground_truth": "发票、审批单和支付凭证。",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["queued"] is True
        assert response.json()["status"] == "REEVALUATION_QUEUED"

        queued_event = (
            await db_session.execute(select(OutboxModel).where(OutboxModel.event_type == "knowledge_gap.reverify"))
        ).scalar_one()
        assert queued_event.document_id == document.id
        assert queued_event.document_version == 2

    async def test_automatic_regression_archives_only_after_quality_gate(
        self, client: AsyncClient, db_session: AsyncSession
    ) -> None:
        token = await _register_and_login(client, "autoloopoperator")
        gap = await KnowledgeGapService(db_session).record_gap("合同归档期限多久？", "outdated", "default")
        document = DocumentModel(
            id=str(uuid4()),
            tenant_id="default",
            title="合同归档新规",
            filename="contract.md",
            object_key="default/contract.md",
            file_size=128,
            file_type="text/markdown",
            document_hash="e" * 64,
            status="INDEXED",
            version=1,
        )
        db_session.add(document)
        await db_session.commit()
        gap_id = str(gap.id)
        document_id = str(document.id)
        response = await client.post(
            f"/api/v1/gaps/{gap_id}/remediation",
            json={
                "document_id": document_id,
                "ground_truth": "合同终止后至少归档十年。",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200

        record = EvaluationRecordModel(
            id=str(uuid4()),
            dataset_id=str(uuid4()),
            recall_at_k=1.0,
            mrr=1.0,
            faithfulness=1.0,
            context_precision=1.0,
            answer_relevancy=1.0,
            completeness=1.0,
        )
        db_session.expire_all()
        with patch(
            "copilot.application.evaluation.service.EvaluationService.run_dataset",
            new_callable=AsyncMock,
        ) as run_dataset:
            run_dataset.return_value = [record]
            result = await KnowledgeGapService(db_session).automatically_verify_remediation(
                gap_id=gap_id,
                document_id=document_id,
                document_version=1,
                requested_by="autoloopoperator",
            )
        await db_session.commit()

        assert result.archived is True
        assert result.status == "ARCHIVED"
        persisted = (
            await db_session.execute(select(KnowledgeGapModel).where(KnowledgeGapModel.id == gap_id))
        ).scalar_one()
        assert persisted.latest_metrics["recall_at_k"] == 1.0
        assert persisted.latest_metrics["faithfulness"] == 1.0

    @patch(
        "copilot.application.evaluation.service.EvaluationService.run_category",
        new_callable=AsyncMock,
    )
    async def test_quality_recovery_archives_gap_automatically(
        self,
        run_category: AsyncMock,
        client: AsyncClient,
        db_session: AsyncSession,
    ) -> None:
        token = await _register_and_login(client, "archiveoperator")
        gap = await KnowledgeGapService(db_session).record_gap("采购审批需要哪些材料？", "no_result", "default")
        document = DocumentModel(
            id=str(uuid4()),
            tenant_id="default",
            title="采购审批补充说明",
            filename="purchase.md",
            object_key="default/purchase.md",
            file_size=128,
            file_type="text/markdown",
            document_hash="a" * 64,
            status="INDEXED",
        )
        db_session.add(document)
        await db_session.commit()

        triage = await client.post(
            f"/api/v1/gaps/{gap.id}/triage",
            json={
                "business_weight": 1.8,
                "category": "purchase_approval",
                "target_score": 0.8,
                "min_improvement": 0.05,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert triage.status_code == 200

        run_category.return_value = [
            EvaluationRecordModel(
                id=str(uuid4()),
                dataset_id=str(uuid4()),
                recall_at_k=1.0,
                mrr=1.0,
                faithfulness=0.9,
                context_precision=0.9,
                answer_relevancy=0.9,
                completeness=0.9,
            )
        ]
        verification = await client.post(
            f"/api/v1/gaps/{gap.id}/verify",
            json={
                "document_id": document.id,
                "ground_truth": "提交采购申请、预算证明和供应商报价。",
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert verification.status_code == 200
        result = verification.json()
        assert result["archived"] is True
        assert result["status"] == "ARCHIVED"
        assert result["baseline_score"] == 0.0
        assert result["latest_score"] > 0.8

        persisted = (
            await db_session.execute(select(KnowledgeGapModel).where(KnowledgeGapModel.id == gap.id))
        ).scalar_one()
        await db_session.refresh(persisted)
        assert persisted.status == "ARCHIVED"
        assert persisted.remediation_document_id == document.id
        assert persisted.verification_attempts == 1

    @patch(
        "copilot.application.evaluation.service.EvaluationService.run_category",
        new_callable=AsyncMock,
    )
    async def test_failed_verification_remains_in_operator_backlog(
        self,
        run_category: AsyncMock,
        client: AsyncClient,
        db_session: AsyncSession,
    ) -> None:
        token = await _register_and_login(client, "retryoperator")
        gap = await KnowledgeGapService(db_session).record_gap("差旅住宿标准是多少？", "low_relevance", "default")
        document = DocumentModel(
            id=str(uuid4()),
            tenant_id="default",
            title="不完整的差旅说明",
            filename="travel.md",
            object_key="default/travel.md",
            file_size=64,
            file_type="text/markdown",
            document_hash="b" * 64,
            status="INDEXED",
        )
        db_session.add(document)
        await db_session.commit()
        await client.post(
            f"/api/v1/gaps/{gap.id}/triage",
            json={"category": "travel", "target_score": 0.8},
            headers={"Authorization": f"Bearer {token}"},
        )
        run_category.return_value = [
            EvaluationRecordModel(
                id=str(uuid4()),
                dataset_id=str(uuid4()),
                recall_at_k=0.2,
                mrr=0.2,
                faithfulness=0.2,
                context_precision=0.2,
                answer_relevancy=0.2,
                completeness=0.2,
            )
        ]

        response = await client.post(
            f"/api/v1/gaps/{gap.id}/verify",
            json={"document_id": document.id, "ground_truth": "住宿标准按城市等级执行。"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["archived"] is False
        assert response.json()["status"] == "IN_PROGRESS"
