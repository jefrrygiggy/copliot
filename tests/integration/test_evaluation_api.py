"""Integration tests for Evaluation API — tests API flow against test database."""

import pytest
from httpx import AsyncClient


async def _register_and_login(client: AsyncClient, username: str = "evaluser") -> str:
    await client.post(
        "/api/v1/auth/register",
        json={"username": username, "email": f"{username}@test.com", "password": "password123"},
    )
    login_resp = await client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": "password123"},
    )
    return login_resp.json()["access_token"]


class TestEvaluationDatasets:
    async def test_create_dataset_requires_auth(self, client: AsyncClient) -> None:
        response = await client.post(
            "/api/v1/evaluation/datasets",
            json={"question": "Q", "ground_truth": "A", "expected_documents": []},
        )
        assert response.status_code in (401, 403)

    async def test_create_dataset(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "createuser")
        response = await client.post(
            "/api/v1/evaluation/datasets",
            json={
                "question": "报销流程是什么？",
                "ground_truth": "提交申请单 → 审批 → 财务支付",
                "expected_documents": [{"id": "doc1"}],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["question"] == "报销流程是什么？"
        assert "id" in data

    async def test_list_datasets(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "listevaluser")
        # Create one first
        await client.post(
            "/api/v1/evaluation/datasets",
            json={"question": "Q1", "ground_truth": "A1", "expected_documents": []},
            headers={"Authorization": f"Bearer {token}"},
        )
        response = await client.get(
            "/api/v1/evaluation/datasets",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1


class TestEvaluationRun:
    async def test_run_evaluation(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "runuser")
        # Create a dataset first
        await client.post(
            "/api/v1/evaluation/datasets",
            json={"question": "Test Q", "ground_truth": "Test A", "expected_documents": []},
            headers={"Authorization": f"Bearer {token}"},
        )
        # Run evaluation (may fail without OpenAI key, but should return 200)
        response = await client.post(
            "/api/v1/evaluation/run",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert data["total"] >= 1

    async def test_run_evaluation_empty_dataset(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "emptyrunuser")
        response = await client.post(
            "/api/v1/evaluation/run",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json()["total"] == 0


class TestEvaluationHistory:
    async def test_history(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "histuser")
        response = await client.get(
            "/api/v1/evaluation/history",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestEvaluationDashboard:
    async def test_dashboard(self, client: AsyncClient) -> None:
        token = await _register_and_login(client, "dashuser")
        response = await client.get(
            "/api/v1/evaluation/dashboard",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "recall_at_5" in data
        assert "mrr" in data
        assert "faithfulness" in data
        assert "context_precision" in data
        assert "answer_relevancy" in data
        assert "total_evaluations" in data
        # All zeros for fresh DB
        assert data["total_evaluations"] == 0
