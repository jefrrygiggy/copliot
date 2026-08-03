"""Opt-in end-to-end + hermetic worker-lifecycle tests.

This package holds TWO kinds of tests:

1. ``test_pipeline_smoke.py::test_worker_lifecycle_*`` - HERMETIC. No live
   cloud. Drives ``consumer_worker.run`` / ``dispatcher_worker.run`` via the
   ``run(stop_event, ...)`` seam with fakes. Collected by the normal suite.
2. ``test_pipeline_smoke.py::test_e2e_pipeline_smoke`` - OPT-IN. Skipped unless
   ``COPILOT_E2E=1`` is set. Uses real RabbitMQ + MinIO + Milvus on the shifted
   compose ports. NOT collected by the normal suite; run explicitly with
   ``COPILOT_E2E=1 pytest tests/e2e``.
"""

from __future__ import annotations

__all__: list[str] = []
