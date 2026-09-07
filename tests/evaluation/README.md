# Evaluation Datasets

This directory contains the project-maintained regression datasets for the Enterprise Knowledge Copilot RAG system.

## Data provenance and validity boundary

| Dataset | Size | Purpose | Current label status |
|---------|-----:|---------|----------------------|
| `golden_dataset.jsonl` | 35 | End-to-end business QA, document-level retrieval, generation and out-of-scope regression | Project-curated, source-controlled labels; **not independently reviewed human gold** |
| `chunking_dataset.jsonl` | 26 | Evidence-level chunking regression for paragraphs, lists, tables, headings and PDF layout | Project-curated evidence locators; **not independently reviewed human gold** |
| `query_variants_dataset.jsonl` | 12 (4 topics × 3 variants) | Canonical/paraphrase/typo retrieval robustness and topic-cluster bootstrap smoke | Project-curated robustness cases; **not independently reviewed human gold** |
| `rag_topics_100.jsonl` | 300 queries (100 topics × 3 variants) | Resume-focused retrieval and end-to-end RAG benchmark: 40 single-document, 20 multi-document, 15 table/list, 10 ambiguous, 10 out-of-scope and 5 conflict topics | Deterministic draft grounded in the 32-document demo corpus; **pending independent review** |
| `langgraph_intent_routes_125.jsonl` | 125 | `chat`/`knowledge`/`ambiguous`/`action_required` routing, including safety-critical boundaries | Deterministic draft; **pending independent review** |
| `document_grading_120.jsonl` | 120 | Document Grading `pass`/`rewrite`/`fallback` decisions | Deterministic controlled-context draft; **pending independent review** |
| `faithfulness_citation_100.jsonl` | 100 | Grounded, unsupported, numeric/date, invalid-citation and wrong-citation detection | Deterministic adversarial draft; **pending independent review** |
| `multi_agent_capability_routes_120.jsonl` | 120 | `rag_fast`/`ops`/`quality`/`multi_agent` capability routing | Deterministic draft; **pending independent review** |
| `multi_agent_simple_60.jsonl` | 60 | Fast-path quality, latency, LLM-call and Token comparison | Deterministic draft; **pending independent review** |
| `multi_agent_complex_40.jsonl` | 40 | Multi-step completion, dependency/parallel scheduling, approval and checkpoint recovery | Deterministic task-contract draft; **pending independent review** |

These files are separate test views, not a claim that every row is an independent human-labeled question.
The resume-focused files are created by `scripts/generate_resume_eval_datasets.py`; its validation checks exact
counts, unique IDs, three stable variants per topic, qrel/evidence closure, label provenance, file hashes and that
each positive evidence phrase occurs in the referenced TXT/MD/DOCX/PDF source. This establishes reproducibility,
but it is not a substitute for independent domain review. `scripts/seed_demo.py` imports the 32 source documents
and the older checked-in cases; it does not turn draft judgments into human gold. Therefore:

- call these files the **project business regression set**, not a 100-item human gold set;
- do not treat demo seeding, dry runs, dashboard seed values or historical demo reports as measured quality;
- before claiming "human-labeled" results, record an independent review of every question, answer, qrel and
  evidence locator, then version the reviewed snapshot and its SHA-256.

## Directory Structure

```
tests/evaluation/
├── README.md                  # This file
└── datasets/
    ├── golden_dataset.jsonl   # 35 end-to-end business regression cases
    ├── chunking_dataset.jsonl # 26 evidence-level chunking cases
    ├── query_variants_dataset.jsonl # 12 query variants grouped into 4 topics
    ├── rag_topics_100.jsonl   # 100 topics × canonical/paraphrase/typo
    ├── langgraph_intent_routes_125.jsonl
    ├── document_grading_120.jsonl
    ├── faithfulness_citation_100.jsonl
    ├── multi_agent_capability_routes_120.jsonl
    ├── multi_agent_simple_60.jsonl
    ├── multi_agent_complex_40.jsonl
    └── resume_eval_manifest.json # counts, corpus keys, SHA-256 and review state
```

## Resume evaluation draft workflow

Generate all seven resume-focused datasets and refresh their manifest:

```powershell
.venv\Scripts\python.exe scripts\generate_resume_eval_datasets.py
```

Verify that the checked-in JSONL files are deterministic, match the manifest and still point to evidence in the
current demo corpus:

```powershell
.venv\Scripts\python.exe scripts\generate_resume_eval_datasets.py --check
.venv\Scripts\python.exe -m pytest tests\unit\test_resume_eval_datasets.py -q
```

For formal measurements, use only the 100 canonical rows as the primary point estimate. Treat canonical,
paraphrase and typo as one Topic cluster and use Topic Cluster Bootstrap when all 300 rows are analyzed. Before
using wording such as “human-labeled” or publishing resume numbers, a reviewer must verify each canonical answer,
document qrel and evidence locator, confirm the two variants preserve intent, adjudicate the five deliberate
document-conflict topics, and freeze a new reviewed manifest with its SHA-256.

## Golden Dataset Format

Each line in `golden_dataset.jsonl` is a JSON object with the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique identifier (e.g., `eval-001`) |
| `category` | string | Test category: `hr`, `finance`, `it`, `general`, `edge_case` |
| `difficulty` | string | Difficulty level: `easy`, `medium`, `hard` |
| `question` | string | The user question in Chinese |
| `ground_truth` | string | Expected correct answer |
| `expected_keywords` | list[str] | Keywords that should appear in a correct answer |
| `expected_documents` | list[str] | Relevant document keys for retrieval evaluation (empty = out-of-scope/no-answer case) |
| `topic_id` | string | Optional independent question-family ID; variants sharing it are cluster-bootstrapped together |
| `query_variant` | string | Optional variant label such as `canonical`, `paraphrase`, `typo`, `ambiguous` |

### Current `golden_dataset.jsonl` categories

| Category | Count | Topics |
|----------|-------|--------|
| `hr` | 6 | 假期、考勤、入离职 |
| `it` | 6 | 账号、设备、VPN 与安全服务 |
| `finance` | 5 | 报销、差旅与财务流程 |
| `general`, `edge_case` | 4 + 4 | 通用问答、模糊/多跳/超出语料 |
| Other business categories | 10 | 工程、采购、安全、办公场所、客户成功、知识运营 |

## Public benchmark positioning

Use public data to validate retrieval choices, and retain the local business set for project-specific behavior:

| Layer | Dataset | Valid conclusion |
|-------|---------|------------------|
| Public primary | [`mteb/T2Retrieval`](https://huggingface.co/datasets/mteb/T2Retrieval), full 118,605-document corpus + seeded 100-query/qrels sample | Dense-only vs BM25-only vs Hybrid+RRF vs Hybrid+RRF+Qwen3-Rerank retrieval quality; this is a project sampled benchmark, not an official MTEB submission |
| Public smoke | [`mteb/T2Reranking`](https://huggingface.co/datasets/mteb/T2Reranking), fixed per-query candidate pools | Model/API wiring and candidate reranking diagnostics only; **not an official full-corpus MTEB retrieval score** |
| Project business regression | The 35 + 26 checked-in cases above | Answer quality, no-answer behavior, evidence/chunk quality, ACL leakage and project latency |
| Project robustness smoke | 12 variants grouped into 4 topics | Paraphrase/typo sensitivity and topic-cluster bootstrap diagnostics; not an independent significance dataset |

The public retrieval datasets do not contain this project's answer ground truth or ACL model, so they cannot
substitute for faithfulness, answer correctness, refusal or tenant-isolation evaluation.

Run the bounded candidate-pool smoke check with:

```powershell
.venv\Scripts\python.exe scripts\hf_t2_reranking_eval.py --limit 100
```

Its JSON output deliberately records
`evaluation_scope=candidate_pool_smoke_not_official_full_corpus_mteb`. Resume-grade public retrieval numbers
must come from the full `T2Retrieval` corpus with a pinned dataset revision and an identical seeded query/qrel
sample and top-k configuration across all four strategies.

Run the formal full-corpus, 100-query sampled benchmark with:

```powershell
.venv\Scripts\python.exe scripts\hf_t2_retrieval_eval.py `
  --query-count 100 `
  --seed 42 `
  --max-doc-chars 1600 `
  --metric-k 5 `
  --secondary-metric-k 10 `
  --output runs/public_eval/t2-retrieval-20260817T123858Z.json
```

The tracked result, complete @5/@10 metrics, paired confidence intervals, hashes and limitations are recorded
in [`docs/evaluation-results/T2_RETRIEVAL.md`](../../docs/evaluation-results/T2_RETRIEVAL.md). The registered
run searched the complete corpus but evaluated only 100 sampled queries; do not describe it as a full-query or
official MTEB result. Its reranking stage is DashScope `qwen3-rerank`, not a local CrossEncoder.

## How to Use the Dataset

### Preferred: project Baseline/Candidate quantification

Capture the same dataset once before and once after one controlled change. Give the two artifacts unique
`--experiment-label` values even when both use `standard`, require a cold answer cache, then finalize them with
paired bootstrap（`auto` 在 `topic_id` 重复时按问题族重采样，否则按 query）：

```powershell
.venv\Scripts\python.exe scripts\quant_eval.py --strategy standard `
  --experiment-label baseline --require-cold --out runs/my-change/baseline.json
.venv\Scripts\python.exe scripts\quant_eval.py --strategy standard `
  --experiment-label candidate --require-cold --out runs/my-change/candidate.json
.venv\Scripts\python.exe scripts\project_quant.py --run-dir runs/my-change `
  --baseline baseline --candidate candidate --judge --bootstrap-unit auto
```

`comparison.json` is the audit artifact: it pins dataset/model/Git/cache/retrieval provenance and reports
candidate-minus-baseline Delta with a query-level paired 95% bootstrap CI. A mean increase whose CI crosses zero
is inconclusive. Dataset SHA or case-set mismatches return a non-zero exit code. Run the 26-case evidence dataset
in a separate directory; never subtract means across the 35-case and 26-case datasets.

### Project business retrieval ablation

To isolate the retrieval stages without answer-generation variance, run all four strategies against the same
business qrels. This is an evaluation-only entry point; production retrieval remains Hybrid:

```powershell
.venv\Scripts\python.exe scripts\business_retrieval_ablation.py `
  --user-id <evaluation-principal-uuid> `
  --out runs/my-ablation/business_retrieval.json `
  --bootstrap-samples 5000 --bootstrap-seed 42 --bootstrap-unit auto `
  --require-success --require-rerank-backend dashscope
```

The artifact contains Dense-only, BM25-only, Hybrid+RRF and Hybrid+RRF+Rerank rankings, absolute IR metrics,
adjacent-stage paired comparisons, ACL principal, dataset/model/Git/retrieval provenance and actual rerank backend.
Its latency is explicitly diagnostic because caches and strategy order are not controlled. Recompute statistics
without repeating retrieval using `--recompare <artifact> --out <new-artifact>`.

### Upload via API

Load all test cases into the evaluation system:

```bash
# Read each line and POST to the datasets endpoint
while IFS= read -r line; do
  question=$(echo "$line" | jq -r '.question')
  ground_truth=$(echo "$line" | jq -r '.ground_truth')
  expected_docs=$(echo "$line" | jq -c '.expected_documents')

  curl -X POST http://localhost:8000/api/v1/evaluation/datasets \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "{
      \"question\": \"$question\",
      \"ground_truth\": \"$ground_truth\",
      \"expected_documents\": $expected_docs
    }"
done < tests/evaluation/datasets/golden_dataset.jsonl
```

### 2. Run Evaluation

Trigger a full evaluation run against the uploaded dataset:

```bash
curl -X POST http://localhost:8000/api/v1/evaluation/run \
  -H "Authorization: Bearer $TOKEN"
```

The system will:
1. Load all dataset entries
2. Query the RAG engine for each question
3. Compare retrieved documents against expected documents
4. Score the generated answer against ground truth
5. Return per-question and aggregate metrics

### 3. View Results

```bash
# View aggregate dashboard metrics
curl http://localhost:8000/api/v1/evaluation/dashboard \
  -H "Authorization: Bearer $TOKEN"

# View evaluation history
curl http://localhost:8000/api/v1/evaluation/history?limit=20 \
  -H "Authorization: Bearer $TOKEN"
```

## How to Add New Test Cases

1. Open `datasets/golden_dataset.jsonl` in a text editor.

2. Append a new JSON object on a single line:

```json
{"id": "eval-036", "category": "hr", "difficulty": "easy", "question": "新问题", "ground_truth": "标准答案", "expected_keywords": ["关键词1", "关键词2"], "expected_documents": ["document_key"]}
```

3. Follow the naming convention: `eval-NNN` with sequential numbering.

4. Set `expected_documents` to the relevant filename stems/document keys. Use an empty list `[]` only for an intentional out-of-scope/no-answer case.

5. After adding cases, re-upload the dataset and run evaluation to include them in the next run.

### Guidelines for Writing Test Cases

- **ground_truth** should be a complete, factual answer that a human expert would give.
- **expected_keywords** should capture the essential terms -- used for quick answer relevancy checks.
- **difficulty** levels:
  - `easy`: Single-hop, direct lookup from a single policy section.
  - `medium`: Requires understanding or combining information from one policy.
  - `hard`: Multi-hop reasoning, ambiguous queries, or out-of-scope detection.
- Include negative/edge cases (out-of-scope, ambiguous) to test the system's fallback behavior.

## How to Run Evaluation via API

The evaluation API has four endpoints:

### POST /api/v1/evaluation/datasets

Create a single evaluation dataset entry.

```bash
curl -X POST http://localhost:8000/api/v1/evaluation/datasets \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "公司年假政策是什么？",
    "ground_truth": "入职满一年的员工享有5天带薪年假...",
    "expected_documents": []
  }'
```

### POST /api/v1/evaluation/run

Run evaluation against all uploaded datasets. Returns per-question scores and aggregate metrics.

### GET /api/v1/evaluation/dashboard

Returns aggregate metrics across all evaluation runs.

### GET /api/v1/evaluation/history?limit=20

Returns the most recent evaluation records with per-question breakdowns.

## Metrics Explained

The evaluation system measures four key dimensions of RAG quality:

### Retrieval Metrics

#### Recall@K

Measures whether the expected documents appear in the top-K retrieved results.

```
Recall@K = (number of expected docs found in top-K) / (total expected docs)
```

- **Range**: 0.0 to 1.0
- **Interpretation**: 1.0 means all expected documents were retrieved. 0.0 means none were found.
- **Why it matters**: If the retriever misses the right documents, the LLM cannot generate a correct answer regardless of its capability.

#### MRR (Mean Reciprocal Rank)

Measures how early the first relevant document appears in the ranked results.

```
MRR = 1 / rank of first relevant document
```

- **Range**: 0.0 to 1.0
- **Interpretation**: 1.0 means the relevant doc is ranked first. 0.5 means it is second. 0.0 means no relevant doc was found.
- **Why it matters**: Higher-ranked relevant documents lead to better context for answer generation.

#### Retrieval Score Average (diagnostic)

`retrieval_score_avg` is the average backend score of the top-5 retrieved chunks. Its scale depends on the
retrieval/rerank backend, so it is not a precision metric, has no universal 0-1 interpretation and is not gated.

The separate generation metric `context_precision` is produced by LLM-as-judge and estimates whether supplied
chunks are relevant to the question; that 0-1 metric is gated.

- **Retrieval score range**: backend-dependent; compare only within the same scoring pipeline.
- **Judge context-precision range**: 0.0 to 1.0; higher means the supplied chunks are more relevant.
- **Why it matters**: Noisy chunks can degrade answer quality, but raw backend score alone does not prove relevance.

### Generation Metrics

#### Faithfulness

Measures whether the generated answer is grounded in the retrieved context (no hallucination).

- **Range**: 0.0 to 1.0
- **Interpretation**: 1.0 means every claim in the answer is supported by the retrieved context. Lower values indicate hallucinated content.
- **Why it matters**: Faithfulness is critical for enterprise applications where incorrect information can have legal or compliance implications.

#### Answer Relevancy

Measures how well the generated answer addresses the user's question, compared against the ground truth.

- **Range**: 0.0 to 1.0
- **Interpretation**: 1.0 means the answer fully addresses the question with correct information. Lower values indicate the answer is off-topic or incomplete.
- **Why it matters**: Even a faithful answer is useless if it does not actually answer the question asked.

### Target Thresholds

| Metric | Target | Minimum Acceptable |
|--------|--------|--------------------|
| Recall@5 | >= 0.90 | >= 0.75 |
| MRR | >= 0.80 | >= 0.65 |
| Context Precision | >= 0.75 | >= 0.55 |
| Faithfulness | >= 0.85 | >= 0.70 |
| Answer Relevancy | >= 0.80 | >= 0.60 |

### Interpreting Results

- **Low Recall but high Context Precision**: The retriever is selective but misses some relevant documents. Consider expanding the search or adding more document variants.
- **High Recall but low Faithfulness**: The retriever finds relevant docs but the LLM hallucinates. Check prompt engineering and add stricter grounding instructions.
- **Low MRR**: Relevant documents exist but are ranked too low. Tune the reranker or adjust hybrid search weights.
- **Low Answer Relevancy with high Faithfulness**: The LLM faithfully answers from context but not the question asked. Review intent analysis and query rewriting nodes.

## CI Integration

To integrate evaluation into CI/CD:

```yaml
# Example GitHub Actions step
- name: Run RAG Evaluation
  run: |
    # baseline.json comes from the pinned reference commit; candidate.json is
    # captured by the candidate job with the same dataset/corpus/model/cache policy.
    python scripts/project_quant.py --run-dir runs/ci \
      --baseline baseline --candidate candidate
```
