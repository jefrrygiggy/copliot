# Evaluation Golden Dataset

This directory contains the golden dataset and evaluation tooling for the Enterprise Knowledge Copilot RAG system.

## Directory Structure

```
tests/evaluation/
├── README.md                  # This file
└── datasets/
    └── golden_dataset.jsonl   # Golden test cases (20 entries)
```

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
| `expected_documents` | list[dict] | Expected document IDs for retrieval evaluation (empty = any relevant doc) |

### Categories

| Category | Count | Topics |
|----------|-------|--------|
| `hr` | 4 | 年假, 请假, 入职, 离职 |
| `finance` | 4 | 报销, 预算, 发票, 审批流程 |
| `it` | 4 | 设备故障, 账号申请, 密码重置, VPN |
| `general` | 4 | 组织架构, 企业文化, 联系方式, 员工福利 |
| `edge_case` | 4 | Multi-hop, ambiguous, out-of-scope |

## How to Use the Dataset

### 1. Upload via API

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
{"id": "eval-021", "category": "hr", "difficulty": "easy", "question": "新问题", "ground_truth": "标准答案", "expected_keywords": ["关键词1", "关键词2"], "expected_documents": []}
```

3. Follow the naming convention: `eval-NNN` with sequential numbering.

4. Set `expected_documents` to a list of document IDs if you have specific documents that should be retrieved. Use an empty list `[]` if any relevant document is acceptable.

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

#### Context Precision

Measures the average relevance score of the top-5 retrieved documents.

```
Context Precision = average(score of doc_1, ..., score of doc_5)
```

- **Range**: 0.0 to 1.0
- **Interpretation**: Higher values mean the retriever consistently returns high-quality, relevant passages.
- **Why it matters**: Low precision means the LLM receives noisy context, which can degrade answer quality.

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
| Recall@5 | >= 0.80 | >= 0.60 |
| MRR | >= 0.70 | >= 0.50 |
| Context Precision | >= 0.75 | >= 0.55 |
| Faithfulness | >= 0.90 | >= 0.75 |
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
    # Upload dataset
    python scripts/eval_upload.py --dataset tests/evaluation/datasets/golden_dataset.jsonl
    # Run evaluation and check thresholds
    python scripts/eval_run.py --min-recall 0.6 --min-faithfulness 0.75
```
