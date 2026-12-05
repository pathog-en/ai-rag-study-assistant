
# Entry 121 — Initial RAG Retrieval Baseline

Date: 2026-12-05

## Configuration

- Embedding model: amazon.titan-embed-text-v2:0
- Embedding dimensions: 1024
- Database: Temporary SQLite database
- Retrieval: Cosine similarity
- Evaluation documents: 4
- Evaluation questions: 4
- Embedding mode: Real Amazon Bedrock
- LLM answer generation: Not evaluated

## Results

| Metric | Result |
|---|---|
| Hit Rate@1 | 1.00 |
| Hit Rate@3 | 1.00 |
| Mean Reciprocal Rank | 1.00 |
| Mean retrieval latency | 1462.9 ms |

## Findings

All four expected documents ranked first.

The evaluation confirmed the basic retrieval pipeline
worked for this controlled dataset.

## Limitations

- Only four questions were evaluated.
- Questions closely matched their source documents.
- Only four documents were available for retrieval.
- No difficult distractor documents were included.
- No unsupported-question handling was evaluated.
- No LLM answer quality or citation accuracy was measured.
- Retrieval latency includes query embedding generation.
- Results are not representative of production accuracy.

## Next Improvements

1. Expand the golden evaluation dataset.
2. Introduce distractor documents and paraphrased questions.
3. Add unsupported-question tests.
4. Compare retrieval quality after architecture changes.
5. Add automated evaluation to CI/CD.
