# Entry 122 - Paraphrased Retrieval Evaluation

Date: 2026-12-07

## Configuration

- Embedding model: amazon.titan-embed-text-v2:0
- Database: Temporary SQLite
- Documents: 4
- Original questions: 4
- Paraphrased questions: 4
- Total questions: 8

## Results

- Hit Rate@1: 1.00
- Hit Rate@3: 1.00
- Mean Reciprocal Rank: 1.00
- Mean retrieval latency: 1579.0 ms

## Findings

All eight questions retrieved the expected document
in first place.

Changing question wording did not reduce retrieval
quality within this controlled dataset.

## Limitations

- Small evaluation dataset
- Distinct document topics
- No difficult distractor documents
- No unsupported-question testing
- No answer generation evaluation
- Limited latency measurements

## Next Step

Introduce semantically similar distractor documents
and measure their impact on retrieval quality.
