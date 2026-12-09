# Entry 123 - Retrieval with Distractor Documents

Date: 2026-12-09

## Configuration

- Embedding model: amazon.titan-embed-text-v2:0
- Database: Temporary SQLite
- Original documents: 4
- Distractor documents: 4
- Total documents: 8
- Total questions: 8

## Distractor Documents

- S3 Lifecycle Rules
- Azure App Configuration
- Terraform Plan
- Kubernetes Deployment

## Results

- Hit Rate@1: 1.00
- Hit Rate@3: 1.00
- Mean Reciprocal Rank: 1.00
- Mean retrieval latency: 1441.9 ms

## Comparison with Entry 122

- Documents increased from 4 to 8.
- All original questions remained unchanged.
- Retrieval accuracy remained unchanged.
- Observed mean latency decreased by 8.7%.

## Findings

All eight questions retrieved the expected document
in first place despite the addition of semantically
related distractor documents.

No retrieval algorithm changes were required.

## Limitations

- Small evaluation dataset
- Short synthetic documents
- Limited distractor complexity
- No unsupported-question testing
- No answer generation evaluation
- Insufficient latency samples to establish a trend

## Next Step

Evaluate unsupported questions and determine whether
the retrieval system can recognize when its knowledge
base lacks relevant information.
