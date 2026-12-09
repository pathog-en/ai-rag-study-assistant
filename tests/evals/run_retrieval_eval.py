
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / "app" / ".env")

sys.path.insert(0, str(ROOT / "app"))

from metrics import hit_at_k, reciprocal_rank


def run_evaluation():
    dataset_path = ROOT / "tests" / "evals" / "golden_cases.json"

    with open(dataset_path, encoding="utf-8-sig") as f:
        dataset = json.load(f)

    with tempfile.TemporaryDirectory() as tmp:
        # Configure isolation BEFORE importing database modules.
        os.environ["SQLITE_PATH"] = str(
            Path(tmp) / "evaluation.db"
        )
        os.environ["DB_MODE"] = "sqlite"
        os.environ["USE_BEDROCK"] = "true"

        from rag.db import init_db
        from rag.auth import create_user_api_key
        from rag.ingest import ingest_markdown
        from rag.retrieve import retrieve

        init_db()

        user_id, _ = create_user_api_key(
            label="Entry 121 Evaluation User"
        )

        print("Ingesting evaluation documents...")

        for doc in dataset["documents"]:
            ingest_markdown(
                user_id=user_id,
                notebook="eval-121",
                title=doc["title"],
                source="evaluation",
                markdown=doc["content"]
            )

        print("Running retrieval evaluations...\n")

        scores_1 = []
        scores_3 = []
        reciprocal_ranks = []
        latencies = []

        for case in dataset["cases"]:
            start = perf_counter()

            hits = retrieve(
                user_id=user_id,
                notebook="eval-121",
                query=case["question"],
                top_k=len(dataset["documents"])
            )

            elapsed_ms = (perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

            titles = [h["doc_title"] for h in hits]
            expected = case["expected_title"]

            h1 = hit_at_k(expected, titles, 1)
            h3 = hit_at_k(expected, titles, 3)
            rr = reciprocal_rank(expected, titles)

            scores_1.append(h1)
            scores_3.append(h3)
            reciprocal_ranks.append(rr)

            print("Question:", case["question"])
            print("Expected:", expected)
            print("Top result:", titles[0] if titles else "NONE")
            print("Hit@1:", h1, "| Hit@3:", h3)
            print("Reciprocal rank:", round(rr, 3))
            print()

        n = len(dataset["cases"])

        print("=== RAG RETRIEVAL EVALUATION RESULTS ===")
        print("Questions tested:", n)
        print("Hit Rate@1:", round(sum(scores_1) / n, 3))
        print("Hit Rate@3:", round(sum(scores_3) / n, 3))
        print("MRR:", round(sum(reciprocal_ranks) / n, 3))
        print(
            "Mean retrieval latency (ms):",
            round(sum(latencies) / n, 1)
        )

        print("\nEvaluation completed.")


if __name__ == "__main__":
    run_evaluation()


