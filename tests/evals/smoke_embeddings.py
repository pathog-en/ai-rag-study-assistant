
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / "app" / ".env")

sys.path.insert(0, str(ROOT / "app"))

# Require real Bedrock embeddings for this test.
os.environ["USE_BEDROCK"] = "true"

from rag.embeddings import embed_texts

text = "Amazon S3 stores data as objects inside buckets."

print("Testing real Bedrock embedding generation...")

vector = embed_texts([text])[0]

assert len(vector) > 0

print("PASS: Bedrock embedding generated")
print("Vector dimensions:", len(vector))
print("Model:", os.getenv(
    "BEDROCK_EMBEDDING_MODEL_ID",
    "amazon.titan-embed-text-v2:0"
))
