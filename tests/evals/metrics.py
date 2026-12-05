
def hit_at_k(expected_title, retrieved_titles, k):
    """Return 1 if the correct document is in the top K."""
    return int(expected_title in retrieved_titles[:k])


def reciprocal_rank(expected_title, retrieved_titles):
    """Score based on the correct document's rank."""
    for rank, title in enumerate(retrieved_titles, start=1):
        if title == expected_title:
            return 1.0 / rank

    return 0.0


if __name__ == "__main__":
    expected = "S3 Fundamentals"

    retrieved = [
        "Terraform State",
        "S3 Fundamentals",
        "Azure Key Vault"
    ]

    print("Hit Rate@1:", hit_at_k(expected, retrieved, 1))
    print("Hit Rate@3:", hit_at_k(expected, retrieved, 3))
    print("Reciprocal Rank:", reciprocal_rank(expected, retrieved))

    assert hit_at_k(expected, retrieved, 1) == 0
    assert hit_at_k(expected, retrieved, 3) == 1
    assert reciprocal_rank(expected, retrieved) == 0.5

    print("PASS: Evaluation metrics working")
