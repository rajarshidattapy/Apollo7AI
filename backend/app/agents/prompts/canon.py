def canon_section(canon: str) -> str:
    """Facts from earlier episodes, to append to a prompt. Empty for a first episode."""
    if not canon:
        return ""
    return (
        "\n\nSERIES CANON (established in earlier episodes; keep it true and use its "
        f"exact names):\n{canon}\n"
    )
