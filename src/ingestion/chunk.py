import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")


def chunk_fixed(text: str, chunk_size: int = 500, overlap: int = 0) -> list[str]:
    """v0: split every N tokens. No respect for sentences, sections, or code blocks."""
    tokens = _enc.encode(text)
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        if window:
            chunks.append(_enc.decode(window))
    return chunks