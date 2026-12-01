"""Fixed-prompt helpers for Grounding DINO: pack class names into <=256-token chunks."""

MAX_TEXT_LEN = 256  # Grounding DINO text limit, including [CLS] and [SEP]


def chunk_names(token_counts, max_len=MAX_TEXT_LEN):
    """Greedily pack consecutive class names into chunks.

    token_counts[i] is the wordpiece count of "name_i ." (no special tokens).
    Returns a list of lists of class indices; each chunk fits in max_len with [CLS]/[SEP].
    """
    chunks, cur, used = [], [], 2
    for i, n in enumerate(token_counts):
        if n + 2 > max_len:
            raise ValueError(f"class {i} alone needs {n + 2} tokens > {max_len}")
        if used + n > max_len:
            chunks.append(cur)
            cur, used = [], 2
        cur.append(i)
        used += n
    if cur:
        chunks.append(cur)
    return chunks


def token_spans(token_counts, chunk):
    """(start, end) token spans of each class's name tokens (dot excluded) inside one chunk.

    Position 0 is [CLS]. Each "name ." contributes n tokens, the last being the dot.
    """
    spans, pos = [], 1
    for i in chunk:
        spans.append((pos, pos + token_counts[i] - 1))
        pos += token_counts[i]
    return spans


def merge_chunk_detections(per_chunk):
    """Concatenate (boxes, scores, class_ids) lists from every chunk, ordered by score desc.

    ponytail: no cross-chunk NMS; the caller's normal NMS/top-k step handles overlap.
    """
    rows = [(s, b, c) for boxes, scores, cls in per_chunk for b, s, c in zip(boxes, scores, cls)]
    rows.sort(key=lambda r: -r[0])
    return [r[1] for r in rows], [r[0] for r in rows], [r[2] for r in rows]
