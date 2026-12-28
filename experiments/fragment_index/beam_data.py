"""Local BEAM 100K inputs for the retrieval diagnostic described in BEAM.md."""

import ast
from hashlib import sha256
from io import BytesIO
from pathlib import Path


PATH = Path(__file__).resolve().parents[2] / ".aris" / "fragment37" / "beam.parquet"
SIZE = 5_429_768
SHA256 = "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace"
MESSAGE = "chat.list.element.list.element."


def _questions(raw, annotate):
    # The publisher stores all questions and annotations in one Python literal.
    # Project before literal_eval so unrelated fields never enter the records.
    groups = ast.parse(raw, mode="eval").body
    for group in groups.values:
        for item in group.elts:
            fields = {k.value: v for k, v in zip(item.keys, item.values)}
            question = ast.literal_eval(fields["question"])
            refs = fields.get("source_chat_ids") if annotate else None
            yield question, ast.literal_eval(refs) if refs is not None else None


def _resolve(refs, positions):
    """Map every branch to its complete set of targets, or fail the whole item."""
    if type(refs) is int:
        targets = positions.get(refs, set())
        return targets if len(targets) == 1 else None
    if isinstance(refs, dict) and len(refs) == 2:
        refs = list(refs.values())
    if not isinstance(refs, list) or not refs:
        return None
    result = set()
    for part in refs:
        targets = _resolve(part, positions)
        if not targets:
            return None
        result.update(targets)
    return result


def _conversation(row, annotate, unit):
    docs, positions = [], {}
    for segment in row["chat"]:
        if unit == "segment":
            docs.append([])
        for message in segment:
            if unit == "message":
                docs.append([])
            docs[-1].append(message["content"])
            if annotate:
                positions.setdefault(message["id"], set()).add(len(docs) - 1)
    queries, evidence = [], []
    for question, refs in _questions(row["probing_questions"], annotate):
        queries.append(question)
        if annotate:
            targets = _resolve(refs, positions)
            evidence.append(sorted(targets) if targets else None)
    result = {"docs": docs, "queries": queries}
    if annotate:
        result["evidence"] = evidence
    return result


def load(annotate=False, unit="segment") -> list[dict]:
    """Read all conversations in source order. Only scoring needs annotate=True."""
    if unit not in ("segment", "message"):
        raise ValueError("unit must be 'segment' or 'message'")
    data = PATH.read_bytes()
    if len(data) != SIZE or sha256(data).hexdigest() != SHA256:
        raise ValueError("BEAM 100K file differs from the pinned version in BEAM.md")

    import pyarrow.parquet as pq

    columns = [MESSAGE + "content", "probing_questions"]
    if annotate:
        columns.append(MESSAGE + "id")
    rows = pq.ParquetFile(BytesIO(data)).read(columns=columns).to_pylist()
    return [_conversation(row, annotate, unit) for row in rows]
