"""Synthetic fixtures only. No network, public benchmark, or trained model needed."""

import unittest
from hashlib import sha256
from io import BytesIO
from unittest.mock import patch

from experiments.fragment_index import beam_data


def conversation(chat, refs):
    batch = []
    for i, ids in enumerate(refs):
        item = {"question": f"q{i}"}
        if ids is not None:
            item["source_chat_ids"] = ids
        batch.append(item)
    return {"chat": chat, "probing_questions": repr({"group": batch})}


class BeamDataTests(unittest.TestCase):
    def test_unannotated_projection_needs_no_ids_or_other_fields(self):
        row = {
            "chat": [[{"role": "a", "content": " one "}, {"role": "b", "content": "two"}], []],
            "probing_questions": (
                "{'z': [{'question': ' z ', 'source_chat_ids': ignored()}], "
                "'a': [{'question': 'a', 'answer': ignored()}, {'question': 'a'}]}"
            ),
        }
        self.assertEqual(
            beam_data._conversation(row, False, "segment"),
            {"docs": [[" one ", "two"], []], "queries": [" z ", "a", "a"]},
        )

    def test_reference_union_is_local_deduplicated_and_uncapped(self):
        messages = [{"id": i, "content": str(i)} for i in range(10, 17)]
        refs = [[16, [11, 10], 11], {"first_event": [10], "second_event": [11]}]
        row = conversation([messages[:2], *[[m] for m in messages[2:]]], refs + [list(range(10, 17))])
        for unit, expected in (
            ("segment", [[0, 5], [0], list(range(6))]),
            ("message", [[0, 1, 6], [0, 1], list(range(7))]),
        ):
            plain = beam_data._conversation(row, False, unit)
            scored = beam_data._conversation(row, True, unit)
            self.assertEqual(scored, {**plain, "evidence": expected})
            self.assertEqual(plain["queries"], ["q0", "q1", "q2"])
            if unit == "message":
                self.assertEqual(plain["docs"], [[str(i)] for i in range(10, 17)])

    def test_partial_missing_or_ambiguous_references_never_score(self):
        chat = [[{"id": 7, "content": "x"}], [{"id": 7, "content": "y"}, {"id": 1, "content": "z"}]]
        row = conversation(chat, [[], [1, 7], [1, 2], [True], [1, []], {"a": [1], "b": []}, None])
        for unit in ("message", "segment"):
            item = beam_data._conversation(row, True, unit)
            self.assertEqual(len(item["queries"]), 7)
            self.assertEqual(item["evidence"], [None] * 7)

    def test_wrong_unit_and_unverified_inputs_fail_before_parsing(self):
        with self.assertRaises(ValueError):
            beam_data.load(unit="word")
        with patch.object(beam_data, "PATH") as path:
            path.read_bytes.return_value = b"x" * beam_data.SIZE
            with self.assertRaises(ValueError):
                beam_data.load()

    def test_nested_parquet_projection(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow is optional for the BEAM diagnostic")
        first = conversation([[{"id": 7, "content": "a", "role": "r"}]], [[7]])
        second = conversation([[{"id": 8, "content": "b", "role": "s"}]], [[7]])
        stream = BytesIO()
        pq.write_table(pa.Table.from_pylist([first, second]), stream)
        data = stream.getvalue()
        with (
            patch.multiple(beam_data, SIZE=len(data), SHA256=sha256(data).hexdigest()),
            patch.object(beam_data, "PATH") as path,
        ):
            path.read_bytes.return_value = data
            self.assertEqual(beam_data.load()[0], {"docs": [["a"]], "queries": ["q0"]})
            self.assertEqual([r["evidence"] for r in beam_data.load(True)], [[[0]], [None]])
