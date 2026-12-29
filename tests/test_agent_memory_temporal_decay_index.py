import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_memory_temporal_decay_index import (
    MemoryIndexError,
    MemoryRecord,
    TemporalMemoryIndex,
    compute_retention,
)
from agent_memory_temporal_decay_index.cli import main


class TestAgentMemoryTemporalDecayIndex(unittest.TestCase):
    def test_ebbinghaus_decay_decreases_with_age(self):
        rec = MemoryRecord("m1", "User prefers dark mode", kind="episodic", created_at=0.0, last_accessed_at=0.0, importance=0.5)
        r_fresh = compute_retention(rec, now=0.0)
        r_day = compute_retention(rec, now=24.0)
        r_week = compute_retention(rec, now=168.0)
        self.assertAlmostEqual(r_fresh, 1.0)
        self.assertGreater(r_fresh, r_day)
        self.assertGreater(r_day, r_week)

    def test_access_reinforcement_boosts_retention(self):
        idx = TemporalMemoryIndex()
        idx.add("Use strict typing", kind="episodic", now=0.0, memory_id="m_plain")
        idx.add("Use strict typing", kind="episodic", now=0.0, memory_id="m_hot")
        idx.reinforce("m_hot", now=10.0)
        idx.reinforce("m_hot", now=20.0)
        r_plain = compute_retention(idx._records["m_plain"], now=60.0)
        r_hot = compute_retention(idx._records["m_hot"], now=60.0)
        self.assertGreater(r_hot, r_plain)

    def test_conflict_supersedes_older_subject_predicate(self):
        idx = TemporalMemoryIndex()
        m1 = idx.add("Database host is localhost", kind="semantic", subject="db", predicate="host", now=0.0)
        m2 = idx.add("Database host is prod-db.internal", kind="semantic", subject="db", predicate="host", now=5.0)
        hits = idx.search("database host", now=10.0)
        self.assertEqual([h.record.memory_id for h in hits], [m2.memory_id])
        all_hits = idx.search("database host", now=10.0, include_superseded=True)
        self.assertEqual(len(all_hits), 2)
        self.assertEqual(idx._records[m1.memory_id].superseded_by, m2.memory_id)

    def test_prune_removes_superseded_and_decayed(self):
        idx = TemporalMemoryIndex()
        idx.add("Old preference", kind="episodic", subject="ui", predicate="theme", now=0.0, importance=0.1, memory_id="old")
        idx.add("New preference", kind="semantic", subject="ui", predicate="theme", now=10.0, importance=0.9, memory_id="new")
        idx.add("Fleeting log", kind="episodic", now=0.0, importance=0.0, memory_id="fleeting")
        pruned = idx.prune(now=200.0, min_retention=0.15)
        self.assertIn("old", pruned)
        self.assertIn("fleeting", pruned)
        self.assertNotIn("new", pruned)

    def test_invalid_inputs_raise_memory_index_error(self):
        idx = TemporalMemoryIndex()
        with self.assertRaises(MemoryIndexError):
            idx.add("", kind="episodic")
        with self.assertRaises(MemoryIndexError):
            idx.add("ok", kind="procedural")
        with self.assertRaises(MemoryIndexError):
            idx.reinforce("missing", now=1.0)
        with self.assertRaises(MemoryIndexError):
            idx.search("  ", now=1.0)

    def test_cli_demo_and_input_file(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo = json.loads(buf.getvalue())
        self.assertEqual(demo["hits"][0]["memory_id"], "m2")
        self.assertIn("m1", demo["pruned_ids"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem.json"
            p.write_text(json.dumps({
                "now": 5.0,
                "query": "python version",
                "records": [{"memory_id": "py", "content": "Python version is 3.12", "kind": "semantic", "now": 0.0}],
            }), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["hits"][0]["memory_id"], "py")
