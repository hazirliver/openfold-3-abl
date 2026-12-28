"""Exercise overlap and launch attribution on a tiny in-memory CUPTI export."""

import sqlite3
import unittest

from scripts.openbind.profiling import timeline_blocks
from scripts.openbind.profiling import timeline_sql as panel


class Trace(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
        CREATE TABLE StringIds (id, value);
        INSERT INTO StringIds VALUES (1,'ncclKernel'),(2,'gemm');
        CREATE TABLE NVTX_EVENTS (start, end, globalTid, text, textId);
        INSERT INTO NVTX_EVENTS VALUES
          (10,12,1,'u233/r3/ema',NULL),(110,112,1,'u234/r3/ema',NULL),
          (12,45,1,'u233/r3/run_trunk',NULL),
          (15,25,1,'u233/r3/checkpoint/4/forward',NULL),
          (15,24,1,'aten::linear, seq = 14, sizes = [[32, 2]]',NULL),
          (48,90,1,'u233/r3/backward',NULL),
          (50,68,2,'LinearBackward, stashed seq = 14',NULL),
          (51,65,2,'aten::copy_, sizes = [[4, 5], [4, 5]]',NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid, correlationId);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
          (19,21,1,1),(30,32,1,2),(51,54,2,3),(52,53,2,4),(70,71,5,5);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
          (start, end, globalPid, correlationId, deviceId, shortName);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
          (20,40,0,1,0,2),(30,50,0,2,0,1),(51,61,0,3,0,2),
          (74,76,0,5,0,1),(100,120,0,7,0,2);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY
          (start,end,globalPid,correlationId,deviceId,copyKind,bytes);
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (54,64,0,4,0,8,256);
        """)

    def test_clipped_intervals_and_stream_unions(self):
        row = panel.extract(self.db, 3, 233, 233)
        self.assertEqual(
            row["wall_ns"],
            dict(no_activity=45, nccl_only=12, other_only=33, overlap=10),
        )
        self.assertEqual(row["calls"], dict(kernel=5, copy=1))
        self.assertEqual(row["duration_ns"], dict(kernel=62, copy=10))
        self.assertEqual(
            row["kernel_phase_ns"],
            {
                "checkpoint/forward": 20,
                "run_trunk": 20,
                "autograd": 10,
                "no_api": 10,
                "untagged": 2,
            },
        )
        self.assertEqual(row["autograd_sources_ns"], {"aten::linear": 10})
        self.assertEqual(row["copy_scopes_ns"], {"copy_[[4, 5], [4, 5]]": 20})
        self.assertEqual(sum(row["gap_ns"].values()), 45)
        self.assertEqual(row["checkpoint_pairs_ns"], [[233, 4, 20, 0]])
        self.assertEqual(
            row["compute_coverage_ns"],
            dict(launch_thread=20, autograd_node=10, unmarked=10),
        )

    def test_nested_module_in_recompute_is_excluded_from_backward(self):
        self.db.executescript("""
            INSERT INTO NVTX_EVENTS VALUES
              (49,69,2,'u233/r3/checkpoint/4/recompute',NULL),
              (51,64,2,'u233/r3/aux_heads',NULL);
        """)
        row = panel.extract(self.db, 3, 233, 233)
        self.assertEqual(row["nested_replay_ns"], {"LinearBackward": 10})
        self.assertEqual(row["backward_outside_replay_ns"], {})

    def test_engine_only_uses_launch_thread_and_does_not_invent_forward(self):
        self.db.execute("DELETE FROM NVTX_EVENTS WHERE text LIKE 'LinearBackward%'")
        label = (
            "autograd::engine::evaluate_function: "
            "torch::autograd::AccumulateGrad, op_id = 5"
        )
        for thread in (1, 2):
            self.db.execute(
                "INSERT INTO NVTX_EVENTS VALUES (49, 68, ?, ?, NULL)", (thread, label)
            )
            row = panel.extract(self.db, 3, 233, 233)
            expected = {"torch::autograd::AccumulateGrad": 10} if thread == 2 else {}
            self.assertEqual(row["engine_only_ns"], expected)
            self.assertEqual(row["backward_nodes_ns"], expected)
            self.assertEqual(row["autograd_sources_ns"], {})

    def test_named_compute_without_sequence_does_not_invent_node(self):
        self.db.execute("DELETE FROM NVTX_EVENTS WHERE text LIKE 'LinearBackward%'")
        row = panel.extract(self.db, 3, 233, 233)
        self.assertEqual(row["extra_ops_ns"], {"aten::copy_": 10})
        self.assertEqual(row["backward_nodes_ns"], {})
        self.assertEqual(
            row["compute_coverage_ns"]["named_op_with_backward_enclosure"], 10
        )

    def test_owner_nesting_and_duplicate_closures(self):
        events = [
            (10, 30, 1, "u233/r3/run_trunk"),
            (11, 27, 1, "u233/r3/pairformer_stack"),
            (12, 15, 1, "u233/r3/checkpoint/31/forward"),
            (16, 18, 1, "u233/r3/checkpoint/32/forward"),
            (19, 22, 2, "u233/r3/checkpoint/33/forward"),
            (30, 50, 3, "u233/r3/checkpoint/31/recompute"),
        ]
        self.assertEqual(
            timeline_blocks.ownership(events, 3),
            [
                [3, 233, 31, "pairformer_stack", 0],
                [3, 233, 32, "pairformer_stack", 1],
                [3, 233, 33, "unknown", 0],
            ],
        )
        with self.assertRaises(ValueError):
            timeline_blocks.ownership(events + [events[2]], 3)

    def test_ambiguous_lineage_and_correlation(self):
        self.db.execute(
            "INSERT INTO NVTX_EVENTS VALUES (16,24,1,'aten::mm, seq = 14',NULL)"
        )
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (17,18,1,1)")
        row = panel.extract(self.db, 3, 233, 233)
        self.assertEqual(row["autograd_sources_ns"], {"ambiguous": 10})
        self.assertEqual(row["ambiguous_correlations"], 1)
        self.assertEqual(row["kernel_phase_ns"]["no_api"], 30)
        self.assertEqual(row["untagged_host_phase_ns"], {"backward": 2, "unmarked": 30})
        self.assertEqual(row["kernel_phase_ns"]["untagged"], 2)

    def test_missing_timeline_and_two_devices_fail(self):
        with self.assertRaises(ValueError):
            panel.extract(self.db, 0, 233, 233)
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET deviceId=1")
        with self.assertRaises(ValueError):
            panel.extract(self.db, 3, 233, 233)

    def test_modern_sequence_and_forward_name(self):
        self.db.execute(
            "UPDATE NVTX_EVENTS SET text='LinearBackward0, seq = 14, op_id = 4'"
            " WHERE text LIKE 'LinearBackward%'"
        )
        self.db.execute(
            "INSERT INTO NVTX_EVENTS VALUES (15,24,1,'GeneratedBackward, seq = 1',NULL)"
        )
        row = panel.extract(self.db, 3, 233, 233)
        self.assertEqual(row["backward_nodes_ns"], {"LinearBackward0": 10})
        self.assertEqual(row["autograd_sources_ns"], {"aten::linear": 10})
        self.assertEqual(row["copy_context_ns"][0][0][1], "LinearBackward0")
