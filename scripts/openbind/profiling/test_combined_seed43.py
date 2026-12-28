"""Run the audited control-first Slurm rehearsal and check the first draw."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import combined_seed43 as trial
from scripts.openbind.profiling import test_tpf_overlap_seed_stage as previous


class CombinedSeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.plan = trial.build(cls.root)
        subprocess.run(
            ["bash", "run_pair.sh", "dry"],
            cwd=cls.root,
            check=True,
            capture_output=True,
        )
        cls.ledger = (cls.root / "submission/ids").read_text().splitlines()

    test_roles = previous.Stage.test_roles

    def test_seed_counts_and_reference_compatibility(self):
        self.assertEqual(self.plan["parent_job"], 9662)
        self.assertEqual(
            self.plan["manifests"]["candidate/core"], trial.combined.smoke.CORE
        )
        result = subprocess.run(
            [sys.executable, "-BS", "-"],
            cwd=self.root / "candidate/src",
            input="""
from scripts.openbind.profiling import combined_optimizer as worker
from scripts.openbind.profiling import stack_dual_seed_pair as pair
from scripts.openbind.profiling import stack_seed_evidence as proof
from scripts.openbind.profiling import rerun
from unittest.mock import patch
from pathlib import Path
import unittest
p=pair.graph.read(Path("../../plan.json"))
case=unittest.TestCase()
pair.validate_plan(p)
for bad in (dict(optimizer_prefix_job=9799),dict(receiver_loop=False),
            dict(train_seed=42),dict(changes={}),dict(patch_sha256="0"*64)):
    with case.assertRaises(ValueError):
        pair.validate_plan(p|bad)
base=proof.project(proof._ARCHIVE)
calls=base|worker.FIRST|{worker.BATCH_CALL:12,rerun.INDEX_CALL:24,rerun.CLIP_CALL:1}
case.assertEqual(worker.counts(calls,True)["first_index_calls"],24)
path=Path.cwd().parents[2]/"profiling"/"private"/"candidate"/"runs"/"compare-turbo-768-10123"
def dispatch(record):
    with patch.object(proof,"_read",side_effect=[proof._ARCHIVE,record.copy()]), \\
         patch.object(proof,"_chunks",return_value=[]), \\
         patch.object(proof,"_heights",return_value=[]):
        return proof.receiver_evidence(p,path)
case.assertEqual(dispatch(calls), (base,[]))
for key in (*worker.FIRST, worker.BATCH_CALL, rerun.INDEX_CALL, rerun.CLIP_CALL):
    with case.assertRaises(ValueError):
        dispatch(calls | {key:0})
""",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
