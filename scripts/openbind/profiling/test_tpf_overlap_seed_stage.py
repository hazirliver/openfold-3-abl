"""Exercise the staged seed-43 guards without Slurm, CUDA or a compiler."""

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.openbind.profiling import tpf_overlap_seed_stage as stage
from scripts.openbind.profiling.test_graph_depth import replaced
from scripts.openbind.profiling.test_tpf_concurrent_build import ENV


def _roles():
    """Run in the dry checkout. Stop at the last guard before actual work."""
    from scripts.openbind.profiling import stack_joint_pair_rank as worker
    from scripts.openbind.profiling import tpf_concurrent_gate as gate

    base = Path(os.environ["C"])
    trial = os.environ["RUN_KEY"] == "candidate-joint-tiles"
    attempt = Path(os.environ["ATTEMPT"])
    config = base / "runs/compare-turbo-768-10123/runner.yaml"
    (attempt / "run").write_text(str(config.parent))
    case = unittest.TestCase()
    for i in range(8):
        os.environ.update(SLURM_PROCID=str(i), SLURM_LOCALID=str(i))
        case.assertEqual(worker.role(config), (attempt, i, worker.MODES[int(trial)]))
    for bad in (dict(OF3_TRAIN_SEED="42"), dict(PARENT="parent-cueq-384-8051")):
        with patch.dict(os.environ, bad), case.assertRaises(ValueError):
            worker.role(config)

    command = ["concurrent", *gate.ARGS, gate.BODY, "ob0", str(config)]
    with (
        patch.object(gate.build, "run") as build,
        patch.object(gate, "coordinate") as coordinate,
    ):
        for module, args in ((gate.build, []), (gate, command)):
            sys.argv = ["module", *args]
            if trial:
                module.main()
            else:
                with case.assertRaises(ValueError):
                    module.main()
            with (
                patch.dict(os.environ, OF3_TRAIN_SEED="42"),
                case.assertRaises(ValueError),
            ):
                module.main()
        for f in (build, coordinate):
            case.assertEqual(f.call_count, int(trial))
    case.assertNotIn("torch", sys.modules)


class Stage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.ledger = stage.rehearse(cls.root)

    def test_roles(self):
        base = self.root / "candidate"
        self.assertEqual(
            self.ledger,
            [
                "candidate candidate-joint-original 100",
                "candidate candidate-joint-tiles 101",
            ],
        )
        for slot, key in enumerate(stage.KEYS):
            attempt = (base / "plan" / key).read_text().strip()
            env = dict(
                ENV,
                C=str(base),
                PAIR_ROOT=str(self.root),
                ATTEMPT=attempt,
                RUN_KEY=key,
                MODE="off",
                STOP="400",
                ARM="turbo",
                OF3_TRIANGLE_BACKEND="turbo",
                OF3_TRAIN_SEED="43",
                OF3_NODES="1",
                OF3_PER_NODE="8",
                OF3_AUDIT_RANKS="8",
                RUNTIME="8399",
                PARENT="parent-cueq-384-9662",
                TORCHINDUCTOR_COMPILE_THREADS="2",
                SLURM_JOB_ID="10123",
                OF3_OBSERVE=str(self.root / "observations" / key),
            )
            if slot:
                env["OF3_TPF_JOINT"] = attempt + "/joint.local"
            subprocess.run(
                [sys.executable, "-BS", "-"],
                input="from pathlib import Path\nimport sys, os, unittest\n"
                "from unittest.mock import patch\n"
                + inspect.getsource(_roles)
                + "\n_roles()\n",
                cwd=base / "src",
                text=True,
                env=env,
                check=True,
                timeout=15,
            )

    def test_pins(self):
        plan = self.root / "plan.json"
        with self.assertRaises(ValueError):
            stage.build(self.root)
        for field, bad in (
            (stage.DIGEST, "0" * 64),
            (stage.HELPERS, "0" * 64),
            ('"parent_job": 9662', '"parent_job": 8051'),
        ):
            with replaced(plan, field, bad), self.assertRaises(ValueError):
                stage.verify(self.root)
        with patch.object(stage, "SNAPSHOT", "0" * 64), self.assertRaises(ValueError):
            stage.verify(self.root)
        tools = self.root / "candidate/src" / stage.seed.TOOLS
        with (
            replaced(tools / "tpf_concurrent_gate.py", '== "43"', '== "42"'),
            self.assertRaisesRegex(ValueError, "Staged sources differ"),
        ):
            stage.verify(self.root)

    def test_parent_audit(self):
        prior = stage.dual.repeat.prior
        data = stage.audit._load(prior.RECEIPT)
        data["audit768_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "stage"
            root.mkdir()
            receipt = root.parent / "tampered.json"
            receipt.write_text(json.dumps(data))
            with (
                patch.object(prior, "RECEIPT", receipt),
                self.assertRaisesRegex(ValueError, "Changed parent or CPU audit"),
            ):
                stage.build(root)
            self.assertFalse(any(root.iterdir()))


if __name__ == "__main__":
    unittest.main()
