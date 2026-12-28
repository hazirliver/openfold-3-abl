"""Check the paired build and rank imports using only private CPU fixtures."""

import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.openbind.profiling import tpf_dual_build as dual


def receipts():
    root = dual.rerun.ROOT / "docs/research/profiling/hopper-20261225"
    first = json.loads((root / "tpf-joint-build-768.json").read_bytes())["records"][0]
    second = json.loads((root / "tpf-tri-build-768.json").read_bytes())
    for field in ("job_id", "manifest_sha256", "experiment"):
        del second[field]
    return dict(attention=first | {"pinned": 1}, multiplication=second | {"pinned": 1})


class PairedBuild(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.scratch / "joint"
        self.root.mkdir(mode=0o700)
        self.rows = receipts()
        self.pins = dict(dual.rerun.TPF_JOINT_TEXT)
        self.pins.update(self.rows["multiplication"]["text_sha256"])
        self.enterContext(patch.dict(os.environ, OF3_TPF_JOINT=str(self.root)))
        self.enterContext(patch.object(dual.rerun, "TPF_JOINT_TEXT", self.pins))
        self.addCleanup(dual._multiplication.cache_clear)
        self.built, self.imported = [], []
        for builder in dual.BUILDERS.values():
            self.enterContext(patch.object(builder, "build", self._build))
            self.enterContext(patch.object(builder, "_sources", return_value={}))
        # Run both frozen loaders, stubbing just the CUDA and native entry points.
        self.enterContext(patch.dict(sys.modules, torch=SimpleNamespace()))
        self.enterContext(patch.object(dual.triangle, "_device"))
        self.enterContext(
            patch.object(
                dual.triangle, "_version", return_value=dual.triangle.TOOLS["cuobjdump"]
            )
        )
        self.enterContext(
            patch.object(dual.triangle, "_inspect", lambda path, key: self.pins[key])
        )
        self.enterContext(patch("importlib.util.module_from_spec", self._import))
        self.enterContext(patch("importlib.machinery.ExtensionFileLoader.exec_module"))

    def _build(self, *, folder, expected):
        name = folder.name
        builder = dual.BUILDERS[name]
        self.assertEqual(builder._private(folder), folder)
        self.assertFalse(list(folder.iterdir()))
        self.assertEqual(expected, self.rows[name]["text_sha256"])
        self.built.append(name)
        hashes = {}
        for key, stem in builder.NAMES.items():
            path = folder / (stem + builder.SUFFIX)
            path.write_text(stem)
            path.chmod(0o400)
            hashes[key] = builder.sr.digest(path)
        data = dict(receipt=self.rows[name], binary_sha256=hashes)
        manifest = folder / "build.json"
        manifest.write_text(json.dumps(data))
        manifest.chmod(0o400)
        return deepcopy(self.rows[name])

    def _import(self, spec):
        self.imported.append(spec.name)
        builder = dual.BUILDERS[Path(spec.origin).parent.name]
        key = next(k for k, v in builder.NAMES.items() if spec.name == v)
        return SimpleNamespace(
            __file__=spec.origin, **{builder.ENTRIES[key]: lambda: None}
        )

    def test_handoff(self):
        result = dual.build(expected=self.pins)
        self.assertEqual(result, self.rows)
        self.assertIs(dual.validate(result, self.pins), result)
        self.assertEqual(self.built, ["attention", "multiplication"])
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertEqual({p.name for p in self.root.iterdir()}, set(self.built))
        self.assertEqual(len(dual.load()), 2)
        modules = dual.multiplication()
        self.assertEqual(len(modules), 2)
        for _ in range(4):
            self.assertIs(dual.multiplication(), modules)
        self.assertEqual(
            self.imported,
            [
                name
                for builder in dual.BUILDERS.values()
                for name in builder.NAMES.values()
            ],
        )
        with self.assertRaises(ValueError):
            dual.build(expected=self.pins)
        with patch.dict(self.pins, backward="c" * 64), self.assertRaises(ValueError):
            dual.multiplication()
        with (
            patch.dict(os.environ, OF3_TPF_JOINT=str(self.scratch)),
            self.assertRaises(ValueError),
        ):
            dual.multiplication()

    def test_pins_and_receipts(self):
        for pins in (
            None,
            {"forward": "a" * 64},
            dict(self.pins, extra="a" * 64),
            dict(self.pins, input=self.pins["forward"]),
            dict(self.pins, backward="b" * 63),
            dict(self.pins, output=True),
        ):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                dual.build(expected=pins)
        self.assertFalse(self.built)
        for row in (
            {},
            dict(self.rows, extra=True),
            dict(self.rows, attention={}),
            dict(self.rows, multiplication=self.rows["attention"]),
        ):
            with self.assertRaises(ValueError):
                dual.validate(row, self.pins)
        for name in self.rows:
            bad = deepcopy(self.rows)
            bad[name]["pinned"] = 0
            with self.assertRaises(ValueError):
                dual.validate(bad, self.pins)

    def test_invalid_scratch(self):
        alias = self.scratch / "alias"
        alias.symlink_to(self.root)
        for bad in ("", "relative", str(alias)):
            with (
                patch.dict(os.environ, OF3_TPF_JOINT=bad),
                self.assertRaises(ValueError),
            ):
                dual.build(expected=self.pins)
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            dual.build(expected=self.pins)
        self.root.chmod(0o700)
        (self.root / "stale").touch()
        with self.assertRaises(ValueError):
            dual.build(expected=self.pins)
        self.assertFalse(self.built)

    def test_mismatched_publication(self):
        def inconsistent(**kwargs):
            row = self._build(**kwargs)
            row["matching_9708_elf"]["input"] ^= 1
            return row

        with (
            patch.object(dual.triangle, "build", inconsistent),
            self.assertRaises(ValueError),
        ):
            dual.build(expected=self.pins)
        self.assertEqual(self.built, ["attention", "multiplication"])
        self.assertFalse(list(self.root.iterdir()))

    def test_reject_mismatched_manifest_before_either_import(self):
        dual.build(expected=self.pins)
        for name, builder in dual.BUILDERS.items():
            path = self.root / name / "build.json"
            original = path.read_text()
            data = json.loads(original)
            key = next(iter(builder.KEYS))
            for field in ("text_sha256", "replica_sha256"):
                data["receipt"][field][key] = "e" * 64
            for bad in (json.dumps(data), '{"receipt":{},' + original[1:]):
                path.chmod(0o600)
                path.write_text(bad)
                path.chmod(0o400)
                for loader in (dual.load, dual.multiplication):
                    with (
                        self.subTest(name=name, loader=loader),
                        self.assertRaises(ValueError),
                    ):
                        loader()
            path.chmod(0o600)
            path.write_text(original)
            path.chmod(0o400)
        self.assertFalse(self.imported)

    def test_reject_changed_files(self):
        dual.build(expected=self.pins)
        folder = self.root / "multiplication"
        file = folder / (dual.triangle.NAMES["output"] + dual.triangle.SUFFIX)
        alias = self.scratch / "alias"
        alias.hardlink_to(file)
        with self.assertRaises(ValueError):
            dual.load()
        alias.unlink()
        file.chmod(0o600)
        with self.assertRaises(ValueError):
            dual.load()
        file.write_text("changed")
        file.chmod(0o400)
        with self.assertRaises(ValueError):
            dual.load()
        self.assertFalse(self.imported)


if __name__ == "__main__":
    unittest.main()
