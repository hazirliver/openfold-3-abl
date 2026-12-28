"""Synthetic disassembly and manifest checks that need no GPU or wheel."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.openbind.profiling import tpf_sass

KERNEL = "turbopairformer_sr_leaf_kernelILi32E"
DUMP = f"""
arch = sm_90a
  Function : {KERNEL}
  /*0000*/ @!P0 HGMMA.64x32x16.F32 R0, R1 ;
  /*0010*/ HMMA.16816.F32 R2, R3 ;
  /*0020*/ @UP0 LDGSTS.E.BYPASS [R0], [R4] ;
  /*0030*/ LDGSTS [R2], [R5] ;
  /*0040*/ EXIT ; /* HGMMA */
  Function : forward
  /*0000*/ UTMALDG.3D [UR4], [UR6] ;
  /*0010*/ WARPGROUP.DEPBAR.LE SB0, 0 ;
"""
USAGE = f"Function {KERNEL}:\n REG:128 STACK:0\n Function forward:\n REG:96"


class TestSass(unittest.TestCase):
    def test_width_predicates_and_function_counts(self):
        rows = tpf_sass.parse_sass(DUMP, USAGE)
        backward, forward = rows
        self.assertEqual(backward["family32"], "sr_leaf")
        self.assertEqual(backward["registers"], 128)
        self.assertEqual(backward["LDGSTS"], 2)
        self.assertEqual(backward["HGMMA"], 1)
        self.assertEqual(backward["HMMA"], 1)
        self.assertEqual(backward["UTMALDG"], 0)
        self.assertEqual(forward["UTMALDG"], 1)
        self.assertIsNone(forward["family32"])
        audit = dict(modules={"test": rows}, manifest_sha256="test", cuobjdump="test")
        rendered = tpf_sass.render(audit)
        # Two copy sites but only one function with copies.
        self.assertIn("| test | 2 | 1 | 1 | 1 | 1 | 0 |", rendered)
        self.assertIn("| 128 | 1 | 1 | 0 | 2 | 0 |", rendered)
        self.assertNotIn("Expected dispatch", rendered)

    def test_other_width_excluded_even_with_32_in_later_arguments(self):
        old, new = "ILi32E", "ILi16ELi32E"
        rows = tpf_sass.parse_sass(DUMP.replace(old, new), USAGE.replace(old, new))
        self.assertIsNone(rows[0]["family32"])

    def test_incomplete_or_invalid_disassembly(self):
        for dump, usage in (
            (DUMP.replace("sm_90a", "sm_80"), USAGE),
            (DUMP.replace("0020", "0030"), USAGE),
            (DUMP.replace("HMMA", "?"), USAGE),
            (DUMP + "Function : forward\n", USAGE),
            (DUMP.split("Function : forward")[0], USAGE),
            (DUMP, USAGE.replace("forward", "other")),
        ):
            with self.subTest(dump=dump, usage=usage), self.assertRaises(ValueError):
                tpf_sass.parse_sass(dump, usage)

    def test_package_digests_and_file_set(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "turbopairformer"
            folder = package / "_ext"
            folder.mkdir(parents=True)
            binary, source = folder / "test.so", package / "test.cu"
            digest = hashlib.sha256(b"test").hexdigest()
            manifest = dict(
                sources={"turbopairformer/test.cu": digest},
                extensions={
                    "turbopairformer_test": {
                        "filename": "turbopairformer/_ext/test.so",
                        "sha256": digest,
                    }
                },
                target={"cuda_arch": "sm_90a"},
            )
            (package / "_build_manifest.json").write_text(json.dumps(manifest))
            binary.write_bytes(b"test")
            source.write_bytes(b"test")
            self.assertEqual(tpf_sass.verify_package(package)[1], {"test": binary})
            for path in (source, binary):
                path.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    tpf_sass.verify_package(package)
                path.write_bytes(b"test")
            (folder / "extra.so").write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "extension list"):
                tpf_sass.verify_package(package)
