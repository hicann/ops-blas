# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the CSBMV CSV self-test entry point on CPU."""

import codecs
import csv
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).with_name("run_self_test.py")
CSV_FIXTURE = SCRIPT.with_name("csbmv_test.csv")


class CsbmvSelfTestCsvTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.csv_path = Path(temp.name) / "cases.csv"
        self.summary_path = Path(temp.name) / "summary.json"

    def run_csv(self, contents):
        self.csv_path.write_bytes(contents)
        argv = [
            str(SCRIPT),
            "--csv",
            str(self.csv_path),
            "--summary",
            str(self.summary_path),
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch("logging.basicConfig"):
            code = runpy.run_path(str(SCRIPT))["main"]()
        summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
        self.summary_path.unlink()
        return code, summary

    def test_bom_preserves_csv_summary(self):
        contents = CSV_FIXTURE.read_bytes()
        with io.StringIO(contents.decode("utf-8-sig"), newline="") as stream:
            expected_cases = len(list(csv.DictReader(stream)))
        plain_code, plain_summary = self.run_csv(contents)
        self.assertEqual(plain_code, 0, plain_summary["failures"])
        self.assertEqual(plain_summary["status"], "PASS")
        self.assertEqual(plain_summary["case_count"], expected_cases)

        bom_code, bom_summary = self.run_csv(codecs.BOM_UTF8 + contents)
        self.assertEqual(bom_code, 0, bom_summary["failures"])
        self.assertEqual(bom_summary, plain_summary)

    def test_missing_case_name_is_rejected(self):
        header = CSV_FIXTURE.read_bytes().splitlines()[0]
        invalid_header = header.replace(b"case_name,", b"unused,", 1)
        code, summary = self.run_csv(codecs.BOM_UTF8 + invalid_header + b"\n")
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "FAIL")
        self.assertTrue(
            any("case_name" in msg for msg in summary["failures"]),
            summary["failures"],
        )


if __name__ == "__main__":
    unittest.main()
