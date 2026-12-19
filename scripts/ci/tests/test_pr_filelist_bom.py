# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().parents[1]


class FilelistBomTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripts/ci").mkdir(parents=True)
        self.paths = self.root / "changed.txt"

    def run_script(self, name, *args):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash is required")
        script = self.root / "scripts/ci" / name
        shutil.copyfile(CI / name, script)
        return subprocess.run(
            [bash, str(script), str(self.paths), *args],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
            env=dict(os.environ, RUN_FLAGS="--no-smoke", RUNNER_NPU_COUNT="1"),
        )

    def test_filelist_bom_preserves_first_operator(self):
        op = self.root / "test/axpy/caxpy"
        op.mkdir(parents=True)
        (op / "CMakeLists.txt").touch()
        (self.root / "build.sh").write_text('echo "$*"\n', encoding="utf-8")
        self.paths.write_bytes(b"\xef\xbb\xbftest/axpy/caxpy/arch35/caxpy_test.cpp\r\n")
        result = self.run_script("run_example.sh", "ascend950")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--ops=caxpy,blasLtMatmul", result.stdout)

    def test_filelist_bom_preserves_first_header_without_final_newline(self):
        (self.root / "sample.h").write_text("void sample();\n", encoding="utf-8")
        self.paths.write_bytes(b"\xef\xbb\xbfsample.h")
        result = self.run_script("check_pragma_once.sh")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("sample.h is missing #pragma once", result.stdout)
