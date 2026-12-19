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


class FullRunTests(unittest.TestCase):
    def test_full_run_does_not_inherit_a_previous_case_filter(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash is required")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script = root / "scripts/ci/run_example.sh"
            script.parent.mkdir(parents=True)
            shutil.copyfile(CI / script.name, script)
            (root / "build.sh").write_text(
                'printf "FILTER=%s\\n" "$BLAS_TEST_CASES"\n', encoding="utf-8"
            )
            paths = root / "files.txt"
            paths.write_text("test/frame/test_main.cpp\n", encoding="utf-8")
            env = dict(
                os.environ, RUN_FLAGS="--no-smoke", BLAS_TEST_CASES="caxpy:TC_001;"
            )
            for selection in ("all", str(paths)):
                with self.subTest(selection=selection):
                    result = subprocess.run(
                        [bash, str(script), selection, "ascend950"],
                        cwd=root,
                        text=True,
                        capture_output=True,
                        env=env,
                        check=False,
                        timeout=15,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("FILTER=", result.stdout.splitlines())
