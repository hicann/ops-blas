# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use shared case CSVs only when the selected architecture lacks its own (issue #1828)."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_smoke_does_not_sample_other_architectures(tmp_path):
    script = tmp_path / "scripts/ci/smoke_sample.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/ci/smoke_sample.py", script)
    script.chmod(0o700)
    test_root = tmp_path / "test"
    for relative, case in [
        ("alpha/arch22/foreign_test.csv", "foreign_case"),
        ("alpha/arch22/shared_test.csv", "foreign_shared_case"),
        ("shared/shared_test.csv", "shared_case"),
        ("current/arch35/current_test.csv", "current_case"),
    ]:
        path = test_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"case_name,expect_result\n{case},SUCCESS\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(script), "arch35", "foreign", "shared", "current"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout == "foreign:ALL;shared:shared_case;current:current_case;"
