# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Smoke sampling should fall back on rows the native CSV loader rejects."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("malformed", ["missing_status", "extra,SUCCESS,value"])
def test_smoke_falls_back_to_all_for_ragged_csv(tmp_path, malformed):
    script = tmp_path / "scripts/ci/smoke_sample.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/ci/smoke_sample.py", script)
    script.chmod(0o700)
    cases = tmp_path / "test/arch35"
    cases.mkdir(parents=True)
    (cases / "broken_test.csv").write_text(
        f"case_name,expect_result\nvalid,SUCCESS\n{malformed}\n", encoding="utf-8"
    )
    (cases / "control_test.csv").write_text(
        "case_name,expect_result\nkeep,SUCCESS\n", encoding="utf-8"
    )
    run = subprocess.run(
        [sys.executable, str(script), "arch35", "broken", "control"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout == "broken:ALL;control:keep;"
