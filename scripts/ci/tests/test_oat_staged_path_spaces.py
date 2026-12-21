# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check the staged-path handoff to OAT without installing the scanner (issue #1829)."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_oat_preserves_spaces_in_a_staged_filename(tmp_path):
    bash = shutil.which("bash") or pytest.skip("Bash is required")
    git = shutil.which("git") or pytest.skip("Git is required")
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "file with spaces.h"
    source.touch()
    subprocess.run([git, "init", "-q", str(repo)], check=True)
    subprocess.run([git, "-C", str(repo), "add", "--", source.name], check=True)
    scanner = tmp_path / "oat"
    scanner.mkdir()
    (scanner / "__init__.py").touch()
    main = scanner / "__main__.py"
    main.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "Path('scanned.txt').write_text(sys.argv[sys.argv.index('-f') + 1])\n",
        encoding="utf-8",
    )
    main.chmod(0o700)
    script = tmp_path / "oat_check.sh"
    script.write_text((ROOT / "scripts/oat_check.sh").read_text(), encoding="utf-8")
    script.chmod(0o700)
    run = subprocess.run(
        [bash, str(script)],
        cwd=repo,
        env=dict(os.environ, PYTHONPATH=str(tmp_path)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    scanned = repo / "scanned.txt"
    assert scanned.is_file(), run.stdout
    assert scanned.read_text() == str(source)
