# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise devkit version gating with valid C preprocessor whitespace (issue #1827)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "macros",
    [
        # Canonical single-space form keeps working.
        "#define ASC_DEVKIT_MAJOR 9\n#define ASC_DEVKIT_MINOR 2\n",
        # Tabs, runs of spaces and the "#  define" directive form.
        "  # define\tASC_DEVKIT_MAJOR\t9\n\t#define  ASC_DEVKIT_MINOR  2\n",
        # Commented-out defines must never win over the real directive line.
        "// #define ASC_DEVKIT_MAJOR 1\n#define ASC_DEVKIT_MAJOR\t9\n#define ASC_DEVKIT_MINOR 2\n",
    ],
)
def test_devkit_version_accepts_cpp_whitespace(tmp_path, macros):
    cmake = shutil.which("cmake") or pytest.skip("CMake is required")
    header = tmp_path / "x86_64-linux/include/version/asc_devkit_version.h"
    header.parent.mkdir(parents=True)
    header.write_text(macros, encoding="utf-8")
    script = tmp_path / "probe.cmake"
    script.write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        'set(CMAKE_SYSTEM_PROCESSOR "x86_64")\n'
        f'set(ASCEND_CANN_PACKAGE_PATH "{tmp_path.as_posix()}")\n'
        f'include("{ROOT.as_posix()}/cmake/asc_devkit_version.cmake")\n'
        "ops_blas_detect_asc_devkit_version()\n"
        "if(NOT ASC_DEVKIT_MAJOR EQUAL 9 OR NOT ASC_DEVKIT_MINOR EQUAL 2 OR NOT ENABLE_BLASLT_MXFP8)\n"
        '  message(FATAL_ERROR "Expected MXFP8 enabled for devkit 9.2")\n'
        "endif()\n",
        encoding="utf-8",
    )
    script.chmod(0o700)
    run = subprocess.run(
        [cmake, "-P", str(script)], capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr
