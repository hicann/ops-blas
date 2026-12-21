# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host C++ regression tests for aclblasLtLoggerOpenFile (issue #1816)."""

from pathlib import Path

from cpp_driver import compile_cpp, run_binary

ROOT = Path(__file__).resolve().parents[2]

ACL_STUB = """\
#pragma once

typedef enum {
    ACL_FLOAT = 0,
    ACL_BF16 = 27
} aclDataType;

typedef void* aclrtStream;
"""

SECUREC_STUB = """\
#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdio>

static inline int vsnprintf_s(char* strDest, size_t destMax, size_t count, const char* format, va_list argList)
{
    if (strDest == nullptr || format == nullptr || destMax == 0) {
        return -1;
    }
    const size_t limit = (count + 1 < destMax) ? (count + 1) : destMax;
    return std::vsnprintf(strDest, limit, format, argList);
}
"""

DRIVER = r"""
#include <cstdio>
#include <cstring>
#include <string>

#include "aclblaslt_logger_impl.h"
#include "cann_ops_blasLt.h"

static int RunSwitchTest(const char* userPath, const char* ownedPath, bool closeUserFirst)
{
    if (aclblasLtLoggerSetLevel(ACLBLASLT_LOG_LEVEL_INFO) != ACLBLAS_STATUS_SUCCESS) {
        return 10;
    }
    if (aclblasLtLoggerSetMask(ACLBLASLT_LOG_MASK_INFO) != ACLBLAS_STATUS_SUCCESS) {
        return 11;
    }

    FILE* userFp = std::fopen(userPath, "w");
    if (userFp == nullptr) {
        return 12;
    }
    if (aclblasLtLoggerSetFile(userFp) != ACLBLAS_STATUS_SUCCESS) {
        std::fclose(userFp);
        return 13;
    }

    auto& logger = AclBlasLt::LoggerManager::GetInstance();
    logger.Log(ACLBLASLT_LOG_MASK_INFO, "testFn", "before_switch");

    if (aclblasLtLoggerOpenFile(ownedPath) != ACLBLAS_STATUS_SUCCESS) {
        std::fclose(userFp);
        return 14;
    }

    if (closeUserFirst) {
        std::fclose(userFp);
        userFp = nullptr;
    }

    logger.Log(ACLBLASLT_LOG_MASK_INFO, "testFn", "after_switch");

    if (userFp != nullptr) {
        std::fclose(userFp);
    }
    return 0;
}

static int RunForceDisableTest(const char* newFilePath, const char* unwritablePath)
{
    if (aclblasLtLoggerForceDisable() != ACLBLAS_STATUS_SUCCESS) {
        return 20;
    }
    if (aclblasLtLoggerOpenFile(nullptr) != ACLBLAS_STATUS_INVALID_VALUE) {
        return 21;
    }
    if (aclblasLtLoggerOpenFile(newFilePath) != ACLBLAS_STATUS_SUCCESS) {
        return 22;
    }
    if (aclblasLtLoggerOpenFile(unwritablePath) != ACLBLAS_STATUS_SUCCESS) {
        return 23;
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 4) {
        return 2;
    }
    const std::string mode(argv[1]);
    if (mode == "switch_keep_open") {
        return RunSwitchTest(argv[2], argv[3], false);
    }
    if (mode == "switch_close_user") {
        return RunSwitchTest(argv[2], argv[3], true);
    }
    if (mode == "force_disable") {
        return RunForceDisableTest(argv[2], argv[3]);
    }
    return 3;
}
"""


def build_logger_driver(tmp_path: Path) -> Path:
    shim_dir = tmp_path / "shim"
    (shim_dir / "acl").mkdir(parents=True)
    (shim_dir / "acl" / "acl.h").write_text(ACL_STUB, encoding="utf-8")
    (shim_dir / "securec.h").write_text(SECUREC_STUB, encoding="utf-8")

    driver_cpp = tmp_path / "logger_driver.cpp"
    driver_cpp.write_text(DRIVER, encoding="utf-8")
    return compile_cpp(
        tmp_path,
        [
            ROOT / "blasLt/internal/src/aclblaslt_logger_impl.cpp",
            ROOT / "blasLt/api/aclblaslt_logger.cpp",
            driver_cpp,
        ],
        "logger_driver",
        (ROOT / "include", ROOT / "blasLt/internal/include", shim_dir),
        ("-O0", "-Wall", "-Wextra"),
    )


def test_openfile_clears_previous_user_file_and_routes_logs(tmp_path):
    binary = build_logger_driver(tmp_path)

    user_log = tmp_path / "user_keep_open.log"
    owned_log = tmp_path / "owned_keep_open.log"
    res = run_binary(binary, ("switch_keep_open", user_log, owned_log))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "before_switch" in user_log.read_text(encoding="utf-8")
    assert "after_switch" not in user_log.read_text(encoding="utf-8")
    assert "after_switch" in owned_log.read_text(encoding="utf-8")

    user_closed_log = tmp_path / "user_closed.log"
    owned_after_close_log = tmp_path / "owned_after_close.log"
    res_closed = run_binary(binary, ("switch_close_user", user_closed_log, owned_after_close_log))
    assert res_closed.returncode == 0, res_closed.stdout + res_closed.stderr
    assert "before_switch" in user_closed_log.read_text(encoding="utf-8")
    assert "after_switch" in owned_after_close_log.read_text(encoding="utf-8")


def test_openfile_after_force_disable_does_not_create_file(tmp_path):
    binary = build_logger_driver(tmp_path)

    should_not_exist = tmp_path / "created_after_disable.log"
    unwritable_path = tmp_path / "missing_subdir" / "should_not_fail.log"
    res = run_binary(binary, ("force_disable", should_not_exist, unwritable_path))
    assert res.returncode == 0, res.stdout + res.stderr
    assert not should_not_exist.exists(), "OpenFile must not create files after ForceDisable"
