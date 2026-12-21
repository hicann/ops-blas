#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""共享测试辅助头冒烟收窄链路回归（issue #1288），不依赖 CANN。

FrameSmokeDetectTest：frame_smoke.py detect 对真实 git diff 的判定契约
（共享头/CI 脚本/文档放行，混合变更、删除头、清单不一致拒绝）。
FrameSmokeSelectTest：select 对真实 CMake/Unix Makefiles 依赖文件的收窄
契约（依赖算子保留、独立算子剔除、未知目标保守保留、零消费头告警放行、
内核消费回退全量）。
FrameSmokeWiringTest：run_example.sh 检测导出与 build.sh 收窄钩子的端到端
接线（桩 cmake 伪造依赖文件与测试 runner，走真实脚本全链路）。
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().parents[1]      # scripts/ci
ROOT = CI.parents[1]                          # 仓库根
HELPER_DTYPE = "test/frame/dtype_utils.h"
HELPER_VERIFY = "test/frame/verify.h"
HELPER_CAST = "blas/common/helper/dtype_cast.h"
OPS = ("direct", "indirect", "other")


def compiler_and_cmake():
    return shutil.which("c++") and shutil.which("cmake")


class FrameSmokeDetectTest(unittest.TestCase):
    """detect 契约：真实 git diff 上的变更分类判定。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        script_dir = self.root / "scripts" / "ci"
        script_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CI / "frame_smoke.py", script_dir / "frame_smoke.py")
        self.write(HELPER_VERIFY, "#pragma once\n")
        self.write(HELPER_DTYPE, "#pragma once\n")
        self.write(HELPER_CAST, "#pragma once\n")
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@e", "commit", "-qm", "base")
        self.git("update-ref", "refs/remotes/origin/master", "HEAD")

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def git(self, *args):
        result = subprocess.run(("git",) + args, cwd=self.root, capture_output=True, text=True,
                                timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def detect(self, filelist_lines, raw_bytes=None):
        filelist = self.root / "changed.txt"
        if raw_bytes is not None:
            filelist.write_bytes(raw_bytes)
        else:
            filelist.write_text("\n".join(filelist_lines) + "\n")
        return subprocess.run(
            ["python3", "scripts/ci/frame_smoke.py", "detect", str(filelist), "origin/master"],
            cwd=self.root, capture_output=True, text=True, timeout=60, check=False,
        )

    def commit_change(self):
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@e", "commit", "-qm", "change")

    def test_helper_and_scripts_only_change_detected(self):
        self.write(HELPER_DTYPE, "#pragma once\n// changed\n")
        self.write("scripts/ci/notes.txt", "x\n")
        self.commit_change()
        result = self.detect([HELPER_DTYPE, "scripts/ci/notes.txt"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), HELPER_DTYPE)

    def test_bom_and_crlf_filelist_accepted(self):
        self.write(HELPER_DTYPE, "#pragma once\n// changed\n")
        self.commit_change()
        result = self.detect([], raw_bytes=b"\xef\xbb\xbf" + HELPER_DTYPE.encode() + b"\r\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), HELPER_DTYPE)

    def test_mixed_change_refused(self):
        self.write(HELPER_DTYPE, "#pragma once\n// changed\n")
        self.write("test/axpy/arch22/caxpy_test.cpp", "int changed;\n")
        self.commit_change()
        result = self.detect([HELPER_DTYPE, "test/axpy/arch22/caxpy_test.cpp"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_deleted_header_refused(self):
        self.git("rm", "-q", HELPER_DTYPE)
        self.commit_change()
        result = self.detect([HELPER_DTYPE])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_filelist_diff_mismatch_refused(self):
        self.write(HELPER_DTYPE, "#pragma once\n// changed\n")
        self.write(HELPER_CAST, "#pragma once\n// changed\n")
        self.commit_change()
        result = self.detect([HELPER_DTYPE])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


@unittest.skipUnless(compiler_and_cmake(), "requires cmake and a C++ compiler")
class FrameSmokeSelectTest(unittest.TestCase):
    """select 契约：真实 CMake 依赖文件上的算子收窄与保守回退。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def build_mini_tree(self, shared_uses_helper):
        script_dir = self.root / "scripts" / "ci"
        script_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CI / "frame_smoke.py", script_dir / "frame_smoke.py")
        self.write(HELPER_DTYPE, "#pragma once\nstatic const int kMarker = 1;\n")
        self.write(HELPER_VERIFY, '#include "dtype_utils.h"\n')
        self.write(HELPER_CAST, "#pragma once\n")
        self.write("test/frame/wrapper.h", '#include "verify.h"\n')
        self.write("test/direct.cpp", '#include "frame/verify.h"\n#include "frame/dtype_utils.h"\nint direct;\n')
        self.write("test/indirect.cpp", '#include "frame/wrapper.h"\nint indirect;\n')
        self.write("test/other.cpp", "int independent;\n")
        self.write("test/unused.cpp", '#include "frame/verify.h"\nint main() { return 0; }\n')
        self.write("shared.cpp", "int shared;\n")
        if shared_uses_helper:
            self.write("shared.cpp", '#include "blas/common/helper/dtype_cast.h"\nint shared;\n')
        self.write("blas/gemm/arch22/gemm_host.cpp", '#include "blas/common/helper/dtype_cast.h"\nint gemm;\n')
        (self.root / "test" / "gemm").mkdir(parents=True, exist_ok=True)
        self.write(
            "CMakeLists.txt",
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(minismoke LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 17)\n"
            "add_library(shared OBJECT shared.cpp)\n"
            "add_library(ops_blas OBJECT blas/gemm/arch22/gemm_host.cpp)\n"
            "target_include_directories(ops_blas PRIVATE ${CMAKE_SOURCE_DIR})\n"
            "add_subdirectory(test)\n",
        )
        self.write(
            "test/CMakeLists.txt",
            "add_library(direct_test OBJECT direct.cpp)\n"
            "add_library(indirect_test OBJECT indirect.cpp)\n"
            "add_library(other_test OBJECT other.cpp)\n"
            "add_library(blasLtMatmul_test OBJECT other.cpp)\n"
            "add_executable(blas_all_test unused.cpp)\n"
            "add_executable(extra_exec unused.cpp)\n",
        )
        self.run_cmd(("cmake", "-S", ".", "-B", "build", "-G", "Unix Makefiles", "-DCMAKE_BUILD_TYPE=Release"))
        self.run_cmd(("cmake", "--build", "build", "--", "-j2"))

    def run_cmd(self, args, check=True):
        return subprocess.run(args, cwd=self.root, capture_output=True, text=True, timeout=600, check=check)

    def select(self, shared_uses_helper):
        self.build_mini_tree(shared_uses_helper)
        headers = f"{HELPER_DTYPE} {HELPER_VERIFY} {HELPER_CAST}"
        ops = ["direct", "indirect", "other", "gemm", "unknownop", "blasLtMatmul"]
        return subprocess.run(
            ["python3", "scripts/ci/frame_smoke.py", "select", "build", headers, *ops],
            cwd=self.root, capture_output=True, text=True, timeout=300, check=False,
        )

    def test_selection_from_dependency_files(self):
        result = self.select(shared_uses_helper=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        # gemm 由 blas 生产对象（源文件 blas/gemm/ 路径）归属；
        # dtype_cast.h 经该生产对象确认，不再出现零消费告警
        self.assertEqual(result.stdout.split(), ["direct", "indirect", "gemm", "unknownop", "blasLtMatmul"])
        self.assertNotIn("no runnable test consumer", result.stderr)

    def test_kernel_consumer_falls_back(self):
        result = self.select(shared_uses_helper=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("shared or unmapped target", result.stderr)


class FrameSmokeWiringTest(unittest.TestCase):
    """端到端接线：run_example.sh 导出 BLAS_SHARED_HEADERS，build.sh 钩子收窄。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("build.sh", "scripts/ci/run_example.sh", "scripts/ci/smoke_sample.py"):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        script_dir = self.root / "scripts" / "ci"
        shutil.copy2(CI / "frame_smoke.py", script_dir / "frame_smoke.py")
        self.write(HELPER_VERIFY, "#pragma once\n")
        self.write(HELPER_DTYPE, "#pragma once\n")
        self.write(HELPER_CAST, "#pragma once\n")
        for op in OPS:
            (self.root / "test" / op / "arch22").mkdir(parents=True)
            (self.root / "test" / op / "CMakeLists.txt").touch()
            (self.root / "test" / op / "arch22" / f"{op}_test.csv").write_text(
                "case_name,expect_result,description\n"
                + "".join(f"case_{i:03d},SUCCESS,base\n" for i in range(16)),
                encoding="utf-8",
            )
        self.run_command("git", "init", "-q")
        self.run_command("git", "config", "user.name", "Test")
        self.run_command("git", "config", "user.email", "test@example.com")
        self.run_command("git", "add", "-A")
        self.run_command("git", "commit", "-qm", "baseline")
        self.run_command("git", "update-ref", "refs/remotes/origin/master", "HEAD")

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def run_command(self, *args, env=None, check=True):
        result = subprocess.run(args, cwd=self.root, env=env or self.env(),
                                capture_output=True, text=True, timeout=300, check=check)
        return result

    def env(self):
        return {
            **os.environ, "PATH": str(self.root / "bin") + os.pathsep + os.environ["PATH"],
            "ASCEND_HOME_PATH": str(self.root / "cann"), "ASC_DIR": "",
            "CHEMV_NETLIB_CONFIG": "", "BLAS_TEST_CASES": "", "RUNNER_NPU_COUNT": "1",
            "RUN_FLAGS": "", "TARGET_BRANCH": "master",
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        }

    def commit_change(self):
        self.run_command("git", "add", "-A")
        self.run_command("git", "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-qm", "change")

    def test_run_example_exports_shared_headers(self):
        (self.root / HELPER_DTYPE).write_text("#pragma once\n// changed\n", encoding="utf-8")
        self.commit_change()
        # 桩 build.sh 在 change commit 之后落盘：不进入 diff，保持清单与 diff 一致
        stub = self.write("build.sh", '#!/bin/bash\necho "SHARED=${BLAS_SHARED_HEADERS:-}"\necho "ARGS=$*"\n')
        stub.chmod(0o755)
        (self.root / "changed.txt").write_text(HELPER_DTYPE + "\n", encoding="utf-8")
        result = self.run_command("bash", "scripts/ci/run_example.sh", "changed.txt", "ascend910b3")
        self.assertIn(f"Shared-header-only change ({HELPER_DTYPE})", result.stdout)
        self.assertIn(f"SHARED={HELPER_DTYPE}", result.stdout)
        self.assertIn("--smoke", result.stdout)
        self.assertIn("Need run all: true", result.stdout)

    def test_run_example_mixed_change_keeps_full_smoke(self):
        (self.root / HELPER_DTYPE).write_text("#pragma once\n// changed\n", encoding="utf-8")
        (self.root / "test/direct/arch22/direct_test.csv").write_text(
            "case_name,expect_result,description\ncase_000,SUCCESS,changed\n", encoding="utf-8")
        self.commit_change()
        # 桩 build.sh 在 change commit 之后落盘：不进入 diff，保持清单与 diff 一致
        stub = self.write("build.sh", '#!/bin/bash\necho "SHARED=${BLAS_SHARED_HEADERS:-}"\necho "ARGS=$*"\n')
        stub.chmod(0o755)
        (self.root / "changed.txt").write_text(
            HELPER_DTYPE + "\ntest/direct/arch22/direct_test.csv\n", encoding="utf-8")
        result = self.run_command("bash", "scripts/ci/run_example.sh", "changed.txt", "ascend910b3")
        self.assertIn("SHARED=", result.stdout)
        self.assertNotIn(f"SHARED={HELPER_DTYPE}", result.stdout)
        self.assertIn("Need run all: true", result.stdout)

    def test_build_hook_narrows_runnable_ops(self):
        self.make_cmake_stub(shared_uses_helper=False)
        (self.root / HELPER_DTYPE).write_text("#pragma once\n// changed\n", encoding="utf-8")
        env = self.env()
        env["BLAS_SHARED_HEADERS"] = HELPER_DTYPE
        result = self.run_command(
            "bash", "build.sh", "--run", "--ops=" + ",".join(OPS), "--soc=ascend910b3", "--smoke",
            env=env, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Shared-header dependency selection: direct indirect", result.stdout)
        # 选中的算子执行全量用例：BLAS_TEST_CASES 必须为空（不做 CSV 抽样），
        # 且固定回归（非 CSV 用例）随全量执行天然保留
        for op in ("direct", "indirect"):
            cases = (self.root / "build" / "test" / op / f"{op}_test.cases").read_text()
            self.assertEqual(cases.strip(), "", f"{op} must run full cases")
        self.assertIn("[PASS] direct_test", result.stdout)
        self.assertIn("[PASS] indirect_test", result.stdout)
        self.assertNotIn("[FAIL]", result.stdout)

    def test_build_hook_falls_back_when_selection_unavailable(self):
        self.make_cmake_stub(shared_uses_helper=False)
        (self.root / "scripts" / "ci" / "frame_smoke.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
        env = self.env()
        env["BLAS_SHARED_HEADERS"] = HELPER_DTYPE
        result = self.run_command(
            "bash", "build.sh", "--run", "--ops=" + ",".join(OPS), "--soc=ascend910b3", "--smoke",
            env=env, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Shared-header selection unavailable, keeping full smoke scope", result.stdout)
        # 回退全量冒烟：抽样生效，runner 收到非空 BLAS_TEST_CASES
        cases = (self.root / "build" / "test" / "direct" / "direct_test.cases").read_text()
        self.assertIn("direct:case_", cases)

    def write_stub_inputs(self, shared_uses_helper):
        # direct 直接包含 dtype_utils.h；indirect 经 wrapper.h 传递依赖（.d 传递闭包
        # 与真实 GCC 行为一致，同时列出两级头）；other 独立无依赖；shared.cpp 按
        # shared_uses_helper 决定是否消费 dtype_cast.h（内核消费触发保守回退）。
        root = self.root
        (root / "test" / "frame" / "wrapper.h").write_text('#include "dtype_utils.h"\n', encoding="utf-8")
        (root / "test" / "direct.cpp").write_text(
            '#include "frame/wrapper.h"\n#include "frame/dtype_utils.h"\nint direct;\n', encoding="utf-8")
        (root / "test" / "indirect.cpp").write_text('#include "frame/wrapper.h"\nint indirect;\n', encoding="utf-8")
        (root / "test" / "other.cpp").write_text("int independent;\n", encoding="utf-8")
        (root / "shared.cpp").write_text(
            '#include "blas/common/helper/dtype_cast.h"\nint shared;\n' if shared_uses_helper else "int shared;\n",
            encoding="utf-8")
        (root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\nproject(minismoke LANGUAGES CXX)\n"
            "add_library(shared OBJECT shared.cpp)\n", encoding="utf-8")
        select_device = root / "scripts" / "select_device.py"
        select_device.parent.mkdir(parents=True, exist_ok=True)
        select_device.write_text("print(0)\n", encoding="utf-8")

    def make_cmake_stub(self, shared_uses_helper):
        # 桩 cmake：伪造 Unix Makefiles 缓存、每算子的对象/依赖文件与测试 runner。
        self.write_stub_inputs(shared_uses_helper)
        root = self.root
        bin_dir = root / "bin"
        bin_dir.mkdir(exist_ok=True)
        repo = str(root)
        dtype = str(root / HELPER_DTYPE)
        wrapper = str(root / "test" / "frame" / "wrapper.h")
        ops_body = ""
        for op in OPS:
            deps = str(root / "test" / op / f"{op}.cpp")
            if op == "direct":
                deps = f"{deps} {dtype}"
            elif op == "indirect":
                deps = f"{deps} {wrapper} {dtype}"
            directory = f'"$BASE_PATH/build/test/{op}/CMakeFiles/{op}_test.dir"'
            obj_path = f'{directory}/{op}_test.o'
            runner = f'"$BASE_PATH/build/test/{op}/{op}_test"'
            ops_body += (
                f'    directory={directory}\n'
                f'    mkdir -p "$directory"\n'
                f'    touch {obj_path}\n'
                f'    printf \'%s: %s\\n\' {obj_path} "{deps}" > {obj_path}.d\n'
                f'    cat > {runner} <<\'RUNNER\'\n'
                '#!/bin/bash\n'
                'printf \'%s\\n\' "${BLAS_TEST_CASES:-}" > "$0.cases"\n'
                'exit 0\n'
                'RUNNER\n'
                f'    chmod +x {runner}\n'
            )
        script = """#!/bin/bash
if [ "$1" = "--build" ]; then
    mkdir -p "$BASE_PATH/build/test"
    printf 'CMAKE_GENERATOR:INTERNAL=Unix Makefiles\\n' > "$BASE_PATH/build/CMakeCache.txt"
__OPS_BODY__
fi
exit 0
""".replace("__OPS_BODY__", ops_body)
        cmake = bin_dir / "cmake"
        cmake.write_text(script, encoding="utf-8")
        cmake.chmod(0o755)


if __name__ == "__main__":
    unittest.main()
