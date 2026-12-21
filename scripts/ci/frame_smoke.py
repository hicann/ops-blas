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
"""共享测试辅助头改动的冒烟收窄（issue #1288）。

detect <pr_filelist> <base>:
    判定本次变更是否全部落在共享头（test/frame/*.h、blas/common/helper/*.h）
    与 CI 脚本/文档/宿主回归——是则输出共享头清单（空格分隔），供 build.sh 在
    全量编译完成后按编译依赖收窄冒烟算子；混合变更、删除头文件、清单与实际
    diff 不一致或 diff 基线不可用时输出空行，调用方保守回退全量冒烟。

select <build_dir> <header...> <op...>:
    全量编译完成后，按 Unix Makefiles 生成的编译依赖文件（.d）找出消费这些
    共享头的测试目标所属算子；构建树中未见对象的算子与 blasLtMatmul 保守
    保留；变更头无任何测试目标消费时（如仅被其他 SoC 架构内核包含的头）如实
    告警后放行，编译影响由 CI 全量编译 Job 覆盖。

Host 回归：python3 -m unittest discover -s scripts/ci/tests -p "test_*.py"
"""
import logging
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

SHARED_HEADER_DIRS = ("test/frame/", "blas/common/helper/")
# G.EDV.05：外部可执行程序使用绝对路径调用，不依赖 PATH 查找
GIT = shutil.which("git") or "/usr/bin/git"
LOGGER = logging.getLogger(__name__)
# build.sh $(...) 捕获的数据通道：裸 formatter 的独立 stdout logger，
# 与诊断 LOGGER（stderr，经 root basicConfig）隔离；G.LOG.02 合规且
# 保持纯文本输出（logging.Formatter("%(message)s") 无任何前缀）
CHANNEL = logging.getLogger("frame_smoke.channel")
_CHANNEL_HANDLER = logging.StreamHandler(sys.stdout)
_CHANNEL_HANDLER.setFormatter(logging.Formatter("%(message)s"))
CHANNEL.addHandler(_CHANNEL_HANDLER)
CHANNEL.propagate = False
CHANNEL.setLevel(logging.INFO)


def read_filelist(path):
    lines = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            if index == 0:
                line = line.lstrip("\ufeff")
            line = line.rstrip("\r").rstrip("\n")
            if line:
                lines.append(line)
    return lines


def diff_name_status(base):
    raw = subprocess.run(
        [GIT, "diff", "--no-renames", "--name-status", "-z", base, "HEAD", "--"],
        capture_output=True, text=True, check=True,
    ).stdout
    fields = raw.split("\0")
    changes = {}
    for status, path in zip(fields[0::2], fields[1::2]):
        if status and path:
            changes[path] = status
    return changes


def detect(filelist_path, base):
    listed = read_filelist(filelist_path)
    try:
        changes = diff_name_status(base)
    except (OSError, subprocess.CalledProcessError) as exc:
        LOGGER.warning("frame_smoke detect: diff base unusable (%s)", exc)
        return ""
    if set(listed) != set(changes):
        LOGGER.warning("frame_smoke detect: filelist does not match the full diff, refuse to narrow")
        return ""
    headers = []
    for path, status in sorted(changes.items()):
        if path.endswith(".md") or path == "build.sh" or path.startswith("scripts/"):
            continue
        if path.startswith(("test/host/", "tests/host/")) and path.endswith(".py"):
            continue
        is_shared_header = path.endswith(".h") and path.startswith(SHARED_HEADER_DIRS)
        if is_shared_header and status in ("M", "A"):
            headers.append(path)
        else:
            LOGGER.warning("frame_smoke detect: non-shared change %s %s, refuse to narrow", status, path)
            return ""
    return " ".join(sorted(headers))


@lru_cache(maxsize=None)
def canonical(path):
    return os.path.realpath(path)


def referenced_headers(obj, build, wanted):
    # Unix Makefiles 为每个目标写出一条 GCC 风格依赖规则；遇到不认识的语法
    # （含续行折叠失败、转义路径）直接报错而不是丢边，交由调用方回退全量。
    # 返回（编译源文件, 命中的共享头集合）。
    rule = Path(str(obj) + ".d").read_text(errors="replace").replace("\\\n", " ").strip()
    target, sep, dependencies = rule.partition(":")
    paths = dependencies.split()
    if not sep or not paths or any(ch in rule for ch in "\\\n#$"):
        raise ValueError(f"unrecognized dependency rule for {obj.name}")
    if canonical(build / target) != str(obj) or not all(os.path.isabs(p) for p in paths):
        raise ValueError(f"invalid paths in dependency rule for {obj.name}")
    return paths[0], wanted.intersection(map(canonical, paths))


def op_from_source(source, repo):
    # 非测试目标对象（算子 host/kernel）按编译源文件路径 blas/<op>/ 归属算子；
    # 源文件不在 blas/<目录> 布局或该目录无对应测试目录时返回 None（保守回退）
    try:
        rel = Path(source).relative_to(repo)
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) < 2 or parts[0] != "blas":
        return None
    candidate = parts[1]
    if (repo / "test" / candidate).is_dir():
        return candidate
    return None


def select(build, headers, ops):
    cache = build / "CMakeCache.txt"
    if "CMAKE_GENERATOR:INTERNAL=Unix Makefiles" not in cache.read_text(errors="replace"):
        raise ValueError("no supported compiler dependency files for this generator")
    repo = build.parent
    wanted = {canonical(str(repo / header)) for header in headers}
    targets = {op + "_test.dir": op for op in ops}
    seen = set()
    affected = set()
    confirmed = set()
    for obj in build.rglob("*.o"):
        directory = next(
            (p for p in obj.parents if p.parent.name == "CMakeFiles" and p.name.endswith(".dir")), None
        )
        if directory is None:
            raise ValueError(f"unmapped object {obj.name}")
        in_tests = directory.relative_to(build).parts[0] == "test"
        op = targets.get(directory.name) if in_tests else None
        if in_tests and op is None:
            # 算子目录内的独立可执行（含合并 Runner blas_all_test）不由
            # per-op runner 调用，跳过；不可执行的同名目录仍按依赖归属处理
            binary = directory.parent.parent / directory.name[:-4]
            if binary.is_file() and os.access(binary, os.X_OK):
                continue
        if op:
            seen.add(op)
        source, matches = referenced_headers(obj, build, wanted)
        if not matches:
            continue
        if op is None:
            # 非测试目标对象（算子 host/kernel）：按源文件 blas/<op>/ 路径归属
            # 算子；无法归属（公共/合并目标）时保守回退全量冒烟
            op = op_from_source(source, repo)
            if op is None:
                raise ValueError(f"dependency in shared or unmapped target {directory.name}")
        affected.add(op)
        confirmed.update(matches)
    unconfirmed = wanted - confirmed
    if unconfirmed:
        LOGGER.warning(
            "no runnable test consumer for %s; compile impact is covered by the full build jobs",
            sorted(unconfirmed),
        )
    return [op for op in ops if op in affected or op not in seen or op == "blasLtMatmul"]


def main():
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        if sys.argv[1] == "detect":
            result = detect(sys.argv[2], sys.argv[3])
        elif sys.argv[1] == "select":
            result = " ".join(select(Path(sys.argv[2]).resolve(), sys.argv[3].split(), sys.argv[4:]))
        else:
            raise ValueError(f"unknown subcommand {sys.argv[1]}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        LOGGER.error("frame_smoke: %s", exc)
        sys.exit(1)
    # 结果是 build.sh 捕获的数据通道：经裸 formatter 的 CHANNEL logger
    # 输出纯文本（G.LOG.02 合规），诊断信息走 LOGGER→stderr
    CHANNEL.info(result)


if __name__ == "__main__":
    main()
