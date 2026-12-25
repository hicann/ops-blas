# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the complete installer only against private real package directories."""

import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pytest

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class InstallResultFixture:
    version: Path
    directories: Sequence[Path]
    libraries: Path
    header: Path


def command_path(name):
    path = shutil.which(name)
    assert path is not None, f"Required Host command not found: {name}"
    assert Path(path).is_absolute(), path
    return path


def c_compiler_path():
    for name in ("clang", "gcc", "cc"):
        path = shutil.which(name)
        if path is not None:
            assert Path(path).is_absolute(), path
            return path
    raise AssertionError("Required Host C compiler not found: clang, gcc or cc")


def create_package(tmp_path, scenario):
    package = tmp_path / "package"
    script = package / "share/info/ops_blas/install.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/package/install.sh", script)
    include = package / "include"
    libraries = package / "lib64"
    include.mkdir()
    libraries.mkdir()
    header = include / "cann_ops_blas_fixture.h"
    header.write_text("#pragma once\nint permission_payload(void);\n")
    for name in ("cann_ops_blas.h", "cann_ops_blasLt.h", "cann_ops_blas_common.h"):
        (include / name).write_text("#pragma once\n")
    if scenario != "missing_library":
        source = tmp_path / "payload.c"
        source.write_text("int permission_payload(void) { return 7; }\n")
        # Real Host shared-library bytes are copied only, never loaded or used
        # as an ACL/CANN runtime, compiler or device API replacement.
        command = [
            c_compiler_path(),
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(libraries / "libops_blas_fixture.so"),
        ]
        compiled = subprocess.run(command, capture_output=True, text=True, check=False)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        for name in ("libops_blas.so", "libops_blasLt.so"):
            shutil.copyfile(libraries / "libops_blas_fixture.so", libraries / name)
    return script, libraries, header


def prepare_package_entries(script, libraries, scenario):
    if scenario == "library_conflict":
        shutil.copyfile(libraries / "libops_blas_fixture.so", libraries / "z_extra.so")
    elif scenario == "metadata_conflict":
        (script.parent / "version.info").write_text("version=1")
    elif scenario in ("directory_conflict", "symlink_conflict"):
        (script.parent / "details").mkdir()
    elif scenario in ("nested_conflict", "nested_file_conflict", "merge_directory"):
        details = script.parent / "details"
        details.mkdir()
        if scenario == "nested_conflict":
            (details / ".data").mkdir()
        else:
            (details / ".data").write_text("new")
    elif scenario == "copy_failure":
        (script.parent / "details").write_text("installed")


def create_readonly_destination(tmp_path, scenario, header_name):
    prefix = tmp_path / "destination"
    version = prefix / "cann"
    directories = [
        version,
        version / "lib64",
        version / "include",
        version / "share",
        version / "share/info",
        version / "share/info/ops_blas",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    info = version / "share/info/ops_blas"
    if scenario == "header_conflict":
        (version / "include" / header_name).mkdir()
    elif scenario == "library_conflict":
        (version / "lib64/z_extra.so").mkdir()
    elif scenario == "metadata_conflict":
        (info / "version.info").mkdir()
    elif scenario == "directory_conflict":
        (info / "details").write_text("installed")
    elif scenario == "symlink_conflict":
        (info / "details").symlink_to("absent")
    elif scenario in ("nested_conflict", "nested_file_conflict", "merge_directory"):
        details = info / "details"
        details.mkdir()
        if scenario == "nested_file_conflict":
            (details / ".data").mkdir()
        else:
            (details / ".data").write_text("installed")
    elif scenario == "copy_failure":
        # A same-inode copy fails in cp after the type checks and library copy.
        os.link(tmp_path / "package/share/info/ops_blas/details", info / "details")
    if scenario.endswith("_conflict"):
        (version / "lib64/libops_blas_fixture.so").write_bytes(b"previous")
    for directory in directories:
        directory.chmod(0o500)
    return prefix, version, directories


def assert_install_result(run, scenario, fixture):
    success = scenario in ("success", "merge_directory")
    assert run.returncode == (0 if success else 1), run.stdout + run.stderr
    if scenario.endswith("_conflict"):
        previous = fixture.version / "lib64/libops_blas_fixture.so"
        assert previous.read_bytes() == b"previous"
        assert not (fixture.version / "include" / fixture.header.name).is_file()
        if scenario in ("directory_conflict", "symlink_conflict", "nested_conflict"):
            assert "Directory destination conflict" in run.stderr
        else:
            assert "File destination is a directory" in run.stderr
    if scenario == "merge_directory":
        data = fixture.version / "share/info/ops_blas/details/.data"
        assert data.read_text() == "new"
    for directory in fixture.directories:
        assert stat.S_IMODE(directory.stat().st_mode) == 0o500, (
            scenario,
            directory,
            run.stdout + run.stderr,
        )
    if scenario == "copy_failure":
        assert "details" in run.stderr
    if success or scenario == "copy_failure":
        assert (fixture.version / "lib64/libops_blas_fixture.so").read_bytes() == (
            fixture.libraries / "libops_blas_fixture.so"
        ).read_bytes()
        assert (fixture.version / "include" / fixture.header.name).read_bytes() == (
            fixture.header.read_bytes()
        )


def run_installer(script, prefix):
    return subprocess.run(
        [
            command_path("bash"),
            str(script),
            "--install",
            "--quiet",
            f"--install-path={prefix}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("missing", ["all", "cann_ops_blasLt.h"])
def test_missing_public_header_is_rejected_before_install(tmp_path, missing):
    script, _, _ = create_package(tmp_path, "missing_library")
    include = script.parents[3] / "include"
    if missing == "all":
        names = ["cann_ops_blas.h", "cann_ops_blasLt.h", "cann_ops_blas_common.h"]
    else:
        names = [missing]
    for name in names:
        (include / name).unlink()
    prefix = tmp_path / "destination"
    run = run_installer(script, prefix)
    output = run.stdout + run.stderr
    assert run.returncode == 1, output
    assert f"missing required header {names[0]}" in output
    assert not (prefix / "cann").exists()


@pytest.mark.parametrize(
    "scenario",
    [
        "header_conflict",
        "library_conflict",
        "metadata_conflict",
        "directory_conflict",
        "symlink_conflict",
        "nested_conflict",
        "nested_file_conflict",
        "merge_directory",
        "copy_failure",
        "success",
        "missing_library",
    ],
)
def test_complete_install_cli_restores_owner_permission_on_every_exit(
    tmp_path, scenario
):
    script, libraries, header = create_package(tmp_path, scenario)
    prepare_package_entries(script, libraries, scenario)
    prefix, version, directories = create_readonly_destination(
        tmp_path, scenario, header.name
    )
    fixture = InstallResultFixture(
        version=version,
        directories=directories,
        libraries=libraries,
        header=header,
    )
    try:
        run = run_installer(script, prefix)
        assert_install_result(run, scenario, fixture)
    finally:
        # Writable modes are restored only on this test's own private directories
        # so pytest can remove artifacts even when the original baseline fails.
        for directory in directories:
            directory.chmod(0o700)


@pytest.mark.parametrize("name", ["libops_blas.so", "libops_blasLt.so"])
@pytest.mark.parametrize("invalid", ["missing", "symlink", "empty", "unreadable"])
def test_invalid_required_library_is_rejected_before_install(tmp_path, name, invalid):
    script, libraries, _ = create_package(tmp_path, "success")
    library = libraries / name
    if invalid == "symlink":
        outside = tmp_path / "outside.so"
        library.rename(outside)
        library.symlink_to(outside)
    elif invalid == "empty":
        library.write_bytes(b"")
    elif invalid == "unreadable":
        library.chmod(0)
        if os.access(library, os.R_OK):
            pytest.skip("Current user can read mode 000 files")
    else:
        library.unlink()
    prefix = tmp_path / "destination"
    run = run_installer(script, prefix)
    assert run.returncode == 1
    assert name in run.stdout + run.stderr
    assert not (prefix / "cann").exists()
