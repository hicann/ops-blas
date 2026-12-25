#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only failure-injection tests for CSV and sanitizer-result validation."""

import csv
import errno
import os
import subprocess
import sys
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import run_memcheck
import verify_accuracy
import verify_performance
from arch35 import gen_csv


class CsvGeneratorTest(unittest.TestCase):
    def generate(self, cases, baseline):
        script = Path(__file__).parent / "arch35" / "gen_csv.py"
        return subprocess.run(
            [sys.executable, str(script), "--out", str(cases), "--baseline-out", str(baseline)],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            cases.write_bytes(b"original")
            link = Path(folder) / "link.csv"
            os.link(cases, link)
            for baseline in (cases, link):
                with self.subTest(baseline=baseline):
                    result = self.generate(cases, baseline)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("--baseline-out", result.stderr)
                    self.assertEqual(cases.read_bytes(), b"original")

    def test_new_case_alias_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            alias = Path(folder) / "CASES.csv"
            cases.touch()
            insensitive = alias.exists()
            cases.unlink()
            result = self.generate(cases, alias)
            if insensitive:
                self.assertEqual(result.returncode, 2)
                self.assertFalse(cases.exists())
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(cases.samefile(alias))

    def test_internal_collision_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            cases.write_bytes(b"original")
            alias = Path(folder) / "link.csv"
            os.link(cases, alias)
            self.assertFalse(gen_csv.write_csv_files(cases, alias, [], []))
            self.assertEqual(cases.read_bytes(), b"original")
            self.assertTrue(alias.samefile(cases))

    def test_internal_collision_removes_new_file(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            self.assertFalse(gen_csv.write_csv_files(cases, cases, [], []))
            self.assertFalse(cases.exists())

    def test_baseline_open_failure_reports_error_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            baseline = Path(folder) / "missing" / "baseline.csv"
            result = self.generate(cases, baseline)
            self.assertFalse(cases.exists())
            self.assertEqual(result.returncode, 2)
            self.assertIn(str(baseline), result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            baseline.parent.mkdir()
            self.assertEqual(self.generate(cases, baseline).returncode, 0)
            self.assertTrue(cases.is_file())

    def test_identity_failure_closes_output(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile(mode="w") as stream:
            cases = Path(folder) / "cases.csv"
            fail_stat = mock.patch.object(gen_csv.os, "fstat", side_effect=OSError("stat failed"))
            with mock.patch("builtins.open", return_value=stream), fail_stat:
                with self.assertRaisesRegex(OSError, "stat failed"), gen_csv.csv_output(cases):
                    self.fail("output was yielded before its identity was checked")
            self.assertTrue(stream.closed)

    @unittest.skipUnless(os.name == "posix", "requires a per-process file size limit")
    def test_case_file_limit_preserves_both_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            baseline = Path(folder) / "baseline.csv"
            cases.write_bytes(b"previous cases")
            baseline.write_bytes(b"id,gpu_ms\nprevious,1.23\n")
            script = Path(__file__).parent / "arch35" / "gen_csv.py"
            limit = (
                "import resource, runpy, sys\n"
                "key = resource.RLIMIT_FSIZE\n"
                "resource.setrlimit(key, (65536, resource.getrlimit(key)[1]))\n"
                "sys.argv = sys.argv[1:]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            )
            result = subprocess.run(
                [sys.executable, "-c", limit, str(script), "--out", str(cases), "--baseline-out", str(baseline)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(f"[Errno {errno.EFBIG}]", result.stderr)
            self.assertEqual(cases.read_bytes(), b"previous cases")
            self.assertEqual(baseline.read_bytes(), b"id,gpu_ms\nprevious,1.23\n")
            self.assertEqual(set(Path(folder).iterdir()), {cases, baseline})

    def test_baseline_row_error_preserves_old_files_and_removes_new_files(self):
        invalid_cell = mock.MagicMock()
        invalid_cell.__str__.side_effect = csv.Error("invalid cell")
        row = dict.fromkeys(gen_csv.BASELINE_COLS, 1)
        row.update(uplo="ACLBLAS_UPPER", n=invalid_cell)
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as folder:
                cases = Path(folder) / "cases.csv"
                baseline = Path(folder) / "baseline.csv"
                if existing:
                    cases.write_bytes(b"old cases")
                baseline.write_bytes(b"old baseline")
                with self.assertRaisesRegex(csv.Error, "invalid cell"):
                    gen_csv.write_csv_files(cases, baseline, [], [row])
                self.assertEqual(baseline.read_bytes(), b"old baseline")
                self.assertEqual(cases.exists(), existing)
                if existing:
                    self.assertEqual(cases.read_bytes(), b"old cases")

    def test_second_rename_failure_restores_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            baseline = Path(folder) / "baseline.csv"
            cases.write_bytes(b"old cases")
            baseline.write_bytes(b"old baseline")
            rename = os.replace

            def fail_baseline(source, destination):
                if Path(destination) == baseline.resolve():
                    raise OSError("cannot replace baseline")
                rename(source, destination)

            with mock.patch.object(gen_csv.os, "replace", side_effect=fail_baseline):
                with self.assertRaisesRegex(OSError, "cannot replace baseline"):
                    gen_csv.write_csv_files(cases, baseline, [], [])
            self.assertEqual(cases.read_bytes(), b"old cases")
            self.assertEqual(baseline.read_bytes(), b"old baseline")
            self.assertEqual(set(Path(folder).iterdir()), {cases, baseline})

    def test_replaced_output_is_not_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            replacement = Path(folder) / "replacement.csv"
            replacement.write_bytes(b"original")
            with self.assertRaisesRegex(OSError, "write failed"):
                with gen_csv.csv_output(cases):
                    replacement.replace(cases)
                    raise OSError("write failed")
            self.assertEqual(cases.read_bytes(), b"original")

    def test_separate_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            cases = Path(folder) / "cases.csv"
            baseline = Path(folder) / "baseline.csv"
            self.assertEqual(self.generate(cases, baseline).returncode, 0)
            for path, has_gpu_time in ((cases, False), (baseline, True)):
                with path.open(newline="") as stream:
                    reader = csv.reader(stream)
                    self.assertEqual("gpu_ms" in next(reader), has_gpu_time)
                    self.assertTrue(next(reader))


class CsvIntegrityTest(unittest.TestCase):
    def check_rejected(self, mutate):
        rows = verify_accuracy.read_cases()
        fields = list(rows[0])
        mutate(rows)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(RuntimeError):
                verify_accuracy.expected_cases(path)

    def test_published_counts(self):
        rows = verify_accuracy.read_cases()
        self.assertEqual(len(rows), 1200)
        self.assertEqual(sum(row["case_name"].startswith("TC_PF_") for row in rows), 200)
        self.assertEqual(len(verify_accuracy.expected_cases(verify_accuracy.HERE / "arch35/cher2_test.csv")), 2233)

    def test_missing_accuracy_row(self):
        self.check_rejected(lambda rows: rows.pop(0))

    def test_duplicate_name(self):
        self.check_rejected(lambda rows: rows[1].update(case_name=rows[0]["case_name"]))

    def test_wrong_category_count(self):
        self.check_rejected(lambda rows: rows[0].update(case_name="TC_PF_9999"))

    def test_generated_name_collision(self):
        self.check_rejected(lambda rows: rows[0].update(case_name="TC_DIST_0"))

    def test_short_and_extra_fields(self):
        source = (verify_accuracy.HERE / "arch35/cher2_test.csv").read_text(encoding="utf-8-sig").splitlines()
        for replacement in (source[1].rsplit(",", 1)[0], source[1] + ",unexpected"):
            with self.subTest(row=replacement), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "cases.csv"
                path.write_text("\n".join([source[0], replacement] + source[2:]) + "\n", encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    verify_accuracy.read_cases(path)


class AccuracyRecordTest(unittest.TestCase):
    metrics = (
        "finite=10 matched=10 ratio=1 max_abs=0 cap=0.01 "
        "nonfinite=0 special_matched=0 mere=0 mare=0"
    )

    def read_log(self, text):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "accuracy.log").write_text(text, encoding="utf-8")
            return verify_accuracy.read_records(output, {"TC_L0_001", "NullHandle"})

    def read(self, imag):
        return self.read_log(
            "[CASE] case=TC_L0_001 n=4 alpha_real=1 alpha_imag=0 expected=0\n"
            f"[ACCURACY] case=TC_L0_001 part=real {self.metrics}\n"
            f"[ACCURACY] case=TC_L0_001 part=imag {imag}\n"
        )

    def check_failed_run(self, summarize_only, error):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            reports = [output / "accuracy_results.csv", output / "accuracy_summary.json"]
            for report in reports:
                report.write_text("previous result", encoding="utf-8")
            xml = output / "accuracy.xml"
            xml.write_text("<testsuites failures='1'/>", encoding="utf-8")
            options = ["--summarize-only"] if summarize_only else ["--binary", str(output / "missing_binary")]
            args = ["verify_accuracy.py", "--output", directory, *options]
            with mock.patch.object(sys, "argv", args), self.assertRaises(error):
                verify_accuracy.main()
            for report in reports:
                self.assertFalse(report.exists())
            self.assertEqual(xml.exists(), summarize_only)

    def test_failed_rerun_invalidates_previous_reports(self):
        self.check_failed_run(False, FileNotFoundError)

    def test_failed_summary_invalidates_previous_reports(self):
        self.check_failed_run(True, RuntimeError)

    def test_duplicate_records(self):
        case = "[CASE] case=TC_L0_001 n=4 alpha_real=1 alpha_imag=0 expected=0\n"
        real = f"[ACCURACY] case=TC_L0_001 part=real {self.metrics}\n"
        imag = f"[ACCURACY] case=TC_L0_001 part=imag {self.metrics}\n"
        for duplicate in (case, real, imag):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(RuntimeError, "Duplicate.*TC_L0_001"):
                self.read_log(case + real + imag + duplicate)

    def test_missing_component_line(self):
        case = "[CASE] case=TC_L0_001 n=4 alpha_real=1 alpha_imag=0 expected=0\n"
        message = "Missing real/imaginary.*TC_L0_001"
        for present in ("real", "imag"):
            with self.subTest(present=present), self.assertRaisesRegex(RuntimeError, message):
                self.read_log(case + f"[ACCURACY] case=TC_L0_001 part={present} {self.metrics}\n")

    def test_truncated_accuracy_header(self):
        for line in ("[ACCURACY]", "[ACCURACY] part=real", "[ACCURACY] case=TC_L0_001", "[ACCURACY] case=x part="):
            with self.subTest(line=line):
                with self.assertRaises(RuntimeError) as error:
                    self.read_log(line)
                self.assertIn("Missing case or part", str(error.exception))
                self.assertIn(line, str(error.exception))

    def test_unexpected_accuracy_case(self):
        with self.assertRaisesRegex(RuntimeError, "Unexpected accuracy case: unknown"):
            self.read_log(f"[ACCURACY] case=unknown part=real {self.metrics}")

    def test_no_statistics_required_for_no_op_or_error(self):
        for n, alpha, expected in ((0, 1, 0), (4, 0, 0), (4, 1, 9)):
            with self.subTest(n=n, alpha=alpha, expected=expected):
                _, metrics = self.read_log(
                    f"[CASE] case=TC_L0_001 n={n} alpha_real={alpha} alpha_imag=0 expected={expected}\n"
                )
                self.assertEqual(metrics, {})

    def test_complete_component_metrics(self):
        params, metrics = self.read(self.metrics)
        row = verify_accuracy.make_result_row("TC_L0_001", params, metrics)
        self.assertEqual(row["real_ratio"], 1.0)
        self.assertEqual(row["imag_mare"], 0.0)

    def test_truncated_component(self):
        with self.assertRaisesRegex(RuntimeError, "TC_L0_001.*imag"):
            self.read("")

    def test_each_metric_is_required(self):
        fields = self.metrics.split()
        for field in fields:
            key = field.split("=")[0]
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "TC_L0_001.*imag.*" + key):
                self.read(" ".join(item for item in fields if item != field))


class MemcheckValidationTest(unittest.TestCase):
    @staticmethod
    def clean_log():
        lines = ["[  PASSED  ] 2 tests."]
        for kernel in ("cher2_kernel", "cher2_aiv_kernel"):
            lines.extend([
                "Start memcheck sanitizer on kernel " + kernel,
                "Sanitizer finished on kernel " + kernel + ". No error detected.",
            ])
        return "\n".join(lines)

    def check_result(self, text=None, count=2, status=None, returncode=0):
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / "result.xml"
            suite = ET.Element("testsuite")
            for index in range(count):
                test = ET.SubElement(
                    suite, "testcase", name=str(index), status="run", result="completed"
                )
                if status:
                    ET.SubElement(test, status)
            ET.ElementTree(suite).write(xml)
            # check_group 现在消费 run_group 预先算好的 XML 判定结果（66851036），
            # 测试需按同一契约调用 check_xml，否则把 Path 当布尔值会恒为真。
            xml_clean = run_memcheck.check_xml(xml, 2, {"*"})
            result = run_memcheck.check_group(
                "unit", 2, {"cher2_kernel", "cher2_aiv_kernel"}, returncode,
                self.clean_log() if text is None else text, xml_clean,
            )
        return result["passed"]

    def test_clean_pair(self):
        self.assertTrue(self.check_result())

    def test_quoted_demangled_symbols(self):
        text = self.clean_log()
        for kernel in ("cher2_kernel", "cher2_aiv_kernel"):
            text = text.replace("kernel " + kernel, 'kernel "' + kernel + '(unsigned char*, Cher2TilingData)"')
        self.assertTrue(self.check_result(text=text))

    def test_missing_instrumentation_and_unpaired_records(self):
        clean = self.clean_log()
        cases = [
            "[  PASSED  ] 2 tests.",
            clean.replace("Start memcheck sanitizer on kernel cher2_aiv_kernel", ""),
            clean.replace("Sanitizer finished on kernel cher2_kernel. No error detected.", ""),
            clean.replace("cher2_aiv_kernel", "other_kernel"),
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(self.check_result(text=text))

    def test_failed_skipped_missing_and_warning(self):
        for status in ("failure", "skipped"):
            with self.subTest(status=status):
                self.assertFalse(self.check_result(status=status))
        self.assertFalse(self.check_result(count=1))
        self.assertFalse(self.check_result(returncode=1))
        self.assertFalse(self.check_result(text=self.clean_log() + "\nWARNING: memory error"))
        self.assertFalse(self.check_result(text=self.clean_log().replace("2 tests.", "1 tests.")))

    def test_fixed_group_sizes(self):
        groups = run_memcheck.test_groups()
        self.assertEqual([group[2] for group in groups], [27, 4])
        self.assertEqual(len(groups[0][1]), 27)


class ProfileOrderTest(unittest.TestCase):
    @staticmethod
    def calls(name):
        return [
            f"[PERF_CALL] case={name} sample={i} phase={'warmup' if i < 5 else 'sample'} status=0"
            for i in range(65)
        ]

    def collect(self, lines):
        batch = [{"case_name": "TC_PF_1001", "n": 512}, {"case_name": "TC_PF_1002", "n": 1024}]
        baseline = [{"id": "first", "gpu_ms": "0.005768"}, {"id": "second", "gpu_ms": "0.006101"}]
        raw = {"cher2_aiv_kernel": [(i, 10 if i < 60 else 15, str(i)) for i in range(120)]}
        return verify_performance.collect_batch_samples(batch, 0, baseline, Path("batch"), "\n".join(lines), raw)

    def test_samples_follow_batch_order(self):
        rows, samples = self.collect(self.calls("TC_PF_1001") + self.calls("TC_PF_1002"))
        self.assertEqual([row["npu_mean_us"] for row in rows], [10, 15])
        self.assertEqual([samples[i]["case"] for i in (59, 60)], ["TC_PF_1001", "TC_PF_1002"])

    def test_reject_reversed_or_interleaved_calls_to_same_kernel(self):
        first = self.calls("TC_PF_1001")
        second = self.calls("TC_PF_1002")
        for calls in (second + first, first[:5] + second + first[5:]):
            with self.subTest(start=calls[0]), self.assertRaises(RuntimeError):
                self.collect(calls)

    def test_reject_changed_phase_and_missing_or_duplicate_samples(self):
        calls = self.calls("TC_PF_1001") + self.calls("TC_PF_1002")
        wrong_phase = [calls[0].replace("warmup", "sample")] + calls[1:]
        for lines in (wrong_phase, calls[:-1], calls + calls[-1:]):
            with self.subTest(count=len(lines)), self.assertRaises(RuntimeError):
                self.collect(lines)


if __name__ == "__main__":
    unittest.main()
