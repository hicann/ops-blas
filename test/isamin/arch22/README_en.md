# aclblasIsamin Atlas A2/A3 Test

## Cases

`isamin_test.csv` fixedly contains 1000 accuracy cases and 200 performance cases.

The input distributions of the accuracy cases are:

- `RANDOM_NORM_5_5`: 500 cases.
- `GAUSS_NORM_5_2`: 500 cases.
- Special inputs are injected through the `special=<tag>;` prefix of `description`, including `nullptr`, `zero`, `alter`, `index`, `extreme`, `inf`, `nan_all`, `nan_first`, `nan_inf`, and `nan_max`.

The output is an INT32 1-based index, and the NPU result must be exactly equal to the CPU golden.

## Accuracy Execution

```bash
bash build.sh --soc=ascend910b3 --ops=isamin
./build/test/isamin/isamin_test \
  --gtest_filter='Isamin/IsaminTest.CsvDriven/*-*TC_PF*' \
  --gtest_color=no
```

The formal accuracy executes `1000/1000`.

## Performance Quick Screening

The default GTest performance branch uses `aclrtEvent`, executing 5 warmups and 20 samples, for quick screening only:

```bash
./build/test/isamin/isamin_test \
  --gtest_filter='Isamin/IsaminTest.CsvDriven/*TC_PF*' \
  --gtest_color=no
```

This timing value is not used as the formal performance criterion.

## msprof Formal Performance

`verify_performance_msprof.py` executes the fixed 200 `TC_PF_*` cases one by one:

```bash
python3 test/isamin/arch22/verify_performance_msprof.py \
  --binary build/test/isamin/isamin_test \
  --output /path/to/new/evidence
```

Each case launches `msprof op` independently:

- `--aic-metrics=BasicInfo`
- `--warm-up=5`
- `--launch-count=15`
- `--replay-mode=kernel`
- `--kernel-name=isamin_kernel`

The test internally executes 5 warm-ups and 15 valid invocations simultaneously. The collection script saves per case:

- 15 raw `OpBasicInfo_*.csv` files.
- `command.json`.
- `msprof.log`, containing stdout/stderr and the GTest results.
- Per-sample `performance_samples.csv`.
- Per-case `performance_results.csv`.
- `performance_summary.json`.

The formal criterion:

$$
msprof\_mean\_us \le gpu\_ms \times \frac{1000}{0.8}
$$

All 200 cases must have 15 positive finite samples, and meet the standard per case. Formal collection totals 3000 kernel samples.
