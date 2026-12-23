# aclblasCrot Test Project (arch35)

A CSV-driven GTest test project, used to verify the functionality, boundaries, accuracy, and performance of `aclblasCrot` (complex64 vector Givens planar rotation). Cases are separated from the operator implementation; adding new cases only requires changing the CSV.

## Directory Structure

```text
test/rot/crot/
├── CMakeLists.txt              # ops_blas_add_gtest_tests(${OPS_BLAS} crot_test)
├── crot_param.h                # CSV rows -> parameter structure
├── crot_golden.h               # CPU golden (implemented per the task specification §2.1.1 formula)
├── run_self_test.py            # Self-check gate: CSV composition validation + full execution + summary JSON
├── run_memcheck.py             # Memory safety: mssanitizer / valgrind / degraded run
└── arch35/
    ├── crot_test.cpp           # GTest case main body (CSV-driven + 7 fixed cases)
    ├── crot_npu_wrapper.h      # H2D/D2H and c/s scalar pointer location control
    └── crot_test.csv           # Case data (1206 cases: accuracy 1006 + performance 200)
```

## Build

```bash
cd <repo-root>
source /root/ascend_env.sh          # Or source <CANN>/set_env.sh
bash build.sh --soc=ascend950 --ops=crot
```

Artifact: `build/test/rot/crot/crot_test`

## Running

```bash
# All cases (accuracy + performance)
./build/test/rot/crot/crot_test

# Accuracy cases only (excluding performance cases)
./build/test/rot/crot/crot_test --gtest_filter='-*TC_PF*'

# Run by category
./build/test/rot/crot/crot_test --gtest_filter='*TC_L0*'      # Basic
./build/test/rot/crot/crot_test --gtest_filter='*TC_ED*'      # Boundaries and negatives
./build/test/rot/crot/crot_test --gtest_filter='*TC_PF_1001*' # A single performance case

# Specify the device
BLAS_DEVICE_ID=1 ./build/test/rot/crot/crot_test --gtest_filter='-*TC_PF*'
```

Or use the self-check gate script (which compiles and parses results itself; see "Self-Check Gate" below for details):

```bash
python3 test/rot/crot/run_self_test.py --repo <repo-root> --device 0
```

## CSV Column Description

| Column | Description |
|---|---|
| `case_name` | Case name, with the prefix determining the category (`TC_L0/SQ/INC/CS/FL/PM/ED/EX/PF`) |
| `description` | Purpose description |
| `n` | Element count; `n <= 0` is a no-op case |
| `x` / `y` | Fill mode strings: `RANDOM_NORM_5_5`, `RANDOM_ALTER`, `RANDOM_EXTREME`, `VALUE_NORM_0/INF/NAN`, `NULLPTR` |
| `incx` / `incy` | Strides, which can be positive/negative/zero |
| `c` | Rotation cosine (real-valued) |
| `s_real` / `s_imag` | Real/imaginary parts of the rotation sine (complex) |
| `expect_result` | Expected return code (`ACLBLAS_STATUS_SUCCESS` / `ACLBLAS_STATUS_INVALID_VALUE`) |
| `mere_threshold` / `mare_multiplier` | Template reserved columns (aligned with the CSV format of the same-family projects); the current determination implementation does not consume these columns (see "Determination Logic" below) |
| `random_seed` | Random seed for filling (the imaginary part uses `seed + 1000`) |
| `cs_ptr_mode` | Location of the c/s scalar pointers: `host` / `device` / `mixed` |

## Determination Logic

- **Return code**: strictly equal to `expect_result`; non-SUCCESS cases compare only the return code.
- **Accuracy**: the golden is recomputed on the CPU by `crot_golden.h` per the task specification §2.1.1 formula, with the real/imaginary parts taking tolerances through
  `applyMixedTolerance(ACL_FLOAT)` (`atol = rtol = 2^-13`, i.e.,
  the ACL_FLOAT default of `test/frame/mixed_tolerance.h`), judged by `Verifier::verifyVector` per
  `|actual - golden| <= atol + rtol*|golden|`, requiring `matched_ratio >= 0.99` and
  `max_abs_error <= max(1e-2, 32*ULP)`. The `mere_threshold` / `mare_multiplier`
  columns of the CSV are template-reserved fields and do not participate in the current determination.
- **Special values**: when inputs contain NaN, the output real/imaginary parts are required to be all NaN; the identity rotation (c=1,s=0) goes through the mixed tolerance determination like ordinary cases, with no bitwise equality/EXACT comparison branch.
- **n <= 0**: only the return code is compared (which should be SUCCESS), and x/y are confirmed unmodified.

## Case Composition

`arch35/crot_test.csv` totals **1206 cases**, distributed by `case_name` prefix as follows:

| Prefix | Count | Category |
|---|---|---|
| `TC_L0` | 8 | Basic functionality |
| `TC_SQ` | 38 | Length scan |
| `TC_INC` | 36 | Stride combinations (positive/negative/zero/mixed) |
| `TC_CS` | 20 | c/s sources (host/device/mixed) and null scalars |
| `TC_FL` | 12 | Special fills (NaN/Inf/extremes) |
| `TC_PM` | 6 | Special parameters (null handle, `n<=0`) |
| `TC_ED` | 10 | Boundaries and negatives |
| `TC_EX` | 876 | Extended coverage |
| `TC_PF` | 200 | Performance shapes (timed separately by the performance gate) |
| Total | 1206 | Of which accuracy cases are 1006 |

At load time, `LoadAndValidateCrotCases()` asserts the total count of 1206, the `TC_PF` count of 200, and unique case_name;
any mismatch throws `std::runtime_error` directly, preventing the suite from silently turning green after the CSV is truncated, a copy fails, or line endings change.

## Expected Results

All 1213 cases (1206 CSV + 7 fixed cases) PASS:

```text
[==========] 1213 tests from 2 test suites ran.
[  PASSED  ] 1213 tests.
```

## Performance Gate

`CrotTest.PerformanceGate` performs **operator-level timing** on the three shape tiers declared in `blas/rot/README_en.md`:

- Timing rule: each round wraps 100 consecutive dispatches with 1 pair of ACL events (amortizing the event overhead), with 10 warm-ups, and 3 rounds taking the best value;
- Data is resident in device memory, excluding H2D/D2H and golden comparison, consistent with the acceptance rule (kernel mean per-invocation elapsed time);
- The three thresholds: `n=1048576 ≤ 21.96us`, `n=2097152 ≤ 43.70us`, `n=4194304 ≤ 119.52us`, failing immediately when exceeded;
- Each run prints `[PERF] n=... kernel_best_us=... kernel_avg_us=... budget_us=...`.

Measured (Ascend 950PR / CANN 9.1.0): **17.15 / 31.10 / 65.50 us**.

## Memory Safety Check

```bash
python3 test/rot/crot/run_memcheck.py --repo <repo-root> --device 0
```

Tools are selected in the order of `msmemcheck`(mssanitizer) → `valgrind` → degraded (`ASCEND_LAUNCH_BLOCKING=1` normal run);
the default filter `*TC_L0_*:*TC_INC_*:*TC_CS_*:*TC_EX_STBIG_*` **includes success-path cases that actually dispatch kernels**
(not only negative cases), requiring at least 60 cases to be executed with 0 failures, and additionally requires `No error detected` under mssanitizer.

## Self-Check Gate

```bash
python3 test/rot/crot/run_self_test.py --repo <repo-root> --device 0
```

It validates the CSV total count/`TC_PF` count/case name uniqueness, executes the full suite, compares "CSV case count == actually executed count",
requires the `[  PASSED  ]` count ≥ 1213, and finally outputs `self_test_summary.json` (including accuracy and `[PERF]` records).

## Aliased Input Cases

The fixed case `CrotTest.AliasedBuffersMatchGolden` covers two scenarios of x and y pointing to the same buffer:
equal strides (`incx == incy == 2`, elements independent) and unequal strides (`incx=1, incy=-1`, with two logical slots sharing
the same physical element). The latter is detected by the host side for the same base address and forced onto the single-threaded serial path (the `serialOnly` of tiling),
with results evaluated chained by logical index order, consistent with the golden.

This case has been mutation-verified: after forcing the host's `serialOnly` to 0, the case immediately reports full real/imag mismatches;
it passes after restoration. The CSV channel cannot cover this scenario, because the wrapper always allocates separate buffers for x and y.

## Assertion That Gap Elements Are Not Written

The fixed case `CrotTest.GapElementsUntouched` fills a full-span buffer with `inc=4` and `n=9` with sentinel values, and after rotation checks element by element that
the non-stride slots (gap elements) keep their original values; the accuracy comparison looks only at stride slots, and only this case can discover silent write corruption caused by index conversion misalignment.

## Adding Cases

Just append a row to `arch35/crot_test.csv`, without changing code. Note:

- When `incx`/`incy` is negative, the buffer is allocated by `(n-1)*|inc|+1`, with the i-th logical element placed at `(n-1-i)*|inc|`;
- When `incx`/`incy` is 0, per the reference implementation semantics (the same element rotated serially N times), the buffer is allocated by n;
- Negative null-pointer cases write `NULLPTR` into the corresponding fill column, setting `expect_result` to `ACLBLAS_STATUS_INVALID_VALUE`.

## Testing Method of the Overflow Rejection Cases

The `ACLBLAS_STATUS_INVALID_VALUE` branch of `(n-1)*|stride| > INT32_MAX` in `crot_host.cpp` **cannot be covered through the CSV**:
`aclblasCrot_npu` allocates device memory by `(n-1)*|inc|+1` before invoking the operator, and `incx=INT32_MIN` requires about 17 GB, so the allocation fails first,
and the validation branch is never reached.

Therefore, that branch is covered by the fixed case `CrotTest.StridedOffsetOverflowRejected`: it invokes the public API
`aclblasCrot` directly with a small amount of device memory (bypassing the wrapper's pre-allocation), verifying:

- `n=3, incx=INT32_MIN` → `INVALID_VALUE`
- `n=3, incy=INT32_MIN` → `INVALID_VALUE`
- `n=3, incx=INT32_MAX` (`2*INT32_MAX > INT32_MAX`) → `INVALID_VALUE`
- `n=1, incx=INT32_MAX` (the span is still 1 element) → `SUCCESS`, with the boundary not falsely rejected

The boundary success case must let the kernel access only the actually allocated device memory: when `n=2` with `INT32_MAX`, the span is 2^31 elements (16 GiB),
and running with a small block of device memory would constitute a deliberate out-of-bounds access, so that shape is covered by the `TC_EX_STBIG` case where the wrapper allocates by the full span.

The **success** path of large strides is covered by the CSV cases `TC_EX_STBIG_001 ~ 006` (`|inc|` taking 1000 / 4096, including negative strides and zero-stride mixtures).
