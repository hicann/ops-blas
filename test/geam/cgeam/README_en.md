# Cgeam Test

## Test Data

| File | Case Count | Purpose |
| --- | ---: | --- |
| `arch35/cgeam_test.csv` | 50 | Default test input, retaining the first 50 cases of the full file in the original order. |
| `arch35/cgeam_test_full.csv` | 1200 | Complete cases, containing 1000 accuracy cases and 200 performance scenario inputs. |

`cgeam_test.cpp` reads `cgeam_test.csv` by the same-name rule, executing only its 50 CSV cases by default, without automatically loading the full file. The original 18 basic API checks continue to execute, with 68 tests running by default in total.

The full file retains all original fields, values, and order. This split does not modify the operator implementation, reference computation, or accuracy determination standards.

## Running

After loading the local CANN environment, execute in the repository root directory:

```bash
bash build.sh --ops=cgeam --soc=ascend950 --run
```

The default test result represents only the preceding 50 CSV cases and the basic API checks, and does not represent full accuracy or performance verification results.
