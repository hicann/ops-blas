# aclblasCgemmStridedBatched ST

This directory adopts the repository GTest + CSV framework and contains 1808 CSV accuracy and interface cases plus 3 independent large-stride regressions, 1811 in total. The CSV includes: the original 1000 task items, the existing 712 supplementary regression items, and 96 batch/UB regression items. It covers N/T/C, column-major, complex scalars, broadcast and shared output, padding, offsets, parameter validation, zero sizes, and NaN/Inf extremes. The original 1708 test data items are cell-by-cell identical to the corresponding accuracy cases of the accepted version.

## Build and Run

Dependencies: CANN 9.1.0, GTest, Netlib BLAS, and LAPACK development packages. Use the actual device ID; the default is logical card 0.

```bash
# Change CANN_HOME to the directory where set_env.sh resides on the local machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
export EAGER_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64
bash build.sh --soc=ascend910b3 --ops=cgemm_strided_batched --device=0
export LD_LIBRARY_PATH=$PWD/build:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH
build/test/cgemm_strided_batched/cgemm_strided_batched_test
```

When using custom installation paths, set `REFBLAS_INCLUDE_DIR`, `REFBLAS_LIB`, `REFLAPACK_LIB`, and `CGEMM_SB_NETLIB_LIBRARY` in the CMake cache first, and then run the preceding build commands. `CGEMM_SB_NETLIB_LIBRARY` must be a real Netlib shared library; the default search uses the `blas/` directory under the system architecture directory.

## Reference Results and Criteria

The accuracy program loads Netlib in isolation and verifies the actual symbol providers of CBLAS and Fortran CGEMM, outputting the reference library paths and the SHA256 at configuration time. The CPU golden is computed per batch; shared-output batches are executed sequentially. The real and imaginary parts are compared separately: atol=rtol=2^-13, matched ratio >= 0.99, and maximum absolute error <= 0.01; NaN matches NaN, and Inf matches Inf of the same sign. Additional regressions check output padding, batch intervals, and guard zones.

Test data uses a fixed random seed, with the real and imaginary parts generated independently; uniform and normal samples each account for half. Quick returns and negative tests check return codes and output invariance. Device buffers use scope management and are released when assertions exit early.

## File Layout

- `cgemm_strided_batched_param.h`: CSV parameter parsing and deterministic input generation.
- `cgemm_strided_batched_golden.h`: Netlib golden, accuracy, and padding checks.
- `arch22/cgemm_strided_batched_npu_wrapper.h`: Device memory allocation, copy, and resource release.
- `arch22/cgemm_strided_batched_test.cpp` and the CSV of the same name: GTest entry and complete accuracy cases.

The performance sampling tool and acceptance materials are stored in the task's personal repository at the fixed version `4d9a267` and are not mixed into the ST deliverables of this directory. Performance acceptance uses 60 consecutive invocations with a single context; the primary readings are the 6th to 15th invocations and the steady-state readings are the 11th to 60th invocations, compared item by item against all 200 GPU baselines.

## Batch Scheduling Regression

The 96 cases of `TC_RV_*` cover N/T/C combinations of the general Cube path and the direct computation path, complex alpha/beta, compact and gapped/offset layouts, input broadcast, shared C, and scaling with empty A/B when alpha=0.

- Direct computation and scaling are dispatched in a single kernel launch to process all batches; inputs are staged into UB through DMA, computed using vector instructions such as Gather/Mul/Add, and then written back through DMA. Shared C uses a single core to update batches in order.
- UB is blocked by 32 rows, with supplementary regressions for 33/65-row cross-block and tail blocks, covering N/T/C, unaligned padding/guard zones, and shared output.
- The Cube path with independent output batches uses in-group batch computation for arbitrary alpha/beta; pack, Cube, and epilogue traverse batches on the Device side, reusing one launch per stage.
- The Host loop of Cube splits groups only when the workspace capacity is insufficient to hold all batches, or when C batches overlap; the former reuses the limited workspace, and the latter preserves the order in which beta reads the results of the previous batch. The library-managed group budget remains 128 MiB, and the user workspace is not expanded.

```bash
build/test/cgemm_strided_batched/cgemm_strided_batched_test --gtest_filter='*TC_RV_*'
```

## Large Leading Dimension Regression

The 3 independent cases of `CgemmSbWideStrideTest.LeadingDimensionBeyondDmaRange` cover the large leading dimensions of A, B, and C respectively.
Each run allocates on the Device only a gapped matrix slightly larger than 4 GiB, and the Host prepares logical data of only two columns; it verifies that when the DMA byte stride exceeds 32 bits, the computation still uses the correct 64-bit column address.
The golden is computed by the same Netlib reference implementation, using only logical matrices with compact storage on the Host.
This group requires at least 5 GiB of free HBM and runs when the device is occupied by no other experiments; skipped results cannot substitute for passing.

```bash
build/test/cgemm_strided_batched/cgemm_strided_batched_test --gtest_filter='*LeadingDimensionBeyondDmaRange*'
```
