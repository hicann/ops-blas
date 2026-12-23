# Quick Start: Based on the ops-blas Repository

## Usage Notes

This guide is intended to help you quickly get started with using the CANN and `ops-blas` operator repository. To help you quickly understand the full operator development process, the **scopy** operator is used as the practice object. Operator source code is organized into directories by chip architecture (the A2/A3 platform corresponds to `arch22/`, and Ascend 950 PR/DT corresponds to `arch35/`). The following uses the A2/A3 hardware platform as an example, whose source files are located in `ops-blas/blas/copy/arch22/`. The specific operation process is as follows:

1. **[Environment Deployment](en/install/quick_install.md)**: Complete the software package installation and source code download, which will not be repeated here. For the quick start scenario, the **CANNLab or Docker environment is recommended**, as the installation is simple.

   > **Note**: The current CANNLab or Docker environment uses the latest commercial CANN package by default; to experience the latest capabilities of the master branch, you can manually install the CANN package, taking care to match the software and source code versions.

2. **[Compilation and Running](#i-compilation-and-running)**: Compile the custom operator package and install it to quickly invoke operators.

3. **[Operator Development](#ii-operator-development)**: Experience the complete closed loop of development, compilation, and verification by modifying an existing operator kernel.

4. **[Operator Debugging](#iii-operator-debugging)**: Master operator printing and performance collection methods.

## I. Compilation and Running

The purpose of this phase is to **quickly experience the standard project process**, verifying whether the environment can successfully compile, package, install, and run operator source code.

### 1. Compile the scopy operator

After the environment is ready (take care to match the software and source code versions), enter the environment, access the project source code root directory, and compile the specified operator.

General compilation command format: `bash build.sh --pkg --soc=<chip version> --ops=<operator name>`. Taking the scopy operator as an example, the compilation command is as follows:

```bash
bash build.sh --pkg --soc=${soc_version} --ops=scopy
```

This section uses scopy for compilation and running. Set `${soc_version}` according to the following platforms.

Visit the [CANN Download Center](https://www.hiascend.com/cann/download), copy the hardware query command according to the page prompts, execute it in the current environment to return the chip ID information, and then enter it back on the official website and press Enter to obtain the product name. The ${soc_version} values corresponding to the product names are as follows. Pass the parameters according to the actual scenario.

- Atlas A2 training products / Atlas A2 inference products: use ascend910b
- Atlas A3 training products / Atlas A3 inference products: use ascend910_93
- 950 series products: use ascend950

Ascend 310P corresponds to `arch20`. The operator and tests of scopy in this section use `arch22` or `arch35`, so please use the platforms supported above. The examples of modifying the kernel later use A2/A3. For the complete support scope, see the [Copy operator](../blas/copy/README_en.md).

<img src="./zh/figures/socInfo.png" alt="Chip version" width="800px" height="160px">

If the following message is displayed, the compilation succeeded.

```bash
Self-extractable archive "cann-<chip name>-ops-blas_${cann_version}_linux-${arch}.run" successfully created.
```

After the compilation succeeds, the run package is stored in the `build_out` directory of the project root directory. The chip name in the file name changes with the `--soc` parameter (for example, `ascend910b` corresponds to `910b`, and `ascend950` corresponds to `950`). `${cann_version}` is taken from `OPS_BLAS_RUN_VERSION` in the repository's `cmake/version.cmake` (currently fixed to 9.0.0) and is unrelated to the locally installed CANN toolkit version.

### 2. Install the scopy operator package

> **Note**: The run package must be installed with the `--install` parameter; without parameters, only the help information is displayed and no installation occurs. You can specify the installation directory with `--install-path=<path>`. The default installation path is `/usr/local/Ascend` for the root user and `~/Ascend` for ordinary users.

Set `ops_blas_run` to the complete file name from the successful compilation log of this run; do not use wildcards (such as `cann-*-ops-blas_*.run`) to locate the installation package: if multiple run packages of other chips or versions are retained in the `build_out/` directory, Bash will execute the multiple files expanded by the wildcard separately as commands and arguments, causing the installation to fail (displaying the help information with exit code 1). The following uses the aarch64 installation package of Ascend 950 as an example.

```bash
ops_blas_run='./build_out/cann-950-ops-blas_9.0.0_linux-aarch64.run'
"$ops_blas_run" --install --quiet
```

### 3. Quick verification: run the operator sample

General running command format: `bash build.sh --soc=${soc_version} --ops=<operator name> --run`.

Taking the scopy operator as an example, its test sample is located in `test/copy/scopy/arch22/scopy_test.cpp`. Run this sample to verify whether the operator functionality generated by this source code compilation works properly. Do not pass `--pkg` here: this command runs the test program built from this source code, and does not package or verify the run package installed in the preceding step. To link and verify the installed library in an independent project, see [Compilation and Running Example](en/develop/compile_and_run_example.md).

```bash
bash build.sh --soc=${soc_version} --ops=scopy --run
```

Expected output: `scopy_test` completes the Scopy data comparison. This test entry also runs Ccopy, so the complete log contains two comparison groups of Scopy and Ccopy and two null-handle negative prompts; only the data comparison part of Scopy is excerpted below.

```text
========== Running scopy_test ==========
Output: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
Golden: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
[Success] Case accuracy is verification passed.
```

> **Tip**: If the compilation has been completed and you only need to re-verify the functionality, you can directly run the compiled binary without compiling again. After compilation, the test binary is located in `build/test/<family>/<operator name>/<operator name>_test`. For example, the test file of the scopy operator is `build/test/copy/scopy/scopy_test`, which can be executed directly:
  >
> ```bash
> ./build/test/copy/scopy/scopy_test
> ```

## II. Operator Development

The purpose of this phase is to try **modifying the kernel function code** of the successfully running scopy operator.

### 1. Modify the kernel implementation

Find the core kernel implementation file of the scopy operator, `blas/copy/arch22/scopy_kernel.cpp`. The transfer of scopy takes two paths:

- `SingleIteration`: transfers one complete block at a time (90KB / 4B = 23040 elements), executed only when the data volume of a single core reaches 23040 elements;
- `SingleIterationAligned`: transfers the remaining elements of less than one block, **and the default sample (16384 elements, 8 cores, 2048 elements per core) takes only this path**.

Taking `SingleIterationAligned` as an example, try commenting out the output transfer `DataCopyPad` operation within it:

```cpp
template <typename T>
__aicore__ inline void CopyAIV<T>::SingleIterationAligned(uint32_t curOffset, uint32_t dataCount)
{
    uint8_t paddingNum = elementsPerBlock - dataCount % elementsPerBlock;
    DataCopyExtParams copyParams{1, dataCount * BYTENUM_PER_FLOAT32, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};

    LocalTensor<T> inLocal = inQueue.AllocTensor<T>();
    DataCopyPad(inLocal, inGM[curOffset], copyParams, padParams);
    inQueue.EnQue<T>(inLocal);

    int32_t eventIDMTE2ToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventIDMTE2ToMTE3);

    LocalTensor<T> outLocal = inQueue.DeQue<T>();
    // Comment out the output transfer, recompile and run, and observe the comparison result of the sample
    // DataCopyPad(outGM[curOffset], outLocal, copyParams);
    inQueue.FreeTensor(outLocal);

    int32_t eventIDMTE3ToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
}
```

### 2. Compilation and verification

Repeat the steps in the [Compilation and Running](#i-compilation-and-running) section:

1. **Recompile**:
    First return to the project root directory, and the compilation command is as follows:

    ```bash
    bash build.sh --pkg --soc=${soc_version} --ops=scopy
    ```

2. **Reinstall**: update `ops_blas_run` according to the successful compilation log of this run.

    ```bash
    ops_blas_run='./build_out/cann-950-ops-blas_9.0.0_linux-aarch64.run'
    "$ops_blas_run" --install --quiet
    ```

3. **Re-verify**:

    ```bash
    bash build.sh --soc=${soc_version} --ops=scopy --run
    ```

4. **Expected result**: after the output transfer is commented out, the sample prints a comparison failure, indicating that the modification has taken effect through compilation and that the test can capture the problem (the output vector of the sample is initialized to 2.3 and the input vector is 1.2; after the output transfer is commented out, the output keeps the initial value 2.3, inconsistent with the expected value 1.2):

    ```text
    ========== Running scopy_test ==========
    Output: 2.3 2.3 2.3 2.3 2.3 2.3 2.3 2.3 ...
    Golden: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
    [Failed] Case accuracy is verification failed!
    ```

5. **Restore and verify**: after restoring the comment to the original code, recompile, install, and run, and the output returns to a successful accuracy comparison, completing the closed loop of "modify → compile → verify":

    ```text
    ========== Running scopy_test ==========
    Output: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
    Golden: 1.2 1.2 1.2 1.2 1.2 1.2 1.2 1.2 ...
    [Success] Case accuracy is verification passed.
    ```

> **Note**: The scopy and ccopy cases in the sample reuse the same kernel, so both cases print a comparison failure after commenting, which is an expected phenomenon.
  >
> If you instead comment out the output transfer in `SingleIteration`, the default sample (2048 elements per core) does not go through that path, and the test still prints `[Success]`; you need to scale up the sample data volume so that a single core reaches 23040 elements (for example, the 8 cores in `test/copy/scopy/arch22/scopy_test.cpp` total 184320 elements) to observe the effect.

## III. Operator Debugging

This phase uses the scopy operator as an example to add printing to the operator and collect operator performance data, to facilitate subsequent problem analysis and locating.

### 1. Printing

If the operator has problems such as execution failure or accuracy anomalies, add printing for problem analysis and locating.

Make code modifications in `blas/copy/arch22/scopy_kernel.cpp` (if you have commented out the output transfer in "II. Operator Development", restore the code first before continuing with this section). The following two examples are added in `Process()` and `SingleIterationAligned()` respectively, and both are executed by the default sample; `SingleIteration` is executed only when the data volume of a single core reaches 23040 elements, so scale up the sample data volume first if you need to add printing in that path.

* **printf**

  This API supports printing scalar-type data, such as integers, characters, and booleans. For details, see "Operator Tuning APIs > printf" in the [Ascend C API](https://hiascend.com/document/redirect/CannCommunityAscendCApi). Add it in `CopyAIV<T>::Process()`:

  ```cpp
  // Print the data volume and start offset of the current core
  AscendC::PRINTF("Block %d: n is %u, calNum is %u, startOffset is %u\n", this->vecIdx, this->n, this->calNum,
                  this->startOffset);
  ```

* **DumpTensor**

  This API supports dumping the content of a specified tensor, and also supports printing custom additional information, such as the current line number. For details, see "Operator Tuning APIs > DumpTensor" in the [Ascend C API](https://hiascend.com/document/redirect/CannCommunityAscendCApi). Add one line after the existing statement `LocalTensor<T> outLocal = inQueue.DeQue<T>();` in `SingleIterationAligned()`:

  ```cpp
  // Print the information of the first 32 elements of outLocal
  AscendC::DumpTensor(outLocal, 0, 32);
  ```

  > **Output location and enabling conditions**
  >
  > `DumpTensor` is enabled by default; if `ASCENDC_DUMP=0` is defined at compile time, the output is disabled. The actual output location and execution method depend on the execution method and CANN version:
  >
  > - The ST process of this QuickStart is single-operator direct invocation, and the test framework uses `aclInit(nullptr)` without loading the dump configuration, so the output is usually displayed directly on the process terminal. If you cannot see it, enable log printing first and rerun:
  >
  >   ```bash
  >   export ASCEND_GLOBAL_LOG_LEVEL=1          # INFO; if still not visible, try 0 (DEBUG)
  >   export ASCEND_LOG_PRINT_TO_STDOUT=1       # New versions; older versions use ASCEND_SLOG_PRINT_TO_STDOUT=1
  >   ```
  >
  >   When not printed to the terminal, host logs are by default in `$HOME/ascend/log/debug/plog/plog-*.log`.
  > - To persist to disk, configure `acl.json` and pass it when calling `aclInit`:
  >
  >   ```json
  >   {
  >     "dump": {
  >       "dump_kernel_data": "tensor",
  >       "dump_path": "./dump"
  >     }
  >   }
  >   ```
  >
  >   The current ST framework uses `aclInit(nullptr)` and does not read this file; when Data Dump is not enabled, some versions write to `ASCEND_WORK_PATH/printf` or `printf/` in the current directory. The persisted files need to be parsed with `show_kernel_debug_data <bin> <out_dir>`.
  > - A single invocation is limited by the dump data volume per core (30KB by default for SIMD, 1MB in some versions), and nothing is printed when exceeded.
  >
  > If there is still no output at the preceding locations, check in order:
  > 1. `ASCENDC_DUMP=0` is not defined at compile time;
  > 2. What is running is the `libops_blas.so` built this time: after `source set_env.sh`, `${ASCEND_HOME_PATH}/lib64` takes precedence over the build directory, and old libraries render the instrumentation completely ineffective; you can first execute `export LD_LIBRARY_PATH=$(pwd)/build:$(pwd)/out/lib64:$LD_LIBRARY_PATH`;
  > 3. The instrumented code is indeed executed (the default sample goes through `SingleIterationAligned`);
  > 4. `dumpSize` does not exceed the actual length of the tensor.

### 2. Performance collection

After the operator functionality is verified as correct, you can collect operator performance data through the `msprof` tool.

- **Generate the executable file**

    Invoke the test sample of the scopy operator to generate the executable file (scopy_test), which is located in the project directory `ops-blas/build/test/copy/scopy`.

    ```bash
    bash build.sh --soc=${soc_version} --ops=scopy
    ```

- **Collect performance data**

    Enter the executable file directory of the scopy operator, `ops-blas/build/test/copy/scopy`, and execute the following command:

    ```bash
    msprof --application="./scopy_test"
    ```

The collection results are in the project directory `ops-blas/build/test/copy/scopy`, and the msprof command automatically parses and exports the performance data result files after execution. For details, see [msprof](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/T&ITools/Profiling/atlasprofiling_16_0110.html#ZH-CN_TOPIC_0000002504160251).
