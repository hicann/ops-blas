# Compilation and Running Example

## Prerequisites

- Ensure that the basic environment has been set up, including the NPU driver and firmware, and the CANN software packages (toolkit + ops). For the environment setup, see [Environment Deployment](../install/quick_install.md).

## Step 1: Compile and install ops-blas

Before compiling, first complete [Download Source Code](../install/quick_install.md#install-basic-dependencies), [Install Basic Dependencies](../install/quick_install.md#install-basic-dependencies), and [Configure CANN Environment Variables](../install/quick_install.md#environment-variable-configuration) in [Environment Deployment](../install/quick_install.md).

1. Compile to generate the run installation package.

    Taking Ascend 950 as an example, execute the following in the ops-blas source code root directory:

    ```bash
    bash build.sh --pkg --soc=ascend950
    ```

    - The `--soc` parameter must be consistent with the chip model of the running device. Supported SOC values: `ascend910b`, `ascend910_93`, `ascend950`, `ascend310p`.
    - The preceding command does not carry the `--ops` parameter and is a full compilation, with the run package containing all operators; for pruned compilation, append `--ops=<operator name 1,operator name 2>` (such as `--ops=sscal`). Note that **the run package contains only the operators compiled this time**: if the operator invoked by the example is not compiled in, `undefined reference to aclblasXxx` is reported at link time. The subsequent examples in this document invoke `aclblasSscal`, so ensure that the run package contains the `sscal` operator (using the preceding full command, or appending `--ops=sscal`).

    After the compilation succeeds, the installation package is generated in the `build_out/` directory, with a file name like `cann-950-ops-blas_<cann_version>_linux-<arch>.run`.

    - `${cann_version}`: taken from `OPS_BLAS_RUN_VERSION` in the repository's `cmake/version.cmake` (currently fixed to 9.0.0), unrelated to the locally installed CANN toolkit version (rule corrected by issue #846).
    - `${arch}`: denotes the CPU architecture, such as `aarch64` and `x86_64`.

<a id="install-the-run-package"></a>

1. Install the run package. Set `ops_blas_run` to the complete file name from the successful compilation log of this run. The following uses the aarch64 installation package of Ascend 950 as an example.

    ```bash
    ops_blas_run='./build_out/cann-950-ops-blas_9.0.0_linux-aarch64.run'
    # Grant executable permission
    chmod +x "$ops_blas_run"
    # When the installation path is not specified, the root user installs to /usr/local/Ascend by default, and ordinary users install to ~/Ascend by default
    if [ -z "${install_path:-}" ]; then
        if [ "$(id -u)" -eq 0 ]; then
            install_path=/usr/local/Ascend
        else
            install_path="${HOME}/Ascend"
        fi
    fi
    "$ops_blas_run" --install --quiet --install-path="${install_path}"
    ```

    - `${install_path}`: denotes the specified installation path; when unset, the root user installs to `/usr/local/Ascend` by default, and ordinary users install to the `~/Ascend` directory by default.
    - Set `ops_blas_run` to the complete file name output in the successful compilation log of this run; do not use wildcards (such as `cann-950-ops-blas_*.run`) to locate the installation package: if multiple run packages are retained in the `build_out/` directory, Bash will execute the multiple files expanded by the wildcard separately as commands and arguments, causing the installation to fail (displaying the help information with exit code 1).

    After installation, the header files and library files of ops-blas are installed into the CANN installation directory:

    ```text
    ${install_path}/cann/
    ├── include/
    │   ├── cann_ops_blas.h
    │   ├── cann_ops_blasLt.h
    │   └── cann_ops_blas_common.h
    └── lib64/
        ├── libops_blas.so
        └── libops_blasLt.so
    ```

## Step 2: Prepare the example code

This chapter uses the scenario where the development and running environments are co-located as an example, that is, code development and code running are on the same machine. The **aclblasSscal** API is used here as an example. For invoking other computation APIs, modify the API invocation script (*.cpp) and compilation script (CMakeLists.txt) according to the actual situation.

1. Create a project directory.

    ```bash
    mkdir -p ops-blas-example
    cd ops-blas-example
    ```

2. Create the code file `test_sscal.cpp` in the project directory.

    ```bash
    vi test_sscal.cpp
    ```

    Paste the following code into the file and save it:

    ```cpp
    #include <cstdio>
    #include <memory>
    #include <vector>

    #include "acl/acl.h"
    #include "cann_ops_blas.h"

    #define CHECK_RET(cond, return_expr) \
        do {                             \
            if (!(cond)) {               \
                return_expr;             \
            }                            \
        } while (0)

    #define LOG_PRINT(message, ...)         \
        do {                                \
            printf(message, ##__VA_ARGS__); \
        } while (0)

    class AclContext {
    public:
        explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

        ~AclContext()
        {
            if (stream_ != nullptr) {
                aclrtDestroyStream(stream_);
                stream_ = nullptr;
            }
            if (deviceSet_) {
                aclrtResetDevice(deviceId_);
                deviceSet_ = false;
            }
            if (aclInited_) {
                aclFinalize();
                aclInited_ = false;
            }
        }

        int Init()
        {
            auto ret = aclInit(nullptr);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
            aclInited_ = true;

            ret = aclrtSetDevice(deviceId_);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
            deviceSet_ = true;

            ret = aclrtCreateStream(&stream_);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
            return ACL_SUCCESS;
        }

        aclrtStream Stream() const { return stream_; }

    private:
        int32_t deviceId_;
        aclrtStream stream_ = nullptr;
        bool aclInited_ = false;
        bool deviceSet_ = false;
    };

    struct AclMemDeleter {
        void operator()(void* p) const { aclrtFree(p); }
    };
    struct BlasHandleDeleter {
        void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
    };

    int aclblasSscalTest(AclContext& ctx)
    {
        aclrtStream stream = ctx.Stream();

        // 1. Create the ops-blas handle
        aclblasHandle_t rawHandle = nullptr;
        auto blasRet = aclblasCreate(&rawHandle);
        CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
                  return blasRet);
        std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

        blasRet = aclblasSetStream(handlePtr.get(), stream);
        CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
                  return blasRet);

        // 2. Prepare Host data
        int n = 5;
        int incx = 1;
        float alpha = 2.0f;
        std::vector<float> xHostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        size_t xBytes = n * sizeof(float);

        // 3. Allocate Device memory and copy data
        void* rawMem = nullptr;
        auto aclRet = aclrtMalloc(&rawMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
        std::unique_ptr<float, AclMemDeleter> xDevicePtr(static_cast<float*>(rawMem));

        aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

        // 4. Invoke aclblasSscal (alpha is a Host pointer)
        blasRet = aclblasSscal(handlePtr.get(), n, &alpha, xDevicePtr.get(), incx);
        CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSscal failed. ERROR: %d\n", blasRet);
                  return blasRet);

        // 5. Synchronize and wait for the task execution to complete
        aclRet = aclrtSynchronizeStream(stream);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

        // 6. Copy the result from the Device back to the Host and print it
        std::vector<float> resultData(n, 0);
        aclRet = aclrtMemcpy(resultData.data(), xBytes, xDevicePtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet);
                  return aclRet);
        for (int i = 0; i < n; i++) {
            LOG_PRINT("result[%d] is: %f\n", i, resultData[i]);
        }

        return ACL_SUCCESS;
    }

    int main()
    {
        AclContext ctx(0);
        auto ret = ctx.Init();
        CHECK_RET(ret == ACL_SUCCESS, return ret);

        ret = aclblasSscalTest(ctx);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSscalTest failed. ERROR: %d\n", ret); return ret);
        return 0;
    }
    ```

3. Create the compilation script `CMakeLists.txt` in the project directory.

    ```bash
    vi CMakeLists.txt
    ```

    Paste the following content into the file and save it (no modification is needed; paths are obtained automatically through environment variables):

    ```cmake
    cmake_minimum_required(VERSION 3.14)

    project(ACLBLAS_EXAMPLE)

    add_compile_options(-std=c++11)

    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")
    set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
    set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

    add_executable(opapi_test
                   test_sscal.cpp)

    # CANN toolkit path; prefer reading the environment variable, and use the default path if unset
    if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_PATH "/usr/local/Ascend/cann")
    endif()

    # ops-blas installed content directory (containing include/ and lib64/); if it differs from the CANN installation path, specify it through the environment variable OPS_BLAS_PATH
    if(NOT "$ENV{OPS_BLAS_PATH}" STREQUAL "")
        set(OPS_BLAS_PATH $ENV{OPS_BLAS_PATH})
    else()
        set(OPS_BLAS_PATH "${ASCEND_PATH}")
    endif()

    include_directories(
        ${ASCEND_PATH}/include
        ${ASCEND_PATH}/include/aclnn
        ${OPS_BLAS_PATH}/include
    )

    target_link_libraries(opapi_test PRIVATE
                          ${ASCEND_PATH}/lib64/libascendcl.so
                          ${OPS_BLAS_PATH}/lib64/libops_blas.so)

    install(TARGETS opapi_test DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    ```

4. Configure the path environment variables.

    CMakeLists.txt obtains paths automatically through environment variables, with no manual editing needed. Execute the following commands in the current terminal to set the environment variables:

    ```bash
    # Configure the CANN environment variables (ASCEND_HOME_PATH is set automatically after sourcing set_env.sh)
    source /usr/local/Ascend/cann/set_env.sh
    # If installed at a specified path, replace it with:
    # source ${install_path}/cann/set_env.sh

    # If the ops-blas installation path differs from CANN, it needs to be specified additionally (not needed in most cases)
    # export OPS_BLAS_PATH=/your/ops-blas/install/path/cann
    ```

    > **Note**:
    >
    > - `source set_env.sh` automatically sets the `ASCEND_HOME_PATH` environment variable, and CMakeLists.txt locates the CANN header files and library files through this variable.
    > - If the run package of ops-blas has been installed into the CANN directory (see "Install the run package"), `OPS_BLAS_PATH` is the same as `ASCEND_HOME_PATH` by default, with no extra setting needed.
    > - To use the BLASLt APIs (such as `aclblasLtMatmul`), additionally link `libops_blasLt.so` in CMakeLists.txt.

## Step 3: Compile and run

The following steps are all executed in the project directory created in Step 2.

1. Create a build directory and compile.

    ```bash
    mkdir -p build
    cd build
    cmake ../ -DCMAKE_CXX_COMPILER=g++
    make
    ```

    After the compilation succeeds, the executable file `opapi_test` is generated in the `build/bin/` directory.

2. Run.

    ```bash
    cd bin
    ./opapi_test
    ```

    Taking the **aclblasSscal** API (n=5, alpha=2.0, x=[1,2,3,4,5]) as an example, the expected output is as follows:

    ```bash
    result[0] is: 2.000000
    result[1] is: 4.000000
    result[2] is: 6.000000
    result[3] is: 8.000000
    result[4] is: 10.000000
    ```

3. If the execution result reports an error and the expected result does not appear, you can use the `aclGetRecentErrMsg` API to obtain the specific error information. Example:

    ```cpp
    blasRet = aclblasSscal(handlePtr.get(), n, &alpha, xDevicePtr.get(), incx);
    if (blasRet != ACLBLAS_STATUS_SUCCESS) {
        printf("aclblasSscal failed. ERROR: %d\n[ERROR msg]%s\n", blasRet, aclGetRecentErrMsg());
        return blasRet;
    }
    ```
