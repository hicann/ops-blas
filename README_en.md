# ops-blas

## 🔥Latest News

- [2026/06] The blas directory adds Level-3 mixed-precision GEMM APIs: [aclblasGemmEx](blas/gemm_ex/), [aclblasGemmBatchedEx](blas/gemm_batched_ex/), [aclblasSgemmGroupedBatched](blas/gemm_grouped_batched/), and more. Completes the batched LAPACK solution chain on A5: [aclblasSgetrfBatched](blas/getrf_batched/), [aclblasSgetriBatched](blas/getri_batched/), [aclblasSgelsBatched](blas/gels_batched/), [aclblasSgetrsBatched](blas/getrs_batched/), and more.
- [2026/05] The blas directory adds computation APIs such as [aclblasSgbmv](blas/gbmv/), [aclblasSsbmv](blas/sbmv/), [aclblasSspmv](blas/spmv/), and [aclblasStpsv](blas/tpsv/).
- [2026/03] The ops-blas project is launched, providing BLAS computation APIs and the modern, flexible aclBLASLt interface.

## 🚀Overview

ops-blas is the operator library in [CANN](https://hiascend.com/software/cann) (Compute Architecture for Neural Networks) that provides high-performance linear algebra computation and lightweight GEMM invocation.

## 🛠️Environment Preparation

[Environment deployment](docs/en/install/quick_install.md) is a prerequisite for experiencing the capabilities of this project. Install the NPU driver and the CANN package first to ensure that the environment works properly.

## ⬇️Source Code Download

After the environment is ready, download the source code of the branch that matches the CANN version. Run the following command and replace \$\{tag\_version\} with the branch tag name.

> Note: If the matching branch source code already exists in the environment, **you can skip this step**. For example, CANNLab provides the source code corresponding to the latest commercial CANN release by default.

```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-blas.git
```

Note: For the CANNLab cloud development environment, the source code matching the latest commercial CANN release is provided by default. To obtain the source code of other versions, use the preceding command.

## 📖Learning Tutorials

- [Quick Start](docs/QUICKSTART_en.md): Quickly experience the core basic capabilities of the project from scratch, covering source code compilation, operator invocation, development, debugging, and other operations.
- [Compilation and Running Example](docs/en/develop/compile_and_run_example.md): Compile and link the installed ops-blas library in an independent project.

## 💬Related Information

- [Directory Structure](docs/en/install/dir_structure.md)
- [API List](docs/en/api_list.md)
- [Contribution Guide](CONTRIBUTING_en.md)
- [Security Statement](SECURITY_en.md)
- [License](LICENSE)
- [SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-linear-algebra)

## 🤝Contact Us

The functions and documentation of this project are being continuously updated and improved. It is recommended that you follow the latest version.

- **Issue feedback**: Submit issues through GitCode [Issues](https://gitcode.com/cann/ops-blas/issues).
- **Community interaction**: Join discussions through GitCode [Discussions](https://gitcode.com/cann/ops-blas/discussions).
- **Technical column**: Obtain technical articles, such as serial tutorials and best practices, through GitCode [Wiki](https://gitcode.com/cann/ops-blas/wiki).
