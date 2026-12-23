# Project Directory

> Some directories or files listed in this chapter are optional; please refer to the actual deliverables. Also note:
>
> - **Directory structure**: `blas/` can be the `${op}/archXX/` structure (such as `blas/gbmv/arch35/`), where `${op}` is the operator name (the family name without the precision prefix, such as `gbmv` and `scal`).
> - **Operator directory and source code prefix**: the file name prefixes such as `*_host.cpp` and `*_kernel.cpp` within the `${op}` directory under `blas/` are consistent with the specific API name (for example, `blas/gbmv/arch35/sgbmv_host.cpp`); refer to the actual files in the directory.
> - **Test subdirectory naming**: subdirectories under `test/` are organized by operator name, and some operators contain precision variant subdirectories (such as `test/gbmv/sgbmv/`); refer to the actual directories under `test/`.
> - **Platform pruning**: some operators do not participate in compilation according to the asc-devkit version switches (the `TENSOR_API_OPS`/`ENABLE_BLAS_*` lists in `blas/CMakeLists.txt`). If the corresponding directory is missing in the local repository or there is no executable, it results from the project pruning strategy.
> - **Architecture subdirectories**: if an `${arch_dir}` (such as `arch35` and `arch22`) exists under an operator directory, it denotes the differentiated implementation for a specific NPU architecture, with the top-level CMake deciding whether to compile it according to the current SOC; the absence of this directory usually indicates that the current implementation has not split architecture-specific source code.
> - **Test project**: cases under `test/` participate in the build only when `BUILD_TEST` is enabled and `TEST_NAMES` (semicolon-separated operator test subdirectory names) is set during project configuration. For details, see the root [CMakeLists.txt](../../../CMakeLists.txt) and [QuickStart](../../../docs/QUICKSTART_en.md).
> - If you need to supplement operators or documentation, you are welcome to refer to the [Contribution Guide](../../../CONTRIBUTING_en.md).

The complete directory hierarchy of the project is introduced as follows:

```text
├── cmake                                               # Project auxiliary CMake scripts (version, packaging, third-party fetching, etc.)
│   ├── asc_devkit_version.cmake                        # CANN asc-devkit version detection (#648 etc.)
│   ├── test.cmake                                      # Test target registration
│   ├── package.cmake                                   # CPack/installation package related logic
│   ├── version.cmake
│   ├── makeself.cmake
│   └── third_party                                     # Third-party dependency fetching
│       ├── makeself-fetch.cmake                        # makeself packer fetching
│       └── ops-tensor.cmake                            # ops-tensor source fetching (pinned tag, consuming header files only)
├── blas                                                # aclBLAS operator source code directory
│   ├── CMakeLists.txt                                  # blas source file collection, platform exclusion, and architecture subdirectory participation rules
│   ├── common                                          # Operator common header files and tools (types, iterators, memory and layout, etc.)
│   │   └── helper                                      # Host-side auxiliary implementations and kernel tool header files (handle, logging, pipe/tiling tools, etc.)
│   └── ${op}                                            # Operator directory (such as gbmv, dot, gemm, copy)
│       ├── README.md                                   # Operator documentation
│       └── ${arch_dir}                                 # Architecture-specific implementation (such as arch35 and arch22), with compilation decided by the SOC configuration
│           ├── ${interface}_host.cpp                   # Host side: parameter checking, task dispatch, etc.
│           ├── ${interface}_kernel.cpp                 # Device side: Ascend C / SIMT kernel function entries
│           └── ${interface}_tiling_data.h              # Optional; Tiling data structure definition
├── blasLt                                              # aclBLASLt source code directory
│   ├── CMakeLists.txt
│   ├── README.md                                       # Overall design and implementation description of LtMatmul
│   ├── api                                             # Public API implementation (aclblaslt_*.cpp, BLASLt-side entries and external logic)
│   ├── common                                          # Common auxiliary implementations and tool header files (helper)
│   ├── internal                                        # Internal implementations (include headers and src implementation sources, such as heuristic, capsule, etc.)
│   ├── matmul                                          # matmul capability implementation (engine, epilogue, and fp32/mxfp4/mxfp8 precision paths)
│   └── matrix_transform                                # Matrix layout transform implementation (arch35, engine)
├── extensions                                          # Extension operators beyond basic BLAS (operator family independent of blas/blasLt)
│   └── ${op}                                           # Extension operator directory (such as complexmatdot), containing README and archXX implementations
├── experimental                                        # Experimental operator directory (not included in the main library release process; see each subdirectory README for details)
│   └── ${op}                                           # Experimental operator directory (such as aclblasTrsmBatched, aclblasCtrsmBatched2)
├── include                                             # Public header files
│   ├── cann_ops_blas.h                                 # aclBLAS API declarations
│   ├── cann_ops_blasLt.h                               # aclBLASLt API declarations
│   └── cann_ops_blas_common.h                          # Common types and declarations
├── docs                                                # Project documentation
│   ├── QUICKSTART.md                                   # Quick start
│   └── zh
│       ├── api_list.md                                 # API list
│       ├── develop                                     # Development/design documents (compilation-and-running example, operator designs, ST development guide, etc.)
│       ├── figures                                     # Documentation image resources
│       └── install
│           ├── quick_install.md                        # Environment deployment
│           └── dir_structure.md                        # Directory structure
├── scripts                                             # Auxiliary scripts (packaging installation instructions, version information generation, etc.)
│   ├── ci                                              # CI auxiliary scripts (run_example, check_pragma_once, etc.)
│   ├── package                                         # Packaging related scripts
│   ├── tests                                           # Script self-tests
│   ├── util                                            # Tool scripts
│   ├── format_cpp.sh                                   # clang-format formatting helper
│   ├── oat_check.sh                                    # OAT compliance check
│   └── select_device.py                                # Test device selection (--device/--devices)
├── .agent                                              # Agent workflow configuration (skill definitions and initialization scripts)
│   ├── init.sh                                         # Agent environment initialization script
│   └── skills                                          # Agent skill definitions (repo-build-guide, repo-coding-rules, etc.)
├── test                                                # Test directory: operator-level C++ tests (built when BUILD_TEST=ON and TEST_NAMES is configured) and Host-side script self-tests
│   ├── CMakeLists.txt                                  # Batch add_subdirectory by TEST_NAMES
│   ├── host                                            # Host-side script self-test cases (installation, dependency detection, device selection, etc.)
│   └── ${op}                                           # Operator directory (such as gbmv, dot, scal)
│       └── ${interface}                                # Precision API subdirectory (such as sgbmv, sdot, sscal), corresponding to the tests of a single API
│           ├── CMakeLists.txt
│           ├── ${interface}_param.h                    # Optional; parameter structure
│           ├── ${interface}_golden.h                   # Optional; CPU golden
│           ├── ${interface}_test.cpp                   # Optional; executable test source file (at the root, compiled for all SOCs)
│           └── ${arch_dir}                             # Optional; architecture-specific test sources (such as arch35), with compilation decided by the SOC_ARCH_DIRS corresponding to --soc
│               ├── ${interface}_npu_wrapper.h
│               ├── ${interface}_test.cpp
│               └── ${interface}_test.csv
├── CMakeLists.txt                                      # Project entry: ops_blas / ops_blasLt libraries, installation rules, optional tests, and packaging
├── CONTRIBUTING.md                                     # Contribution guide
├── LICENSE                                             # Open-source license
├── OAT.xml                                             # OAT compliance scan configuration
├── README.md                                           # Project overview
├── SECURITY.md                                         # Security statement
├── build.sh                                            # Build script
├── install_deps.sh                                     # Dependency installation script
├── requirements.txt                                    # Python dependency list
├── .pre-commit-config.yaml                             # pre-commit hook configuration
└── ...
```
