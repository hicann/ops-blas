# Contribution Guide

This project welcomes developers to try it out and contribute. Before participating in community contributions, see [cann-community](https://gitcode.com/cann/community) to learn about the code of conduct, sign the CLA, and get familiar with the contribution process of the source code repository.

## Preparation

When preparing local code and submitting a PR, pay attention to the following items:

1. When submitting a PR, fill in the service background, purpose, and solution of the PR according to the PR template.
2. If your changes involve new features, new APIs, new configuration parameters, or modified code flows (other than a simple bug fix), be sure to discuss the solution through an issue first to prevent your code from being rejected. If you are not sure whether the change is a simple bug fix, it is recommended that you submit an issue for discussion.

## Contribution Scenarios

Developer contribution scenarios mainly include:

- [Contribute a new operator](#1-contribute-a-new-operator)
- [Fix operator bugs](#2-fix-operator-bugs)
- [Optimize operators](#3-optimize-operators)
- [Correct documentation](#4-correct-documentation)
- [Help resolve issues reported by others](#5-help-resolve-issues-reported-by-others)

---

## 1. Contribute a New Operator

The operator development contribution process is as follows:

![Operator development contribution flow](./docs/zh/figures/operatorDevContributionFlow.png "Operator development contribution flow")

If you want to design and implement a brand-new BLAS operator on an NPU, you are welcome to share your ideas and design solution in an issue. The complete contribution process is as follows:

### 1. Create a Requirement Issue

Create a `Requirement|需求建议` issue and describe the design solution of the new operator. The issue generally needs to contain the following content:

- **Background**
- **Value/purpose**
- **Design solution**

For detailed operation steps, refer to: [Issue Operation Guide](https://gitcode.com/cann/community/blob/master/contributor/issue-operation.md).

### 2. Requirement Review

After creating the requirement issue, apply for a SIG topic and attend the Ops-linear-algebra SIG regular meeting for review at the specified time.

- [Meeting time](https://etherpad-cann.meeting.osinfra.cn/p/sig-ops-linear-algebra)
- [Topic application](https://etherpad-cann.meeting.osinfra.cn/p/sig-ops-linear-algebra)
- [Meeting link](https://meeting.osinfra.cn/cann?sig=sig-ops-linear-algebra)

**Handling urgent requirements:**

If a requirement is urgent, you can apply for an ad-hoc SIG meeting:

1. Fill in the topic application: [Topic application](https://etherpad-cann.meeting.osinfra.cn/p/sig-ops-linear-algebra)
2. Send an email to the [maintainer](https://gitcode.com/cann/community/blob/master/CANN/sigs/ops-linear-algebra/README.md). It is recommended that the email subject indicate the requested ad-hoc SIG topic and its content

**Requirement acceptance:**

If the requirement is accepted, [SIG members](https://gitcode.com/cann/community/blob/master/CANN/sigs/ops-linear-algebra/sig-info.yaml) will assign a proper operator path to you. Submit the contributed operator to the corresponding directory under `blas/`.

### 3. PR Submission

#### Notes on PR Submission

**Preparation before submission:**

- It is recommended that you submit the PR after the requirement review is passed.
- Before submitting the PR, prepare the development environment, carefully learn the project-specific development specifications and copyright statement requirements to ensure that your contribution complies with the project standards, and sign the CLA. For detailed operation steps, refer to: [PR Operation Guide](https://gitcode.com/cann/community/blob/master/contributor/pull_request_operation.md).

**Deliverable requirements:**

| Type | Requirement | Reference |
|------|------|---------|
| Code deliverables | Provide the Host-side operator implementation, Device-side kernel implementation, and operator test files | [Quick Start](docs/QUICKSTART_en.md) |
| Documentation deliverables | The operator README is required; other documents are optional depending on the situation | Refer to an existing operator README, for example, [blas/gemm_ex/README.md](blas/gemm_ex/README.md) |
| Accuracy requirements | Newly contributed operators must meet the accuracy standard | [Open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |

**Compliance checks:**

- [ ] Does the code comply with the [C++ Coding Standards](https://gitcode.com/cann/community/blob/master/contributor/coding-standards/C++%20Coding%20standards.md)
- [ ] Does the code compile (`bash build.sh --ops=${op} --soc=${soc_version}`)
- [ ] Do all tests pass (`bash build.sh --ops=${op} --soc=${soc_version} --run`)
- [ ] Does the Markdown syntax of the documentation comply with the specifications

**Submission specifications:**

- **API declaration**: For a new operator, add the API declaration in `include/cann_ops_blas.h`.
- **Contribution directory**: Submit to the `blas/${op}/` directory as advised by SIG members. You can refer to the placement rules of existing operator files.
- **PR submission**: Use `git` commands to submit a PR to the target branch. Check whether the PR title is clear and the PR description is standardized (specifying the changed content and reason, and whether the corresponding issue is linked).

> **Note**: If you want to contribute a project-standard operator, its deliverables and development process are more complex than those of ecosystem operators, including multi-architecture support, Tiling implementation, and the GTest test framework. For the detailed contribution guide, refer to [Appendix](#appendix).

### 4. CI Gate

Trigger the open-source repository gate by commenting with the `compile` command, and make modifications based on the CI check results. Currently, the CI gate contains the following check items:

- Code compilation
- Static check (if a codecheck false positive is involved, submit it to SIG members for masking)

After the gate is passed, @ Committer in the related issue.

### 5. Committer Review

After the Committer review, review comments will be fed back. Modify the code based on the comments, and @ Committer after completion.

### 6. Maintainer Merge

After the Committer review is passed, the `/lgtm` label will be added. The Maintainer performs the final review. After confirming that everything is correct, the Maintainer adds the `/approve` label and merges the PR.

---

## 2. Fix Operator Bugs

If you find operator bugs in this project and want to fix them, you are welcome to create issues for feedback and tracking.

You can follow the guideline in [Submitting/Handling Issues](https://gitcode.com/cann/community#提交Issue处理Issue任务) to create a `Bug-Report|缺陷反馈` issue to describe the bug.

---

## 3. Optimize Operators

If you have ideas on how to enhance the generality or improve the performance of certain operator implementations in this project and want to implement these optimizations, you are welcome to contribute operator optimizations.

You can follow the guideline in [Submitting/Handling Issues](https://gitcode.com/cann/community#提交Issue处理Issue任务) to create a `Requirement|需求建议` issue to describe the optimization points and provide your design solution.

---

## 4. Correct Documentation

If you find description errors in some operator documentation in this project, you are welcome to create issues for feedback and fixes.

You can follow the guideline in [Submitting/Handling Issues](https://gitcode.com/cann/community#提交Issue处理Issue任务) to create a `Documentation|文档反馈` issue to point out the problems in the corresponding documentation. For the README documentation specification, refer to an existing operator README, for example, [blas/gemm_ex/README.md](blas/gemm_ex/README.md).

---

## 5. Help Resolve Issues Reported by Others

If you have a proper solution to a problem reported by others in the community, you are welcome to comment on the issue to exchange ideas, help others resolve problems and pain points, and jointly improve usability.

If the issue requires code modification, you can enter `/assign` or `/assign @yourself` in the issue comment box to assign the issue to yourself and follow up to help resolve the problem.

---

## Appendix

### Project-standard Operator Deliverables

```text
blas/${op}/                                # Operator source code directory (${op} is the operator name, for example, gbmv, scal, dot)
├── README.md                              # Operator documentation
└── ${arch_dir}/                           # Architecture-specific implementation (for example, arch35 and arch22)
    ├── ${interface}_host.cpp              # Host side: parameter validation, Tiling computation, and task dispatch
    ├── ${interface}_kernel.cpp            # Device side: kernel function implementation
    └── ${interface}_tiling_data.h         # Optional; Tiling data structure definition

test/${op}/${interface}/                   # Operator test directory (${op} is the operator family directory, and ${interface} is the precision API directory)
├── CMakeLists.txt                         # Test compilation configuration
├── ${interface}_param.h                   # Test parameter structure
├── ${interface}_golden.h                  # CPU golden reference implementation
└── ${arch_dir}/                           # Architecture-specific test sources
    ├── ${interface}_npu_wrapper.h         # NPU invocation wrapper
    ├── ${interface}_test.cpp              # GTest main test file
    └── ${interface}_test.csv              # CSV-driven test case data
```

> **Note**:
>
> - `${op}` is the operator name (without the precision prefix), for example, `gbmv`, `scal`, `dot`, `gemm`, and `copy`.
> - `${interface}` is the precision API name (with the precision prefix), for example, `sgbmv`, `sscal`, `sdot`, `sgemv`, and `scopy`.
> - `${arch_dir}` is the architecture subdirectory, for example, `arch22` (Atlas A2/A3) and `arch35` (Ascend 950), which is determined by the `--soc` parameter at compile time.
> - The operator source code directory (`blas/`) does **not** need a `CMakeLists.txt`, which is collected automatically by `blas/CMakeLists.txt`.
> - The test directory (`test/`) **must** provide a `CMakeLists.txt`, which calls `ops_blas_add_gtest_tests()` to register tests.
