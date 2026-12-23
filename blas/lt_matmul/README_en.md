# aclblasLtMatmul — Atlas A2/A3

This directory completes the arch22 path of the existing 16-parameter public `aclblasLtMatmul`, reusing
`include/cann_ops_blasLt.h` and compiling into `ops_blasLt`; the normal `ops_blas` automatic collection excludes this directory.
arch35 goes through an independent build branch. This document describes the API, algorithms, and resource conventions of this architecture.

| Product | Supported |
|---|---|
| Atlas A2 series products | Supported |
| Atlas A3 series products | Supported |

## API Semantics

A/B/C/D FLOAT32, `ACLBLAS_COMPUTE_32F`, FLOAT32 HOST scalars, ROW, single batch, and
the DEFAULT epilogue are supported. For real values, OP_C is equivalent to OP_T, and the nine public transposition specifications are reduced to four actual transpositions. The four leading dimensions are each interpreted independently by
row width. After Create(ld=0), GetAttribute(LD) returns the original value 0, and when executing a ROW plan it is resolved as
max(1, cols); when the stride needs to be precomputed, explicitly specify a non-zero LD. C==D requires valid layouts to be identical.
For the support domain and status code differences from arch35, see [Common API Description](../../blasLt/README_en.md).

The validation order remains handle, descriptors, scalars, pointerMode, zero dimensions of m/n, layout/type/enumeration, the actually accessed
pointers, and workspace. alpha=0 or k=0 does not read A/B; beta=0 does not read C; the degenerate beta=1 makes an exact out-of-place copy of the old C,
and can be a no-op in place; beta non-zero with a null C returns an error. An explicit stream is passed as is, and the API does not synchronize implicitly.

## Algorithms and Device Memory

| Scheme | Capacity Contract | Main Path |
|---|---|---|
| H0, ID `0x22000000` | 0 bytes of additional GM workspace | Cube products write D directly; in-place with non-zero beta uses MIX to save the old C before merging; tail columns are processed serially by vectors |
| H1, ID `0x22000001` | `4*m*ceil16(n)` bytes | Logical full-N products write the padded R, then merge according to the independent C/D pitches; D is written directly when conditions are met |
| H2, ID `0x22000002` | H1 product capacity + NZ capacity of the two physical inputs + 16 bytes | First re-lay A/B exactly as NZ, then generate the product with the FP32 Cube; non-trivial alpha/beta uses R and the epilogue |
| H3, ID `0x22000003` | `4*R+16` bytes, `R=4*m*ceil16(n)` | Four-way split-K products and full merging |
| H4, ID `0x22000004` | R + NZ capacity of A + 16 bytes | A re-layout, NZ/ND Cube, and the required epilogue |
| H5, ID `0x22000005` | R | 96×160 tiles for short-K matrices |
| H9, ID `0x22000009` | R | 32-column blocking for small-M transposed matrices |
| H10, ID `0x2200000a` | A/B re-layout, NZ products, and 512B alignment margin, accounted by `BuildFusedShortStorage` | Fused path for short-K matrices, with ordered fallback for non-trivial scalars |
| H11/H12, ID `0x2200000b`/`0x2200000c` | R | Independent tiles for TT/NN short-K rectangular matrices |

`ceil16(n)=16*ceil(n/16)`. H1 requires n>=16 and the aligned pitch to be representable in INT32; otherwise, the heuristic provides only
H0. The default preference is 32 MiB; the H1 capacity of 4096² is 64 MiB, and the test wrapper explicitly sets a 128 MiB budget.
Capacity uses checked arithmetic, with the heuristic and launch sharing the model; modifying the
`max_workspace_bytes` of the capsule cannot bypass the check. A non-empty workspace only requires the 16B alignment of the common contract, and must not
overlap with the active inputs and outputs. The launch of this operator does not allocate internal device matrix workspaces.

The physical matrix `rows×cols` of H2 occupies `4*ceil16(rows)*ceil8(cols)` bytes, and for transposition, rows/cols are determined first by the
physical layout of the input. The 16-byte margin is used to align the starting points of the two NZ planes up to 32B;
the caller still only needs 16B alignment. H2 supports `0<k<=4096`, retains the capsule with a maximum base tile of 128×128, and
does not change the capacities of H0/H1. The heuristic prefers H2 only for already-verified narrow matrix families, with a sufficient budget, and when the capacity does not exceed 1.2 times the total physical span of A+B+D; when the budget is insufficient, H1/H0 are returned in sequence. The capacity of an explicit AlgoInit is still recomputed at execution time from the actual layout. All paths are counted in the packed kernel, and numerical fallbacks and degenerate scaling retain the original rules.

The allocated and actually used amounts of the caller are recorded separately. For a normal staged H1, used equals the product capacity;
alpha=1/beta=0 uses the high-order Matmul native ND output, writing D directly by logical N and the real ldd, including unaligned tail columns,
with used=0. Only ND_ALIGN requires padding the output rows, and this restriction cannot be applied to ND. Degenerate scaling and the numerical fallback executed in Netlib order also do not use R,
but an explicit H1 must still satisfy the capacity contract. Test canaries and alignment margins are test overhead and are listed separately.

For numerically sensitive small matrices, long K, non-finite scalars, or large-coefficient reductions, the vector fallback with Netlib FP32 ordering can be used;
the routing conditions are subject to the final frozen source code. H0 MIX uses one group of AIC and two AIVs, coordinating the old-C snapshot,
product, and merging through flags 8/9/10, with a complete handshake for empty half-blocks. The core count and on-chip capacity are obtained through platform APIs, and HF32 is disabled for the FP32 Cube.

For the TN output of long-K H1 using a 128×128 grid, 64×192 is selected if switching to 64×192 can increase the number of computation cores within a single round, and the task count
does not exceed the available AICs. The full K and the logical N tail columns are still computed by the actual pitch, and the on-chip resources,
workspace capacity, and numerical fallback rules follow H1.

The capsule retains the 16-byte `PackedAlgo` and the magic `0xACBD1234`, validating the algorithm ID, tile, policy, buffers,
splitK, and flags. The public declaration and configuration API ABI are retained, and no parallel Matmul/AlgoCheck APIs are added. The support domain, budget, and priority of the above optimized algorithms are subject to the `Supports*`, `Build*Storage`, and
`aclblasLtMatmulAlgoGetHeuristic` implementations in the frozen host; H1/H0 are retained when the budget is insufficient. The original capacity
contracts of H0/H1/H2 remain unchanged. Enabled paths such as H10 are included in the full API timing, and the evidence for historical unfused candidates is retained independently.

## Files and Test Project

`arch22/lt_matmul_host.cpp` handles parameter validation, algorithm selection, workspace, and task dispatch;
`lt_matmul_tiling.h` defines the internally passed-by-value parameters, and `lt_matmul_kernel.h` declares the internal launch API.
The related kernels are merged by computation path:

| File | Computation Path |
|---|---|
| `lt_matmul_cube_kernel.cpp` | ND Cube, MIX in-place epilogue, and the TN 64×192 variant |
| `lt_matmul_pack_kernel.cpp` | NZ two-sided/one-sided packing and the 16/64/80-row variants |
| `lt_matmul_rect_kernel.cpp` | Rectangular short K, 160-column bands, and the NZ-input Cube variant |
| `lt_matmul_split_kernel.cpp`, `lt_matmul_h9_kernel.cpp` | split-K and long-K pipelines |
| `lt_matmul_mixed_nz_kernel.cpp`, `lt_matmul_fused_short_kernel.cpp` | NZ MIX and short-K fused pipelines |
| `lt_matmul_fused_scale_kernel.cpp`, `lt_matmul_vector.cpp`, `lt_matmul_ordered.cpp` | Fused scaling, vector epilogue, and ordered numerical fallback |

The implementation is compiled into `ops_blasLt`, and tests use the unified repository build entry and the `blasLtMatmul_test` target.
The regression files of GTest are compiled independently; the original 1200-line task CSV, 200-line GPU table, and 36 supplementary CSVs are located in
`test/lt_matmul/arch22/`. For the accuracy and performance criteria, see [Test Rules](../../test/lt_matmul/README_en.md).
