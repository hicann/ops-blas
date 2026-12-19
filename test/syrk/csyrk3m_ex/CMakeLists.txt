# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# GTest CSV-driven precision and performance target.
ops_blas_add_gtest_tests(${OPS_BLAS} csyrk3m_ex_test)

target_include_directories(
    csyrk3m_ex_test
    PRIVATE
    ${CMAKE_SOURCE_DIR}/blas/syrk/arch35
    ${CMAKE_SOURCE_DIR}/test/syrk/csyrk)

# The Netlib reference dominates the full-CSV host run; this target otherwise
# inherits no optimization flag.
target_compile_options(csyrk3m_ex_test PRIVATE -O2)
