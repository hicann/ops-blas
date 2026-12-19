/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ── sspr2 arch22 ST（GTest + CSV 驱动，NPU 后端） ───────────────────────────
// 执行流：CSV 装载 → fill+seed 生成 → aclblasSspr2_npu → 返回码断言
// → check 分派（GOLDEN/AP_UNCHANGED/NAN_PROPAGATE/NO_COMPUTE/STATUS_ONLY/
// FRAME_GUARD）→ 逐 case_id 输出 EVIDENCE 行。
// 组成：
//   Sspr2Arch22 —— 测试用例 CSV（19 列）逐条执行；
//   Sspr2Pf     —— TC_PF 性能用例（sspr2_test.csv，200 条，perf/verify 双模式）。

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <vector>

#include "verify.h"
#include "blas_test.h"
#include "csv_loader.h"
#include "sspr2_param.h"
#include "sspr2_golden.h"
#include "sspr2_npu_wrapper.h"
#include "Sspr2Arch22Test.h"
#include "Sspr2Arch22PfTest.h"

using sspr2_pf::CaseBuffers;
using sspr2_pf::PrepareBuffers;
using sspr2_pf::PrintEvidence;

namespace {

// FRAME_GUARD 用例显式长度元数据（装载层长度断言配合）
const std::map<std::string, std::map<std::string, size_t>>& FrameGuardCases()
{
    static const std::map<std::string, std::map<std::string, size_t>> kGuard = {
        {"SSPR2-L2-016", {{"ap", 5}}},
    };
    return kGuard;
}

} // namespace

// ── TEST_F: handle=nullptr（CSV 无 handle 列，由测试工程构造） ──
TEST_F(Sspr2Arch22Test, NullHandle)
{
    float alpha = 1.0f;
    float x[16] = {0};
    float ap[136] = {0};
    aclblasStatus_t ret = aclblasSspr2_npu(nullptr, ACLBLAS_UPPER, 16, &alpha, x, 1, x, 1, ap);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_HANDLE_IS_NULLPTR));
    PrintEvidence("SSPR2-L0-010-wrapper", "ACLBLAS_STATUS_HANDLE_IS_NULLPTR", "STATUS_ONLY", "PASS");
}

// issue #1890：alpha 按 API 口径为 Host 内存指针，Device 指针须在解引用前被
// 指针位置校验拒绝并返回明确错误码（与 arch35 口径一致），不得访问设备地址。
// 直接调用 aclblasSspr2：被拒绝时不会启动 kernel，Host 侧 x/ap 指针不会被引用。
TEST_F(Sspr2Arch22Test, DeviceAlphaRejected)
{
    constexpr int n = 16;
    const float alphaHost = 2.5f;
    float x[16] = {0};
    float ap[136] = {0};
    void* dAlpha = nullptr;
    ASSERT_EQ(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemcpy(dAlpha, sizeof(float), &alphaHost, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    const aclblasStatus_t ret =
        aclblasSspr2(Sspr2Arch22Test::handle_, ACLBLAS_UPPER, n, static_cast<const float*>(dAlpha), x, 1, x, 1, ap);
    aclrtFree(dAlpha);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(ACLBLAS_STATUS_INVALID_VALUE));
    PrintEvidence("SSPR2-L0-011-device-alpha", "ACLBLAS_STATUS_INVALID_VALUE", "STATUS_ONLY", "PASS");
}

// 测试用例 CSV（19 列，与本文件同目录）
static std::vector<Sspr2Param> GetAllSspr2Cases()
{
    std::string dir;
    {
        std::string p(__FILE__);
        size_t s = p.rfind('/');
        if (s != std::string::npos)
            dir = p.substr(0, s + 1);
    }
    return GetCasesFromCsv<Sspr2Param>(dir + "sspr2_test_cases.csv");
}

INSTANTIATE_TEST_SUITE_P(
    Sspr2Arch22, Sspr2Arch22Test, ::testing::ValuesIn(GetAllSspr2Cases()), PrintCaseInfoString<Sspr2Param>);

TEST_P(Sspr2Arch22Test, CsvDriven)
{
    const Sspr2Param& p = GetParam();
    const auto& c = p.core;
    ASSERT_NE(c.check, sspr2_st::CheckKind::UNKNOWN) << "[" << c.caseId << "] unknown check kind";

    // FRAME_GUARD：装载层长度断言，不向算子下发
    if (c.check == sspr2_st::CheckKind::FRAME_GUARD) {
        auto it = FrameGuardCases().find(c.caseId);
        ASSERT_NE(it, FrameGuardCases().end()) << "[" << c.caseId << "] lacks guard metadata";
        for (const auto& kv : it->second) {
            const size_t expect = (kv.first == "ap") ? c.ApLen() : (kv.first == "x" ? c.XLen() : c.YLen());
            EXPECT_NE(kv.second, expect) << "[" << c.caseId << "] declared len unexpectedly matches";
        }
        PrintEvidence(c.caseId, "FRAME_GUARD(loader)", "FRAME_GUARD", "PASS");
        return;
    }

    CaseBuffers b = PrepareBuffers(p);
    // CSV 无 handle 列：expect=HANDLE_IS_NULLPTR 的用例（L0-010/L2-010）
    // 由测试工程构造 nullptr handle，其余用框架共享有效句柄。
    const bool expectNullHandle = (c.expectResult == "ACLBLAS_STATUS_HANDLE_IS_NULLPTR");
    const aclblasStatus_t ret = aclblasSspr2_npu(
        expectNullHandle ? nullptr : Sspr2Arch22Test::handle_, static_cast<aclblasFillMode_t>(c.uplo), c.n, b.alphaPtr,
        b.xPtr, c.incx, b.yPtr, c.incy, b.apPtr);

    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult))
        << "[" << c.caseId << "] status mismatch: got " << sspr2_st::StatusName(ret);
    if (static_cast<int>(ret) != static_cast<int>(p.expectResult)) {
        PrintEvidence(c.caseId, sspr2_st::StatusName(ret), "STATUS", "FAIL");
        return;
    }

    const std::string retStr = sspr2_st::StatusName(ret);
    if (ret != ACLBLAS_STATUS_SUCCESS || c.check == sspr2_st::CheckKind::STATUS_ONLY) {
        PrintEvidence(c.caseId, retStr, "STATUS_ONLY", "PASS");
        return;
    }
    if (c.check == sspr2_st::CheckKind::NO_COMPUTE) {
        ASSERT_EQ(c.n, 0);
        PrintEvidence(c.caseId, retStr, "NO_COMPUTE", "PASS");
        return;
    }

    const size_t apLen = c.ApLen();
    if (c.check == sspr2_st::CheckKind::AP_UNCHANGED) {
        ASSERT_TRUE(sspr2_st::VerifyExactBits(b.apPtr, b.apOrig.data(), apLen))
            << "[" << c.caseId << "] AP changed under alpha=0 quick return";
        PrintEvidence(c.caseId, retStr, "AP_UNCHANGED", "PASS");
        return;
    }

    // golden：同输入调用内置 cblas_sspr2_ref（Netlib sspr2.f 语义）
    std::vector<float> golden = b.apOrig;
    Sspr2GoldenCompute(c.uplo, c.n, c.alphaNull ? 0.0f : c.alpha, b.xPtr, c.incx, b.yPtr, c.incy, golden.data());
    auto r = sspr2_st::VerifyGoldenTolerance(b.apPtr, golden.data(), apLen, c.rtol, c.atol, 1e-2);
    ASSERT_TRUE(r.Pass(c.matchedRatio)) << "[" << c.caseId << "] tol fail: mismatch=" << r.mismatchCount
                                        << " ratio=" << r.matchedRatio << " maxAbsErr=" << r.maxAbsErr;

    if (c.check == sspr2_st::CheckKind::NAN_PROPAGATE) {
        ASSERT_GT(sspr2_st::CountNan(b.apPtr, apLen), size_t{0});
        PrintEvidence(c.caseId, retStr, "NAN_PROPAGATE", "PASS");
        return;
    }
    PrintEvidence(c.caseId, retStr, "GOLDEN", "PASS");
}

INSTANTIATE_TEST_SUITE_P(
    Sspr2Pf, Sspr2Arch22PfTest, ::testing::ValuesIn(sspr2_pf::GetPfCases()),
    PrintCaseInfoString<sspr2_pf::Sspr2PfParam>);

TEST_P(Sspr2Arch22PfTest, PerfDriven)
{
    const sspr2_pf::Sspr2PfParam& p = GetParam();
    if (sspr2_pf::PfVerifyMode()) {
        RunPfVerifyCase(p);
        return;
    }
    RunPfPerfCase(p);
}
