/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <securec.h>

#include "acl/acl.h"
#include "dtype_cast.h"

// issue #1955: per-element byte size must match aclDataTypeSize exactly; the previous
// default of 4 misreported 1/2/8/16-byte dtypes (BOOL/UINT8=1, INT16/UINT16=2,
// INT64/UINT64/DOUBLE/COMPLEX64=8, COMPLEX128=16) and silently corrupted byte strides in
// quantizeToBytes/dequantizeFromBytes. Unlisted types (ACL_DT_UNDEFINED/ACL_STRING) return
// 0 so missing entries surface immediately instead of producing a fake 4-byte layout.
//
// SDK 形态兼容（!2207 检视）：ACL_HIFLOAT4/ACL_HIFLOAT4_SCALE 为高版本枚举，各 SDK 暴露
// 形态不一（9.3.0 为独立枚举；部分 SDK 以宏别名指向 ACL_FLOAT4_E1M2；旧 SDK 不暴露）。
// 两枚举不进静态 switch——宏别名形态下 case 值与 FP4 分支重合会触发 duplicate case
// value（CI PreSmoke_A2 实测）。静态 switch 先行：别名/同值形态由既有 FP4 等分支兜底，
// 口径一致；未命中的 dtype 再走探测分支。探测用依赖表达式 SFINAE（口径同 csv_loader.h
// OptionalHifloat4Value），仅识别独立枚举形态；失败返回 ACL_DT_UNDEFINED，比较恒假。
// 命中时直接委托 aclDataTypeSize，尺寸随运行时真值、不随 SDK 漂移。
namespace dtype_size_detail {
template <typename T>
inline constexpr auto DistinctHifloat4Value(int) -> decltype(T::ACL_HIFLOAT4, T{})
{
    return static_cast<T>(T::ACL_HIFLOAT4);
}

template <typename T>
inline constexpr T DistinctHifloat4Value(...)
{
    return static_cast<T>(ACL_DT_UNDEFINED);
}

template <typename T>
inline constexpr auto DistinctHifloat4ScaleValue(int) -> decltype(T::ACL_HIFLOAT4_SCALE, T{})
{
    return static_cast<T>(T::ACL_HIFLOAT4_SCALE);
}

template <typename T>
inline constexpr T DistinctHifloat4ScaleValue(...)
{
    return static_cast<T>(ACL_DT_UNDEFINED);
}

// 探测分支命中（dtype 为独立枚举形态的 HIFLOAT4/HIFLOAT4_SCALE）时委托 aclDataTypeSize，
// 尺寸随运行时真值、不随 SDK 漂移；未命中返回 0，由调用方回落未列举口径
inline size_t OptionalHifloat4Size(aclDataType dtype)
{
#ifndef ACL_HIFLOAT4
    const aclDataType probed = DistinctHifloat4Value<aclDataType>(0);
    if (probed != ACL_DT_UNDEFINED && dtype == probed) {
        return aclDataTypeSize(probed);
    }
#endif
    return 0;
}

inline size_t OptionalHifloat4ScaleSize(aclDataType dtype)
{
#ifndef ACL_HIFLOAT4_SCALE
    const aclDataType probed = DistinctHifloat4ScaleValue<aclDataType>(0);
    if (probed != ACL_DT_UNDEFINED && dtype == probed) {
        return aclDataTypeSize(probed);
    }
#endif
    return 0;
}
} // namespace dtype_size_detail

inline size_t dtypeByteSize(aclDataType dtype)
{
    switch (dtype) {
        case ACL_BOOL:
        case ACL_UINT8:
        case ACL_INT8:
        case ACL_INT4:
        case ACL_UINT1:
        case ACL_HIFLOAT8:
        case ACL_FLOAT8_E4M3FN:
        case ACL_FLOAT8_E5M2:
        case ACL_FLOAT8_E8M0:
            return 1;
        case ACL_FLOAT16:
        case ACL_BF16:
        case ACL_INT16:
        case ACL_UINT16:
            return 2;
        case ACL_FLOAT:
        case ACL_INT32:
        case ACL_UINT32:
        case ACL_COMPLEX32:
            return 4;
        case ACL_INT64:
        case ACL_UINT64:
        case ACL_DOUBLE:
        case ACL_COMPLEX64:
            return 8;
        case ACL_COMPLEX128:
            return 16;
        case ACL_FLOAT6_E3M2:
        case ACL_FLOAT6_E2M3:
        case ACL_FLOAT4_E2M1:
        case ACL_FLOAT4_E1M2:
            // FP6/FP4 打包尺寸随 SDK 演进漂移（9.3.0 运行时真值为 8），委托运行时
            return aclDataTypeSize(dtype);
        default:
            break;
    }
    const size_t optionalSize = dtype_size_detail::OptionalHifloat4Size(dtype);
    if (optionalSize != 0) {
        return optionalSize;
    }
    const size_t optionalScaleSize = dtype_size_detail::OptionalHifloat4ScaleSize(dtype);
    if (optionalScaleSize != 0) {
        return optionalScaleSize;
    }
    return 0;
}

inline uint8_t floatToFp8E4m3(float val)
{
    if (std::isnan(val))
        return 0x7F;
    if (std::isinf(val))
        // issue #1817: E4M3FN has no Inf encoding; only 0x7F/0xFF are NaN.
        // -Inf must encode as 0xFF (-NaN), not 0xF8 (which decodes to -256.0f).
        return (val < 0) ? 0xFF : 0x7F;
    if (val == 0.0f)
        return 0;

    uint32_t sign = 0;
    float absVal = val;
    if (val < 0) {
        sign = 1;
        absVal = -val;
    }

    const float maxVal = 448.0f;
    if (absVal > maxVal)
        absVal = maxVal;

    if (absVal < 0x1p-6f) {
        // issue #1202: 次正规区步长固定为 2^-9，就进舍入允许尾数进位到 8——
        // 位型 8 即最小正规数 2^-6（0x08/0x88），不得钳为最大次正规 7
        int submant = static_cast<int>(absVal * 512.0f + 0.5f);
        return static_cast<uint8_t>((sign << 7) | submant);
    }

    int eExp = static_cast<int>(std::floor(std::log2(absVal)));
    float norm = absVal / std::pow(2.0f, eExp);
    int eMant = static_cast<int>((norm - 1.0f) * 8.0f + 0.5f);
    if (eMant > 7) {
        eMant = 0;
        eExp++;
    }

    eExp += 7;
    if (eExp >= 15) {
        // issue #819: E4M3FN 无 Inf 编码，指数域上限 15 仍为有限值区间：
        // 256~448（含 248 的 RNE 进位路径）按正常有限值编码，
        // 仅进位超出可表示域时饱和到 0x7E=448，不再一律写成 0x7F=NaN。
        eExp = 15;
        if (eMant > 6) {
            eMant = 6;
        }
    }
    return static_cast<uint8_t>((sign << 7) | (eExp << 3) | eMant);
}

inline float fp8E4m3ToFloat(uint8_t fp8)
{
    uint32_t sign = (fp8 >> 7) & 1;
    uint32_t exp = (fp8 >> 3) & 0xF;
    uint32_t mant = fp8 & 0x7;
    float val;
    if (exp == 0 && mant == 0) {
        val = 0.0f;
    } else if (exp == 15 && mant == 7) {
        // issue #819: E4M3FN 仅 0x7F/0xFF 为 NaN，无 Inf 编码语义；
        // exp==15 且 mant 0~6 为 256~448 的合法有限值，走下方正常解码公式。
        val = NAN;
    } else if (exp == 0) {
        val = static_cast<float>(mant) / 8.0f * std::pow(2.0f, -6.0f);
    } else {
        val = (1.0f + static_cast<float>(mant) / 8.0f) * std::pow(2.0f, static_cast<float>(exp) - 7.0f);
    }
    return sign ? -val : val;
}

inline uint8_t floatToFp8E5m2(float val)
{
    if (std::isnan(val))
        return 0x7F;
    if (std::isinf(val))
        // issue #1817: E5M2 Inf is exp=31/mant=0; 0x7F is a NaN payload.
        // +Inf must encode as 0x7C so it round-trips to +Infinity.
        return (val < 0) ? 0xFC : 0x7C;
    if (val == 0.0f)
        return 0;

    uint32_t sign = 0;
    float absVal = val;
    if (val < 0) {
        sign = 1;
        absVal = -val;
    }

    const float maxVal = 57344.0f;
    if (absVal > maxVal)
        absVal = maxVal;

    if (absVal < 0x1p-14f) {
        // issue #1202: 次正规区步长固定为 2^-16，就进舍入允许尾数进位到 4——
        // 位型 4 即最小正规数 2^-14（0x04/0x84），不得钳为最大次正规 3
        int submant = static_cast<int>(absVal * 65536.0f + 0.5f);
        return static_cast<uint8_t>((sign << 7) | submant);
    }

    int eExp = static_cast<int>(std::floor(std::log2(absVal)));
    float norm = absVal / std::pow(2.0f, eExp);
    int eMant = static_cast<int>((norm - 1.0f) * 4.0f + 0.5f);
    if (eMant > 3) {
        eMant = 0;
        eExp++;
    }

    eExp += 15;
    if (eExp >= 31) {
        eExp = 31;
        eMant = 0;
    }
    return static_cast<uint8_t>((sign << 7) | (eExp << 2) | eMant);
}

inline float fp8E5m2ToFloat(uint8_t fp8)
{
    uint32_t sign = (fp8 >> 7) & 1;
    uint32_t exp = (fp8 >> 2) & 0x1F;
    uint32_t mant = fp8 & 0x3;
    float val;
    if (exp == 0 && mant == 0) {
        val = 0.0f;
    } else if (exp == 31) {
        val = (mant == 0) ? INFINITY : NAN;
    } else if (exp == 0) {
        val = static_cast<float>(mant) / 4.0f * std::pow(2.0f, -14.0f);
    } else {
        val = (1.0f + static_cast<float>(mant) / 4.0f) * std::pow(2.0f, static_cast<float>(exp) - 15.0f);
    }
    return sign ? -val : val;
}

// 整型量化统一模板：float 就近取整后钳到目标类型值域再落盘。宽整型在 double 域
// 钳位（float 域无法精确表示 int64/uint64 边界），比较后仅在值域内做 cast，无 UB。
template <typename T>
inline void quantizeIntToBytes(float src, uint8_t* dst, size_t dstSize)
{
    T value = 0;
    if (!std::isnan(src)) {
        const double rounded = std::nearbyint(static_cast<double>(src));
        const double lo = static_cast<double>(std::numeric_limits<T>::min());
        const double hi = static_cast<double>(std::numeric_limits<T>::max());
        if (rounded <= lo) {
            value = std::numeric_limits<T>::min();
        } else if (rounded >= hi) {
            value = std::numeric_limits<T>::max();
        } else {
            value = static_cast<T>(rounded);
        }
    }
    if (memcpy_s(dst, dstSize, &value, sizeof(value)) != EOK)
        return;
}

// 浮点家族单标量转换（FP16/BF16/FP8/BOOL/DOUBLE），命中返回 true
inline bool quantizeFloatFamilyToBytes(float src, uint8_t* dst, size_t dstSize, aclDataType dtype)
{
    switch (dtype) {
        case ACL_FLOAT16: {
            const uint16_t v = blas_common::FloatToHalf(src);
            if (memcpy_s(dst, dstSize, &v, sizeof(v)) != EOK)
                return false;
            return true;
        }
        case ACL_BF16: {
            const uint16_t v = blas_common::FloatToBf16(src);
            if (memcpy_s(dst, dstSize, &v, sizeof(v)) != EOK)
                return false;
            return true;
        }
        case ACL_FLOAT8_E4M3FN:
            dst[0] = floatToFp8E4m3(src);
            return true;
        case ACL_FLOAT8_E5M2:
            dst[0] = floatToFp8E5m2(src);
            return true;
        case ACL_BOOL:
            dst[0] = (src != 0.0f) ? 1U : 0U;
            return true;
        case ACL_DOUBLE: {
            const double v = static_cast<double>(src);
            if (memcpy_s(dst, dstSize, &v, sizeof(v)) != EOK)
                return false;
            return true;
        }
        default:
            return false;
    }
}

// 单标量 float → dtype 字节槽。槽宽由调用方按 dtypeByteSize 预留；无标量转换器的
// dtype（COMPLEX*/FP6/FP4/HIFLOAT8/E8M0/INT4/UINT1 等）走字节直通：仅拷贝源 float 前
// min(槽宽, sizeof(float)) 字节、槽内其余保持预置零——8/16 字节槽不再越界读源，
// 1/2 字节槽不再被 float 位型整写覆盖；往返语义仅对 ≥4 字节槽成立（低 4 字节位型）。
inline void quantizeScalarToBytes(float src, uint8_t* dst, size_t dstSize, aclDataType dtype)
{
    switch (dtype) {
        case ACL_INT8:
            quantizeIntToBytes<int8_t>(src, dst, dstSize);
            break;
        case ACL_UINT8:
            quantizeIntToBytes<uint8_t>(src, dst, dstSize);
            break;
        case ACL_INT16:
            quantizeIntToBytes<int16_t>(src, dst, dstSize);
            break;
        case ACL_UINT16:
            quantizeIntToBytes<uint16_t>(src, dst, dstSize);
            break;
        case ACL_INT32:
            quantizeIntToBytes<int32_t>(src, dst, dstSize);
            break;
        case ACL_UINT32:
            quantizeIntToBytes<uint32_t>(src, dst, dstSize);
            break;
        case ACL_INT64:
            quantizeIntToBytes<int64_t>(src, dst, dstSize);
            break;
        case ACL_UINT64:
            quantizeIntToBytes<uint64_t>(src, dst, dstSize);
            break;
        default:
            if (!quantizeFloatFamilyToBytes(src, dst, dstSize, dtype)) {
                if (memcpy_s(dst, dstSize, &src, std::min(sizeof(float), dstSize)) != EOK)
                    return;
            }
            break;
    }
}

inline std::vector<uint8_t> quantizeToBytes(const std::vector<float>& src, aclDataType dtype)
{
    if (src.empty())
        return {};
    const size_t elemSize = dtypeByteSize(dtype);
    if (elemSize == 0)
        return {};
    std::vector<uint8_t> dst(src.size() * elemSize);
    for (size_t i = 0; i < src.size(); i++) {
        quantizeScalarToBytes(src[i], &dst[i * elemSize], dst.size() - i * elemSize, dtype);
    }
    return dst;
}

// 槽内钳制读取定宽位型：读取长度按 min(sizeof(T), srcSize) 钳制，失败返回 0
template <typename T>
inline T loadOrZero(const uint8_t* src, size_t srcSize)
{
    T value = 0;
    if (memcpy_s(&value, sizeof(value), src, std::min(sizeof(value), srcSize)) != EOK)
        return T(0);
    return value;
}

// 单标量 dtype 字节槽 → float。读取长度钳到槽内剩余字节，宽类型槽不再越界写目标；
// 无标量转换器的 dtype 按低 min(槽宽, sizeof(float)) 字节位型直读（与既有 4 字节
// float 位型语义兼容），1/2 字节槽读出值无类型语义（该类 dtype 无 float 标量转换）。
inline float dequantizeScalarFromBytes(const uint8_t* src, size_t srcSize, aclDataType dtype)
{
    switch (dtype) {
        case ACL_INT8:
            return static_cast<float>(loadOrZero<int8_t>(src, srcSize));
        case ACL_UINT8:
            return static_cast<float>(loadOrZero<uint8_t>(src, srcSize));
        case ACL_INT16:
            return static_cast<float>(loadOrZero<int16_t>(src, srcSize));
        case ACL_UINT16:
            return static_cast<float>(loadOrZero<uint16_t>(src, srcSize));
        case ACL_INT32:
            return static_cast<float>(loadOrZero<int32_t>(src, srcSize));
        case ACL_UINT32:
            return static_cast<float>(loadOrZero<uint32_t>(src, srcSize));
        case ACL_INT64:
            return static_cast<float>(loadOrZero<int64_t>(src, srcSize));
        case ACL_UINT64:
            return static_cast<float>(loadOrZero<uint64_t>(src, srcSize));
        case ACL_FLOAT16:
            return blas_common::HalfToFloat(loadOrZero<uint16_t>(src, srcSize));
        case ACL_BF16:
            return blas_common::Bf16ToFloat(loadOrZero<uint16_t>(src, srcSize));
        case ACL_FLOAT8_E4M3FN:
            return fp8E4m3ToFloat(src[0]);
        case ACL_FLOAT8_E5M2:
            return fp8E5m2ToFloat(src[0]);
        case ACL_BOOL:
            return static_cast<float>(src[0] != 0);
        case ACL_DOUBLE:
            return static_cast<float>(loadOrZero<double>(src, srcSize));
        default:
            break;
    }
    return loadOrZero<float>(src, srcSize);
}

inline std::vector<float> dequantizeFromBytes(const std::vector<uint8_t>& src, aclDataType dtype, size_t count)
{
    const size_t elemSize = dtypeByteSize(dtype);
    if (src.empty() || count == 0 || elemSize == 0)
        return {};
    std::vector<float> dst(count);
    for (size_t i = 0; i < count; i++) {
        dst[i] = dequantizeScalarFromBytes(&src[i * elemSize], src.size() - i * elemSize, dtype);
    }
    return dst;
}

inline void quantizeRoundTrip(std::vector<float>& data, aclDataType dtype)
{
    auto bytes = quantizeToBytes(data, dtype);
    auto result = dequantizeFromBytes(bytes, dtype, data.size());
    data.swap(result);
}
