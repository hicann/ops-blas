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

#include <cstdint>
#include <iostream>
#include <string>

// ── Safe numeric parsers（issue #660：解析失败输出可见告警后回退默认值，
//    不再静默吞掉——CSV 拼写错误/脏数据至少留下可检索的信号）──
inline void ReportParseFallback(const char* parser, const std::string& s, double def)
{
    std::cout << "[csv_loader] " << parser << " failed for '" << s << "', using default " << def << std::endl;
}

inline int parseInt(const std::string& s, int def = 0)
{
    try {
        return std::stoi(s);
    } catch (...) {
        ReportParseFallback("parseInt", s, def);
        return def;
    }
}
inline int64_t parseInt64(const std::string& s, int64_t def = 0)
{
    try {
        return std::stoll(s);
    } catch (...) {
        ReportParseFallback("parseInt64", s, def);
        return def;
    }
}
inline float parseFloat(const std::string& s, float def = 0.0f)
{
    try {
        return std::stof(s);
    } catch (...) {
        ReportParseFallback("parseFloat", s, def);
        return def;
    }
}
inline double parseDouble(const std::string& s, double def = 0.0)
{
    try {
        return std::stod(s);
    } catch (...) {
        ReportParseFallback("parseDouble", s, def);
        return def;
    }
}
inline uint32_t parseUint(const std::string& s, uint32_t def = 0)
{
    try {
        unsigned long val = std::stoul(s);
        if (val > UINT32_MAX) {
            ReportParseFallback("parseUint", s, def);
            return def;
        }
        return static_cast<uint32_t>(val);
    } catch (...) {
        ReportParseFallback("parseUint", s, def);
        return def;
    }
}
