/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemv_batched_t_bigm_sync_common.h
 * \brief Shared raw-CCE Split-M handshake and UB helpers for arch22 big-M Trans=T/C kernels.
 */

#pragma once

#include "gemv_batched_kernel_common.h"

namespace gemv_batched_arch22 {

constexpr uint32_t RAW_SYNC_READY = 1U;
constexpr uint32_t RAW_SYNC_RESET = 0U;
constexpr uint32_t RAW_SYNC_SLOT_U32_STRIDE = ALIGN_BYTES / F32_BYTES;
constexpr uint64_t RAW_VEC_MASK_ALL = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint8_t RAW_VEC_REP_BLKS = static_cast<uint8_t>(VEC_REPEAT_BLK_STRIDE);
constexpr uintptr_t RAW_UB_LIMIT_BYTES = 196608U;
constexpr uintptr_t RAW_VGATHER_BASE_LIMIT = 65536U;
constexpr uintptr_t RAW_UB_ALIGN_512 = 512U;

template <typename T>
GEMV_INLINE __ubuf__ T* RawUbPtr(uintptr_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(byteOff);
}

GEMV_INLINE uint32_t SafeModU32Common(uint32_t num, uint32_t den) { return (den == 0U) ? 0U : (num % den); }

template <event_t kEv>
GEMV_INLINE void QueueRawSyncFlagRead(__ubuf__ uint32_t* flagUb, __gm__ uint32_t* flagGm)
{
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf(flagUb, flagGm, 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, kEv);
    }
}

template <event_t kEv>
GEMV_INLINE void PollRawSyncFlagReady(__ubuf__ uint32_t* flagUb, __gm__ uint32_t* flagGm, bool prefetched)
{
    if ASCEND_IS_AIV {
        if (!prefetched) {
            QueueRawSyncFlagRead<kEv>(flagUb, flagGm);
        }
        while (true) {
            wait_flag(PIPE_MTE2, PIPE_S, kEv);
            if (*flagUb == RAW_SYNC_READY) {
                break;
            }
            set_flag(PIPE_S, PIPE_MTE2, kEv);
            wait_flag(PIPE_S, PIPE_MTE2, kEv);
            copy_gm_to_ubuf(flagUb, flagGm, 0, 1, 1, 0, 0);
            set_flag(PIPE_MTE2, PIPE_S, kEv);
        }
    }
}

template <event_t kEv>
GEMV_INLINE void FetchWsAndResetRawSyncFlag(
    __ubuf__ void* wsUb, __gm__ float* wsGm, uint16_t wsBlks, __ubuf__ uint32_t* flagUb, __gm__ uint32_t* flagGm)
{
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf(wsUb, wsGm, 0, 1, wsBlks, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, kEv);
        *flagUb = RAW_SYNC_RESET;
        set_flag(PIPE_S, PIPE_MTE3, kEv);
        wait_flag(PIPE_S, PIPE_MTE3, kEv);
        copy_ubuf_to_gm(flagGm, flagUb, 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, kEv);
    }
}

template <event_t kEv>
GEMV_INLINE void PublishWsAndSignalRawSyncFlag(
    __gm__ float* wsGm, __ubuf__ void* dotsUb, uint16_t wsBlks, __ubuf__ uint32_t* flagUb, __gm__ uint32_t* flagGm)
{
    if ASCEND_IS_AIV {
        set_flag(PIPE_V, PIPE_MTE3, kEv);
        wait_flag(PIPE_V, PIPE_MTE3, kEv);
        copy_ubuf_to_gm(wsGm, dotsUb, 0, 1, wsBlks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, kEv);
        wait_flag(PIPE_MTE3, PIPE_S, kEv);
        *flagUb = RAW_SYNC_READY;
        set_flag(PIPE_S, PIPE_MTE3, kEv);
        wait_flag(PIPE_S, PIPE_MTE3, kEv);
        copy_ubuf_to_gm(flagGm, flagUb, 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, kEv);
    }
}

} // namespace gemv_batched_arch22
