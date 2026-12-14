// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// UnifiedDcfnV4 (.dcfn v4): Single Unified Two-Phase Direct Cubeful Network
// with NNUE-style Layer-0 parent-to-child delta updates, multi-layer dynamic
// AVX2 ReLU k-list zero-skipping outer-product panels, 78-way lazy CubefulOutcomes,
// and parallel multi-context 21-roll Bellman self-play + counterfactual Take-boundary
// target collection.
#pragma once

#include "bearoff.h"
#include "board.h"
#include "cube.h"
#include "cube_vig_ridge.h"
#include "encoding.h"
#include "hybrid_nnue.h"
#include "match_equity.h"
#include "moves.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#ifndef BGBOT_DCFN_AVX2
#define BGBOT_DCFN_AVX2 1
#endif
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace bgbot {

struct DcfnV4Header {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 4;
    uint32_t flags = 1;           // bit0: has_outcomes78, bit1: has_cubeless6
    uint32_t in_dim = 320;        // 224 (legacy) or 320 (297 board + 23 Universal Two-Phase Context)
    uint32_t n_layers = 5;        // 1..6 hidden ReLU layers
    uint32_t hidden[6] = {768, 512, 256, 256, 256, 0};
    uint32_t out_classes = 78;    // 78-way CubefulOutcomes
    uint32_t reserved[4]{};
};
static_assert(sizeof(DcfnV4Header) == 64, "DcfnV4Header must be 64 bytes");

namespace dcfn_v4 {

static constexpr int IN_BOARD_DIM_224 = 201; // 196 Tesauro + 5 O(1) flags
static constexpr int IN_BOARD_DIM_320 = 297; // 196 Tesauro + 3 flags + 4 geom + 80 BG80 + 14 Race14
static constexpr int IN_BOARD_DIM     = 201; // Kept for 224-D callers
static constexpr int IN_CTX_DIM       = 23;  // Two-phase universal payoff-algebra context
static constexpr int IN_DIM_224       = 224;
static constexpr int IN_DIM_320       = 320;
static constexpr int IN_DIM           = 320; // Max supported input dimension (multiple of 32 floats)
static constexpr int MAX_IN_DIM       = 320;
static constexpr int MAX_LAYERS       = 6;
static constexpr int MAX_HID          = 1024;
static constexpr int PW               = 16;  // 16 floats = 2 AVX2 YMM registers (1 cache line)
static constexpr int CHUNK_ROWS       = 64;  // L1/L2 cache-hot batch chunk
static constexpr int OUT_CLASSES      = 78;
static constexpr int OUT_PADDED       = 80;  // 10 AVX2 YMM registers
static constexpr int CL_CLASSES       = 6;   // [win_single, win_gammon_only, win_bg, loss_single, loss_gammon_only, loss_bg]
static constexpr int CL_PADDED        = 8;   // 1 AVX2 YMM register

inline int ctz32(uint32_t mask) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(mask);
#endif
}

struct AlignedBuf {
    float* ptr = nullptr;
    size_t count = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { allocate(n); }
    ~AlignedBuf() { reset(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void reset() {
        if (ptr) {
#if defined(_MSC_VER)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            count = 0;
        }
    }

    void allocate(size_t n) {
        reset();
        if (n == 0) return;
        const size_t bytes = ((n * sizeof(float) + 63u) / 64u) * 64u;
#if defined(_MSC_VER)
        ptr = static_cast<float*>(_aligned_malloc(bytes, 64));
#else
        // posix_memalign, not std::aligned_alloc: libc++ marks the latter as
        // introduced in macOS 10.15, so it is a hard compile error under the lower
        // deployment target cibuildwheel uses for the x86_64 wheels.  This matches
        // what AlignedPodBuf in dcfn_v6_routed.h already does.
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
        ptr = static_cast<float*>(p);
#endif
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
        count = n;
    }
};

// Encode board [0..200] in the ON-ROLL player's (mover's) perspective (224-D mode).
inline void encode_board201(const Board& roller_b, float* __restrict out) {
    std::memset(out, 0, IN_BOARD_DIM_224 * sizeof(float));
    int p_on = roller_b[25];
    int o_on = roller_b[0];
    int max_p_pt = (p_on > 0) ? 25 : 0;
    int min_o_pt = (o_on > 0) ? 0 : 25;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = roller_b[pt];
        if (v > 0) {
            p_on += v;
            if (pt > max_p_pt) max_p_pt = pt;
            float* f = out + (pt - 1) * 4;
            f[0] = 1.0f;
            if (v >= 2) f[1] = 1.0f;
            if (v >= 3) f[2] = 1.0f;
            if (v > 3)  f[3] = static_cast<float>(v - 3) * 0.5f;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            if (pt < min_o_pt) min_o_pt = pt;
            const int opp_pt = 25 - pt;
            float* f = out + 98 + (opp_pt - 1) * 4;
            f[0] = 1.0f;
            if (av >= 2) f[1] = 1.0f;
            if (av >= 3) f[2] = 1.0f;
            if (av > 3)  f[3] = static_cast<float>(av - 3) * 0.5f;
        }
    }

    out[96]  = static_cast<float>(roller_b[25]) * 0.5f;
    out[97]  = static_cast<float>(15 - p_on) * (1.0f / 15.0f);
    out[194] = static_cast<float>(roller_b[0]) * 0.5f;
    out[195] = static_cast<float>(15 - o_on) * (1.0f / 15.0f);

    const bool contact_free = (max_p_pt < min_o_pt);
    out[196] = contact_free ? 1.0f : 0.0f;
    out[197] = (p_on & 1) ? 1.0f : 0.0f;
    out[198] = (o_on & 1) ? 1.0f : 0.0f;
    out[199] = (o_on == 15) ? 1.0f : 0.0f; // opp_off == 0 => mover can win gammon
    out[200] = (p_on == 15) ? 1.0f : 0.0f; // mover_off == 0 => mover can lose gammon
}

inline void compute_race_extra8_v4(const Board& post_b, float* __restrict out8) {
    int p_on = post_b[25], o_on = post_b[0];
    int p_max_pt = (p_on > 0) ? 25 : 0;
    int o_max_pt = (o_on > 0) ? 25 : 0;
    int p_out_home = p_on, o_out_home = o_on;
    for (int i = 1; i <= 24; ++i) {
        const int v = post_b[i];
        if (v > 0) {
            p_on += v;
            p_max_pt = i;
            if (i > 6) p_out_home += v;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            const int op = 25 - i;
            if (op > o_max_pt) o_max_pt = op;
            if (op > 6) o_out_home += av;
        }
    }
    const int p_min_rolls = (p_on + 1) / 2;
    const int o_min_rolls = (o_on + 1) / 2;
    out8[0] = static_cast<float>(15 - p_on) * (1.0f / 15.0f);
    out8[1] = static_cast<float>(15 - o_on) * (1.0f / 15.0f);
    out8[2] = static_cast<float>(o_min_rolls - p_min_rolls) * 0.25f;
    out8[3] = (p_on & 1) ? 0.5f : -0.5f;
    out8[4] = (o_on & 1) ? 0.5f : -0.5f;
    out8[5] = static_cast<float>(p_max_pt) * (1.0f / 12.0f);
    out8[6] = static_cast<float>(o_max_pt) * (1.0f / 12.0f);
    out8[7] = static_cast<float>(o_out_home - p_out_home) * (1.0f / 15.0f);
}

inline uint32_t board_diff_mask24(const Board& b, const Board& base) {
#if defined(BGBOT_DCFN_AVX2)
    const __m256i bn0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 1));
    const __m256i bo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 1));
    const __m256i bn1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 9));
    const __m256i bo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 9));
    const __m256i bn2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 17));
    const __m256i bo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 17));
    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn0, bo0)))) ^ 0xFFu;
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn1, bo1)))) ^ 0xFFu;
    const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn2, bo2)))) ^ 0xFFu;
    return m0 | (m1 << 8) | (m2 << 16);
#else
    uint32_t mask = 0;
    for (int i = 0; i < 24; ++i) {
        if (b[i + 1] != base[i + 1]) mask |= (1u << i);
    }
    return mask;
#endif
}

// Encode rich 297-D board representation [0..296] in ON-ROLL player's perspective (320-D mode):
//   [0..195]:   Tesauro thermometer (196)
//   [196..198]: [contact_free, mover_on & 1, opp_on & 1] (3)
//   [199..202]: geom4 [0.5*(max_win-1), 0.5*(max_loss-1), 0.01*(op-rp), 0.005*(op+rp-200)] (4)
//   [203..282]: BG80 O(1) contact & snake/backgame/prime/shot/escape/timing globals on post_b (80, 0 in race)
//   [283..296]: Race14 O(1) pure-race & bearoff roll-count globals on post_b (14, 0 in contact)
inline void encode_board297_impl(const Board& roller_b,
                                 const Board& post_b,
                                 const Board* mover_base,
                                 const float* saved_aux80,
                                 int base_front,
                                 float* __restrict out,
                                 int* out_front = nullptr)
{
    std::memset(out, 0, IN_BOARD_DIM_320 * sizeof(float));
    int p_on = roller_b[25];
    int o_on = roller_b[0];
    int rp = p_on * 25;
    int op = o_on * 25;
    int max_p_pt = (p_on > 0) ? 25 : 0;
    int min_o_pt = (o_on > 0) ? 0 : 25;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = roller_b[pt];
        if (v > 0) {
            p_on += v;
            rp += v * pt;
            if (pt > max_p_pt) max_p_pt = pt;
            float* f = out + (pt - 1) * 4;
            f[0] = 1.0f;
            if (v >= 2) f[1] = 1.0f;
            if (v >= 3) f[2] = 1.0f;
            if (v > 3)  f[3] = static_cast<float>(v - 3) * 0.5f;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            const int opp_pt = 25 - pt;
            op += av * opp_pt;
            if (pt < min_o_pt) min_o_pt = pt;
            float* f = out + 98 + (opp_pt - 1) * 4;
            f[0] = 1.0f;
            if (av >= 2) f[1] = 1.0f;
            if (av >= 3) f[2] = 1.0f;
            if (av > 3)  f[3] = static_cast<float>(av - 3) * 0.5f;
        }
    }

    out[96]  = static_cast<float>(roller_b[25]) * 0.5f;
    out[97]  = static_cast<float>(15 - p_on) * (1.0f / 15.0f);
    out[194] = static_cast<float>(roller_b[0]) * 0.5f;
    out[195] = static_cast<float>(15 - o_on) * (1.0f / 15.0f);

    const bool contact_free = (max_p_pt < min_o_pt);
    const auto lim = ridge_detail::outcome_limits(roller_b, contact_free);
    out[196] = contact_free ? 1.0f : 0.0f;
    out[197] = (p_on & 1) ? 1.0f : 0.0f;
    out[198] = (o_on & 1) ? 1.0f : 0.0f;
    out[199] = 0.5f * (lim.max_win - 1.0f);
    out[200] = 0.5f * (lim.max_loss - 1.0f);
    out[201] = 0.01f * static_cast<float>(op - rp);
    out[202] = 0.005f * static_cast<float>(op + rp - 200);

    if (!contact_free) {
        if (mover_base && saved_aux80) {
            const uint32_t dmask = board_diff_mask24(post_b, *mover_base);
            const auto st = compute_contact_aux_bg80_delta(post_b, *mover_base, dmask, saved_aux80, base_front, out + 203, false);
            if (out_front) *out_front = st.front_in_opp_view;
        } else {
            const auto st = compute_contact_aux_bg80(post_b, out + 203, false);
            if (out_front) *out_front = st.front_in_opp_view;
        }
    } else {
        if (out_front) *out_front = 0;
        int pon_r = 0, oon_r = 0;
        hnfl_detail::compute_race6_globals(post_b, pon_r, oon_r, out + 283);
        compute_race_extra8_v4(post_b, out + 289);
    }
}

inline void encode_board297(const Board& roller_b, float* __restrict out) {
    const Board post_b = flip(roller_b);
    encode_board297_impl(roller_b, post_b, nullptr, nullptr, 0, out);
}

inline void encode_board_v4(const Board& roller_b, int in_dim, float* __restrict out) {
    if (in_dim == IN_DIM_320) encode_board297(roller_b, out);
    else encode_board201(roller_b, out);
}

// Encode 23-D Universal Two-Phase Context in the ON-ROLL player's perspective.
template <typename PsiFn>
inline void encode_ctx23(const CubeInfo& roller_ci, bool ica, PsiFn&& psi_fn, float* __restrict out23) {
    bool is_dead = false;
    const auto psi = psi_fn(roller_ci, &is_dead);
    const float eff_ica = (ica && can_double(roller_ci)) ? 1.0f : 0.0f;
    out23[0] = psi[0]; // centered_live
    out23[1] = psi[1]; // mine_live
    out23[2] = psi[2]; // theirs_live
    out23[3] = eff_ica;
    for (int i = 3; i < 20; ++i) {
        out23[1 + i] = psi[i]; // [4..20] = psi[3..19] (17 floats)
    }
    out23[21] = is_dead ? 1.0f : 0.0f;
    float craw_flag = 0.0f;
    if (!roller_ci.is_money() && (roller_ci.match.away1 == 1 || roller_ci.match.away2 == 1)) {
        craw_flag = roller_ci.match.is_crawford ? 1.0f : -1.0f;
    }
    out23[22] = craw_flag;
}

template <typename PsiFn>
inline void encode_full_v4(const Board& roller_b, const CubeInfo& roller_ci, bool ica, int in_dim, PsiFn&& psi_fn, float* __restrict out) {
    const int bdim = in_dim - IN_CTX_DIM;
    encode_board_v4(roller_b, in_dim, out);
    encode_ctx23(roller_ci, ica, std::forward<PsiFn>(psi_fn), out + bdim);
}

template <typename PsiFn>
inline void encode_full224(const Board& roller_b, const CubeInfo& roller_ci, bool ica, PsiFn&& psi_fn, float* __restrict out224) {
    encode_board201(roller_b, out224);
    encode_ctx23(roller_ci, ica, std::forward<PsiFn>(psi_fn), out224 + IN_BOARD_DIM_224);
}

// Build sorted list of column indices k in [0, K) where at least one of mr rows is > 0 (or != 0 for layer 0).
inline int build_nonzero_klist(const float* __restrict A, int lda, int mr, int K, int* __restrict kl) {
    int nk = 0;
#if defined(BGBOT_DCFN_AVX2)
    const __m256 zero = _mm256_setzero_ps();
    int k = 0;
    if (mr == 4) {
        const float* r0 = A;
        const float* r1 = A + lda;
        const float* r2 = A + 2 * lda;
        const float* r3 = A + 3 * lda;
        for (; k + 8 <= K; k += 8) {
            const __m256 u01 = _mm256_or_ps(_mm256_cmp_ps(_mm256_loadu_ps(r0 + k), zero, _CMP_NEQ_OQ),
                                            _mm256_cmp_ps(_mm256_loadu_ps(r1 + k), zero, _CMP_NEQ_OQ));
            const __m256 u23 = _mm256_or_ps(_mm256_cmp_ps(_mm256_loadu_ps(r2 + k), zero, _CMP_NEQ_OQ),
                                            _mm256_cmp_ps(_mm256_loadu_ps(r3 + k), zero, _CMP_NEQ_OQ));
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_or_ps(u01, u23)));
            while (m) {
                kl[nk++] = k + ctz32(m);
                m &= (m - 1u);
            }
        }
    } else if (mr == 3) {
        const float* r0 = A;
        const float* r1 = A + lda;
        const float* r2 = A + 2 * lda;
        for (; k + 8 <= K; k += 8) {
            const __m256 u01 = _mm256_or_ps(_mm256_cmp_ps(_mm256_loadu_ps(r0 + k), zero, _CMP_NEQ_OQ),
                                            _mm256_cmp_ps(_mm256_loadu_ps(r1 + k), zero, _CMP_NEQ_OQ));
            const __m256 u2  = _mm256_cmp_ps(_mm256_loadu_ps(r2 + k), zero, _CMP_NEQ_OQ);
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_or_ps(u01, u2)));
            while (m) {
                kl[nk++] = k + ctz32(m);
                m &= (m - 1u);
            }
        }
    } else if (mr == 2) {
        const float* r0 = A;
        const float* r1 = A + lda;
        for (; k + 8 <= K; k += 8) {
            const __m256 u01 = _mm256_or_ps(_mm256_cmp_ps(_mm256_loadu_ps(r0 + k), zero, _CMP_NEQ_OQ),
                                            _mm256_cmp_ps(_mm256_loadu_ps(r1 + k), zero, _CMP_NEQ_OQ));
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(u01));
            while (m) {
                kl[nk++] = k + ctz32(m);
                m &= (m - 1u);
            }
        }
    } else {
        for (; k + 8 <= K; k += 8) {
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(A + k), zero, _CMP_NEQ_OQ)));
            while (m) {
                kl[nk++] = k + ctz32(m);
                m &= (m - 1u);
            }
        }
    }
    for (; k < K; ++k) {
        bool nz = false;
        for (int r = 0; r < mr; ++r) {
            if (A[r * lda + k] != 0.0f) { nz = true; break; }
        }
        if (nz) kl[nk++] = k;
    }
#else
    for (int k = 0; k < K; ++k) {
        bool nz = false;
        for (int r = 0; r < mr; ++r) {
            if (A[r * lda + k] != 0.0f) { nz = true; break; }
        }
        if (nz) kl[nk++] = k;
    }
#endif
    return nk;
}

struct PackedHiddenLayer {
    int K = 0;
    int M = 0;
    int npan = 0;      // M / PW
    AlignedBuf W_pan;  // [npan][K][PW]
    AlignedBuf bias;   // [npan * PW]
};

class UnifiedDcfnV4 {
public:
    DcfnV4Header hdr{};
    int in_dim = IN_DIM_320;
    int board_dim = IN_BOARD_DIM_320;
    int n_layers = 0;
    std::array<PackedHiddenLayer, MAX_LAYERS> layers{};
    AlignedBuf W0_row;    // [in_dim][H0_pad] for NNUE-style forward_delta on Layer 0
    int H0_pad = 0;
    int H_last = 0;
    AlignedBuf w_val;     // [H_last]
    float b_val = 0.0f;
    AlignedBuf W_out;     // [H_last][OUT_PADDED]
    AlignedBuf b_out;     // [OUT_PADDED]
    bool has_cubeless6 = false;
    AlignedBuf W_cl6;     // [H_last][CL_PADDED]
    AlignedBuf b_cl6;     // [CL_PADDED]

    void load_from_stream(std::ifstream& f, const DcfnV4Header& h) {
        init_escape_tables();
        hdr = h;
        if ((hdr.in_dim != IN_DIM_224 && hdr.in_dim != IN_DIM_320) ||
            hdr.n_layers < 1 || hdr.n_layers > MAX_LAYERS || hdr.out_classes != OUT_CLASSES) {
            throw std::runtime_error("Invalid DCFN v4 dimensions in header");
        }
        in_dim = static_cast<int>(hdr.in_dim);
        board_dim = in_dim - IN_CTX_DIM;
        n_layers = static_cast<int>(hdr.n_layers);
        for (int l = 0; l < n_layers; ++l) {
            const int K = (l == 0) ? in_dim : static_cast<int>(hdr.hidden[l - 1]);
            const int M = static_cast<int>(hdr.hidden[l]);
            if (M <= 0 || M > MAX_HID || (M % PW) != 0) {
                throw std::runtime_error("DCFN v4 hidden layer size must be in (0, 1024] and divisible by 16");
            }
            std::vector<float> W_raw(static_cast<size_t>(K) * M);
            std::vector<float> b_raw(static_cast<size_t>(M));
            f.read(reinterpret_cast<char*>(W_raw.data()), W_raw.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(b_raw.data()), b_raw.size() * sizeof(float));
            if (!f) throw std::runtime_error("Truncated DCFN v4 hidden layer weights");

            auto& L = layers[l];
            L.K = K;
            L.M = M;
            L.npan = M / PW;
            L.W_pan.allocate(static_cast<size_t>(L.npan) * K * PW);
            L.bias.allocate(static_cast<size_t>(M));
            std::memcpy(L.bias.ptr, b_raw.data(), static_cast<size_t>(M) * sizeof(float));

            // Pack [K, M] -> [npan, K, PW]
            for (int p = 0; p < L.npan; ++p) {
                float* pan_dst = L.W_pan.ptr + static_cast<size_t>(p) * K * PW;
                const int m0 = p * PW;
                for (int k = 0; k < K; ++k) {
                    std::memcpy(pan_dst + static_cast<size_t>(k) * PW,
                                W_raw.data() + static_cast<size_t>(k) * M + m0,
                                PW * sizeof(float));
                }
            }

            if (l == 0) {
                H0_pad = M;
                W0_row.allocate(static_cast<size_t>(in_dim) * H0_pad);
                std::memcpy(W0_row.ptr, W_raw.data(), static_cast<size_t>(in_dim) * H0_pad * sizeof(float));
            }
        }

        H_last = layers[n_layers - 1].M;
        w_val.allocate(static_cast<size_t>(H_last));
        f.read(reinterpret_cast<char*>(w_val.ptr), static_cast<size_t>(H_last) * sizeof(float));
        f.read(reinterpret_cast<char*>(&b_val), sizeof(float));
        if (!f) throw std::runtime_error("Truncated DCFN v4 scalar value head");

        std::vector<float> W_out_raw(static_cast<size_t>(H_last) * OUT_CLASSES);
        std::vector<float> b_out_raw(OUT_CLASSES);
        f.read(reinterpret_cast<char*>(W_out_raw.data()), W_out_raw.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(b_out_raw.data()), b_out_raw.size() * sizeof(float));
        if (!f) throw std::runtime_error("Truncated DCFN v4 78-way outcomes head");

        W_out.allocate(static_cast<size_t>(H_last) * OUT_PADDED);
        b_out.allocate(OUT_PADDED);
        std::memcpy(b_out.ptr, b_out_raw.data(), OUT_CLASSES * sizeof(float));
        for (int j = 0; j < H_last; ++j) {
            std::memcpy(W_out.ptr + static_cast<size_t>(j) * OUT_PADDED,
                        W_out_raw.data() + static_cast<size_t>(j) * OUT_CLASSES,
                        OUT_CLASSES * sizeof(float));
        }

        has_cubeless6 = (hdr.flags & 2u) != 0u;
        if (has_cubeless6) {
            std::vector<float> W_cl_raw(static_cast<size_t>(H_last) * CL_CLASSES);
            std::vector<float> b_cl_raw(CL_CLASSES);
            f.read(reinterpret_cast<char*>(W_cl_raw.data()), W_cl_raw.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(b_cl_raw.data()), b_cl_raw.size() * sizeof(float));
            if (!f) throw std::runtime_error("Truncated DCFN v4 6-way cubeless head");

            W_cl6.allocate(static_cast<size_t>(H_last) * CL_PADDED);
            b_cl6.allocate(CL_PADDED);
            std::memcpy(b_cl6.ptr, b_cl_raw.data(), CL_CLASSES * sizeof(float));
            for (int j = 0; j < H_last; ++j) {
                std::memcpy(W_cl6.ptr + static_cast<size_t>(j) * CL_PADDED,
                            W_cl_raw.data() + static_cast<size_t>(j) * CL_CLASSES,
                            CL_CLASSES * sizeof(float));
            }
        } else {
            W_cl6.reset();
            b_cl6.reset();
        }
    }

    // Compute Layer-0 pre-activation p0[0..H0-1] for a single row x[0..K_end-1] (with bias if init_bias=true).
    inline void accum_layer0_preact(const float* __restrict x, int k_start, int k_end, float* __restrict p0, bool init_bias) const {
        const int M = H0_pad;
        if (init_bias) {
            std::memcpy(p0, layers[0].bias.ptr, static_cast<size_t>(M) * sizeof(float));
        }
        int kl[IN_DIM];
        int nk = 0;
        for (int k = k_start; k < k_end; ++k) {
            if (x[k] != 0.0f) kl[nk++] = k;
        }
#if defined(BGBOT_DCFN_AVX2)
        for (int m = 0; m < M; m += 64) {
            const int rem = M - m;
            if (rem >= 64) {
                __m256 a0 = _mm256_loadu_ps(p0 + m +  0);
                __m256 a1 = _mm256_loadu_ps(p0 + m +  8);
                __m256 a2 = _mm256_loadu_ps(p0 + m + 16);
                __m256 a3 = _mm256_loadu_ps(p0 + m + 24);
                __m256 a4 = _mm256_loadu_ps(p0 + m + 32);
                __m256 a5 = _mm256_loadu_ps(p0 + m + 40);
                __m256 a6 = _mm256_loadu_ps(p0 + m + 48);
                __m256 a7 = _mm256_loadu_ps(p0 + m + 56);
                for (int i = 0; i < nk; ++i) {
                    const int k = kl[i];
                    const __m256 xv = _mm256_broadcast_ss(x + k);
                    const float* w = W0_row.ptr + static_cast<size_t>(k) * M + m;
                    a0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w +  0), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w +  8), a1);
                    a2 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 16), a2);
                    a3 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 24), a3);
                    a4 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 32), a4);
                    a5 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 40), a5);
                    a6 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 48), a6);
                    a7 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 56), a7);
                }
                _mm256_storeu_ps(p0 + m +  0, a0);
                _mm256_storeu_ps(p0 + m +  8, a1);
                _mm256_storeu_ps(p0 + m + 16, a2);
                _mm256_storeu_ps(p0 + m + 24, a3);
                _mm256_storeu_ps(p0 + m + 32, a4);
                _mm256_storeu_ps(p0 + m + 40, a5);
                _mm256_storeu_ps(p0 + m + 48, a6);
                _mm256_storeu_ps(p0 + m + 56, a7);
            } else {
                for (int j = m; j < M; j += 16) {
                    __m256 a0 = _mm256_loadu_ps(p0 + j);
                    __m256 a1 = _mm256_loadu_ps(p0 + j + 8);
                    for (int i = 0; i < nk; ++i) {
                        const int k = kl[i];
                        const __m256 xv = _mm256_broadcast_ss(x + k);
                        const float* w = W0_row.ptr + static_cast<size_t>(k) * M + j;
                        a0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),     a0);
                        a1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8), a1);
                    }
                    _mm256_storeu_ps(p0 + j,     a0);
                    _mm256_storeu_ps(p0 + j + 8, a1);
                }
            }
        }
#else
        for (int i = 0; i < nk; ++i) {
            const int k = kl[i];
            const float xv = x[k];
            const float* w = W0_row.ptr + static_cast<size_t>(k) * M;
            for (int j = 0; j < M; ++j) p0[j] += xv * w[j];
        }
#endif
    }

    // Apply parent p0 + sparse board delta (x_child[0..k_limit-1] - x_par[0..k_limit-1]) -> ReLU -> act0[0..H0-1].
    inline void layer0_from_delta(const float* __restrict p0,
                                  const float* __restrict x_par,
                                  const float* __restrict x_child,
                                  int k_limit,
                                  float* __restrict act0) const
    {
        int kl[IN_DIM];
        float dv[IN_DIM];
        int nd = 0;
        for (int k = 0; k < k_limit; ++k) {
            const float d = x_child[k] - x_par[k];
            if (d != 0.0f) {
                kl[nd] = k;
                dv[nd] = d;
                ++nd;
            }
        }
        const int M = H0_pad;
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        int m = 0;
        for (; m + 64 <= M; m += 64) {
            __m256 a0 = _mm256_loadu_ps(p0 + m +  0);
            __m256 a1 = _mm256_loadu_ps(p0 + m +  8);
            __m256 a2 = _mm256_loadu_ps(p0 + m + 16);
            __m256 a3 = _mm256_loadu_ps(p0 + m + 24);
            __m256 a4 = _mm256_loadu_ps(p0 + m + 32);
            __m256 a5 = _mm256_loadu_ps(p0 + m + 40);
            __m256 a6 = _mm256_loadu_ps(p0 + m + 48);
            __m256 a7 = _mm256_loadu_ps(p0 + m + 56);
            for (int i = 0; i < nd; ++i) {
                const __m256 dvec = _mm256_broadcast_ss(dv + i);
                const float* w = W0_row.ptr + static_cast<size_t>(kl[i]) * M + m;
                a0 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w +  0), a0);
                a1 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w +  8), a1);
                a2 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 56), a7);
            }
            _mm256_storeu_ps(act0 + m +  0, _mm256_max_ps(a0, zero));
            _mm256_storeu_ps(act0 + m +  8, _mm256_max_ps(a1, zero));
            _mm256_storeu_ps(act0 + m + 16, _mm256_max_ps(a2, zero));
            _mm256_storeu_ps(act0 + m + 24, _mm256_max_ps(a3, zero));
            _mm256_storeu_ps(act0 + m + 32, _mm256_max_ps(a4, zero));
            _mm256_storeu_ps(act0 + m + 40, _mm256_max_ps(a5, zero));
            _mm256_storeu_ps(act0 + m + 48, _mm256_max_ps(a6, zero));
            _mm256_storeu_ps(act0 + m + 56, _mm256_max_ps(a7, zero));
        }
        for (; m < M; m += 16) {
            __m256 a0 = _mm256_loadu_ps(p0 + m);
            __m256 a1 = _mm256_loadu_ps(p0 + m + 8);
            for (int i = 0; i < nd; ++i) {
                const __m256 dvec = _mm256_broadcast_ss(dv + i);
                const float* w = W0_row.ptr + static_cast<size_t>(kl[i]) * M + m;
                a0 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w),     a0);
                a1 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 8), a1);
            }
            _mm256_storeu_ps(act0 + m,     _mm256_max_ps(a0, zero));
            _mm256_storeu_ps(act0 + m + 8, _mm256_max_ps(a1, zero));
        }
#else
        for (int j = 0; j < M; ++j) {
            float acc = p0[j];
            for (int i = 0; i < nd; ++i) acc += dv[i] * W0_row.ptr[static_cast<size_t>(kl[i]) * M + j];
            act0[j] = std::max(0.0f, acc);
        }
#endif
    }

    // Run TWO adjacent panels (32 output units = 4 AVX2 YMM registers) for MR in {1..3} rows (12 accumulators + 2 loads + 1 bcast = 15 YMMs!).
    template <int MR>
    inline void run_2panel_tile(const PackedHiddenLayer& L, int p,
                                const float* __restrict A, int lda,
                                const int* __restrict kl, int nk,
                                float* __restrict B, int ldb) const
    {
        const int K = L.K;
        const size_t ps = static_cast<size_t>(K) * PW;
        const float* pan0 = L.W_pan.ptr + static_cast<size_t>(p) * ps;
        const float* pan1 = pan0 + ps;
        const int m0 = p * PW;
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        const __m256 b0 = _mm256_load_ps(L.bias.ptr + m0);
        const __m256 b1 = _mm256_load_ps(L.bias.ptr + m0 + 8);
        const __m256 b2 = _mm256_load_ps(L.bias.ptr + m0 + 16);
        const __m256 b3 = _mm256_load_ps(L.bias.ptr + m0 + 24);

        __m256 r0_0 = b0, r0_1 = b1, r0_2 = b2, r0_3 = b3;
        __m256 r1_0 = b0, r1_1 = b1, r1_2 = b2, r1_3 = b3;
        __m256 r2_0 = b0, r2_1 = b1, r2_2 = b2, r2_3 = b3;

        if (kl == nullptr) {
            for (int k = 0; k < K; ++k) {
                const size_t off = static_cast<size_t>(k) * PW;
                const __m256 w0 = _mm256_load_ps(pan0 + off);
                const __m256 w1 = _mm256_load_ps(pan0 + off + 8);
                const __m256 w2 = _mm256_load_ps(pan1 + off);
                const __m256 w3 = _mm256_load_ps(pan1 + off + 8);

                const __m256 x0 = _mm256_broadcast_ss(A + k);
                r0_0 = _mm256_fmadd_ps(x0, w0, r0_0);
                r0_1 = _mm256_fmadd_ps(x0, w1, r0_1);
                r0_2 = _mm256_fmadd_ps(x0, w2, r0_2);
                r0_3 = _mm256_fmadd_ps(x0, w3, r0_3);
                if constexpr (MR >= 2) {
                    const __m256 x1 = _mm256_broadcast_ss(A + lda + k);
                    r1_0 = _mm256_fmadd_ps(x1, w0, r1_0);
                    r1_1 = _mm256_fmadd_ps(x1, w1, r1_1);
                    r1_2 = _mm256_fmadd_ps(x1, w2, r1_2);
                    r1_3 = _mm256_fmadd_ps(x1, w3, r1_3);
                }
                if constexpr (MR >= 3) {
                    const __m256 x2 = _mm256_broadcast_ss(A + 2 * lda + k);
                    r2_0 = _mm256_fmadd_ps(x2, w0, r2_0);
                    r2_1 = _mm256_fmadd_ps(x2, w1, r2_1);
                    r2_2 = _mm256_fmadd_ps(x2, w2, r2_2);
                    r2_3 = _mm256_fmadd_ps(x2, w3, r2_3);
                }
            }
        } else {
            for (int idx = 0; idx < nk; ++idx) {
                if constexpr (MR <= 2) {
                    if (idx + 8 < nk) {
                        const size_t pfo = static_cast<size_t>(kl[idx + 8]) * PW;
                        _mm_prefetch(reinterpret_cast<const char*>(pan0 + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(pan1 + pfo), _MM_HINT_T0);
                    }
                }
                const int k = kl[idx];
                const size_t off = static_cast<size_t>(k) * PW;
                const __m256 w0 = _mm256_load_ps(pan0 + off);
                const __m256 w1 = _mm256_load_ps(pan0 + off + 8);
                const __m256 w2 = _mm256_load_ps(pan1 + off);
                const __m256 w3 = _mm256_load_ps(pan1 + off + 8);

                const __m256 x0 = _mm256_broadcast_ss(A + k);
                r0_0 = _mm256_fmadd_ps(x0, w0, r0_0);
                r0_1 = _mm256_fmadd_ps(x0, w1, r0_1);
                r0_2 = _mm256_fmadd_ps(x0, w2, r0_2);
                r0_3 = _mm256_fmadd_ps(x0, w3, r0_3);
                if constexpr (MR >= 2) {
                    const __m256 x1 = _mm256_broadcast_ss(A + lda + k);
                    r1_0 = _mm256_fmadd_ps(x1, w0, r1_0);
                    r1_1 = _mm256_fmadd_ps(x1, w1, r1_1);
                    r1_2 = _mm256_fmadd_ps(x1, w2, r1_2);
                    r1_3 = _mm256_fmadd_ps(x1, w3, r1_3);
                }
                if constexpr (MR >= 3) {
                    const __m256 x2 = _mm256_broadcast_ss(A + 2 * lda + k);
                    r2_0 = _mm256_fmadd_ps(x2, w0, r2_0);
                    r2_1 = _mm256_fmadd_ps(x2, w1, r2_1);
                    r2_2 = _mm256_fmadd_ps(x2, w2, r2_2);
                    r2_3 = _mm256_fmadd_ps(x2, w3, r2_3);
                }
            }
        }

        _mm256_storeu_ps(B + m0,      _mm256_max_ps(r0_0, zero));
        _mm256_storeu_ps(B + m0 + 8,  _mm256_max_ps(r0_1, zero));
        _mm256_storeu_ps(B + m0 + 16, _mm256_max_ps(r0_2, zero));
        _mm256_storeu_ps(B + m0 + 24, _mm256_max_ps(r0_3, zero));
        if constexpr (MR >= 2) {
            _mm256_storeu_ps(B + ldb + m0,      _mm256_max_ps(r1_0, zero));
            _mm256_storeu_ps(B + ldb + m0 + 8,  _mm256_max_ps(r1_1, zero));
            _mm256_storeu_ps(B + ldb + m0 + 16, _mm256_max_ps(r1_2, zero));
            _mm256_storeu_ps(B + ldb + m0 + 24, _mm256_max_ps(r1_3, zero));
        }
        if constexpr (MR >= 3) {
            _mm256_storeu_ps(B + 2 * ldb + m0,      _mm256_max_ps(r2_0, zero));
            _mm256_storeu_ps(B + 2 * ldb + m0 + 8,  _mm256_max_ps(r2_1, zero));
            _mm256_storeu_ps(B + 2 * ldb + m0 + 16, _mm256_max_ps(r2_2, zero));
            _mm256_storeu_ps(B + 2 * ldb + m0 + 24, _mm256_max_ps(r2_3, zero));
        }
#else
        run_panel_tile<MR>(L, p,     A, lda, kl, nk, B, ldb);
        run_panel_tile<MR>(L, p + 1, A, lda, kl, nk, B, ldb);
#endif
    }

    // Run ONE panel p (16 output units = 1 cache line per k) for a tile of MR in {1..4} rows.
    template <int MR>
    inline void run_panel_tile(const PackedHiddenLayer& L, int p,
                               const float* __restrict A, int lda,
                               const int* __restrict kl, int nk,
                               float* __restrict B, int ldb) const
    {
        const int K = L.K;
        const float* pan = L.W_pan.ptr + static_cast<size_t>(p) * K * PW;
        const int m0 = p * PW;
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        const __m256 blo = _mm256_load_ps(L.bias.ptr + m0);
        const __m256 bhi = _mm256_load_ps(L.bias.ptr + m0 + 8);

        __m256 r0_lo = blo, r0_hi = bhi;
        __m256 r1_lo = blo, r1_hi = bhi;
        __m256 r2_lo = blo, r2_hi = bhi;
        __m256 r3_lo = blo, r3_hi = bhi;

        if (kl == nullptr) {
            for (int k = 0; k < K; ++k) {
                const float* wp = pan + static_cast<size_t>(k) * PW;
                const __m256 wlo = _mm256_load_ps(wp);
                const __m256 whi = _mm256_load_ps(wp + 8);
                const __m256 x0 = _mm256_broadcast_ss(A + k);
                r0_lo = _mm256_fmadd_ps(x0, wlo, r0_lo);
                r0_hi = _mm256_fmadd_ps(x0, whi, r0_hi);
                if constexpr (MR >= 2) {
                    const __m256 x1 = _mm256_broadcast_ss(A + lda + k);
                    r1_lo = _mm256_fmadd_ps(x1, wlo, r1_lo);
                    r1_hi = _mm256_fmadd_ps(x1, whi, r1_hi);
                }
                if constexpr (MR >= 3) {
                    const __m256 x2 = _mm256_broadcast_ss(A + 2 * lda + k);
                    r2_lo = _mm256_fmadd_ps(x2, wlo, r2_lo);
                    r2_hi = _mm256_fmadd_ps(x2, whi, r2_hi);
                }
                if constexpr (MR >= 4) {
                    const __m256 x3 = _mm256_broadcast_ss(A + 3 * lda + k);
                    r3_lo = _mm256_fmadd_ps(x3, wlo, r3_lo);
                    r3_hi = _mm256_fmadd_ps(x3, whi, r3_hi);
                }
            }
        } else {
            for (int idx = 0; idx < nk; ++idx) {
                if constexpr (MR <= 2) {
                    if (idx + 8 < nk) {
                        _mm_prefetch(reinterpret_cast<const char*>(pan + static_cast<size_t>(kl[idx + 8]) * PW), _MM_HINT_T0);
                    }
                }
                const int k = kl[idx];
                const float* wp = pan + static_cast<size_t>(k) * PW;
                const __m256 wlo = _mm256_load_ps(wp);
                const __m256 whi = _mm256_load_ps(wp + 8);

                const __m256 x0 = _mm256_broadcast_ss(A + k);
                r0_lo = _mm256_fmadd_ps(x0, wlo, r0_lo);
                r0_hi = _mm256_fmadd_ps(x0, whi, r0_hi);

                if constexpr (MR >= 2) {
                    const __m256 x1 = _mm256_broadcast_ss(A + lda + k);
                    r1_lo = _mm256_fmadd_ps(x1, wlo, r1_lo);
                    r1_hi = _mm256_fmadd_ps(x1, whi, r1_hi);
                }
                if constexpr (MR >= 3) {
                    const __m256 x2 = _mm256_broadcast_ss(A + 2 * lda + k);
                    r2_lo = _mm256_fmadd_ps(x2, wlo, r2_lo);
                    r2_hi = _mm256_fmadd_ps(x2, whi, r2_hi);
                }
                if constexpr (MR >= 4) {
                    const __m256 x3 = _mm256_broadcast_ss(A + 3 * lda + k);
                    r3_lo = _mm256_fmadd_ps(x3, wlo, r3_lo);
                    r3_hi = _mm256_fmadd_ps(x3, whi, r3_hi);
                }
            }
        }

        _mm256_storeu_ps(B + m0,     _mm256_max_ps(r0_lo, zero));
        _mm256_storeu_ps(B + m0 + 8, _mm256_max_ps(r0_hi, zero));
        if constexpr (MR >= 2) {
            _mm256_storeu_ps(B + ldb + m0,     _mm256_max_ps(r1_lo, zero));
            _mm256_storeu_ps(B + ldb + m0 + 8, _mm256_max_ps(r1_hi, zero));
        }
        if constexpr (MR >= 3) {
            _mm256_storeu_ps(B + 2 * ldb + m0,     _mm256_max_ps(r2_lo, zero));
            _mm256_storeu_ps(B + 2 * ldb + m0 + 8, _mm256_max_ps(r2_hi, zero));
        }
        if constexpr (MR >= 4) {
            _mm256_storeu_ps(B + 3 * ldb + m0,     _mm256_max_ps(r3_lo, zero));
            _mm256_storeu_ps(B + 3 * ldb + m0 + 8, _mm256_max_ps(r3_hi, zero));
        }
#else
        for (int r = 0; r < MR; ++r) {
            float acc[PW];
            std::memcpy(acc, L.bias.ptr + m0, PW * sizeof(float));
            const float* ar = A + r * lda;
            if (kl == nullptr) {
                for (int k = 0; k < K; ++k) {
                    const float xv = ar[k];
                    const float* wp = pan + static_cast<size_t>(k) * PW;
                    for (int u = 0; u < PW; ++u) acc[u] += xv * wp[u];
                }
            } else {
                for (int idx = 0; idx < nk; ++idx) {
                    const int k = kl[idx];
                    const float xv = ar[k];
                    const float* wp = pan + static_cast<size_t>(k) * PW;
                    for (int u = 0; u < PW; ++u) acc[u] += xv * wp[u];
                }
            }
            float* br = B + r * ldb + m0;
            for (int u = 0; u < PW; ++u) br[u] = std::max(0.0f, acc[u]);
        }
#endif
    }

    // Propagate n rows from start_layer (0 = from raw 224 inputs, 1 = from precomputed act0[n][H0])
    // through hidden layers [start_layer .. n_layers - 1] and read out raw scalar values.
    // Loop order: panel outer, tile inner (BLIS L1/L2 cache blocking — eliminates 16x L3 weight streaming!).
    inline void forward_from_layer(int start_layer,
                                   const float* __restrict in_rows, int in_stride, int n_rows,
                                   float* __restrict out_raw_val,
                                   float* __restrict out_final_acts = nullptr) const
    {
        static constexpr int MAX_TILES = (CHUNK_ROWS + 2) / 3; // 22 3-row tiles per 64-row chunk
        static thread_local AlignedBuf tls_buf0;
        static thread_local AlignedBuf tls_buf1;
        static thread_local std::vector<int> tls_kl;
        if (tls_buf0.count < CHUNK_ROWS * MAX_HID) {
            tls_buf0.allocate(CHUNK_ROWS * MAX_HID);
            tls_buf1.allocate(CHUNK_ROWS * MAX_HID);
            tls_kl.resize(MAX_TILES * MAX_HID);
        }
        float* buf0 = tls_buf0.ptr;
        float* buf1 = tls_buf1.ptr;
        int* kl_base = tls_kl.data();

        for (int c0 = 0; c0 < n_rows; c0 += CHUNK_ROWS) {
            const int cn = std::min(CHUNK_ROWS, n_rows - c0);
            const float* src = in_rows + static_cast<size_t>(c0) * in_stride;
            int src_ld = in_stride;
            float* cur_a = nullptr;
            float* cur_b = buf0;

            const int n_full = cn / 3;
            const int rem = cn - n_full * 3;
            int tile_nk[MAX_TILES];
            const int* tile_kl_ptr[MAX_TILES];

            for (int l = start_layer; l < n_layers; ++l) {
                const auto& L = layers[l];
                const float* A = (l == start_layer) ? src : cur_a;
                const int lda = (l == start_layer) ? src_ld : L.K;
                float* B = cur_b;
                const int ldb = L.M;
                const int dense_thresh = (7 * L.K) / 8;

                // 1. Build sparse nonzero k-lists per 3-row tile (falling back to dense walk if >= 87.5% nonzero)
                for (int t = 0; t < n_full; ++t) {
                    int* kp = kl_base + t * MAX_HID;
                    const int nk = build_nonzero_klist(A + static_cast<size_t>(t * 3) * lda, lda, 3, L.K, kp);
                    tile_nk[t] = nk;
                    tile_kl_ptr[t] = (nk <= dense_thresh) ? kp : nullptr;
                }
                if (rem > 0) {
                    int* kp = kl_base + n_full * MAX_HID;
                    const int nk = build_nonzero_klist(A + static_cast<size_t>(n_full * 3) * lda, lda, rem, L.K, kp);
                    tile_nk[n_full] = nk;
                    tile_kl_ptr[n_full] = (nk <= dense_thresh) ? kp : nullptr;
                }

                // 2. 2-Panel OUTER (32 outputs = 4 YMMs, keeps 32xK panel in L1/L2 cache!), 3-row tile INNER!
                int p = 0;
                for (; p + 2 <= L.npan; p += 2) {
                    for (int t = 0; t < n_full; ++t) {
                        const size_t r = static_cast<size_t>(t * 3);
                        run_2panel_tile<3>(L, p, A + r * lda, lda, tile_kl_ptr[t], tile_nk[t], B + r * ldb, ldb);
                    }
                    if (rem == 2) {
                        const size_t r = static_cast<size_t>(n_full * 3);
                        run_2panel_tile<2>(L, p, A + r * lda, lda, tile_kl_ptr[n_full], tile_nk[n_full], B + r * ldb, ldb);
                    } else if (rem == 1) {
                        const size_t r = static_cast<size_t>(n_full * 3);
                        run_2panel_tile<1>(L, p, A + r * lda, lda, tile_kl_ptr[n_full], tile_nk[n_full], B + r * ldb, ldb);
                    }
                }
                for (; p < L.npan; ++p) {
                    for (int t = 0; t < n_full; ++t) {
                        const size_t r = static_cast<size_t>(t * 3);
                        run_panel_tile<3>(L, p, A + r * lda, lda, tile_kl_ptr[t], tile_nk[t], B + r * ldb, ldb);
                    }
                    if (rem == 2) {
                        const size_t r = static_cast<size_t>(n_full * 3);
                        run_panel_tile<2>(L, p, A + r * lda, lda, tile_kl_ptr[n_full], tile_nk[n_full], B + r * ldb, ldb);
                    } else if (rem == 1) {
                        const size_t r = static_cast<size_t>(n_full * 3);
                        run_panel_tile<1>(L, p, A + r * lda, lda, tile_kl_ptr[n_full], tile_nk[n_full], B + r * ldb, ldb);
                    }
                }

                cur_a = B;
                cur_b = (B == buf0) ? buf1 : buf0;
            }

            const float* fin = (start_layer < n_layers) ? cur_a : src;
            const int fin_ld = (start_layer < n_layers) ? H_last : src_ld;
            const float* wv = w_val.ptr;

            for (int r = 0; r < cn; ++r) {
                const float* h = fin + static_cast<size_t>(r) * fin_ld;
                if (out_final_acts) {
                    std::memcpy(out_final_acts + static_cast<size_t>(c0 + r) * H_last, h, static_cast<size_t>(H_last) * sizeof(float));
                }
#if defined(BGBOT_DCFN_AVX2)
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int j = 0; j < H_last; j += 16) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(h + j),     _mm256_load_ps(wv + j),     acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 8), _mm256_load_ps(wv + j + 8), acc1);
                }
                const __m256 s256 = _mm256_add_ps(acc0, acc1);
                __m128 lo = _mm256_castps256_ps128(s256);
                __m128 hi = _mm256_extractf128_ps(s256, 1);
                __m128 s = _mm_add_ps(lo, hi);
                __m128 shuf = _mm_movehdup_ps(s);
                s = _mm_add_ps(s, shuf);
                shuf = _mm_movehl_ps(shuf, s);
                s = _mm_add_ss(s, shuf);
                out_raw_val[c0 + r] = b_val + _mm_cvtss_f32(s);
#else
                float acc = b_val;
                for (int j = 0; j < H_last; ++j) acc += h[j] * wv[j];
                out_raw_val[c0 + r] = acc;
#endif
            }
        }
    }

#if defined(BGBOT_DCFN_AVX2)
    // Fast Cody-Waite degree-5 AVX2 exp(x) for x in [-40, 0] (< 2e-7 relative error, ~12x faster than 8x std::exp).
    static inline __m256 fast_exp256_neg(__m256 x) {
        const __m256 lo = _mm256_set1_ps(-40.0f);
        const __m256 hi = _mm256_setzero_ps();
        x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

        const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
        const __m256 half  = _mm256_set1_ps(0.5f);
        __m256 fx = _mm256_fmadd_ps(x, log2e, half);
        fx = _mm256_floor_ps(fx);

        const __m256 c1 = _mm256_set1_ps(0.693359375f);
        const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
        x = _mm256_fnmadd_ps(fx, c1, x);
        x = _mm256_fnmadd_ps(fx, c2, x);

        __m256 z = _mm256_mul_ps(x, x);
        __m256 y = _mm256_set1_ps(1.9875691500e-4f);
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
        y = _mm256_fmadd_ps(y, x, half);
        y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));

        __m256i emm0 = _mm256_cvttps_epi32(fx);
        emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
        emm0 = _mm256_slli_epi32(emm0, 23);
        return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
    }
#endif

    // Ultra-fast 1-YMM sparse-ReLU 6-class masked softmax -> 5-way cubeless [W, GW, BW, GL, BL] readout (~45 ns).
    inline void readout_cubeless5_from_klist(const float* __restrict h,
                                             const int* __restrict kl,
                                             int nk,
                                             const ridge_detail::OutcomeLimits& limits,
                                             std::array<float, 5>& out_probs,
                                             float& out_cl_eq) const
    {
        alignas(32) float logits[CL_PADDED];
#if defined(BGBOT_DCFN_AVX2)
        __m256 acc = _mm256_load_ps(b_cl6.ptr);
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const __m256 x = _mm256_broadcast_ss(h + j);
            acc = _mm256_fmadd_ps(x, _mm256_load_ps(W_cl6.ptr + static_cast<size_t>(j) * CL_PADDED), acc);
        }
        _mm256_store_ps(logits, acc);
#else
        std::memcpy(logits, b_cl6.ptr, CL_CLASSES * sizeof(float));
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const float xv = h[j];
            const float* w = W_cl6.ptr + static_cast<size_t>(j) * CL_PADDED;
            for (int c = 0; c < CL_CLASSES; ++c) logits[c] += xv * w[c];
        }
#endif
        const int lim_w = std::clamp(static_cast<int>(limits.max_win), 1, 3);
        const int lim_l = std::clamp(static_cast<int>(limits.max_loss), 1, 3);
        const bool m6[CL_CLASSES] = {true, lim_w >= 2, lim_w >= 3, true, lim_l >= 2, lim_l >= 3};
        float max_l = -1e30f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c] && logits[c] > max_l) max_l = logits[c];
        }
        float q[CL_CLASSES]{};
#if defined(BGBOT_DCFN_AVX2)
        alignas(32) float exps[CL_PADDED];
        _mm256_store_ps(exps, fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(logits), _mm256_set1_ps(max_l))));
        float sum_e = 0.0f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) {
                q[c] = exps[c];
                sum_e += exps[c];
            }
        }
#else
        float sum_e = 0.0f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                q[c] = e;
                sum_e += e;
            }
        }
#endif
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < CL_CLASSES; ++c) q[c] *= inv;
        } else {
            q[0] = 0.5f;
            q[3] = 0.5f;
        }
        const float bw = q[2];
        const float gw = q[1] + q[2];
        const float w  = q[0] + gw;
        const float bl = q[5];
        const float gl = q[4] + q[5];
        out_probs = {w, gw, bw, gl, bl};
        out_cl_eq = 2.0f * w - 1.0f + gw + bw - gl - bl;
    }

    inline void readout_cubeless5(const float* __restrict h,
                                  const ridge_detail::OutcomeLimits& limits,
                                  std::array<float, 5>& out_probs,
                                  float& out_cl_eq) const
    {
        int kl[MAX_HID];
        const int nk = build_nonzero_klist(h, H_last, 1, H_last, kl);
        readout_cubeless5_from_klist(h, kl, nk, limits, out_probs, out_cl_eq);
    }

    // Lazy sparse-ReLU 78-way CubefulOutcomes readout (+ optional shared-klist 5-way cubeless readout)
    // from final hidden activation h[0..H_last-1].
    template <typename MaskFn, typename OwnerFn, typename OutStruct>
    inline OutStruct readout_outcomes78(const float* __restrict h,
                                        const ridge_detail::OutcomeLimits& limits,
                                        const CubeInfo& ci,
                                        MaskFn&& mask_fn,
                                        OwnerFn&& owner_fn,
                                        std::array<float, 5>* out_cl_probs = nullptr,
                                        float* out_cl_eq = nullptr) const
    {
        int kl[MAX_HID];
        const int nk = build_nonzero_klist(h, H_last, 1, H_last, kl);
        if (out_cl_probs && has_cubeless6) {
            float cl_eq_tmp = 0.0f;
            readout_cubeless5_from_klist(h, kl, nk, limits, *out_cl_probs, cl_eq_tmp);
            if (out_cl_eq) *out_cl_eq = cl_eq_tmp;
        }
        alignas(32) float logits[OUT_PADDED];
#if defined(BGBOT_DCFN_AVX2)
        __m256 o0 = _mm256_load_ps(b_out.ptr +  0);
        __m256 o1 = _mm256_load_ps(b_out.ptr +  8);
        __m256 o2 = _mm256_load_ps(b_out.ptr + 16);
        __m256 o3 = _mm256_load_ps(b_out.ptr + 24);
        __m256 o4 = _mm256_load_ps(b_out.ptr + 32);
        __m256 o5 = _mm256_load_ps(b_out.ptr + 40);
        __m256 o6 = _mm256_load_ps(b_out.ptr + 48);
        __m256 o7 = _mm256_load_ps(b_out.ptr + 56);
        __m256 o8 = _mm256_load_ps(b_out.ptr + 64);
        __m256 o9 = _mm256_load_ps(b_out.ptr + 72);
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const __m256 x = _mm256_broadcast_ss(h + j);
            const float* w = W_out.ptr + static_cast<size_t>(j) * OUT_PADDED;
            o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
            o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
            o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
            o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
            o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
            o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
            o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
            o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
            o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
            o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
        }
        _mm256_store_ps(logits +  0, o0);
        _mm256_store_ps(logits +  8, o1);
        _mm256_store_ps(logits + 16, o2);
        _mm256_store_ps(logits + 24, o3);
        _mm256_store_ps(logits + 32, o4);
        _mm256_store_ps(logits + 40, o5);
        _mm256_store_ps(logits + 48, o6);
        _mm256_store_ps(logits + 56, o7);
        _mm256_store_ps(logits + 64, o8);
        _mm256_store_ps(logits + 72, o9);
#else
        std::memcpy(logits, b_out.ptr, OUT_CLASSES * sizeof(float));
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const float xv = h[j];
            const float* w = W_out.ptr + static_cast<size_t>(j) * OUT_PADDED;
            for (int c = 0; c < OUT_CLASSES; ++c) logits[c] += xv * w[c];
        }
#endif
        const auto mask = mask_fn(limits, ci);
        float max_l = -1e30f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c] && logits[c] > max_l) max_l = logits[c];
        }
        OutStruct out{};
        out.start_cube = std::max(1, ci.cube_value);
        out.start_owner = owner_fn(ci.owner);
#if defined(BGBOT_DCFN_AVX2)
        const __m256 vmax = _mm256_set1_ps(max_l);
        alignas(32) float exps[OUT_PADDED];
        for (int g = 0; g < OUT_PADDED; g += 8) {
            _mm256_store_ps(exps + g, fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(logits + g), vmax)));
        }
        float sum_e = 0.0f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c]) {
                out.p[c] = exps[c];
                sum_e += exps[c];
            } else {
                out.p[c] = 0.0f;
            }
        }
#else
        float sum_e = 0.0f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                out.p[c] = e;
                sum_e += e;
            } else {
                out.p[c] = 0.0f;
            }
        }
#endif
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < OUT_CLASSES; ++c) out.p[c] *= inv;
        } else {
            out.p[1] = 0.5f;
            out.p[5] = 0.5f;
        }
        return out;
    }
};

} // namespace dcfn_v4
} // namespace bgbot
