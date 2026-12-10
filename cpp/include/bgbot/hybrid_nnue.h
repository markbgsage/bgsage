// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Native CPU SIMD (x86-64 AVX2/FMA + ARM64 NEON + portable scalar) inference
// kernel and Strategy for Stage 12 HybridNNUE-Funnel (.hnfl) networks:
//   - Zero-centered 808-state (slot, exact_count) spatial lookup table
//   - O(1) race (6) and contact/backgame/containment (32 or 44) globals
//   - Wide incremental gated ReGLU stem (S pairs = 2*S units)
//   - Direct linear skip highway (S -> 6) + L1-resident ResReGLU bottleneck
//   - Shared-stem multi-head specialist routing + Snake root-pinning
#pragma once

#include "bgbot/board.h"
#include "bgbot/encoding.h"
#include "bgbot/neural_net.h"
#include "bgbot/strategy.h"
#include "bgbot/types.h"

#if (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || (defined(_MSC_VER) && defined(_M_X64))
#include <immintrin.h>
#define BGBOT_HNFL_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define BGBOT_HNFL_NEON 1
#endif

#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bgbot {

namespace hnfl_detail {

constexpr int RACE6_GLOBALS = 6;
constexpr int CONTACT32_GLOBALS = 32;
constexpr int CONTACT44_GLOBALS = 44;

inline int popcnt32(uint32_t x) {
#ifdef _MSC_VER
#if defined(_M_ARM64)
    // Portable SWAR popcount on MSVC ARM64
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#else
    return static_cast<int>(__popcnt(x));
#endif
#else
    return __builtin_popcount(x);
#endif
}

inline int ctz32(uint32_t x) {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(x);
#endif
}

inline int bsr32_1based(uint32_t mask) {
    if (!mask) return 0;
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanReverse(&idx, mask);
    return static_cast<int>(idx) + 1;
#else
    return 32 - __builtin_clz(mask);
#endif
}

inline uint32_t reverse24(uint32_t m) {
    m = ((m >> 1) & 0x55555555u) | ((m & 0x55555555u) << 1);
    m = ((m >> 2) & 0x33333333u) | ((m & 0x33333333u) << 2);
    m = ((m >> 4) & 0x0F0F0F0Fu) | ((m & 0x0F0F0F0Fu) << 4);
    m = ((m >> 8) & 0x00FF00FFu) | ((m & 0x00FF00FFu) << 8);
    m = (m >> 16) | (m << 16);
    return (m >> 8) & 0xFFFFFFu;
}

struct FastEscapeTable {
    uint8_t counts[6][4096];

    FastEscapeTable() {
        for (int back = 19; back <= 24; ++back) {
            const int target = 15;
            for (unsigned mask = 0; mask < 4096; ++mask) {
                auto blocked = [&](int pt) -> bool {
                    int bit = pt - (back - 12);
                    if (bit < 0 || bit >= 12) return false;
                    return (mask & (1u << bit)) != 0;
                };
                int esc = 0;
                for (int d1 = 1; d1 <= 6; ++d1) {
                    for (int d2 = 1; d2 <= d1; ++d2) {
                        bool ok = false;
                        if (d1 == d2) {
                            int cur = back;
                            for (int s = 0; s < 4; ++s) {
                                int nxt = cur - d1;
                                if (nxt <= 0 || blocked(nxt)) break;
                                cur = nxt;
                                if (cur <= target) { ok = true; break; }
                            }
                        } else {
                            if (!blocked(back - d1)) {
                                if (back - d1 <= target) ok = true;
                                else if (!blocked(back - d1 - d2) && (back - d1 - d2 <= target)) ok = true;
                            }
                            if (!ok && !blocked(back - d2)) {
                                if (back - d2 <= target) ok = true;
                                else if (!blocked(back - d1 - d2) && (back - d1 - d2 <= target)) ok = true;
                            }
                        }
                        if (ok) esc += (d1 == d2) ? 1 : 2;
                    }
                }
                counts[back - 19][mask] = static_cast<uint8_t>(esc);
            }
        }
    }
};

inline const FastEscapeTable& escape_lut() {
    static const FastEscapeTable lut;
    return lut;
}

struct FastContainEscapeTable {
    uint8_t esc0[4096];

    FastContainEscapeTable() {
        for (int i = 0; i < 4096; ++i) {
            int c = 0;
            for (int n0 = 0; n0 <= 5; ++n0) {
                for (int n1 = 0; n1 <= n0; ++n1) {
                    if (!(i & (1 << (n0 + n1 + 1))) &&
                        !((i & (1 << n0)) && (i & (1 << n1)))) {
                        c += (n0 == n1) ? 1 : 2;
                    }
                }
            }
            esc0[i] = static_cast<uint8_t>(c);
        }
    }
};

inline const FastContainEscapeTable& contain_escape_lut() {
    static const FastContainEscapeTable lut;
    return lut;
}

inline void compute_contact32_core(
    const Board& b,
    int p_bar, int o_bar, int p_on, int o_on,
    int p_pips, int o_pips, int p_pips2, int o_pips2,
    uint32_t p_occ, uint32_t p_made, uint32_t p_blot,
    uint32_t o_occ, uint32_t o_made, uint32_t o_blot,
    int p_back, int o_min_pt, int p_back_cnt, int o_back_cnt,
    float* __restrict g)
{
    const bool race = (p_bar == 0 && o_bar == 0 && p_back < o_min_pt);
    const float contact_span = race ? 0.0f : static_cast<float>((std::max)(0, p_back - o_min_pt)) * (1.0f / 24.0f);

    int p_bc = 0, p_fp = p_pips;
    int o_bc = 0, o_fp = o_pips;
    if (!race) {
        int contact_p_pips = 0;
        uint32_t pm = (o_min_pt < 24) ? (p_occ & (~0u << o_min_pt)) : 0u;
        while (pm) {
            const int i = ctz32(pm);
            const int p = i + 1;
            const int v = b[p];
            p_bc += v * (p - o_min_pt);
            contact_p_pips += v * p;
            pm &= pm - 1;
        }
        if (p_bar > 0) p_bc += p_bar * (25 - o_min_pt);
        p_fp = p_pips - p_bar * 25 - contact_p_pips;

        int contact_o_pips = 0;
        uint32_t om = (p_back >= 2) ? (o_occ & ((1u << (p_back - 1)) - 1u)) : 0u;
        while (om) {
            const int i = ctz32(om);
            const int p = i + 1;
            const int av = -b[p];
            o_bc += av * (p_back - p);
            contact_o_pips += av * (25 - p);
            om &= om - 1;
        }
        if (o_bar > 0) o_bc += o_bar * p_back;
        o_fp = o_pips - o_bar * 25 - contact_o_pips;
    }

    const int p_home_made = popcnt32(p_made & 0x3Fu);
    const int o_home_made = popcnt32(o_made & (0x3Fu << 18));
    const int p_opp_anc   = popcnt32(p_made & (0x3Fu << 18));
    const int o_opp_anc   = popcnt32(o_made & 0x3Fu);

    const uint32_t p_src = p_occ | (p_bar > 0 ? (1u << 24) : 0u);
    const uint32_t p_reach = (p_src >> 1) | (p_src >> 2) | (p_src >> 3)
                           | (p_src >> 4) | (p_src >> 5) | (p_src >> 6);
    const int p_direct_hits = popcnt32(o_blot & p_reach);

    const uint32_t o_reach = (o_occ << 1) | (o_occ << 2) | (o_occ << 3)
                           | (o_occ << 4) | (o_occ << 5) | (o_occ << 6)
                           | (o_bar > 0 ? 0x3Fu : 0u);
    const int o_direct_hits = popcnt32(p_blot & o_reach);

    auto max_prime6 = [](uint32_t m) -> int {
        if (!m) return 0;
        const uint32_t m2 = m & (m >> 1);
        if (!m2) return 1;
        const uint32_t m3 = m2 & (m >> 2);
        if (!m3) return 2;
        const uint32_t m4 = m3 & (m >> 3);
        if (!m4) return 3;
        const uint32_t m5 = m4 & (m >> 4);
        if (!m5) return 4;
        const uint32_t m6 = m5 & (m >> 5);
        return m6 ? 6 : 5;
    };

    const auto& elut = escape_lut();
    int p_esc = 36;
    if (p_bar > 0) {
        p_esc = (6 - o_home_made) * (6 + o_home_made);
    } else if (p_back >= 19) {
        p_esc = elut.counts[p_back - 19][(o_made >> (p_back - 13)) & 4095u];
    }

    const int o_back_opp_view = 25 - o_min_pt;
    int o_esc = 36;
    if (o_bar > 0) {
        o_esc = (6 - p_home_made) * (6 + p_home_made);
    } else if (o_back_opp_view >= 19) {
        const uint32_t p_made_rev = reverse24(p_made);
        o_esc = elut.counts[o_back_opp_view - 19][(p_made_rev >> (o_back_opp_view - 13)) & 4095u];
    }

    const float p_mom2 = (p_on > 0) ? (static_cast<float>(p_pips2) - static_cast<float>(p_pips * p_pips) / static_cast<float>(p_on)) : 0.0f;
    const float o_mom2 = (o_on > 0) ? (static_cast<float>(o_pips2) - static_cast<float>(o_pips * o_pips) / static_cast<float>(o_on)) : 0.0f;

    g[0]  = static_cast<float>(p_pips) * (1.0f / 200.0f);
    g[1]  = static_cast<float>(o_pips) * (1.0f / 200.0f);
    g[2]  = static_cast<float>(o_pips - p_pips) * (1.0f / 100.0f);
    g[3]  = static_cast<float>(o_pips - p_pips) / static_cast<float>(p_pips + o_pips + 10);
    g[4]  = race ? 1.0f : 0.0f;
    g[5]  = contact_span;
    g[6]  = static_cast<float>(p_back) * (1.0f / 25.0f);
    g[7]  = static_cast<float>(o_back_opp_view) * (1.0f / 25.0f);
    g[8]  = static_cast<float>(p_home_made) * (1.0f / 6.0f);
    g[9]  = static_cast<float>(o_home_made) * (1.0f / 6.0f);
    g[10] = static_cast<float>(p_home_made * p_home_made) * (1.0f / 36.0f);
    g[11] = static_cast<float>(o_home_made * o_home_made) * (1.0f / 36.0f);
    g[12] = static_cast<float>(p_opp_anc) * (1.0f / 4.0f);
    g[13] = static_cast<float>(o_opp_anc) * (1.0f / 4.0f);
    g[14] = static_cast<float>(popcnt32(p_blot)) * (1.0f / 8.0f);
    g[15] = static_cast<float>(popcnt32(o_blot)) * (1.0f / 8.0f);
    g[16] = static_cast<float>(p_direct_hits) * (1.0f / 6.0f);
    g[17] = static_cast<float>(o_direct_hits) * (1.0f / 6.0f);
    g[18] = static_cast<float>(max_prime6(p_made)) * (1.0f / 6.0f);
    g[19] = static_cast<float>(max_prime6(o_made)) * (1.0f / 6.0f);
    g[20] = static_cast<float>(p_back_cnt) * (1.0f / 10.0f);
    g[21] = static_cast<float>(o_back_cnt) * (1.0f / 10.0f);
    g[22] = (o_bar > 0) ? (static_cast<float>(p_home_made) * (1.0f / 6.0f)) : 0.0f;
    g[23] = (p_bar > 0) ? (static_cast<float>(o_home_made) * (1.0f / 6.0f)) : 0.0f;
    g[24] = static_cast<float>(p_bc) * (1.0f / 167.0f);
    g[25] = static_cast<float>(o_bc) * (1.0f / 167.0f);
    g[26] = static_cast<float>(p_fp) * (1.0f / 100.0f);
    g[27] = static_cast<float>(o_fp) * (1.0f / 100.0f);
    g[28] = static_cast<float>(p_esc) * (1.0f / 36.0f);
    g[29] = static_cast<float>(o_esc) * (1.0f / 36.0f);
    g[30] = p_mom2 * (1.0f / 400.0f);
    g[31] = o_mom2 * (1.0f / 400.0f);
}

inline int player_spare_timing_o1(const Board& b, int p_bar, int o_min_pt) {
    int t = 24 * p_bar;
    int no = p_bar;
    const int anchor_lo = (std::max)(13, o_min_pt + 1);
    for (int pt = 24; pt >= anchor_lo; --pt) {
        const int c = b[pt];
        if (c > 0 && c != 2) {
            const int n = (c > 2) ? (c - 2) : 1;
            no += n;
            t += (pt - 1) * n;
        }
    }
    const int mid_hi = (std::min)(24, anchor_lo - 1);
    for (int pt = mid_hi; pt >= 7; --pt) {
        const int c = b[pt];
        if (c > 0) {
            no += c;
            t += (pt - 1) * c;
        }
    }
    for (int pt = 6; pt >= 1; --pt) {
        const int c = (b[pt] > 0) ? b[pt] : 0;
        if (c > 2) {
            t += (pt - 1) * (c - 2);
            no += (c - 2);
        } else if (c < 2) {
            const int def = 2 - c;
            if (no >= def) {
                t -= (pt - 1) * def;
                no -= def;
            }
        }
    }
    return (t > 0) ? t : 0;
}

inline int opp_spare_timing_o1(const Board& b, int o_bar, int o_opp_min) {
    int t = 24 * o_bar;
    int no = o_bar;
    const int anchor_lo = (std::max)(13, o_opp_min + 1);
    for (int op = 24; op >= anchor_lo; --op) {
        const int raw = b[25 - op];
        const int c = (raw < 0) ? -raw : 0;
        if (c > 0 && c != 2) {
            const int n = (c > 2) ? (c - 2) : 1;
            no += n;
            t += (op - 1) * n;
        }
    }
    const int mid_hi = (std::min)(24, anchor_lo - 1);
    for (int op = mid_hi; op >= 7; --op) {
        const int raw = b[25 - op];
        const int c = (raw < 0) ? -raw : 0;
        if (c > 0) {
            no += c;
            t += (op - 1) * c;
        }
    }
    for (int op = 6; op >= 1; --op) {
        const int raw = b[25 - op];
        const int c = (raw < 0) ? -raw : 0;
        if (c > 2) {
            t += (op - 1) * (c - 2);
            no += (c - 2);
        } else if (c < 2) {
            const int def = 2 - c;
            if (no >= def) {
                t -= (op - 1) * def;
                no -= def;
            }
        }
    }
    return (t > 0) ? t : 0;
}

inline float player_backbone_o1(const Board& b, uint32_t p_made) {
    uint32_t made = p_made & ~1u;
    int previous = 0, weighted_count = 0, checker_count = 0;
    while (made) {
        const int point = bsr32_1based(made);
        made ^= 1u << (point - 1);
        if (previous) {
            const int gap = previous - point;
            const int weight = gap <= 6 ? 11 : (gap <= 11 ? 13 - gap : 0);
            weighted_count += weight * b[previous];
            checker_count += b[previous];
        }
        previous = point;
    }
    if (checker_count == 0) return 0.0f;
    return 1.0f - static_cast<float>(weighted_count) / static_cast<float>(11 * checker_count);
}

inline float opp_backbone_o1(const Board& b, uint32_t o_made_rev) {
    uint32_t made = o_made_rev & ~1u;
    int previous = 0, weighted_count = 0, checker_count = 0;
    while (made) {
        const int op = bsr32_1based(made);
        made ^= 1u << (op - 1);
        if (previous) {
            const int gap = previous - op;
            const int weight = gap <= 6 ? 11 : (gap <= 11 ? 13 - gap : 0);
            const int c = -b[25 - previous];
            weighted_count += weight * c;
            checker_count += c;
        }
        previous = op;
    }
    if (checker_count == 0) return 0.0f;
    return 1.0f - static_cast<float>(weighted_count) / static_cast<float>(11 * checker_count);
}

inline void compute_contact12_extra_o1(
    const Board& b,
    int p_bar, int o_bar,
    uint32_t p_made, uint32_t o_made,
    int p_back, int o_min_pt,
    int p_back_cnt, int o_back_cnt,
    float* __restrict g_extra)
{
    const int p_opp_anc = popcnt32(p_made & (0x3Fu << 18));
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);

    const int o_opp_min = (p_bar > 0) ? 0 : ((p_back > 0) ? (25 - p_back) : 25);
    g_extra[0] = static_cast<float>(player_spare_timing_o1(b, p_bar, o_min_pt)) * (1.0f / 100.0f);
    g_extra[1] = static_cast<float>(opp_spare_timing_o1(b, o_bar, o_opp_min)) * (1.0f / 100.0f);

    const uint32_t o_made_rev = reverse24(o_made);
    g_extra[2] = player_backbone_o1(b, p_made);
    g_extra[3] = opp_backbone_o1(b, o_made_rev);

    g_extra[4] = (p_opp_anc > 1) ? (static_cast<float>(p_back_cnt - 3) * 0.25f) : 0.0f;
    g_extra[5] = (o_opp_anc > 1) ? (static_cast<float>(o_back_cnt - 3) * 0.25f) : 0.0f;
    g_extra[6] = (p_opp_anc == 1) ? (static_cast<float>(p_back_cnt) * 0.125f) : 0.0f;
    g_extra[7] = (o_opp_anc == 1) ? (static_cast<float>(o_back_cnt) * 0.125f) : 0.0f;

    const auto& clut = contain_escape_lut();
    int p_min_esc = 36, o_min_esc = 36;
    for (int gnubg_i = 15; gnubg_i < 24; ++gnubg_i) {
        const int sh = 24 - gnubg_i;
        const int pe = clut.esc0[(p_made >> sh) & 4095u];
        const int oe = clut.esc0[(o_made_rev >> sh) & 4095u];
        if (pe < p_min_esc) p_min_esc = pe;
        if (oe < o_min_esc) o_min_esc = oe;
    }
    g_extra[8]  = static_cast<float>(36 - p_min_esc) * (1.0f / 36.0f);
    g_extra[9]  = static_cast<float>(36 - o_min_esc) * (1.0f / 36.0f);

    const int o_rear_in_p = (o_bar > 0) ? 0 : o_min_pt;
    const int p_rear_in_o = (p_bar > 0) ? 0 : ((p_back > 0) ? (25 - p_back) : 25);
    int p_act_esc = 36;
    if (o_rear_in_p <= 9) {
        const int lim = (std::min)(24, 25 - (std::max)(1, o_rear_in_p));
        for (int gnubg_i = 15; gnubg_i < lim; ++gnubg_i) {
            const int pe = clut.esc0[(p_made >> (24 - gnubg_i)) & 4095u];
            if (pe < p_act_esc) p_act_esc = pe;
        }
    }
    int o_act_esc = 36;
    if (p_rear_in_o <= 9) {
        const int lim = (std::min)(24, 25 - (std::max)(1, p_rear_in_o));
        for (int gnubg_i = 15; gnubg_i < lim; ++gnubg_i) {
            const int oe = clut.esc0[(o_made_rev >> (24 - gnubg_i)) & 4095u];
            if (oe < o_act_esc) o_act_esc = oe;
        }
    }
    g_extra[10] = static_cast<float>(36 - p_act_esc) * (1.0f / 36.0f);
    g_extra[11] = static_cast<float>(36 - o_act_esc) * (1.0f / 36.0f);
}

inline void compute_race6_globals(const Board& b, int& p_on_out, int& o_on_out,
                                  float* __restrict g)
{
    const int p_bar = b[25], o_bar = b[0];
    int p_on = p_bar, o_on = o_bar;
    int p_pips = p_bar * 25, o_pips = o_bar * 25;
    int p_pips2 = p_bar * 625, o_pips2 = o_bar * 625;
    for (int p = 1; p <= 24; ++p) {
        const int v = b[p];
        if (v > 0) {
            p_on += v; p_pips += v * p; p_pips2 += v * p * p;
        } else if (v < 0) {
            const int av = -v, op = 25 - p;
            o_on += av; o_pips += av * op; o_pips2 += av * op * op;
        }
    }
    p_on_out = p_on;
    o_on_out = o_on;
    const float p_mom2 = (p_on > 0) ? (static_cast<float>(p_pips2) - static_cast<float>(p_pips * p_pips) / static_cast<float>(p_on)) : 0.0f;
    const float o_mom2 = (o_on > 0) ? (static_cast<float>(o_pips2) - static_cast<float>(o_pips * o_pips) / static_cast<float>(o_on)) : 0.0f;
    g[0] = static_cast<float>(p_pips) * (1.0f / 200.0f);
    g[1] = static_cast<float>(o_pips) * (1.0f / 200.0f);
    g[2] = static_cast<float>(o_pips - p_pips) * (1.0f / 100.0f);
    g[3] = static_cast<float>(o_pips - p_pips) / static_cast<float>(p_pips + o_pips + 10);
    g[4] = p_mom2 * (1.0f / 400.0f);
    g[5] = o_mom2 * (1.0f / 400.0f);
}

inline int classify_contact_regime6_from_masks(
    const Board& b, int p_on, int o_on, int p_pips, int o_pips,
    uint32_t p_made, uint32_t o_made)
{
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && snake_category(b))
        return 5;
    if (((15 - o_on) >= CONTAINMENT_E_OFF_MIN || (15 - p_on) >= CONTAINMENT_E_OFF_MIN) &&
        containment_category(b))
        return 5;

    const int p_opp_anc = popcnt32(p_made >> 18);
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && p_pips > o_pips) || (o_opp_anc >= 2 && o_pips > p_pips)) {
        if (massive_category(b) || backgame_category(b) != BackgameCategory::NONE)
            return 4;
        if (backgame_phase(b) == BackgamePhase::EARLY_CONTAINMENT)
            return 5;
    }

    switch (classify_contact_game_plan(b, p_pips, o_pips)) {
        case GamePlan::RACING:    return 0;
        case GamePlan::ATTACKING: return 1;
        case GamePlan::PRIMING:   return 2;
        case GamePlan::ANCHORING: return 3;
        default:                  return 0;
    }
}

inline void compute_contact_globals(const Board& b, int n_globals,
                                    int& p_on_out, int& o_on_out,
                                    float* __restrict g,
                                    int* regime6_out = nullptr)
{
    const int p_bar = b[25], o_bar = b[0];
    int p_pips = p_bar * 25, o_pips = o_bar * 25;
    int p_pips2 = p_bar * 625, o_pips2 = o_bar * 625;
    int p_on = p_bar, o_on = o_bar;
    uint32_t p_occ = 0, p_made = 0, p_blot = 0;
    uint32_t o_occ = 0, o_made = 0, o_blot = 0;
    int p_back = (p_bar > 0) ? 25 : 0;
    int o_min_pt = (o_bar > 0) ? 0 : 25;
    int p_back_cnt = p_bar, o_back_cnt = o_bar;

    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v == 0) continue;
        const int p = i + 1;
        const uint32_t bit = 1u << i;
        if (v > 0) {
            p_on += v;
            p_pips += v * p;
            p_pips2 += v * p * p;
            p_occ |= bit;
            if (v >= 2) p_made |= bit;
            else        p_blot |= bit;
            p_back = p;
            if (p >= 19) p_back_cnt += v;
        } else {
            const int av = -v;
            const int op = 25 - p;
            o_on += av;
            o_pips += av * op;
            o_pips2 += av * op * op;
            o_occ |= bit;
            if (av >= 2) o_made |= bit;
            else         o_blot |= bit;
            if (p < o_min_pt) o_min_pt = p;
            if (p <= 6) o_back_cnt += av;
        }
    }
    p_on_out = p_on;
    o_on_out = o_on;
    compute_contact32_core(
        b, p_bar, o_bar, p_on, o_on, p_pips, o_pips, p_pips2, o_pips2,
        p_occ, p_made, p_blot, o_occ, o_made, o_blot,
        p_back, o_min_pt, p_back_cnt, o_back_cnt, g);
    if (n_globals == CONTACT44_GLOBALS) {
        compute_contact12_extra_o1(
            b, p_bar, o_bar, p_made, o_made, p_back, o_min_pt, p_back_cnt, o_back_cnt, g + 32);
    }
    if (regime6_out != nullptr) {
        *regime6_out = classify_contact_regime6_from_masks(
            b, p_on, o_on, p_pips, o_pips, p_made, o_made);
    }
}

// Fast single-pass bitmask-gated 6-regime router for contact positions (!is_race(b)):
//   0: Racing (contact), 1: Attacking, 2: Priming, 3: Anchoring,
//   4: Backgame / Massive backgame, 5: Containment / Snake / Early-containment
inline int classify_contact_regime6(const Board& b) {
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    return classify_contact_regime6_from_masks(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
}

inline GamePlan classify_contact_game_plan_fast(
    const Board& board, int p_on, int o_on,
    int player_pips, int opponent_pips,
    uint32_t p_made, uint32_t o_made)
{
    int n_opp_back = board[0];
    for (int i = 1; i <= 6; ++i) {
        if (board[i] < 0) n_opp_back -= board[i];
    }
    if (n_opp_back == 0) {
        if (player_pips < opponent_pips) return GamePlan::RACING;
        int n_player_back = board[25];
        for (int i = 19; i <= 24; ++i) {
            if (board[i] > 0) n_player_back += board[i];
        }
        if (n_player_back > 1) return GamePlan::ANCHORING;
        const int n_player_borne = 15 - p_on;
        const int n_opp_borne = 15 - o_on;
        if (n_opp_borne > n_player_borne) {
            int n_opp_offside = board[0];
            for (int i = 1; i <= 13; ++i) {
                if (board[i] < 0) { n_opp_offside = 1; break; }
            }
            if (n_opp_offside == 0) return GamePlan::ATTACKING;
        }
        return GamePlan::RACING;
    }

    if (player_pips < opponent_pips) {
        int n_home = 0, n_out = 0;
        for (int i = 1; i <= 6; ++i)  if (board[i] > 0) n_home += board[i];
        for (int i = 7; i <= 12; ++i) if (board[i] > 0) n_out  += board[i];
        const int n_zone = n_home + n_out;
        const int n_rest = p_on - n_zone;
        if (n_rest == 0 && n_out < 4) return GamePlan::RACING;
        if (n_zone >= 8) {
            if (popcnt32(o_made & 0x3Fu) >= 2) return GamePlan::RACING;
            if (board[0] > 0) return GamePlan::ATTACKING;
            int opp_blot_pnt = -1;
            for (int i = 1; i <= 6; ++i) {
                if (board[i] == -1) { opp_blot_pnt = i; break; }
            }
            if (opp_blot_pnt >= 0) {
                for (int i = opp_blot_pnt + 1; i <= 6; ++i) {
                    if (board[i] > 0) return GamePlan::ATTACKING;
                }
                return GamePlan::RACING;
            }
            int n_player_back = board[25];
            for (int i = 19; i <= 24; ++i) {
                if (board[i] > 0) n_player_back += board[i];
            }
            if (n_player_back < 2) {
                int opp_max = board[0] > 0 ? 0 : -1;
                for (int i = 1; i <= 5; ++i) {
                    if (board[i] < 0) opp_max = i;
                }
                if (opp_max != -1) {
                    const uint32_t m = (p_made >> opp_max) & ((1u << (11 - opp_max)) - 1u);
                    if ((m & (m >> 1) & (m >> 2)) != 0) return GamePlan::PRIMING;
                }
                return GamePlan::RACING;
            }
            return GamePlan::ATTACKING;
        }
        return GamePlan::RACING;
    }

    const int n_player_borne = 15 - p_on;
    const int n_opp_borne = 15 - o_on;
    if (n_player_borne > n_opp_borne) {
        int n_player_offside = board[25];
        for (int i = 13; i <= 24 && n_player_offside == 0; ++i) {
            if (board[i] > 0) n_player_offside = 1;
        }
        if (n_player_offside == 0) return GamePlan::RACING;
    }

    const int n_home_anchors = popcnt32(p_made & 0x3Fu);
    const bool has_deep_point = (p_made & 0x7u) != 0;
    const bool has_gap = (board[4] <= 0 || board[5] <= 0 || board[6] <= 0);
    if (n_home_anchors < 4 && has_deep_point && has_gap) {
        const double pip_diff_ratio = (player_pips + opponent_pips > 0)
            ? 2.0 * (player_pips - opponent_pips) / (player_pips + opponent_pips) : 0.0;
        if (pip_diff_ratio <= 0.1) return GamePlan::ATTACKING;
        int n_player_back = board[25];
        for (int i = 19; i <= 24; ++i) if (board[i] > 0) n_player_back += board[i];
        return (n_player_back < 2) ? GamePlan::RACING : GamePlan::ANCHORING;
    }

    if ((o_made & 0x38u) != 0) {
        int n_player_back = board[25];
        for (int i = 19; i <= 24; ++i) if (board[i] > 0) n_player_back += board[i];
        if (n_player_back >= 2) return GamePlan::ANCHORING;
        int n_opp_blots = board[0] > 0 ? 1 : 0;
        for (int i = 1; i <= 12 && n_opp_blots == 0; ++i) if (board[i] == -1) n_opp_blots = 1;
        const double pip_diff_ratio = (player_pips + opponent_pips > 0)
            ? 2.0 * (player_pips - opponent_pips) / (player_pips + opponent_pips) : 0.0;
        return (n_opp_blots > 0 && pip_diff_ratio <= 0.1) ? GamePlan::ATTACKING : GamePlan::RACING;
    }

    int n_primers = 0, n_primers_bar = 0;
    for (int i = 4; i <= 12; ++i) {
        if (board[i] >= 1) {
            ++n_primers;
            if (i >= 5 && i <= 8) ++n_primers_bar;
        }
    }
    if (n_primers >= 4 || n_primers_bar >= 3) return GamePlan::PRIMING;

    int n_opp_blots = board[0] > 0 ? 1 : 0;
    for (int i = 1; i <= 12 && n_opp_blots == 0; ++i) if (board[i] == -1) n_opp_blots = 1;
    const double pip_diff_ratio = (player_pips + opponent_pips > 0)
        ? 2.0 * (player_pips - opponent_pips) / (player_pips + opponent_pips) : 0.0;
    if (n_opp_blots > 0 && pip_diff_ratio <= 0.1) return GamePlan::ATTACKING;

    int n_player_back = board[25];
    for (int i = 19; i <= 24; ++i) if (board[i] > 0) n_player_back += board[i];
    return (n_player_back >= 2) ? GamePlan::ANCHORING : GamePlan::PRIMING;
}

inline int classify_contact_regime20_from_masks(
    const Board& b, int p_on, int o_on, int p_pips, int o_pips,
    uint32_t p_made, uint32_t o_made)
{
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && snake_category(b))
        return 18;
    if (((15 - o_on) >= CONTAINMENT_E_OFF_MIN || (15 - p_on) >= CONTAINMENT_E_OFF_MIN) &&
        containment_category(b))
        return 17;

    const int p_opp_anc = popcnt32(p_made >> 18);
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && p_pips > o_pips) || (o_opp_anc >= 2 && o_pips > p_pips)) {
        if (massive_category(b)) return 19;
        const auto cat = backgame_category(b);
        if (cat != BackgameCategory::NONE) return 13 + static_cast<int>(cat);
        if (backgame_phase(b) == BackgamePhase::EARLY_CONTAINMENT) return 16;
    }

    const auto pgp = classify_contact_game_plan_fast(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
    const auto ogp = classify_contact_game_plan_fast(
        flip(b), o_on, p_on, o_pips, p_pips, reverse24(o_made), reverse24(p_made));
    const int p16 = std::clamp(game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

inline int classify_contact_regime20(const Board& b) {
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    return classify_contact_regime20_from_masks(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
}

// Smooth Top-2 boundary interpolation across continuous pip-lead / pip-ratio
// phase boundaries in classify_contact_regime20 (for Experiment 1 MarginBlend20H).
inline void classify_contact_regime20_margin_blend(
    const Board& b, int& h1_out, int& h2_out, float& alpha_out)
{
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    h1_out = classify_contact_regime20_from_masks(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
    h2_out = h1_out;
    alpha_out = 0.0f;
    // Specialist structural categories (13..19) stay crisp; blend standard game-plan pip boundaries (0..12)
    if (h1_out >= 13) return;
    constexpr int kPipMargin = 8;
    const int diff = p_pips - o_pips;
    if (std::abs(diff) < kPipMargin) {
        const int pert_p = (diff < 0) ? (o_pips + 1) : (o_pips - 1);
        const int h_alt = classify_contact_regime20_from_masks(b, p_on, o_on, pert_p, o_pips, p_made, o_made);
        if (h_alt != h1_out && h_alt < 13) {
            h2_out = h_alt;
            alpha_out = 0.5f * (1.0f - static_cast<float>(std::abs(diff)) / static_cast<float>(kPipMargin));
            return;
        }
    }
    const float sum_p = static_cast<float>((std::max)(1, p_pips + o_pips));
    const float ratio = 2.0f * static_cast<float>(diff) / sum_p;
    if (std::abs(ratio - 0.10f) < 0.06f) {
        const int target_diff = static_cast<int>((ratio <= 0.10f ? 0.13f : 0.07f) * 0.5f * sum_p);
        const int pert_p = o_pips + target_diff;
        const int h_alt = classify_contact_regime20_from_masks(b, p_on, o_on, pert_p, o_pips, p_made, o_made);
        if (h_alt != h1_out && h_alt < 13) {
            h2_out = h_alt;
            alpha_out = 0.5f * (1.0f - std::abs(ratio - 0.10f) / 0.06f);
        }
    }
}

// Maps 2-anchor backgame depth bitmask (bit d in 1..6) to the 10 dedicated anchor-pair heads:
//   Deep   : 13 (2-1), 20 (3-1), 21 (3-2)
//   Middle : 14 (4-1), 22 (4-2), 23 (5-1 / 6-1), 24 (5-2 / 6-2)
//   Double : 15 (4-3 / 6-3), 25 (5-3), 26 (5-4 / 6-4 / 6-5)
inline int head27_from_anchor_depth_mask(int mask) {
    int d1 = 0, d2 = 0, n = 0;
    for (int d = 1; d <= 6; ++d) {
        if (mask & (1 << d)) {
            ++n;
            if (d1 == 0) d1 = d;
            else if (d2 == 0) d2 = d;
        }
    }
    if (n < 2) return -1;
    if (d1 == 1 && d2 == 2) return 13; // 21
    if (d1 == 1 && d2 == 3) return 20; // 31
    if (d1 == 2 && d2 == 3) return 21; // 32
    if (d1 == 1 && d2 == 4) return 14; // 41
    if (d1 == 2 && d2 == 4) return 22; // 42
    if (d1 == 1 && (d2 == 5 || d2 == 6)) return 23; // 51
    if (d1 == 2 && (d2 == 5 || d2 == 6)) return 24; // 52
    if (d1 == 3 && (d2 == 4 || d2 == 6)) return 15; // 43
    if (d1 == 3 && d2 == 5) return 25; // 53
    return 26; // 54
}

inline int classify_contact_regime27_from_masks(
    const Board& b, int p_on, int o_on, int p_pips, int o_pips,
    uint32_t p_made, uint32_t o_made)
{
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && snake_category(b))
        return 18;
    if (((15 - o_on) >= CONTAINMENT_E_OFF_MIN || (15 - p_on) >= CONTAINMENT_E_OFF_MIN) &&
        containment_category(b))
        return 17;

    const int p_opp_anc = popcnt32(p_made >> 18);
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);
    const bool maybe_bg = (p_opp_anc >= 2 && p_pips > o_pips) || (o_opp_anc >= 2 && o_pips > p_pips);
    if (maybe_bg && massive_category(b)) return 19;

    const auto pgp = classify_contact_game_plan_fast(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
    const auto ogp = classify_contact_game_plan_fast(
        flip(b), o_on, p_on, o_pips, p_pips, reverse24(o_made), reverse24(p_made));

    if (maybe_bg) {
        if (pgp == GamePlan::ANCHORING && ogp == GamePlan::RACING && p_pips > o_pips) {
            int mask = 0;
            for (int pt = 19; pt <= 24; ++pt) if (b[pt] >= 2) mask |= (1 << (25 - pt));
            const int h27 = head27_from_anchor_depth_mask(mask);
            if (h27 >= 0) return h27;
        } else if (pgp == GamePlan::RACING && ogp == GamePlan::ANCHORING && o_pips > p_pips) {
            int mask = 0;
            for (int pt = 1; pt <= 6; ++pt) if (b[pt] <= -2) mask |= (1 << pt);
            const int h27 = head27_from_anchor_depth_mask(mask);
            if (h27 >= 0) return h27;
        }
        if (backgame_phase(b) == BackgamePhase::EARLY_CONTAINMENT) return 16;
    }

    const int p16 = std::clamp(game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

inline int classify_contact_regime27(const Board& b) {
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    return classify_contact_regime27_from_masks(b, p_on, o_on, p_pips, o_pips, p_made, o_made);
}

#if defined(BGBOT_HNFL_AVX2)
inline int extract_nonzero_indices_avx2(const float* __restrict x, int n, uint16_t* __restrict out_idx) {
    const __m256 zero = _mm256_setzero_ps();
    int nnz = 0;
    int i = 0;
    for (; i + 7 < n; i += 8) {
        uint32_t m = static_cast<uint32_t>(
            _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), zero, _CMP_NEQ_OQ)));
        while (m) {
            const int bit = ctz32(m);
            m &= m - 1;
            out_idx[nnz++] = static_cast<uint16_t>(i + bit);
        }
    }
    for (; i < n; ++i) {
        if (x[i] != 0.0f) out_idx[nnz++] = static_cast<uint16_t>(i);
    }
    return nnz;
}
#endif

} // namespace hnfl_detail

class HybridNNUENet {
public:
    static constexpr uint32_t HNFL_MAGIC = 0x484E464Cu; // "HNFL" (FP32)
    static constexpr uint32_t HNQ1_MAGIC = 0x484E5131u; // "HNQ1" (QAT int16 stem + uint8*int8 heads)
    static constexpr uint32_t HNF2_MAGIC = 0x484E4632u; // "HNF2" (Dual-Stem: Standard Contact + Backgame Specialist)

    struct ResBlock {
        std::vector<float> w_gate_T; // [B, 2*B] column-major
        std::vector<float> b_gate;   // [2*B]
        std::vector<float> w_proj_T; // [B, B] column-major
        std::vector<float> b_proj;   // [B]
    };

    struct Head {
        std::vector<float> w_skip_T8;  // [S, 8] padded column-major
        std::array<float, 8> b_out8{}; // [8] padded
        std::vector<float> w_down_T;   // [S, B] column-major
        std::vector<float> b_down;     // [B]
        std::vector<ResBlock> blocks;
        std::vector<float> w_out_T8;   // [B, 8] padded column-major
    };

    struct QuantLinear {
        int in_dim = 0;
        int out_dim = 0;
        std::vector<int8_t> w_packed; // [(in_dim/4) * out_dim * 4]
        std::vector<float> scale;     // [out_dim]
        std::vector<float> bias;      // [out_dim]
    };

    struct QuantResBlock {
        QuantLinear q_gate; // [B -> 2*B]
        QuantLinear q_proj; // [B -> B]
    };

    struct QuantHead {
        QuantLinear q_skip; // [S -> 8] (folds b_out8 into bias)
        QuantLinear q_down; // [S -> B]
        std::vector<QuantResBlock> blocks;
        QuantLinear q_out;  // [B -> 8] (bias = 0)
    };

    static void read_quant_linear(std::istream& f, QuantLinear& ql, int in_d, int out_d) {
        ql.in_dim = in_d;
        ql.out_dim = out_d;
        ql.w_packed.resize((in_d / 4) * out_d * 4);
        ql.scale.resize(out_d);
        ql.bias.resize(out_d);
        f.read(reinterpret_cast<char*>(ql.w_packed.data()), ql.w_packed.size() * sizeof(int8_t));
        f.read(reinterpret_cast<char*>(ql.scale.data()), ql.scale.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(ql.bias.data()), ql.bias.size() * sizeof(float));
    }

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open HybridNNUE file: " + path);
        load_stream(f, path);
    }

    void load_stream(std::istream& f, const std::string& path) {
        uint32_t magic = 0;
        int32_t ni = 0, sp = 0, bt = 0, nb = 0, nh = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&ni), 4);
        f.read(reinterpret_cast<char*>(&sp), 4);
        f.read(reinterpret_cast<char*>(&bt), 4);
        f.read(reinterpret_cast<char*>(&nb), 4);
        f.read(reinterpret_cast<char*>(&nh), 4);
        if (magic != HNFL_MAGIC && magic != HNQ1_MAGIC)
            throw std::runtime_error("Invalid HNFL/HNQ1 magic in " + path);
        if (nh < 1 || nh > 32 ||
            (ni != 0 && ni != 6 && ni != 32 && ni != 44 &&
             ni != EXT56_GLOBALS && ni != BG80_GLOBALS &&
             ni != EXT88_GLOBALS && ni != BG112_GLOBALS))
            throw std::runtime_error("Unsupported HNFL header (nh/ni) in " + path);
        if (sp <= 0 || sp > 512 || (sp % 8) != 0 || bt < 0 || bt > 256 || (bt % 8) != 0)
            throw std::runtime_error("Invalid stem/bottleneck dims in " + path);

        is_quantized_ = (magic == HNQ1_MAGIC);
        if (is_quantized_ && ((sp % 16) != 0))
            throw std::runtime_error("HNQ1 requires stem_pairs divisible by 16 in " + path);

        n_globals_ = ni;
        stem_pairs_ = sp;
        stem_width_ = 2 * sp;
        bottleneck_ = bt;
        n_blocks_ = nb;
        n_heads_ = nh;

        if (is_quantized_) {
            e_table_.clear(); w0_T_.clear(); b0_.clear(); heads_.clear();
            e_table_q_.resize(808 * stem_width_);
            f.read(reinterpret_cast<char*>(e_table_q_.data()), e_table_q_.size() * sizeof(int16_t));
            w0_T_q_.resize(ni * stem_width_);
            if (ni > 0) {
                f.read(reinterpret_cast<char*>(w0_T_q_.data()), w0_T_q_.size() * sizeof(int16_t));
            }
            b0_q_.resize(stem_width_);
            f.read(reinterpret_cast<char*>(b0_q_.data()), b0_q_.size() * sizeof(int16_t));

            qheads_.clear();
            qheads_.resize(nh);
            for (int h = 0; h < nh; ++h) {
                auto& qh = qheads_[h];
                read_quant_linear(f, qh.q_skip, sp, 8);
                if (bt > 0) {
                    read_quant_linear(f, qh.q_down, sp, bt);
                    qh.blocks.resize(nb);
                    for (int b = 0; b < nb; ++b) {
                        read_quant_linear(f, qh.blocks[b].q_gate, bt, 2 * bt);
                        read_quant_linear(f, qh.blocks[b].q_proj, bt, bt);
                    }
                    read_quant_linear(f, qh.q_out, bt, 8);
                }
            }
            if (!f) throw std::runtime_error("Truncated HNQ1 file: " + path);
            return;
        }

        e_table_q_.clear(); w0_T_q_.clear(); b0_q_.clear(); qheads_.clear();
        e_table_.resize(808 * stem_width_);
        f.read(reinterpret_cast<char*>(e_table_.data()), e_table_.size() * sizeof(float));

        w0_T_.resize(ni * stem_width_);
        if (ni > 0) {
            f.read(reinterpret_cast<char*>(w0_T_.data()), w0_T_.size() * sizeof(float));
        }
        b0_.resize(stem_width_);
        f.read(reinterpret_cast<char*>(b0_.data()), b0_.size() * sizeof(float));

        heads_.clear();
        heads_.resize(nh);
        std::vector<float> w_skip_rm(6 * sp);
        std::vector<float> b_out_6(6);
        std::vector<float> w_out_rm(bt > 0 ? 6 * bt : 0);

        for (int h = 0; h < nh; ++h) {
            auto& hd = heads_[h];
            f.read(reinterpret_cast<char*>(w_skip_rm.data()), w_skip_rm.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(b_out_6.data()), b_out_6.size() * sizeof(float));
            hd.w_skip_T8.assign(sp * 8, 0.0f);
            for (int s = 0; s < sp; ++s)
                for (int o = 0; o < 6; ++o)
                    hd.w_skip_T8[s * 8 + o] = w_skip_rm[o * sp + s];
            hd.b_out8.fill(0.0f);
            for (int o = 0; o < 6; ++o) hd.b_out8[o] = b_out_6[o];

            if (bt > 0) {
                hd.w_down_T.resize(sp * bt);
                hd.b_down.resize(bt);
                f.read(reinterpret_cast<char*>(hd.w_down_T.data()), hd.w_down_T.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(hd.b_down.data()), hd.b_down.size() * sizeof(float));

                hd.blocks.resize(nb);
                for (int b = 0; b < nb; ++b) {
                    auto& blk = hd.blocks[b];
                    blk.w_gate_T.resize(bt * 2 * bt);
                    blk.b_gate.resize(2 * bt);
                    blk.w_proj_T.resize(bt * bt);
                    blk.b_proj.resize(bt);
                    f.read(reinterpret_cast<char*>(blk.w_gate_T.data()), blk.w_gate_T.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(blk.b_gate.data()), blk.b_gate.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(blk.w_proj_T.data()), blk.w_proj_T.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(blk.b_proj.data()), blk.b_proj.size() * sizeof(float));
                }
                f.read(reinterpret_cast<char*>(w_out_rm.data()), w_out_rm.size() * sizeof(float));
                hd.w_out_T8.assign(bt * 8, 0.0f);
                for (int k = 0; k < bt; ++k)
                    for (int o = 0; o < 6; ++o)
                        hd.w_out_T8[k * 8 + o] = w_out_rm[o * bt + k];
            }
        }
        if (!f) throw std::runtime_error("Truncated HybridNNUE file: " + path);
    }

    int stem_pairs() const { return stem_pairs_; }
    int stem_width() const { return stem_width_; }
    int bottleneck() const { return bottleneck_; }
    int n_globals() const { return n_globals_; }
    int n_heads() const { return n_heads_; }
    bool is_quantized() const { return is_quantized_; }
    void set_classify_regime27(bool v) noexcept { classify_regime27_ = v; }

    static inline int16_t quantize_global_q13(float g) {
        const float c = (g < -3.9f) ? -3.9f : ((g > 3.9f) ? 3.9f : g);
        return static_cast<int16_t>(std::nearbyint(c * 8192.0f));
    }

    static inline int16_t mulhrs_q15_scalar(int16_t a, int16_t b) {
        return static_cast<int16_t>(((static_cast<int32_t>(a) * static_cast<int32_t>(b)) + 16384) >> 15);
    }

    // Requires saved_stem[>= 1024 floats] and saved_inputs[>= 160 floats]
    inline void save_stem_base(const Board& base, float* __restrict saved_stem,
                               float* __restrict saved_inputs,
                               bool save_tactics = false) const
    {
        const int sw = stem_width_;

        int p_on = base[25], o_on = base[0];
        if (n_globals_ == BG112_GLOBALS) {
            const auto meta = compute_contact_aux_bg112(base, saved_inputs, save_tactics);
            p_on = meta.p_on;
            o_on = meta.o_on;
            saved_inputs[n_globals_ + 2] = static_cast<float>(meta.front_in_opp_view);
        } else if (n_globals_ == EXT88_GLOBALS) {
            const auto meta = compute_contact_aux_88(base, saved_inputs, save_tactics);
            p_on = meta.p_on;
            o_on = meta.o_on;
            saved_inputs[n_globals_ + 2] = static_cast<float>(meta.front_in_opp_view);
        } else if (n_globals_ == BG80_GLOBALS) {
            const auto meta = compute_contact_aux_bg80(base, saved_inputs, save_tactics);
            p_on = meta.p_on;
            o_on = meta.o_on;
            saved_inputs[n_globals_ + 2] = static_cast<float>(meta.front_in_opp_view);
        } else if (n_globals_ == EXT56_GLOBALS) {
            const auto meta = compute_contact_aux_56(base, saved_inputs, save_tactics);
            p_on = meta.p_on;
            o_on = meta.o_on;
            saved_inputs[n_globals_ + 2] = static_cast<float>(meta.front_in_opp_view);
        } else if (n_globals_ == hnfl_detail::RACE6_GLOBALS) {
            hnfl_detail::compute_race6_globals(base, p_on, o_on, saved_inputs);
        } else if (n_globals_ == hnfl_detail::CONTACT32_GLOBALS || n_globals_ == hnfl_detail::CONTACT44_GLOBALS) {
            hnfl_detail::compute_contact_globals(base, n_globals_, p_on, o_on, saved_inputs);
        } else {
            for (int p = 1; p <= 24; ++p) {
                const int v = base[p];
                if (v > 0) p_on += v;
                else if (v < 0) o_on -= v;
            }
        }

        int emb_rows[28];
        int n_emb = 0;
        for (int i = 0; i < 24; ++i) {
            const int v = base[i + 1];
            if (v != 0) {
                emb_rows[n_emb++] = i * 31 + (std::clamp(v, -15, 15) + 15);
            }
        }
        const int p_bar = std::clamp(base[25], 0, 15);
        const int o_bar = std::clamp(base[0], 0, 15);
        const int p_off = std::clamp(15 - p_on, 0, 15);
        const int o_off = std::clamp(15 - o_on, 0, 15);
        if (p_bar != 0) emb_rows[n_emb++] = 744 + p_bar;
        if (o_bar != 0) emb_rows[n_emb++] = 760 + o_bar;
        if (p_off != 0) emb_rows[n_emb++] = 776 + p_off;
        if (o_off != 0) emb_rows[n_emb++] = 792 + o_off;
        saved_inputs[n_globals_]     = static_cast<float>(p_off);
        saved_inputs[n_globals_ + 1] = static_cast<float>(o_off);

        if (is_quantized_) {
            int16_t* __restrict dst_q = reinterpret_cast<int16_t*>(saved_stem);
            int16_t* __restrict g_q_save = reinterpret_cast<int16_t*>(saved_inputs + 96);
            int nz_idx_q[96];
            int16_t nz_gq[96];
            int n_nz_q = 0;
            for (int i = 0; i < n_globals_; ++i) {
                const int16_t gq = quantize_global_q13(saved_inputs[i]);
                g_q_save[i] = gq;
                if (gq != 0) {
                    nz_idx_q[n_nz_q] = i;
                    nz_gq[n_nz_q++] = gq;
                }
            }
            const int16_t* __restrict b0q = b0_q_.data();
            const int16_t* __restrict etq = e_table_q_.data();
            const int16_t* __restrict wtq = w0_T_q_.data();
#if defined(BGBOT_HNFL_AVX2)
            int j = 0;
            for (; j + 127 < sw; j += 128) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 16));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 32));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 48));
                __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 64));
                __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 80));
                __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 96));
                __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j + 112));
                for (int r = 0; r < n_emb; ++r) {
                    const int16_t* e = etq + emb_rows[r] * sw + j;
                    a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e)));
                    a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 16)));
                    a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 32)));
                    a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 48)));
                    a4 = _mm256_add_epi16(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 64)));
                    a5 = _mm256_add_epi16(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 80)));
                    a6 = _mm256_add_epi16(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 96)));
                    a7 = _mm256_add_epi16(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + 112)));
                }
                for (int c = 0; c < n_nz_q; ++c) {
                    const __m256i vg = _mm256_set1_epi16(nz_gq[c]);
                    const int16_t* w = wtq + nz_idx_q[c] * sw + j;
                    a0 = _mm256_add_epi16(a0, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w))));
                    a1 = _mm256_add_epi16(a1, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16))));
                    a2 = _mm256_add_epi16(a2, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32))));
                    a3 = _mm256_add_epi16(a3, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48))));
                    a4 = _mm256_add_epi16(a4, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64))));
                    a5 = _mm256_add_epi16(a5, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80))));
                    a6 = _mm256_add_epi16(a6, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96))));
                    a7 = _mm256_add_epi16(a7, _mm256_mulhrs_epi16(vg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112))));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j),       a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 16),  a1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 32),  a2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 48),  a3);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 64),  a4);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 80),  a5);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 96),  a6);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j + 112), a7);
            }
            for (; j < sw; j += 16) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0q + j));
                for (int r = 0; r < n_emb; ++r) {
                    a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(etq + emb_rows[r] * sw + j)));
                }
                for (int c = 0; c < n_nz_q; ++c) {
                    a0 = _mm256_add_epi16(a0, _mm256_mulhrs_epi16(_mm256_set1_epi16(nz_gq[c]),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wtq + nz_idx_q[c] * sw + j))));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_q + j), a0);
            }
#else
            std::memcpy(dst_q, b0q, sw * sizeof(int16_t));
            for (int r = 0; r < n_emb; ++r) {
                const int16_t* e = etq + emb_rows[r] * sw;
                for (int j = 0; j < sw; ++j)
                    dst_q[j] = static_cast<int16_t>(static_cast<uint16_t>(dst_q[j]) + static_cast<uint16_t>(e[j]));
            }
            for (int c = 0; c < n_nz_q; ++c) {
                const int16_t* w = wtq + nz_idx_q[c] * sw;
                const int16_t gq = nz_gq[c];
                for (int j = 0; j < sw; ++j)
                    dst_q[j] = static_cast<int16_t>(static_cast<uint16_t>(dst_q[j]) + static_cast<uint16_t>(mulhrs_q15_scalar(gq, w[j])));
            }
#endif
            return;
        }

        int nz_idx[128];
        float nz_val[128];
        int n_nz = 0;
        for (int i = 0; i < n_globals_; ++i) {
            if (saved_inputs[i] != 0.0f) {
                nz_idx[n_nz] = i;
                nz_val[n_nz++] = saved_inputs[i];
            }
        }

        const float* __restrict b0p = b0_.data();
        const float* __restrict et = e_table_.data();
        const float* __restrict wt = w0_T_.data();
#if defined(BGBOT_HNFL_AVX2)
        int j = 0;
        for (; j + 63 < sw; j += 64) {
            __m256 a0 = _mm256_loadu_ps(b0p + j);
            __m256 a1 = _mm256_loadu_ps(b0p + j + 8);
            __m256 a2 = _mm256_loadu_ps(b0p + j + 16);
            __m256 a3 = _mm256_loadu_ps(b0p + j + 24);
            __m256 a4 = _mm256_loadu_ps(b0p + j + 32);
            __m256 a5 = _mm256_loadu_ps(b0p + j + 40);
            __m256 a6 = _mm256_loadu_ps(b0p + j + 48);
            __m256 a7 = _mm256_loadu_ps(b0p + j + 56);
            for (int r = 0; r < n_emb; ++r) {
                const float* e = et + emb_rows[r] * sw + j;
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(e));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(e + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(e + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(e + 24));
                a4 = _mm256_add_ps(a4, _mm256_loadu_ps(e + 32));
                a5 = _mm256_add_ps(a5, _mm256_loadu_ps(e + 40));
                a6 = _mm256_add_ps(a6, _mm256_loadu_ps(e + 48));
                a7 = _mm256_add_ps(a7, _mm256_loadu_ps(e + 56));
            }
            for (int c = 0; c < n_nz; ++c) {
                const __m256 v = _mm256_broadcast_ss(nz_val + c);
                const float* w = wt + nz_idx[c] * sw + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 56), a7);
            }
            _mm256_storeu_ps(saved_stem + j,      a0);
            _mm256_storeu_ps(saved_stem + j + 8,  a1);
            _mm256_storeu_ps(saved_stem + j + 16, a2);
            _mm256_storeu_ps(saved_stem + j + 24, a3);
            _mm256_storeu_ps(saved_stem + j + 32, a4);
            _mm256_storeu_ps(saved_stem + j + 40, a5);
            _mm256_storeu_ps(saved_stem + j + 48, a6);
            _mm256_storeu_ps(saved_stem + j + 56, a7);
        }
        for (; j + 31 < sw; j += 32) {
            __m256 a0 = _mm256_loadu_ps(b0p + j);
            __m256 a1 = _mm256_loadu_ps(b0p + j + 8);
            __m256 a2 = _mm256_loadu_ps(b0p + j + 16);
            __m256 a3 = _mm256_loadu_ps(b0p + j + 24);
            for (int r = 0; r < n_emb; ++r) {
                const float* e = et + emb_rows[r] * sw + j;
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(e));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(e + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(e + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(e + 24));
            }
            for (int c = 0; c < n_nz; ++c) {
                const __m256 v = _mm256_broadcast_ss(nz_val + c);
                const float* w = wt + nz_idx[c] * sw + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
            }
            _mm256_storeu_ps(saved_stem + j,      a0);
            _mm256_storeu_ps(saved_stem + j + 8,  a1);
            _mm256_storeu_ps(saved_stem + j + 16, a2);
            _mm256_storeu_ps(saved_stem + j + 24, a3);
        }
        for (; j < sw; j += 8) {
            __m256 a0 = _mm256_loadu_ps(b0p + j);
            for (int r = 0; r < n_emb; ++r) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(et + emb_rows[r] * sw + j));
            }
            for (int c = 0; c < n_nz; ++c) {
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(nz_val + c), _mm256_loadu_ps(wt + nz_idx[c] * sw + j), a0);
            }
            _mm256_storeu_ps(saved_stem + j, a0);
        }
#elif defined(BGBOT_HNFL_NEON)
        int j = 0;
        for (; j + 15 < sw; j += 16) {
            float32x4_t a0 = vld1q_f32(b0p + j);
            float32x4_t a1 = vld1q_f32(b0p + j + 4);
            float32x4_t a2 = vld1q_f32(b0p + j + 8);
            float32x4_t a3 = vld1q_f32(b0p + j + 12);
            for (int r = 0; r < n_emb; ++r) {
                const float* e = et + emb_rows[r] * sw + j;
                a0 = vaddq_f32(a0, vld1q_f32(e));
                a1 = vaddq_f32(a1, vld1q_f32(e + 4));
                a2 = vaddq_f32(a2, vld1q_f32(e + 8));
                a3 = vaddq_f32(a3, vld1q_f32(e + 12));
            }
            for (int c = 0; c < n_nz; ++c) {
                const float32x4_t v = vdupq_n_f32(nz_val[c]);
                const float* w = wt + nz_idx[c] * sw + j;
                a0 = vfmaq_f32(a0, v, vld1q_f32(w));
                a1 = vfmaq_f32(a1, v, vld1q_f32(w + 4));
                a2 = vfmaq_f32(a2, v, vld1q_f32(w + 8));
                a3 = vfmaq_f32(a3, v, vld1q_f32(w + 12));
            }
            vst1q_f32(saved_stem + j,      a0);
            vst1q_f32(saved_stem + j + 4,  a1);
            vst1q_f32(saved_stem + j + 8,  a2);
            vst1q_f32(saved_stem + j + 12, a3);
        }
        for (; j < sw; j += 4) {
            float32x4_t a0 = vld1q_f32(b0p + j);
            for (int r = 0; r < n_emb; ++r) {
                a0 = vaddq_f32(a0, vld1q_f32(et + emb_rows[r] * sw + j));
            }
            for (int c = 0; c < n_nz; ++c) {
                a0 = vfmaq_f32(a0, vdupq_n_f32(nz_val[c]), vld1q_f32(wt + nz_idx[c] * sw + j));
            }
            vst1q_f32(saved_stem + j, a0);
        }
#else
        std::memcpy(saved_stem, b0p, sw * sizeof(float));
        for (int r = 0; r < n_emb; ++r) {
            const float* e = et + emb_rows[r] * sw;
            for (int j = 0; j < sw; ++j) saved_stem[j] += e[j];
        }
        for (int c = 0; c < n_nz; ++c) {
            const float* w = wt + nz_idx[c] * sw;
            const float v = nz_val[c];
            for (int j = 0; j < sw; ++j) saved_stem[j] += v * w[j];
        }
#endif
    }

    struct CachedH0Entry {
        const HybridNNUENet* net = nullptr;
        Board board{};
        alignas(32) float g44[64]{};
        alignas(32) float h0[256]{};
    };

    struct CachedH0Table {
        static constexpr uint32_t SETS = 64; // 64 sets x 2 ways = 128 post-move slots (~122 KB TLS)
        std::array<std::array<CachedH0Entry, 2>, SETS> sets{};
        std::array<uint8_t, SETS> victim{};
    };

    static inline uint32_t hash_board_h0(const Board& b) {
        uint32_t h = 2166136261u;
        for (int i = 0; i < 26; ++i) {
            h = (h ^ static_cast<uint32_t>(b[i] + 32)) * 16777619u;
        }
        return (h ^ (h >> 16)) & (CachedH0Table::SETS - 1);
    }

    static inline CachedH0Table& tls_h0_table() {
        static thread_local CachedH0Table tbl;
        return tbl;
    }

    inline const CachedH0Entry* record_h0_cache(const Board& b,
                                                const float* __restrict g44_in,
                                                const float* __restrict h0_in) const
    {
        const int g_copy = (std::min)(n_globals_, 56);
        if (g_copy <= 0 || stem_pairs_ > 256) return nullptr;
        auto& tbl = tls_h0_table();
        const uint32_t s = hash_board_h0(b);
        auto& ways = tbl.sets[s];
        int w = 0;
        if (ways[0].net == this && ways[0].board == b) {
            w = 0;
        } else if (ways[1].net == this && ways[1].board == b) {
            w = 1;
        } else {
            w = tbl.victim[s] & 1;
            tbl.victim[s] = static_cast<uint8_t>(w ^ 1);
            ways[w].net = this;
            ways[w].board = b;
        }
        std::memcpy(ways[w].g44, g44_in, static_cast<size_t>(g_copy) * sizeof(float));
        std::memcpy(ways[w].h0, h0_in, stem_pairs_ * sizeof(float));
        return &ways[w];
    }

    inline const CachedH0Entry* lookup_h0_cache(const Board& b) const {
        if (n_globals_ <= 0 || stem_pairs_ > 256) return nullptr;
        const auto& tbl = tls_h0_table();
        const uint32_t s = hash_board_h0(b);
        const auto& ways = tbl.sets[s];
        if (ways[0].net == this && ways[0].board == b) return &ways[0];
        if (ways[1].net == this && ways[1].board == b) return &ways[1];
        return nullptr;
    }

    // Extract canonical gated stem h0[S] and g44[44] for Stage 12 distilled cube-vig
    inline void stem_to_h0(const float* __restrict stem, float* __restrict h0_out) const {
        const int S = stem_pairs_;
#if defined(BGBOT_HNFL_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < S; j += 8) {
            __m256 u = _mm256_max_ps(_mm256_loadu_ps(stem + j), zero);
            __m256 v = _mm256_loadu_ps(stem + S + j);
            _mm256_storeu_ps(h0_out + j, _mm256_mul_ps(u, v));
        }
#elif defined(BGBOT_HNFL_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int j = 0; j < S; j += 4) {
            float32x4_t u = vmaxq_f32(vld1q_f32(stem + j), zero);
            float32x4_t v = vld1q_f32(stem + S + j);
            vst1q_f32(h0_out + j, vmulq_f32(u, v));
        }
#else
        for (int j = 0; j < S; ++j) h0_out[j] = (std::max)(0.0f, stem[j]) * stem[S + j];
#endif
    }

    inline void compute_h0_and_g44(const Board& b, float* __restrict h0_out,
                                   float* __restrict g44_out) const
    {
        alignas(32) float stem[1024];
        alignas(32) float inp[160];
        save_stem_base(b, stem, inp);
        const int g_copy = (std::min)(n_globals_, 56);
        if (g_copy > 0) std::memcpy(g44_out, inp, static_cast<size_t>(g_copy) * sizeof(float));
        stem_to_h0(stem, h0_out);
    }

    inline void compute_h0_and_g44_delta(
        const Board& b, const Board& base,
        const float* __restrict saved_stem, const float* __restrict saved_inputs,
        float* __restrict h0_out, float* __restrict g44_out) const
    {
        const int sw = stem_width_;
        alignas(32) float stem[1024];
        std::memcpy(stem, saved_stem, sw * sizeof(float));

        const float* et = e_table_.data();
        const int po_o = static_cast<int>(saved_inputs[n_globals_]);
        const int oo_o = static_cast<int>(saved_inputs[n_globals_ + 1]);

        int p_on = 0, o_on = 0;
        alignas(32) float cur_glob[128];
        hnfl_detail::compute_contact_globals(b, n_globals_, p_on, o_on, cur_glob);
        std::memcpy(g44_out, cur_glob, hnfl_detail::CONTACT44_GLOBALS * sizeof(float));

#if defined(BGBOT_HNFL_AVX2)
        const __m256i bn0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 1));
        const __m256i bo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 1));
        const __m256i bn1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 9));
        const __m256i bo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 9));
        const __m256i bn2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 17));
        const __m256i bo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 17));
        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn0, bo0)))) ^ 0xFFu;
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn1, bo1)))) ^ 0xFFu;
        const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn2, bo2)))) ^ 0xFFu;
        uint32_t diff_mask = m0 | (m1 << 8) | (m2 << 16);
        while (diff_mask) {
            const int i = hnfl_detail::ctz32(diff_mask);
            diff_mask &= diff_mask - 1;
            const int idx_n = i * 31 + (std::clamp(b[i + 1], -15, 15) + 15);
            const int idx_o = i * 31 + (std::clamp(base[i + 1], -15, 15) + 15);
            add_diff_vec_simd(stem, et + idx_n * sw, et + idx_o * sw, sw);
        }
#else
        for (int i = 0; i < 24; ++i) {
            if (b[i + 1] != base[i + 1]) {
                const int idx_n = i * 31 + (std::clamp(b[i + 1], -15, 15) + 15);
                const int idx_o = i * 31 + (std::clamp(base[i + 1], -15, 15) + 15);
                add_diff_vec_simd(stem, et + idx_n * sw, et + idx_o * sw, sw);
            }
        }
#endif
        const int pb_n = std::clamp(b[25], 0, 15), pb_o = std::clamp(base[25], 0, 15);
        if (pb_n != pb_o) add_diff_vec_simd(stem, et + (744 + pb_n) * sw, et + (744 + pb_o) * sw, sw);
        const int ob_n = std::clamp(b[0], 0, 15), ob_o = std::clamp(base[0], 0, 15);
        if (ob_n != ob_o) add_diff_vec_simd(stem, et + (760 + ob_n) * sw, et + (760 + ob_o) * sw, sw);
        const int po_n = std::clamp(15 - p_on, 0, 15);
        if (po_n != po_o) add_diff_vec_simd(stem, et + (776 + po_n) * sw, et + (776 + po_o) * sw, sw);
        const int oo_n = std::clamp(15 - o_on, 0, 15);
        if (oo_n != oo_o) add_diff_vec_simd(stem, et + (792 + oo_n) * sw, et + (792 + oo_o) * sw, sw);

        int d_idx[128];
        float d_val[128];
        int n_del = 0;
        for (int k = 0; k < n_globals_; ++k) {
            const float d = cur_glob[k] - saved_inputs[k];
            if (d != 0.0f) { d_idx[n_del] = k; d_val[n_del++] = d; }
        }
        if (n_del > 0)
            accumulate_sparse_cols_simd(w0_T_.data(), sw, d_idx, d_val, n_del, stem);
        stem_to_h0(stem, h0_out);
    }

    inline std::array<float, NUM_OUTPUTS> forward_board(
        const Board& b, int head_idx = 0, bool cache_h0 = false) const
    {
        alignas(32) float stem[1024];
        alignas(32) float inp[160];
        save_stem_base(b, stem, inp, cache_h0);
        return eval_from_stem_raw(stem, head_idx, cache_h0 ? &b : nullptr, inp);
    }

    inline std::array<float, NUM_OUTPUTS> forward_save_base(
        const Board& b, float* __restrict saved_stem, float* __restrict saved_inputs,
        int head_idx = 0, bool cache_h0 = false) const
    {
        save_stem_base(b, saved_stem, saved_inputs, cache_h0);
        return eval_from_stem_raw(saved_stem, head_idx, cache_h0 ? &b : nullptr, saved_inputs);
    }

    inline std::array<float, NUM_OUTPUTS> forward_board_delta(
        const Board& b, const Board& base,
        const float* __restrict saved_stem, const float* __restrict saved_inputs,
        int head_idx = 0, bool cache_h0 = false,
        int* resolved_head_out = nullptr,
        std::array<float, NUM_OUTPUTS>* canonical_probs_out = nullptr,
        float* __restrict h0_out_only = nullptr) const
    {
        const int sw = stem_width_;
        alignas(32) float stem[1024];

        const int po_o = static_cast<int>(saved_inputs[n_globals_]);
        const int oo_o = static_cast<int>(saved_inputs[n_globals_ + 1]);

        int dp_on = b[25] - base[25];
        int do_on = b[0] - base[0];
        uint32_t diff_mask_full = 0;
        int add_rows[28];
        int sub_rows[28];
        int n_diff = 0;

#if defined(BGBOT_HNFL_AVX2)
        const __m256i bn0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 1));
        const __m256i bo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 1));
        const __m256i bn1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 9));
        const __m256i bo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 9));
        const __m256i bn2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 17));
        const __m256i bo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 17));

        const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn0, bo0)))) ^ 0xFFu;
        const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn1, bo1)))) ^ 0xFFu;
        const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn2, bo2)))) ^ 0xFFu;
        diff_mask_full = m0 | (m1 << 8) | (m2 << 16);
        uint32_t diff_mask = diff_mask_full;

        while (diff_mask) {
            const int i = hnfl_detail::ctz32(diff_mask);
            diff_mask &= diff_mask - 1;
            const int vn = b[i + 1];
            const int vo = base[i + 1];
            add_rows[n_diff] = i * 31 + (std::clamp(vn, -15, 15) + 15);
            sub_rows[n_diff++] = i * 31 + (std::clamp(vo, -15, 15) + 15);
            if (n_globals_ == 0) {
                dp_on += (vn > 0 ? vn : 0) - (vo > 0 ? vo : 0);
                do_on += (vn < 0 ? -vn : 0) - (vo < 0 ? -vo : 0);
            }
        }
#else
        for (int i = 0; i < 24; ++i) {
            const int vn = b[i + 1];
            const int vo = base[i + 1];
            if (vn != vo) {
                diff_mask_full |= (1u << i);
                add_rows[n_diff] = i * 31 + (std::clamp(vn, -15, 15) + 15);
                sub_rows[n_diff++] = i * 31 + (std::clamp(vo, -15, 15) + 15);
                if (n_globals_ == 0) {
                    dp_on += (vn > 0 ? vn : 0) - (vo > 0 ? vo : 0);
                    do_on += (vn < 0 ? -vn : 0) - (vo < 0 ? -vo : 0);
                }
            }
        }
#endif

        int p_on = 0, o_on = 0;
        int canonical_head = 0;
        alignas(32) float cur_glob[128];
        if (n_globals_ == BG112_GLOBALS || n_globals_ == EXT88_GLOBALS ||
            n_globals_ == BG80_GLOBALS || n_globals_ == EXT56_GLOBALS) {
            const int prev_front = static_cast<int>(saved_inputs[n_globals_ + 2]);
            const auto meta = (n_globals_ == BG112_GLOBALS)
                ? compute_contact_aux_bg112_delta(
                      b, base, diff_mask_full, saved_inputs, prev_front, cur_glob, cache_h0)
                : (n_globals_ == EXT88_GLOBALS)
                    ? compute_contact_aux_88_delta(
                          b, base, diff_mask_full, saved_inputs, prev_front, cur_glob, cache_h0)
                    : (n_globals_ == BG80_GLOBALS)
                        ? compute_contact_aux_bg80_delta(
                              b, base, diff_mask_full, saved_inputs, prev_front, cur_glob, cache_h0)
                        : compute_contact_aux_56_delta(
                              b, base, diff_mask_full, saved_inputs, prev_front, cur_glob, cache_h0);
            p_on = meta.p_on;
            o_on = meta.o_on;
            if (head_idx < 0 || resolved_head_out != nullptr || canonical_probs_out != nullptr) {
                if (n_heads_ <= 1) canonical_head = 0;
                else if (n_heads_ <= 6)
                    canonical_head = hnfl_detail::classify_contact_regime6_from_masks(
                        b, meta.p_on, meta.o_on, meta.p_pips, meta.o_pips, meta.p_made, meta.o_made_in_p_view);
                else if (classify_regime27_ || n_heads_ >= 27)
                    canonical_head = hnfl_detail::classify_contact_regime27_from_masks(
                        b, meta.p_on, meta.o_on, meta.p_pips, meta.o_pips, meta.p_made, meta.o_made_in_p_view);
                else
                    canonical_head = hnfl_detail::classify_contact_regime20_from_masks(
                        b, meta.p_on, meta.o_on, meta.p_pips, meta.o_pips, meta.p_made, meta.o_made_in_p_view);
            }
        } else if (n_globals_ == hnfl_detail::RACE6_GLOBALS) {
            hnfl_detail::compute_race6_globals(b, p_on, o_on, cur_glob);
            canonical_head = 0;
        } else if (n_globals_ == hnfl_detail::CONTACT32_GLOBALS || n_globals_ == hnfl_detail::CONTACT44_GLOBALS) {
            const bool need_canon = (head_idx < 0 || resolved_head_out != nullptr || canonical_probs_out != nullptr);
            const bool want_r6 = (need_canon && n_heads_ > 1 && n_heads_ <= 6);
            hnfl_detail::compute_contact_globals(
                b, n_globals_, p_on, o_on, cur_glob, want_r6 ? &canonical_head : nullptr);
            if (need_canon && n_heads_ > 6) {
                canonical_head = hnfl_detail::classify_contact_regime20(b);
            }
        } else {
            p_on = (15 - po_o) + dp_on;
            o_on = (15 - oo_o) + do_on;
            canonical_head = 0;
        }

        const int resolved_head = (head_idx >= 0)
            ? head_idx
            : ((canonical_head < n_heads_) ? canonical_head : 0);
        if (resolved_head_out) *resolved_head_out = canonical_head;

        const int pb_n = std::clamp(b[25], 0, 15), pb_o = std::clamp(base[25], 0, 15);
        if (pb_n != pb_o) { add_rows[n_diff] = 744 + pb_n; sub_rows[n_diff++] = 744 + pb_o; }
        const int ob_n = std::clamp(b[0], 0, 15), ob_o = std::clamp(base[0], 0, 15);
        if (ob_n != ob_o) { add_rows[n_diff] = 760 + ob_n; sub_rows[n_diff++] = 760 + ob_o; }
        const int po_n = std::clamp(15 - p_on, 0, 15);
        if (po_n != po_o) { add_rows[n_diff] = 776 + po_n; sub_rows[n_diff++] = 776 + po_o; }
        const int oo_n = std::clamp(15 - o_on, 0, 15);
        if (oo_n != oo_o) { add_rows[n_diff] = 792 + oo_n; sub_rows[n_diff++] = 792 + oo_o; }

        if (is_quantized_) {
            const int16_t* __restrict base_q = reinterpret_cast<const int16_t*>(saved_stem);
            const int16_t* __restrict old_gq = reinterpret_cast<const int16_t*>(saved_inputs + 96);
            int16_t* __restrict dst_q = reinterpret_cast<int16_t*>(stem);
            int q_idx[96];
            int16_t q_cur[96];
            int16_t q_old[96];
            int n_qdel = 0;
            for (int k = 0; k < n_globals_; ++k) {
                const int16_t cg = quantize_global_q13(cur_glob[k]);
                const int16_t og = old_gq[k];
                if (cg != og) {
                    q_idx[n_qdel] = k;
                    q_cur[n_qdel] = cg;
                    q_old[n_qdel++] = og;
                }
            }
            const int16_t* __restrict etq = e_table_q_.data();
            const int16_t* __restrict wtq = w0_T_q_.data();
#if defined(BGBOT_HNFL_AVX2)
            const int16_t* ea_ptrs[28];
            const int16_t* es_ptrs[28];
            for (int r = 0; r < n_diff; ++r) {
                ea_ptrs[r] = etq + add_rows[r] * sw;
                es_ptrs[r] = etq + sub_rows[r] * sw;
            }
            const int16_t* w_ptrs[96];
            for (int c = 0; c < n_qdel; ++c) w_ptrs[c] = wtq + q_idx[c] * sw;
            const int S = stem_pairs_;
            if (canonical_probs_out == nullptr && (S & 63) == 0) {
                alignas(32) uint8_t h0_u8[512];
                const __m256i z16 = _mm256_setzero_si256();
                const __m256i c4080 = _mm256_set1_epi16(4080);
                for (int s = 0; s < S; s += 64) {
                    __m256i u0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + s));
                    __m256i u1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + s + 16));
                    __m256i u2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + s + 32));
                    __m256i u3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + s + 48));
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + S + s));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + S + s + 16));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + S + s + 32));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + S + s + 48));
                    for (int r = 0; r < n_diff; ++r) {
                        const int16_t* ea = ea_ptrs[r] + s;
                        const int16_t* es = es_ptrs[r] + s;
                        u0 = _mm256_add_epi16(u0, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea)),          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es))));
                        u1 = _mm256_add_epi16(u1, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 16)),     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 16))));
                        u2 = _mm256_add_epi16(u2, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 32)),     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 32))));
                        u3 = _mm256_add_epi16(u3, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 48)),     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 48))));
                        v0 = _mm256_add_epi16(v0, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + S)),      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + S))));
                        v1 = _mm256_add_epi16(v1, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + S + 16)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + S + 16))));
                        v2 = _mm256_add_epi16(v2, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + S + 32)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + S + 32))));
                        v3 = _mm256_add_epi16(v3, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + S + 48)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + S + 48))));
                    }
                    for (int c = 0; c < n_qdel; ++c) {
                        const __m256i vc = _mm256_set1_epi16(q_cur[c]);
                        const __m256i vo = _mm256_set1_epi16(q_old[c]);
                        const int16_t* w = w_ptrs[c] + s;
                        const __m256i wu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
                        const __m256i wu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
                        const __m256i wu2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
                        const __m256i wu3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48));
                        const __m256i wv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S));
                        const __m256i wv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S + 16));
                        const __m256i wv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S + 32));
                        const __m256i wv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + S + 48));
                        u0 = _mm256_add_epi16(u0, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wu0), _mm256_mulhrs_epi16(vo, wu0)));
                        u1 = _mm256_add_epi16(u1, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wu1), _mm256_mulhrs_epi16(vo, wu1)));
                        u2 = _mm256_add_epi16(u2, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wu2), _mm256_mulhrs_epi16(vo, wu2)));
                        u3 = _mm256_add_epi16(u3, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wu3), _mm256_mulhrs_epi16(vo, wu3)));
                        v0 = _mm256_add_epi16(v0, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wv0), _mm256_mulhrs_epi16(vo, wv0)));
                        v1 = _mm256_add_epi16(v1, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wv1), _mm256_mulhrs_epi16(vo, wv1)));
                        v2 = _mm256_add_epi16(v2, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wv2), _mm256_mulhrs_epi16(vo, wv2)));
                        v3 = _mm256_add_epi16(v3, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, wv3), _mm256_mulhrs_epi16(vo, wv3)));
                    }
                    u0 = _mm256_min_epi16(_mm256_max_epi16(u0, z16), c4080);
                    u1 = _mm256_min_epi16(_mm256_max_epi16(u1, z16), c4080);
                    u2 = _mm256_min_epi16(_mm256_max_epi16(u2, z16), c4080);
                    u3 = _mm256_min_epi16(_mm256_max_epi16(u3, z16), c4080);
                    v0 = _mm256_min_epi16(_mm256_max_epi16(v0, z16), c4080);
                    v1 = _mm256_min_epi16(_mm256_max_epi16(v1, z16), c4080);
                    v2 = _mm256_min_epi16(_mm256_max_epi16(v2, z16), c4080);
                    v3 = _mm256_min_epi16(_mm256_max_epi16(v3, z16), c4080);
                    const __m256i p0 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u0, 3), _mm256_slli_epi16(v0, 2)), 7);
                    const __m256i p1 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u1, 3), _mm256_slli_epi16(v1, 2)), 7);
                    const __m256i p2 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u2, 3), _mm256_slli_epi16(v2, 2)), 7);
                    const __m256i p3 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u3, 3), _mm256_slli_epi16(v3, 2)), 7);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(h0_u8 + s),      _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(h0_u8 + s + 32), _mm256_permute4x64_epi64(_mm256_packus_epi16(p2, p3), 0xD8));
                }
                return eval_from_h0_u8_raw(h0_u8, resolved_head);
            }
            int j = 0;
            for (; j + 127 < sw; j += 128) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j));
                __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 16));
                __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 32));
                __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 48));
                __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 64));
                __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 80));
                __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 96));
                __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j + 112));
                for (int r = 0; r < n_diff; ++r) {
                    const int16_t* ea = ea_ptrs[r] + j;
                    const int16_t* es = es_ptrs[r] + j;
                    a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea)),       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es))));
                    a1 = _mm256_add_epi16(a1, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 16)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 16))));
                    a2 = _mm256_add_epi16(a2, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 32)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 32))));
                    a3 = _mm256_add_epi16(a3, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 48)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 48))));
                    a4 = _mm256_add_epi16(a4, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 64)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 64))));
                    a5 = _mm256_add_epi16(a5, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 80)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 80))));
                    a6 = _mm256_add_epi16(a6, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 96)),  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 96))));
                    a7 = _mm256_add_epi16(a7, _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea + 112)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es + 112))));
                }
                for (int c = 0; c < n_qdel; ++c) {
                    const __m256i vc = _mm256_set1_epi16(q_cur[c]);
                    const __m256i vo = _mm256_set1_epi16(q_old[c]);
                    const int16_t* w = w_ptrs[c] + j;
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
                    const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32));
                    const __m256i w3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48));
                    const __m256i w4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64));
                    const __m256i w5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80));
                    const __m256i w6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96));
                    const __m256i w7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112));
                    a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w0), _mm256_mulhrs_epi16(vo, w0)));
                    a1 = _mm256_add_epi16(a1, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w1), _mm256_mulhrs_epi16(vo, w1)));
                    a2 = _mm256_add_epi16(a2, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w2), _mm256_mulhrs_epi16(vo, w2)));
                    a3 = _mm256_add_epi16(a3, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w3), _mm256_mulhrs_epi16(vo, w3)));
                    a4 = _mm256_add_epi16(a4, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w4), _mm256_mulhrs_epi16(vo, w4)));
                    a5 = _mm256_add_epi16(a5, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w5), _mm256_mulhrs_epi16(vo, w5)));
                    a6 = _mm256_add_epi16(a6, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w6), _mm256_mulhrs_epi16(vo, w6)));
                    a7 = _mm256_add_epi16(a7, _mm256_sub_epi16(_mm256_mulhrs_epi16(vc, w7), _mm256_mulhrs_epi16(vo, w7)));
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j),       a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 16),  a1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 32),  a2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 48),  a3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 64),  a4);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 80),  a5);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 96),  a6);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j + 112), a7);
            }
            for (; j < sw; j += 16) {
                __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_q + j));
                for (int r = 0; r < n_diff; ++r) {
                    a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ea_ptrs[r] + j)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(es_ptrs[r] + j))));
                }
                for (int c = 0; c < n_qdel; ++c) {
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptrs[c] + j));
                    a0 = _mm256_add_epi16(a0, _mm256_sub_epi16(
                        _mm256_mulhrs_epi16(_mm256_set1_epi16(q_cur[c]), w0),
                        _mm256_mulhrs_epi16(_mm256_set1_epi16(q_old[c]), w0)));
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst_q + j), a0);
            }
#else
            std::memcpy(dst_q, base_q, sw * sizeof(int16_t));
            for (int r = 0; r < n_diff; ++r) {
                const int16_t* ea = etq + add_rows[r] * sw;
                const int16_t* es = etq + sub_rows[r] * sw;
                for (int j = 0; j < sw; ++j) {
                    const uint16_t diff = static_cast<uint16_t>(ea[j]) - static_cast<uint16_t>(es[j]);
                    dst_q[j] = static_cast<int16_t>(static_cast<uint16_t>(dst_q[j]) + diff);
                }
            }
            for (int c = 0; c < n_qdel; ++c) {
                const int16_t* w = wtq + q_idx[c] * sw;
                const int16_t cg = q_cur[c], og = q_old[c];
                for (int j = 0; j < sw; ++j) {
                    const uint16_t diff = static_cast<uint16_t>(mulhrs_q15_scalar(cg, w[j])) -
                                          static_cast<uint16_t>(mulhrs_q15_scalar(og, w[j]));
                    dst_q[j] = static_cast<int16_t>(static_cast<uint16_t>(dst_q[j]) + diff);
                }
            }
#endif
            auto primary = eval_from_stem_raw(stem, resolved_head, cache_h0 ? &b : nullptr, cur_glob);
            if (canonical_probs_out) {
                *canonical_probs_out = (canonical_head == resolved_head)
                    ? primary
                    : eval_from_stem_raw(stem, canonical_head, nullptr, nullptr);
            }
            return primary;
        }

        int d_idx[128];
        float d_val[128];
        int n_del = 0;
        if (n_globals_ > 0) {
            int k = 0;
#if defined(BGBOT_HNFL_AVX2)
            const __m256 z8 = _mm256_setzero_ps();
            for (; k + 7 < n_globals_; k += 8) {
                const __m256 d8 = _mm256_sub_ps(_mm256_loadu_ps(cur_glob + k), _mm256_loadu_ps(saved_inputs + k));
                uint32_t m = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d8, z8, _CMP_NEQ_OQ)));
                if (m) {
                    alignas(32) float d_arr[8];
                    _mm256_store_ps(d_arr, d8);
                    while (m) {
                        const int bit = hnfl_detail::ctz32(m);
                        m &= m - 1;
                        d_idx[n_del] = k + bit;
                        d_val[n_del++] = d_arr[bit];
                    }
                }
            }
#endif
            for (; k < n_globals_; ++k) {
                const float d = cur_glob[k] - saved_inputs[k];
                if (d != 0.0f) { d_idx[n_del] = k; d_val[n_del++] = d; }
            }
        }

        const float* __restrict et = e_table_.data();
        const float* __restrict wt = w0_T_.data();
#if defined(BGBOT_HNFL_AVX2)
        // Fast fused stem-delta + ReGLU path when canonical_probs_out == nullptr (99.9% of calls!):
        // accumulates (u, v) pairs in 8 YMM registers (32 pairs per tile) and writes h0[S] directly,
        // eliminating the 1,280-byte stem[] stack write + read completely!
        const int S = stem_pairs_;
        if (canonical_probs_out == nullptr && (S & 31) == 0) {
            alignas(32) float h0_local[512];
            float* __restrict h0_dst = (h0_out_only != nullptr) ? h0_out_only : h0_local;
            const __m256 zero = _mm256_setzero_ps();
            const float* ea_ptrs[28];
            const float* es_ptrs[28];
            for (int r = 0; r < n_diff; ++r) {
                ea_ptrs[r] = et + add_rows[r] * sw;
                es_ptrs[r] = et + sub_rows[r] * sw;
            }
            const float* w_ptrs[128];
            for (int c = 0; c < n_del; ++c) {
                w_ptrs[c] = wt + d_idx[c] * sw;
            }
            for (int s = 0; s < S; s += 32) {
                __m256 u0 = _mm256_loadu_ps(saved_stem + s);
                __m256 u1 = _mm256_loadu_ps(saved_stem + s + 8);
                __m256 u2 = _mm256_loadu_ps(saved_stem + s + 16);
                __m256 u3 = _mm256_loadu_ps(saved_stem + s + 24);
                __m256 v0 = _mm256_loadu_ps(saved_stem + S + s);
                __m256 v1 = _mm256_loadu_ps(saved_stem + S + s + 8);
                __m256 v2 = _mm256_loadu_ps(saved_stem + S + s + 16);
                __m256 v3 = _mm256_loadu_ps(saved_stem + S + s + 24);
                for (int r = 0; r < n_diff; ++r) {
                    const float* ea = ea_ptrs[r] + s;
                    const float* es = es_ptrs[r] + s;
                    u0 = _mm256_add_ps(u0, _mm256_sub_ps(_mm256_loadu_ps(ea),          _mm256_loadu_ps(es)));
                    u1 = _mm256_add_ps(u1, _mm256_sub_ps(_mm256_loadu_ps(ea + 8),      _mm256_loadu_ps(es + 8)));
                    u2 = _mm256_add_ps(u2, _mm256_sub_ps(_mm256_loadu_ps(ea + 16),     _mm256_loadu_ps(es + 16)));
                    u3 = _mm256_add_ps(u3, _mm256_sub_ps(_mm256_loadu_ps(ea + 24),     _mm256_loadu_ps(es + 24)));
                    v0 = _mm256_add_ps(v0, _mm256_sub_ps(_mm256_loadu_ps(ea + S),      _mm256_loadu_ps(es + S)));
                    v1 = _mm256_add_ps(v1, _mm256_sub_ps(_mm256_loadu_ps(ea + S + 8),  _mm256_loadu_ps(es + S + 8)));
                    v2 = _mm256_add_ps(v2, _mm256_sub_ps(_mm256_loadu_ps(ea + S + 16), _mm256_loadu_ps(es + S + 16)));
                    v3 = _mm256_add_ps(v3, _mm256_sub_ps(_mm256_loadu_ps(ea + S + 24), _mm256_loadu_ps(es + S + 24)));
                }
                int c = 0;
                for (; c + 1 < n_del; c += 2) {
                    const __m256 dv0 = _mm256_broadcast_ss(d_val + c);
                    const __m256 dv1 = _mm256_broadcast_ss(d_val + c + 1);
                    const float* w0 = w_ptrs[c] + s;
                    const float* w1 = w_ptrs[c + 1] + s;
                    u0 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0),          u0);
                    u1 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + 8),      u1);
                    u2 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + 16),     u2);
                    u3 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + 24),     u3);
                    v0 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + S),      v0);
                    v1 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + S + 8),  v1);
                    v2 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + S + 16), v2);
                    v3 = _mm256_fmadd_ps(dv0, _mm256_loadu_ps(w0 + S + 24), v3);
                    u0 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1),          u0);
                    u1 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + 8),      u1);
                    u2 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + 16),     u2);
                    u3 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + 24),     u3);
                    v0 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + S),      v0);
                    v1 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + S + 8),  v1);
                    v2 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + S + 16), v2);
                    v3 = _mm256_fmadd_ps(dv1, _mm256_loadu_ps(w1 + S + 24), v3);
                }
                for (; c < n_del; ++c) {
                    const __m256 dv = _mm256_broadcast_ss(d_val + c);
                    const float* w = w_ptrs[c] + s;
                    u0 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w),          u0);
                    u1 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + 8),      u1);
                    u2 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + 16),     u2);
                    u3 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + 24),     u3);
                    v0 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + S),      v0);
                    v1 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + S + 8),  v1);
                    v2 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + S + 16), v2);
                    v3 = _mm256_fmadd_ps(dv, _mm256_loadu_ps(w + S + 24), v3);
                }
                _mm256_storeu_ps(h0_dst + s,      _mm256_mul_ps(_mm256_max_ps(u0, zero), v0));
                _mm256_storeu_ps(h0_dst + s + 8,  _mm256_mul_ps(_mm256_max_ps(u1, zero), v1));
                _mm256_storeu_ps(h0_dst + s + 16, _mm256_mul_ps(_mm256_max_ps(u2, zero), v2));
                _mm256_storeu_ps(h0_dst + s + 24, _mm256_mul_ps(_mm256_max_ps(u3, zero), v3));
            }
            if (h0_out_only != nullptr) {
                if (cache_h0) record_h0_cache(b, cur_glob, h0_dst);
                return {};
            }
            return eval_from_h0_raw(h0_dst, resolved_head, cache_h0 ? &b : nullptr, cur_glob);
        }
        int j = 0;
        for (; j + 63 < sw; j += 64) {
            __m256 a0 = _mm256_loadu_ps(saved_stem + j);
            __m256 a1 = _mm256_loadu_ps(saved_stem + j + 8);
            __m256 a2 = _mm256_loadu_ps(saved_stem + j + 16);
            __m256 a3 = _mm256_loadu_ps(saved_stem + j + 24);
            __m256 a4 = _mm256_loadu_ps(saved_stem + j + 32);
            __m256 a5 = _mm256_loadu_ps(saved_stem + j + 40);
            __m256 a6 = _mm256_loadu_ps(saved_stem + j + 48);
            __m256 a7 = _mm256_loadu_ps(saved_stem + j + 56);
            for (int r = 0; r < n_diff; ++r) {
                const float* ea = et + add_rows[r] * sw + j;
                const float* es = et + sub_rows[r] * sw + j;
                a0 = _mm256_add_ps(a0, _mm256_sub_ps(_mm256_loadu_ps(ea),      _mm256_loadu_ps(es)));
                a1 = _mm256_add_ps(a1, _mm256_sub_ps(_mm256_loadu_ps(ea + 8),  _mm256_loadu_ps(es + 8)));
                a2 = _mm256_add_ps(a2, _mm256_sub_ps(_mm256_loadu_ps(ea + 16), _mm256_loadu_ps(es + 16)));
                a3 = _mm256_add_ps(a3, _mm256_sub_ps(_mm256_loadu_ps(ea + 24), _mm256_loadu_ps(es + 24)));
                a4 = _mm256_add_ps(a4, _mm256_sub_ps(_mm256_loadu_ps(ea + 32), _mm256_loadu_ps(es + 32)));
                a5 = _mm256_add_ps(a5, _mm256_sub_ps(_mm256_loadu_ps(ea + 40), _mm256_loadu_ps(es + 40)));
                a6 = _mm256_add_ps(a6, _mm256_sub_ps(_mm256_loadu_ps(ea + 48), _mm256_loadu_ps(es + 48)));
                a7 = _mm256_add_ps(a7, _mm256_sub_ps(_mm256_loadu_ps(ea + 56), _mm256_loadu_ps(es + 56)));
            }
            for (int c = 0; c < n_del; ++c) {
                const __m256 v = _mm256_broadcast_ss(d_val + c);
                const float* w = wt + d_idx[c] * sw + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 56), a7);
            }
            _mm256_store_ps(stem + j,      a0);
            _mm256_store_ps(stem + j + 8,  a1);
            _mm256_store_ps(stem + j + 16, a2);
            _mm256_store_ps(stem + j + 24, a3);
            _mm256_store_ps(stem + j + 32, a4);
            _mm256_store_ps(stem + j + 40, a5);
            _mm256_store_ps(stem + j + 48, a6);
            _mm256_store_ps(stem + j + 56, a7);
        }
        for (; j + 31 < sw; j += 32) {
            __m256 a0 = _mm256_loadu_ps(saved_stem + j);
            __m256 a1 = _mm256_loadu_ps(saved_stem + j + 8);
            __m256 a2 = _mm256_loadu_ps(saved_stem + j + 16);
            __m256 a3 = _mm256_loadu_ps(saved_stem + j + 24);
            for (int r = 0; r < n_diff; ++r) {
                const float* ea = et + add_rows[r] * sw + j;
                const float* es = et + sub_rows[r] * sw + j;
                a0 = _mm256_add_ps(a0, _mm256_sub_ps(_mm256_loadu_ps(ea),      _mm256_loadu_ps(es)));
                a1 = _mm256_add_ps(a1, _mm256_sub_ps(_mm256_loadu_ps(ea + 8),  _mm256_loadu_ps(es + 8)));
                a2 = _mm256_add_ps(a2, _mm256_sub_ps(_mm256_loadu_ps(ea + 16), _mm256_loadu_ps(es + 16)));
                a3 = _mm256_add_ps(a3, _mm256_sub_ps(_mm256_loadu_ps(ea + 24), _mm256_loadu_ps(es + 24)));
            }
            for (int c = 0; c < n_del; ++c) {
                const __m256 v = _mm256_broadcast_ss(d_val + c);
                const float* w = wt + d_idx[c] * sw + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
            }
            _mm256_store_ps(stem + j,      a0);
            _mm256_store_ps(stem + j + 8,  a1);
            _mm256_store_ps(stem + j + 16, a2);
            _mm256_store_ps(stem + j + 24, a3);
        }
        for (; j < sw; j += 8) {
            __m256 a0 = _mm256_loadu_ps(saved_stem + j);
            for (int r = 0; r < n_diff; ++r) {
                a0 = _mm256_add_ps(a0, _mm256_sub_ps(_mm256_loadu_ps(et + add_rows[r] * sw + j),
                                                     _mm256_loadu_ps(et + sub_rows[r] * sw + j)));
            }
            for (int c = 0; c < n_del; ++c) {
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(d_val + c), _mm256_loadu_ps(wt + d_idx[c] * sw + j), a0);
            }
            _mm256_store_ps(stem + j, a0);
        }
#elif defined(BGBOT_HNFL_NEON)
        int j = 0;
        for (; j + 15 < sw; j += 16) {
            float32x4_t a0 = vld1q_f32(saved_stem + j);
            float32x4_t a1 = vld1q_f32(saved_stem + j + 4);
            float32x4_t a2 = vld1q_f32(saved_stem + j + 8);
            float32x4_t a3 = vld1q_f32(saved_stem + j + 12);
            for (int r = 0; r < n_diff; ++r) {
                const float* ea = et + add_rows[r] * sw + j;
                const float* es = et + sub_rows[r] * sw + j;
                a0 = vaddq_f32(a0, vsubq_f32(vld1q_f32(ea),      vld1q_f32(es)));
                a1 = vaddq_f32(a1, vsubq_f32(vld1q_f32(ea + 4),  vld1q_f32(es + 4)));
                a2 = vaddq_f32(a2, vsubq_f32(vld1q_f32(ea + 8),  vld1q_f32(es + 8)));
                a3 = vaddq_f32(a3, vsubq_f32(vld1q_f32(ea + 12), vld1q_f32(es + 12)));
            }
            for (int c = 0; c < n_del; ++c) {
                const float32x4_t v = vdupq_n_f32(d_val[c]);
                const float* w = wt + d_idx[c] * sw + j;
                a0 = vfmaq_f32(a0, v, vld1q_f32(w));
                a1 = vfmaq_f32(a1, v, vld1q_f32(w + 4));
                a2 = vfmaq_f32(a2, v, vld1q_f32(w + 8));
                a3 = vfmaq_f32(a3, v, vld1q_f32(w + 12));
            }
            vst1q_f32(stem + j,      a0);
            vst1q_f32(stem + j + 4,  a1);
            vst1q_f32(stem + j + 8,  a2);
            vst1q_f32(stem + j + 12, a3);
        }
        for (; j < sw; j += 4) {
            float32x4_t a0 = vld1q_f32(saved_stem + j);
            for (int r = 0; r < n_diff; ++r) {
                a0 = vaddq_f32(a0, vsubq_f32(vld1q_f32(et + add_rows[r] * sw + j),
                                             vld1q_f32(et + sub_rows[r] * sw + j)));
            }
            for (int c = 0; c < n_del; ++c) {
                a0 = vfmaq_f32(a0, vdupq_n_f32(d_val[c]), vld1q_f32(wt + d_idx[c] * sw + j));
            }
            vst1q_f32(stem + j, a0);
        }
#else
        std::memcpy(stem, saved_stem, sw * sizeof(float));
        for (int r = 0; r < n_diff; ++r) {
            const float* ea = et + add_rows[r] * sw;
            const float* es = et + sub_rows[r] * sw;
            for (int j = 0; j < sw; ++j) stem[j] += ea[j] - es[j];
        }
        for (int c = 0; c < n_del; ++c) {
            const float* w = wt + d_idx[c] * sw;
            const float v = d_val[c];
            for (int j = 0; j < sw; ++j) stem[j] += v * w[j];
        }
#endif
        if (h0_out_only != nullptr && !is_quantized_) {
            stem_to_h0(stem, h0_out_only);
            if (cache_h0) record_h0_cache(b, cur_glob, h0_out_only);
            return {};
        }
        auto primary = eval_from_stem_raw(stem, resolved_head, cache_h0 ? &b : nullptr, cur_glob);
        if (canonical_probs_out) {
            *canonical_probs_out = (canonical_head == resolved_head)
                ? primary
                : eval_from_stem_raw(stem, canonical_head, nullptr, nullptr);
        }
        return primary;
    }

    // Evaluates post-stem activations to 5 raw cumulative probabilities
    // (caller applies bound_nn_probs / clamp_probs_to_board per strategy convention).
    inline std::array<float, NUM_OUTPUTS> eval_from_stem_raw(
        const float* __restrict pre_stem, int head_idx = 0,
        const Board* cache_board = nullptr, const float* __restrict cache_g44 = nullptr) const
    {
        if (is_quantized_) {
            return eval_from_qstem_raw(reinterpret_cast<const int16_t*>(pre_stem), head_idx);
        }
        const int S = stem_pairs_;
        alignas(32) float h0[512];
#if defined(BGBOT_HNFL_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < S; j += 8) {
            __m256 u = _mm256_max_ps(_mm256_loadu_ps(pre_stem + j), zero);
            __m256 v = _mm256_loadu_ps(pre_stem + S + j);
            _mm256_store_ps(h0 + j, _mm256_mul_ps(u, v));
        }
#elif defined(BGBOT_HNFL_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int j = 0; j < S; j += 4) {
            float32x4_t u = vmaxq_f32(vld1q_f32(pre_stem + j), zero);
            float32x4_t v = vld1q_f32(pre_stem + S + j);
            vst1q_f32(h0 + j, vmulq_f32(u, v));
        }
#else
        for (int j = 0; j < S; ++j) h0[j] = (std::max)(0.0f, pre_stem[j]) * pre_stem[S + j];
#endif
        return eval_from_h0_raw(h0, head_idx, cache_board, cache_g44);
    }

    inline std::array<float, NUM_OUTPUTS> eval_from_h0_raw(
        const float* __restrict h0, int head_idx = 0,
        const Board* cache_board = nullptr, const float* __restrict cache_g44 = nullptr) const
    {
        const auto& hd = heads_[(head_idx >= 0 && head_idx < n_heads_) ? head_idx : 0];
        const int S = stem_pairs_;
        const int B = bottleneck_;
        alignas(32) float logits8[8];

#if defined(BGBOT_HNFL_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        const float* ws = hd.w_skip_T8.data();

        if (B == 16 || B == 24 || B == 32 || B == 48 || B == 64) {
            // Exact 0-ULP sequential FMA accumulation matching eval_from_h0_batch4 bit-for-bit!
            __m256 sk0 = _mm256_loadu_ps(hd.b_out8.data());
            for (int s = 0; s < S; ++s) {
                sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s), _mm256_loadu_ps(ws + s * 8), sk0);
            }
            _mm256_store_ps(logits8, sk0);

            if (B == 16) {
                const float* wd = hd.w_down_T.data();
                const float* bd = hd.b_down.data();
                __m256 z0 = _mm256_loadu_ps(bd), z1 = _mm256_loadu_ps(bd + 8);
                for (int s = 0; s < S; ++s) {
                    const __m256 x = _mm256_broadcast_ss(h0 + s);
                    const float* w = wd + s * 16;
                    z0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w),     z0);
                    z1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w + 8), z1);
                }
                z0 = _mm256_max_ps(z0, zero);
                z1 = _mm256_max_ps(z1, zero);
                alignas(32) float z_arr[16];
                alignas(32) float g_arr[16];
                for (int b = 0; b < n_blocks_; ++b) {
                    _mm256_store_ps(z_arr,     z0);
                    _mm256_store_ps(z_arr + 8, z1);
                    const auto& blk = hd.blocks[b];
                    const float* bg = blk.b_gate.data();
                    const float* wg = blk.w_gate_T.data();
                    __m256 u0 = _mm256_loadu_ps(bg),      u1 = _mm256_loadu_ps(bg + 8);
                    __m256 v0 = _mm256_loadu_ps(bg + 16), v1 = _mm256_loadu_ps(bg + 24);
                    for (int k = 0; k < 16; ++k) {
                        const __m256 x = _mm256_broadcast_ss(z_arr + k);
                        const float* g = wg + k * 32;
                        u0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g),      u0);
                        u1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 8),  u1);
                        v0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 16), v0);
                        v1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 24), v1);
                    }
                    const __m256 z8 = _mm256_setzero_ps();
                    _mm256_store_ps(g_arr,     _mm256_mul_ps(_mm256_max_ps(u0, z8), v0));
                    _mm256_store_ps(g_arr + 8, _mm256_mul_ps(_mm256_max_ps(u1, z8), v1));
                    const float* bp = blk.b_proj.data();
                    const float* wp = blk.w_proj_T.data();
                    z0 = _mm256_add_ps(_mm256_load_ps(z_arr),     _mm256_loadu_ps(bp));
                    z1 = _mm256_add_ps(_mm256_load_ps(z_arr + 8), _mm256_loadu_ps(bp + 8));
                    for (int k = 0; k < 16; ++k) {
                        const __m256 gx = _mm256_broadcast_ss(g_arr + k);
                        const float* p = wp + k * 16;
                        z0 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p),     z0);
                        z1 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p + 8), z1);
                    }
                }
                _mm256_store_ps(z_arr,     z0);
                _mm256_store_ps(z_arr + 8, z1);
                sk0 = _mm256_load_ps(logits8);
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < 16; ++k) {
                    sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr + k), _mm256_loadu_ps(wo + k * 8), sk0);
                }
            } else if (B == 24) {
                const float* wd = hd.w_down_T.data();
                const float* bd = hd.b_down.data();
                __m256 z0 = _mm256_loadu_ps(bd), z1 = _mm256_loadu_ps(bd + 8), z2 = _mm256_loadu_ps(bd + 16);
                for (int s = 0; s < S; ++s) {
                    const __m256 x = _mm256_broadcast_ss(h0 + s);
                    const float* w = wd + s * 24;
                    z0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w),      z0);
                    z1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w + 8),  z1);
                    z2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w + 16), z2);
                }
                z0 = _mm256_max_ps(z0, zero);
                z1 = _mm256_max_ps(z1, zero);
                z2 = _mm256_max_ps(z2, zero);
                alignas(32) float z_arr[24];
                alignas(32) float g_arr[24];
                for (int b = 0; b < n_blocks_; ++b) {
                    _mm256_store_ps(z_arr,      z0);
                    _mm256_store_ps(z_arr + 8,  z1);
                    _mm256_store_ps(z_arr + 16, z2);
                    const auto& blk = hd.blocks[b];
                    const float* bg = blk.b_gate.data();
                    const float* wg = blk.w_gate_T.data();
                    __m256 u0 = _mm256_loadu_ps(bg),      u1 = _mm256_loadu_ps(bg + 8),  u2 = _mm256_loadu_ps(bg + 16);
                    __m256 v0 = _mm256_loadu_ps(bg + 24), v1 = _mm256_loadu_ps(bg + 32), v2 = _mm256_loadu_ps(bg + 40);
                    for (int k = 0; k < 24; ++k) {
                        const __m256 x = _mm256_broadcast_ss(z_arr + k);
                        const float* g = wg + k * 48;
                        u0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g),      u0);
                        u1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 8),  u1);
                        u2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 16), u2);
                        v0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 24), v0);
                        v1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 32), v1);
                        v2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + 40), v2);
                    }
                    const __m256 z8 = _mm256_setzero_ps();
                    _mm256_store_ps(g_arr,      _mm256_mul_ps(_mm256_max_ps(u0, z8), v0));
                    _mm256_store_ps(g_arr + 8,  _mm256_mul_ps(_mm256_max_ps(u1, z8), v1));
                    _mm256_store_ps(g_arr + 16, _mm256_mul_ps(_mm256_max_ps(u2, z8), v2));
                    const float* bp = blk.b_proj.data();
                    const float* wp = blk.w_proj_T.data();
                    z0 = _mm256_add_ps(_mm256_load_ps(z_arr),      _mm256_loadu_ps(bp));
                    z1 = _mm256_add_ps(_mm256_load_ps(z_arr + 8),  _mm256_loadu_ps(bp + 8));
                    z2 = _mm256_add_ps(_mm256_load_ps(z_arr + 16), _mm256_loadu_ps(bp + 16));
                    for (int k = 0; k < 24; ++k) {
                        const __m256 gx = _mm256_broadcast_ss(g_arr + k);
                        const float* p = wp + k * 24;
                        z0 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p),      z0);
                        z1 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p + 8),  z1);
                        z2 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p + 16), z2);
                    }
                }
                _mm256_store_ps(z_arr,      z0);
                _mm256_store_ps(z_arr + 8,  z1);
                _mm256_store_ps(z_arr + 16, z2);
                sk0 = _mm256_load_ps(logits8);
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < 24; ++k) {
                    sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr + k), _mm256_loadu_ps(wo + k * 8), sk0);
                }
            } else { // B == 32, 48, or 64 (16-unit half tiles matching batch4 0-ULP order)
                const float* wd = hd.w_down_T.data();
                const float* bd = hd.b_down.data();
                alignas(32) float z_arr[64];
                alignas(32) float g_arr[64];
                for (int half = 0; half < B; half += 16) {
                    __m256 z0 = _mm256_loadu_ps(bd + half), z1 = _mm256_loadu_ps(bd + half + 8);
                    for (int s = 0; s < S; ++s) {
                        const __m256 x = _mm256_broadcast_ss(h0 + s);
                        const float* w = wd + s * B + half;
                        z0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w),     z0);
                        z1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w + 8), z1);
                    }
                    _mm256_store_ps(z_arr + half,     _mm256_max_ps(z0, zero));
                    _mm256_store_ps(z_arr + half + 8, _mm256_max_ps(z1, zero));
                }
                for (int b = 0; b < n_blocks_; ++b) {
                    const auto& blk = hd.blocks[b];
                    const float* bg = blk.b_gate.data();
                    const float* wg = blk.w_gate_T.data();
                    const __m256 z8 = _mm256_setzero_ps();
                    for (int half = 0; half < B; half += 16) {
                        __m256 u0 = _mm256_loadu_ps(bg + half),         u1 = _mm256_loadu_ps(bg + half + 8);
                        __m256 v0 = _mm256_loadu_ps(bg + B + half),     v1 = _mm256_loadu_ps(bg + B + half + 8);
                        for (int k = 0; k < B; ++k) {
                            const __m256 x = _mm256_broadcast_ss(z_arr + k);
                            const float* g = wg + k * (2 * B);
                            u0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + half),         u0);
                            u1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + half + 8),     u1);
                            v0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + B + half),     v0);
                            v1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(g + B + half + 8), v1);
                        }
                        _mm256_store_ps(g_arr + half,     _mm256_mul_ps(_mm256_max_ps(u0, z8), v0));
                        _mm256_store_ps(g_arr + half + 8, _mm256_mul_ps(_mm256_max_ps(u1, z8), v1));
                    }
                    const float* bp = blk.b_proj.data();
                    const float* wp = blk.w_proj_T.data();
                    for (int half = 0; half < B; half += 16) {
                        __m256 z0 = _mm256_add_ps(_mm256_load_ps(z_arr + half),     _mm256_loadu_ps(bp + half));
                        __m256 z1 = _mm256_add_ps(_mm256_load_ps(z_arr + half + 8), _mm256_loadu_ps(bp + half + 8));
                        for (int k = 0; k < B; ++k) {
                            const __m256 gx = _mm256_broadcast_ss(g_arr + k);
                            const float* p = wp + k * B + half;
                            z0 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p),     z0);
                            z1 = _mm256_fmadd_ps(gx, _mm256_loadu_ps(p + 8), z1);
                        }
                        _mm256_store_ps(z_arr + half,     z0);
                        _mm256_store_ps(z_arr + half + 8, z1);
                    }
                }
                sk0 = _mm256_load_ps(logits8);
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < B; ++k) {
                    sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr + k), _mm256_loadu_ps(wo + k * 8), sk0);
                }
            }
            if (cache_board != nullptr && cache_g44 != nullptr) {
                record_h0_cache(*cache_board, cache_g44, h0);
            }
            return logits8_to_probs5_avx2(sk0);
        }

        __m256 acc0 = _mm256_loadu_ps(hd.b_out8.data());
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        {
            for (int s = 0; s < S; s += 4) {
                acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s),     _mm256_loadu_ps(ws + (s + 0) * 8), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s + 1), _mm256_loadu_ps(ws + (s + 1) * 8), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s + 2), _mm256_loadu_ps(ws + (s + 2) * 8), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s + 3), _mm256_loadu_ps(ws + (s + 3) * 8), acc3);
            }

            if (B > 0) {
                alignas(32) float z[256];
                gemv_colmajor_reg_simd(hd.w_down_T.data(), hd.b_down.data(), h0, S, B, z, true, false);
                for (int b = 0; b < n_blocks_; ++b) {
                    run_block_fp32_reg_simd(hd.blocks[b], B, z);
                }
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < B; k += 4) {
                    acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k),     _mm256_loadu_ps(wo + (k + 0) * 8), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k + 1), _mm256_loadu_ps(wo + (k + 1) * 8), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k + 2), _mm256_loadu_ps(wo + (k + 2) * 8), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k + 3), _mm256_loadu_ps(wo + (k + 3) * 8), acc3);
                }
            }
        }
        __m256 vlogits = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        _mm256_store_ps(logits8, vlogits);

        float mlog = logits8[0];
        for (int o = 1; o < 6; ++o) if (logits8[o] > mlog) mlog = logits8[o];
        logits8[6] = mlog - 88.0f;
        logits8[7] = mlog - 88.0f;
        __m256 vp = exp256_ps(_mm256_sub_ps(_mm256_load_ps(logits8), _mm256_set1_ps(mlog)));
        alignas(32) float p6[8];
        _mm256_store_ps(p6, vp);
#elif defined(BGBOT_HNFL_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        float32x4_t acc0_lo = vld1q_f32(hd.b_out8.data());
        float32x4_t acc0_hi = vld1q_f32(hd.b_out8.data() + 4);
        float32x4_t acc1_lo = zero;
        float32x4_t acc1_hi = zero;
        const float* ws = hd.w_skip_T8.data();
        for (int s = 0; s < S; s += 2) {
            float32x4_t h_a = vdupq_n_f32(h0[s]);
            float32x4_t h_b = vdupq_n_f32(h0[s + 1]);
            acc0_lo = vfmaq_f32(acc0_lo, h_a, vld1q_f32(ws + (s + 0) * 8));
            acc0_hi = vfmaq_f32(acc0_hi, h_a, vld1q_f32(ws + (s + 0) * 8 + 4));
            acc1_lo = vfmaq_f32(acc1_lo, h_b, vld1q_f32(ws + (s + 1) * 8));
            acc1_hi = vfmaq_f32(acc1_hi, h_b, vld1q_f32(ws + (s + 1) * 8 + 4));
        }
        if (B > 0) {
            alignas(32) float z[256];
            gemv_colmajor_reg_simd(hd.w_down_T.data(), hd.b_down.data(), h0, S, B, z, true, false);
            for (int b = 0; b < n_blocks_; ++b) {
                run_block_fp32_reg_simd(hd.blocks[b], B, z);
            }
            const float* wo = hd.w_out_T8.data();
            for (int k = 0; k < B; k += 2) {
                float32x4_t z_a = vdupq_n_f32(z[k]);
                float32x4_t z_b = vdupq_n_f32(z[k + 1]);
                acc0_lo = vfmaq_f32(acc0_lo, z_a, vld1q_f32(wo + (k + 0) * 8));
                acc0_hi = vfmaq_f32(acc0_hi, z_a, vld1q_f32(wo + (k + 0) * 8 + 4));
                acc1_lo = vfmaq_f32(acc1_lo, z_b, vld1q_f32(wo + (k + 1) * 8));
                acc1_hi = vfmaq_f32(acc1_hi, z_b, vld1q_f32(wo + (k + 1) * 8 + 4));
            }
        }
        vst1q_f32(logits8,     vaddq_f32(acc0_lo, acc1_lo));
        vst1q_f32(logits8 + 4, vaddq_f32(acc0_hi, acc1_hi));
        float mlog = logits8[0];
        for (int o = 1; o < 6; ++o) if (logits8[o] > mlog) mlog = logits8[o];
        float p6[6];
        for (int o = 0; o < 6; ++o) p6[o] = std::exp(logits8[o] - mlog);
#else
        for (int o = 0; o < 6; ++o) logits8[o] = hd.b_out8[o];
        for (int s = 0; s < S; ++s) {
            const float hs = h0[s];
            const float* ws = hd.w_skip_T8.data() + s * 8;
            for (int o = 0; o < 6; ++o) logits8[o] += hs * ws[o];
        }
        if (B > 0) {
            alignas(32) float z[256];
            gemv_colmajor_reg_simd(hd.w_down_T.data(), hd.b_down.data(), h0, S, B, z, true, false);
            for (int b = 0; b < n_blocks_; ++b) {
                run_block_fp32_reg_simd(hd.blocks[b], B, z);
            }
            for (int k = 0; k < B; ++k) {
                const float zk = z[k];
                const float* wo = hd.w_out_T8.data() + k * 8;
                for (int o = 0; o < 6; ++o) logits8[o] += zk * wo[o];
            }
        }
        float mlog = logits8[0];
        for (int o = 1; o < 6; ++o) if (logits8[o] > mlog) mlog = logits8[o];
        float p6[6];
        for (int o = 0; o < 6; ++o) p6[o] = std::exp(logits8[o] - mlog);
#endif
        const float psum = p6[0] + p6[1] + p6[2] + p6[3] + p6[4] + p6[5];
        if (cache_board != nullptr && cache_g44 != nullptr) {
            record_h0_cache(*cache_board, cache_g44, h0);
        }
        const float inv = 1.0f / psum;
        const float q0 = p6[0] * inv;
        const float q1 = p6[1] * inv;
        const float q2 = p6[2] * inv;
        const float q4 = p6[4] * inv;
        const float q5 = p6[5] * inv;
        return {
            q0 + q1 + q2, // W
            q0 + q1,      // Gw
            q0,           // Bw
            q4 + q5,      // Gl
            q5            // Bl
        };
    }

    // Probability-free raw head latent extractor for DirectCubefulEngine:
    // computes raw6[6] (skip + ResReGLU out, NO exp/softmax!) and z_out[B] (final ResReGLU hidden state).
    inline void eval_head_latents_no_prob(
        const float* __restrict h0,
        int head_idx,
        float* __restrict out_raw6,
        float* __restrict out_zB) const
    {
        const auto& hd = heads_[(head_idx >= 0 && head_idx < n_heads_) ? head_idx : 0];
        const int S = stem_pairs_;
        const int B = bottleneck_;
        alignas(32) float logits8[8];
#if defined(BGBOT_HNFL_AVX2)
        const float* ws = hd.w_skip_T8.data();
        __m256 sk0 = _mm256_loadu_ps(hd.b_out8.data());
        for (int s = 0; s < S; ++s) {
            sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s), _mm256_loadu_ps(ws + s * 8), sk0);
        }
        if (B > 0) {
            gemv_colmajor_reg_simd(hd.w_down_T.data(), hd.b_down.data(), h0, S, B, out_zB, true, false);
            for (int b = 0; b < n_blocks_; ++b) {
                run_block_fp32_reg_simd(hd.blocks[b], B, out_zB);
            }
            const float* wo = hd.w_out_T8.data();
            for (int k = 0; k < B; ++k) {
                sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(out_zB + k), _mm256_loadu_ps(wo + k * 8), sk0);
            }
        }
        _mm256_store_ps(logits8, sk0);
        std::memcpy(out_raw6, logits8, 6 * sizeof(float));
#else
        for (int o = 0; o < 6; ++o) logits8[o] = hd.b_out8[o];
        for (int s = 0; s < S; ++s) {
            const float hs = h0[s];
            const float* ws = hd.w_skip_T8.data() + s * 8;
            for (int o = 0; o < 6; ++o) logits8[o] += hs * ws[o];
        }
        if (B > 0) {
            gemv_colmajor_reg_simd(hd.w_down_T.data(), hd.b_down.data(), h0, S, B, out_zB, true, false);
            for (int b = 0; b < n_blocks_; ++b) {
                run_block_fp32_reg_simd(hd.blocks[b], B, out_zB);
            }
            for (int k = 0; k < B; ++k) {
                const float zk = out_zB[k];
                const float* wo = hd.w_out_T8.data() + k * 8;
                for (int o = 0; o < 6; ++o) logits8[o] += zk * wo[o];
            }
        }
        std::memcpy(out_raw6, logits8, 6 * sizeof(float));
#endif
    }

#if defined(BGBOT_HNFL_AVX2)
    static inline std::array<float, NUM_OUTPUTS> logits8_to_probs5_avx2(__m256 vlogits) {
        alignas(32) float logits8[8];
        _mm256_store_ps(logits8, vlogits);
        float mlog = logits8[0];
        for (int o = 1; o < 6; ++o) if (logits8[o] > mlog) mlog = logits8[o];
        logits8[6] = mlog - 88.0f;
        logits8[7] = mlog - 88.0f;
        __m256 vp = exp256_ps(_mm256_sub_ps(_mm256_load_ps(logits8), _mm256_set1_ps(mlog)));
        alignas(32) float p6[8];
        _mm256_store_ps(p6, vp);
        const float inv = 1.0f / (p6[0] + p6[1] + p6[2] + p6[3] + p6[4] + p6[5]);
        const float q0 = p6[0] * inv, q1 = p6[1] * inv, q2 = p6[2] * inv;
        const float q4 = p6[4] * inv, q5 = p6[5] * inv;
        return {q0 + q1 + q2, q0 + q1, q0, q4 + q5, q5};
    }
#endif

    // 4-candidate register-blocked head kernel: streams w_skip_T8, w_down_T, ResReGLU blocks, and w_out_T8
    // ONCE from L1D cache across 4 sibling h0[S] vectors sharing head_idx (4x fewer weight loads, zero spills).
    inline void eval_from_h0_batch4(
        const float* __restrict h0_0,
        const float* __restrict h0_1,
        const float* __restrict h0_2,
        const float* __restrict h0_3,
        int head_idx,
        std::array<float, NUM_OUTPUTS>& out0,
        std::array<float, NUM_OUTPUTS>& out1,
        std::array<float, NUM_OUTPUTS>& out2,
        std::array<float, NUM_OUTPUTS>& out3) const
    {
#if defined(BGBOT_HNFL_AVX2)
        const int B = bottleneck_;
        if (!is_quantized_ && (B == 16 || B == 24 || B == 32 || B == 48 || B == 64)) {
            const auto& hd = heads_[(head_idx >= 0 && head_idx < n_heads_) ? head_idx : 0];
            const int S = stem_pairs_;
            const __m256 zero = _mm256_setzero_ps();
            const float* ws = hd.w_skip_T8.data();

            __m256 sk0 = _mm256_loadu_ps(hd.b_out8.data());
            __m256 sk1 = sk0, sk2 = sk0, sk3 = sk0;
            for (int s = 0; s < S; ++s) {
                const __m256 w = _mm256_loadu_ps(ws + s * 8);
                sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0_0 + s), w, sk0);
                sk1 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0_1 + s), w, sk1);
                sk2 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0_2 + s), w, sk2);
                sk3 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0_3 + s), w, sk3);
            }
            alignas(32) float sk_arr[4][8];
            _mm256_store_ps(sk_arr[0], sk0);
            _mm256_store_ps(sk_arr[1], sk1);
            _mm256_store_ps(sk_arr[2], sk2);
            _mm256_store_ps(sk_arr[3], sk3);

            if (B == 16) {
                const float* wd = hd.w_down_T.data();
                const float* bd = hd.b_down.data();
                __m256 a0 = _mm256_loadu_ps(bd), a1 = _mm256_loadu_ps(bd + 8);
                __m256 b0 = a0, b1 = a1, c0 = a0, c1 = a1, d0 = a0, d1 = a1;
                for (int s = 0; s < S; ++s) {
                    const float* w = wd + s * 16;
                    const __m256 w0 = _mm256_loadu_ps(w);
                    const __m256 w1 = _mm256_loadu_ps(w + 8);
                    const __m256 x0 = _mm256_broadcast_ss(h0_0 + s);
                    const __m256 x1 = _mm256_broadcast_ss(h0_1 + s);
                    const __m256 x2 = _mm256_broadcast_ss(h0_2 + s);
                    const __m256 x3 = _mm256_broadcast_ss(h0_3 + s);
                    a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                    b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                    c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                    d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                }
                alignas(32) float z_arr[4][16];
                alignas(32) float g_arr[4][16];
                _mm256_store_ps(z_arr[0], _mm256_max_ps(a0, zero)); _mm256_store_ps(z_arr[0] + 8, _mm256_max_ps(a1, zero));
                _mm256_store_ps(z_arr[1], _mm256_max_ps(b0, zero)); _mm256_store_ps(z_arr[1] + 8, _mm256_max_ps(b1, zero));
                _mm256_store_ps(z_arr[2], _mm256_max_ps(c0, zero)); _mm256_store_ps(z_arr[2] + 8, _mm256_max_ps(c1, zero));
                _mm256_store_ps(z_arr[3], _mm256_max_ps(d0, zero)); _mm256_store_ps(z_arr[3] + 8, _mm256_max_ps(d1, zero));

                for (int blk_i = 0; blk_i < n_blocks_; ++blk_i) {
                    const auto& blk = hd.blocks[blk_i];
                    const float* bg = blk.b_gate.data();
                    const float* wg = blk.w_gate_T.data();
                    a0 = _mm256_loadu_ps(bg); a1 = _mm256_loadu_ps(bg + 8);
                    b0 = a0; b1 = a1; c0 = a0; c1 = a1; d0 = a0; d1 = a1;
                    for (int k = 0; k < 16; ++k) {
                        const float* g = wg + k * 32;
                        const __m256 w0 = _mm256_loadu_ps(g);
                        const __m256 w1 = _mm256_loadu_ps(g + 8);
                        const __m256 x0 = _mm256_broadcast_ss(z_arr[0] + k);
                        const __m256 x1 = _mm256_broadcast_ss(z_arr[1] + k);
                        const __m256 x2 = _mm256_broadcast_ss(z_arr[2] + k);
                        const __m256 x3 = _mm256_broadcast_ss(z_arr[3] + k);
                        a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                        b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                        c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                        d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                    }
                    const __m256 z8 = _mm256_setzero_ps();
                    _mm256_store_ps(g_arr[0], _mm256_max_ps(a0, z8)); _mm256_store_ps(g_arr[0] + 8, _mm256_max_ps(a1, z8));
                    _mm256_store_ps(g_arr[1], _mm256_max_ps(b0, z8)); _mm256_store_ps(g_arr[1] + 8, _mm256_max_ps(b1, z8));
                    _mm256_store_ps(g_arr[2], _mm256_max_ps(c0, z8)); _mm256_store_ps(g_arr[2] + 8, _mm256_max_ps(c1, z8));
                    _mm256_store_ps(g_arr[3], _mm256_max_ps(d0, z8)); _mm256_store_ps(g_arr[3] + 8, _mm256_max_ps(d1, z8));

                    a0 = _mm256_loadu_ps(bg + 16); a1 = _mm256_loadu_ps(bg + 24);
                    b0 = a0; b1 = a1; c0 = a0; c1 = a1; d0 = a0; d1 = a1;
                    for (int k = 0; k < 16; ++k) {
                        const float* g = wg + k * 32 + 16;
                        const __m256 w0 = _mm256_loadu_ps(g);
                        const __m256 w1 = _mm256_loadu_ps(g + 8);
                        const __m256 x0 = _mm256_broadcast_ss(z_arr[0] + k);
                        const __m256 x1 = _mm256_broadcast_ss(z_arr[1] + k);
                        const __m256 x2 = _mm256_broadcast_ss(z_arr[2] + k);
                        const __m256 x3 = _mm256_broadcast_ss(z_arr[3] + k);
                        a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                        b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                        c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                        d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                    }
                    _mm256_store_ps(g_arr[0], _mm256_mul_ps(_mm256_load_ps(g_arr[0]), a0));
                    _mm256_store_ps(g_arr[0] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[0] + 8), a1));
                    _mm256_store_ps(g_arr[1], _mm256_mul_ps(_mm256_load_ps(g_arr[1]), b0));
                    _mm256_store_ps(g_arr[1] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[1] + 8), b1));
                    _mm256_store_ps(g_arr[2], _mm256_mul_ps(_mm256_load_ps(g_arr[2]), c0));
                    _mm256_store_ps(g_arr[2] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[2] + 8), c1));
                    _mm256_store_ps(g_arr[3], _mm256_mul_ps(_mm256_load_ps(g_arr[3]), d0));
                    _mm256_store_ps(g_arr[3] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[3] + 8), d1));

                    const float* bp = blk.b_proj.data();
                    const float* wp = blk.w_proj_T.data();
                    const __m256 bp0 = _mm256_loadu_ps(bp), bp1 = _mm256_loadu_ps(bp + 8);
                    a0 = _mm256_add_ps(_mm256_load_ps(z_arr[0]), bp0); a1 = _mm256_add_ps(_mm256_load_ps(z_arr[0] + 8), bp1);
                    b0 = _mm256_add_ps(_mm256_load_ps(z_arr[1]), bp0); b1 = _mm256_add_ps(_mm256_load_ps(z_arr[1] + 8), bp1);
                    c0 = _mm256_add_ps(_mm256_load_ps(z_arr[2]), bp0); c1 = _mm256_add_ps(_mm256_load_ps(z_arr[2] + 8), bp1);
                    d0 = _mm256_add_ps(_mm256_load_ps(z_arr[3]), bp0); d1 = _mm256_add_ps(_mm256_load_ps(z_arr[3] + 8), bp1);
                    for (int k = 0; k < 16; ++k) {
                        const float* p = wp + k * 16;
                        const __m256 w0 = _mm256_loadu_ps(p);
                        const __m256 w1 = _mm256_loadu_ps(p + 8);
                        const __m256 x0 = _mm256_broadcast_ss(g_arr[0] + k);
                        const __m256 x1 = _mm256_broadcast_ss(g_arr[1] + k);
                        const __m256 x2 = _mm256_broadcast_ss(g_arr[2] + k);
                        const __m256 x3 = _mm256_broadcast_ss(g_arr[3] + k);
                        a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                        b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                        c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                        d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                    }
                    _mm256_store_ps(z_arr[0], a0); _mm256_store_ps(z_arr[0] + 8, a1);
                    _mm256_store_ps(z_arr[1], b0); _mm256_store_ps(z_arr[1] + 8, b1);
                    _mm256_store_ps(z_arr[2], c0); _mm256_store_ps(z_arr[2] + 8, c1);
                    _mm256_store_ps(z_arr[3], d0); _mm256_store_ps(z_arr[3] + 8, d1);
                }

                sk0 = _mm256_load_ps(sk_arr[0]); sk1 = _mm256_load_ps(sk_arr[1]);
                sk2 = _mm256_load_ps(sk_arr[2]); sk3 = _mm256_load_ps(sk_arr[3]);
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < 16; ++k) {
                    const __m256 w = _mm256_loadu_ps(wo + k * 8);
                    sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[0] + k), w, sk0);
                    sk1 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[1] + k), w, sk1);
                    sk2 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[2] + k), w, sk2);
                    sk3 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[3] + k), w, sk3);
                }
                out0 = logits8_to_probs5_avx2(sk0);
                out1 = logits8_to_probs5_avx2(sk1);
                out2 = logits8_to_probs5_avx2(sk2);
                out3 = logits8_to_probs5_avx2(sk3);
                return;
            }

            if (B == 24) {
                const float* wd = hd.w_down_T.data();
                const float* bd = hd.b_down.data();
                __m256 a0 = _mm256_loadu_ps(bd), a1 = _mm256_loadu_ps(bd + 8), a2 = _mm256_loadu_ps(bd + 16);
                __m256 b0 = a0, b1 = a1, b2 = a2;
                __m256 c0 = a0, c1 = a1, c2 = a2;
                __m256 d0 = a0, d1 = a1, d2 = a2;
                for (int s = 0; s < S; ++s) {
                    const float* w = wd + s * 24;
                    const __m256 w0 = _mm256_loadu_ps(w);
                    const __m256 w1 = _mm256_loadu_ps(w + 8);
                    const __m256 w2 = _mm256_loadu_ps(w + 16);
                    __m256 x = _mm256_broadcast_ss(h0_0 + s);
                    a0 = _mm256_fmadd_ps(x, w0, a0); a1 = _mm256_fmadd_ps(x, w1, a1); a2 = _mm256_fmadd_ps(x, w2, a2);
                    x = _mm256_broadcast_ss(h0_1 + s);
                    b0 = _mm256_fmadd_ps(x, w0, b0); b1 = _mm256_fmadd_ps(x, w1, b1); b2 = _mm256_fmadd_ps(x, w2, b2);
                    x = _mm256_broadcast_ss(h0_2 + s);
                    c0 = _mm256_fmadd_ps(x, w0, c0); c1 = _mm256_fmadd_ps(x, w1, c1); c2 = _mm256_fmadd_ps(x, w2, c2);
                    x = _mm256_broadcast_ss(h0_3 + s);
                    d0 = _mm256_fmadd_ps(x, w0, d0); d1 = _mm256_fmadd_ps(x, w1, d1); d2 = _mm256_fmadd_ps(x, w2, d2);
                }
                alignas(32) float z_arr[4][24];
                alignas(32) float g_arr[4][24];
                const __m256 z8 = _mm256_setzero_ps();
                _mm256_store_ps(z_arr[0], _mm256_max_ps(a0, z8)); _mm256_store_ps(z_arr[0] + 8, _mm256_max_ps(a1, z8)); _mm256_store_ps(z_arr[0] + 16, _mm256_max_ps(a2, z8));
                _mm256_store_ps(z_arr[1], _mm256_max_ps(b0, z8)); _mm256_store_ps(z_arr[1] + 8, _mm256_max_ps(b1, z8)); _mm256_store_ps(z_arr[1] + 16, _mm256_max_ps(b2, z8));
                _mm256_store_ps(z_arr[2], _mm256_max_ps(c0, z8)); _mm256_store_ps(z_arr[2] + 8, _mm256_max_ps(c1, z8)); _mm256_store_ps(z_arr[2] + 16, _mm256_max_ps(c2, z8));
                _mm256_store_ps(z_arr[3], _mm256_max_ps(d0, z8)); _mm256_store_ps(z_arr[3] + 8, _mm256_max_ps(d1, z8)); _mm256_store_ps(z_arr[3] + 16, _mm256_max_ps(d2, z8));

                for (int blk_i = 0; blk_i < n_blocks_; ++blk_i) {
                    const auto& blk = hd.blocks[blk_i];
                    const float* bg = blk.b_gate.data();
                    const float* wg = blk.w_gate_T.data();
                    a0 = _mm256_loadu_ps(bg); a1 = _mm256_loadu_ps(bg + 8); a2 = _mm256_loadu_ps(bg + 16);
                    b0 = a0; b1 = a1; b2 = a2; c0 = a0; c1 = a1; c2 = a2; d0 = a0; d1 = a1; d2 = a2;
                    for (int k = 0; k < 24; ++k) {
                        const float* g = wg + k * 48;
                        const __m256 w0 = _mm256_loadu_ps(g);
                        const __m256 w1 = _mm256_loadu_ps(g + 8);
                        const __m256 w2 = _mm256_loadu_ps(g + 16);
                        __m256 x = _mm256_broadcast_ss(z_arr[0] + k);
                        a0 = _mm256_fmadd_ps(x, w0, a0); a1 = _mm256_fmadd_ps(x, w1, a1); a2 = _mm256_fmadd_ps(x, w2, a2);
                        x = _mm256_broadcast_ss(z_arr[1] + k);
                        b0 = _mm256_fmadd_ps(x, w0, b0); b1 = _mm256_fmadd_ps(x, w1, b1); b2 = _mm256_fmadd_ps(x, w2, b2);
                        x = _mm256_broadcast_ss(z_arr[2] + k);
                        c0 = _mm256_fmadd_ps(x, w0, c0); c1 = _mm256_fmadd_ps(x, w1, c1); c2 = _mm256_fmadd_ps(x, w2, c2);
                        x = _mm256_broadcast_ss(z_arr[3] + k);
                        d0 = _mm256_fmadd_ps(x, w0, d0); d1 = _mm256_fmadd_ps(x, w1, d1); d2 = _mm256_fmadd_ps(x, w2, d2);
                    }
                    const __m256 zf = _mm256_setzero_ps();
                    _mm256_store_ps(g_arr[0], _mm256_max_ps(a0, zf)); _mm256_store_ps(g_arr[0] + 8, _mm256_max_ps(a1, zf)); _mm256_store_ps(g_arr[0] + 16, _mm256_max_ps(a2, zf));
                    _mm256_store_ps(g_arr[1], _mm256_max_ps(b0, zf)); _mm256_store_ps(g_arr[1] + 8, _mm256_max_ps(b1, zf)); _mm256_store_ps(g_arr[1] + 16, _mm256_max_ps(b2, zf));
                    _mm256_store_ps(g_arr[2], _mm256_max_ps(c0, zf)); _mm256_store_ps(g_arr[2] + 8, _mm256_max_ps(c1, zf)); _mm256_store_ps(g_arr[2] + 16, _mm256_max_ps(c2, zf));
                    _mm256_store_ps(g_arr[3], _mm256_max_ps(d0, zf)); _mm256_store_ps(g_arr[3] + 8, _mm256_max_ps(d1, zf)); _mm256_store_ps(g_arr[3] + 16, _mm256_max_ps(d2, zf));

                    a0 = _mm256_loadu_ps(bg + 24); a1 = _mm256_loadu_ps(bg + 32); a2 = _mm256_loadu_ps(bg + 40);
                    b0 = a0; b1 = a1; b2 = a2; c0 = a0; c1 = a1; c2 = a2; d0 = a0; d1 = a1; d2 = a2;
                    for (int k = 0; k < 24; ++k) {
                        const float* g = wg + k * 48 + 24;
                        const __m256 w0 = _mm256_loadu_ps(g);
                        const __m256 w1 = _mm256_loadu_ps(g + 8);
                        const __m256 w2 = _mm256_loadu_ps(g + 16);
                        __m256 x = _mm256_broadcast_ss(z_arr[0] + k);
                        a0 = _mm256_fmadd_ps(x, w0, a0); a1 = _mm256_fmadd_ps(x, w1, a1); a2 = _mm256_fmadd_ps(x, w2, a2);
                        x = _mm256_broadcast_ss(z_arr[1] + k);
                        b0 = _mm256_fmadd_ps(x, w0, b0); b1 = _mm256_fmadd_ps(x, w1, b1); b2 = _mm256_fmadd_ps(x, w2, b2);
                        x = _mm256_broadcast_ss(z_arr[2] + k);
                        c0 = _mm256_fmadd_ps(x, w0, c0); c1 = _mm256_fmadd_ps(x, w1, c1); c2 = _mm256_fmadd_ps(x, w2, c2);
                        x = _mm256_broadcast_ss(z_arr[3] + k);
                        d0 = _mm256_fmadd_ps(x, w0, d0); d1 = _mm256_fmadd_ps(x, w1, d1); d2 = _mm256_fmadd_ps(x, w2, d2);
                    }
                    _mm256_store_ps(g_arr[0], _mm256_mul_ps(_mm256_load_ps(g_arr[0]), a0));
                    _mm256_store_ps(g_arr[0] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[0] + 8), a1));
                    _mm256_store_ps(g_arr[0] + 16, _mm256_mul_ps(_mm256_load_ps(g_arr[0] + 16), a2));
                    _mm256_store_ps(g_arr[1], _mm256_mul_ps(_mm256_load_ps(g_arr[1]), b0));
                    _mm256_store_ps(g_arr[1] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[1] + 8), b1));
                    _mm256_store_ps(g_arr[1] + 16, _mm256_mul_ps(_mm256_load_ps(g_arr[1] + 16), b2));
                    _mm256_store_ps(g_arr[2], _mm256_mul_ps(_mm256_load_ps(g_arr[2]), c0));
                    _mm256_store_ps(g_arr[2] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[2] + 8), c1));
                    _mm256_store_ps(g_arr[2] + 16, _mm256_mul_ps(_mm256_load_ps(g_arr[2] + 16), c2));
                    _mm256_store_ps(g_arr[3], _mm256_mul_ps(_mm256_load_ps(g_arr[3]), d0));
                    _mm256_store_ps(g_arr[3] + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[3] + 8), d1));
                    _mm256_store_ps(g_arr[3] + 16, _mm256_mul_ps(_mm256_load_ps(g_arr[3] + 16), d2));

                    const float* bp = blk.b_proj.data();
                    const float* wp = blk.w_proj_T.data();
                    a0 = _mm256_add_ps(_mm256_load_ps(z_arr[0]), _mm256_loadu_ps(bp));
                    a1 = _mm256_add_ps(_mm256_load_ps(z_arr[0] + 8), _mm256_loadu_ps(bp + 8));
                    a2 = _mm256_add_ps(_mm256_load_ps(z_arr[0] + 16), _mm256_loadu_ps(bp + 16));
                    b0 = _mm256_add_ps(_mm256_load_ps(z_arr[1]), _mm256_loadu_ps(bp));
                    b1 = _mm256_add_ps(_mm256_load_ps(z_arr[1] + 8), _mm256_loadu_ps(bp + 8));
                    b2 = _mm256_add_ps(_mm256_load_ps(z_arr[1] + 16), _mm256_loadu_ps(bp + 16));
                    c0 = _mm256_add_ps(_mm256_load_ps(z_arr[2]), _mm256_loadu_ps(bp));
                    c1 = _mm256_add_ps(_mm256_load_ps(z_arr[2] + 8), _mm256_loadu_ps(bp + 8));
                    c2 = _mm256_add_ps(_mm256_load_ps(z_arr[2] + 16), _mm256_loadu_ps(bp + 16));
                    d0 = _mm256_add_ps(_mm256_load_ps(z_arr[3]), _mm256_loadu_ps(bp));
                    d1 = _mm256_add_ps(_mm256_load_ps(z_arr[3] + 8), _mm256_loadu_ps(bp + 8));
                    d2 = _mm256_add_ps(_mm256_load_ps(z_arr[3] + 16), _mm256_loadu_ps(bp + 16));
                    for (int k = 0; k < 24; ++k) {
                        const float* p = wp + k * 24;
                        const __m256 w0 = _mm256_loadu_ps(p);
                        const __m256 w1 = _mm256_loadu_ps(p + 8);
                        const __m256 w2 = _mm256_loadu_ps(p + 16);
                        __m256 x = _mm256_broadcast_ss(g_arr[0] + k);
                        a0 = _mm256_fmadd_ps(x, w0, a0); a1 = _mm256_fmadd_ps(x, w1, a1); a2 = _mm256_fmadd_ps(x, w2, a2);
                        x = _mm256_broadcast_ss(g_arr[1] + k);
                        b0 = _mm256_fmadd_ps(x, w0, b0); b1 = _mm256_fmadd_ps(x, w1, b1); b2 = _mm256_fmadd_ps(x, w2, b2);
                        x = _mm256_broadcast_ss(g_arr[2] + k);
                        c0 = _mm256_fmadd_ps(x, w0, c0); c1 = _mm256_fmadd_ps(x, w1, c1); c2 = _mm256_fmadd_ps(x, w2, c2);
                        x = _mm256_broadcast_ss(g_arr[3] + k);
                        d0 = _mm256_fmadd_ps(x, w0, d0); d1 = _mm256_fmadd_ps(x, w1, d1); d2 = _mm256_fmadd_ps(x, w2, d2);
                    }
                    _mm256_store_ps(z_arr[0], a0); _mm256_store_ps(z_arr[0] + 8, a1); _mm256_store_ps(z_arr[0] + 16, a2);
                    _mm256_store_ps(z_arr[1], b0); _mm256_store_ps(z_arr[1] + 8, b1); _mm256_store_ps(z_arr[1] + 16, b2);
                    _mm256_store_ps(z_arr[2], c0); _mm256_store_ps(z_arr[2] + 8, c1); _mm256_store_ps(z_arr[2] + 16, c2);
                    _mm256_store_ps(z_arr[3], d0); _mm256_store_ps(z_arr[3] + 8, d1); _mm256_store_ps(z_arr[3] + 16, d2);
                }

                sk0 = _mm256_load_ps(sk_arr[0]); sk1 = _mm256_load_ps(sk_arr[1]);
                sk2 = _mm256_load_ps(sk_arr[2]); sk3 = _mm256_load_ps(sk_arr[3]);
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < 24; ++k) {
                    const __m256 w = _mm256_loadu_ps(wo + k * 8);
                    sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[0] + k), w, sk0);
                    sk1 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[1] + k), w, sk1);
                    sk2 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[2] + k), w, sk2);
                    sk3 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[3] + k), w, sk3);
                }
                out0 = logits8_to_probs5_avx2(sk0);
                out1 = logits8_to_probs5_avx2(sk1);
                out2 = logits8_to_probs5_avx2(sk2);
                out3 = logits8_to_probs5_avx2(sk3);
                return;
            }

            if (B == 32 || B == 48 || B == 64) {
                const float* wd = hd.w_down_T.data();
                const float* bd = hd.b_down.data();
                alignas(32) float z_arr[4][64];
                alignas(32) float g_arr[4][64];
                for (int half = 0; half < B; half += 16) {
                    __m256 a0 = _mm256_loadu_ps(bd + half), a1 = _mm256_loadu_ps(bd + half + 8);
                    __m256 b0 = a0, b1 = a1, c0 = a0, c1 = a1, d0 = a0, d1 = a1;
                    for (int s = 0; s < S; ++s) {
                        const float* w = wd + s * B + half;
                        const __m256 w0 = _mm256_loadu_ps(w);
                        const __m256 w1 = _mm256_loadu_ps(w + 8);
                        const __m256 x0 = _mm256_broadcast_ss(h0_0 + s);
                        const __m256 x1 = _mm256_broadcast_ss(h0_1 + s);
                        const __m256 x2 = _mm256_broadcast_ss(h0_2 + s);
                        const __m256 x3 = _mm256_broadcast_ss(h0_3 + s);
                        a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                        b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                        c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                        d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                    }
                    const __m256 zf = _mm256_setzero_ps();
                    _mm256_store_ps(z_arr[0] + half, _mm256_max_ps(a0, zf)); _mm256_store_ps(z_arr[0] + half + 8, _mm256_max_ps(a1, zf));
                    _mm256_store_ps(z_arr[1] + half, _mm256_max_ps(b0, zf)); _mm256_store_ps(z_arr[1] + half + 8, _mm256_max_ps(b1, zf));
                    _mm256_store_ps(z_arr[2] + half, _mm256_max_ps(c0, zf)); _mm256_store_ps(z_arr[2] + half + 8, _mm256_max_ps(c1, zf));
                    _mm256_store_ps(z_arr[3] + half, _mm256_max_ps(d0, zf)); _mm256_store_ps(z_arr[3] + half + 8, _mm256_max_ps(d1, zf));
                }

                for (int blk_i = 0; blk_i < n_blocks_; ++blk_i) {
                    const auto& blk = hd.blocks[blk_i];
                    const float* bg = blk.b_gate.data();
                    const float* wg = blk.w_gate_T.data();
                    for (int half = 0; half < B; half += 16) {
                        __m256 a0 = _mm256_loadu_ps(bg + half), a1 = _mm256_loadu_ps(bg + half + 8);
                        __m256 b0 = a0, b1 = a1, c0 = a0, c1 = a1, d0 = a0, d1 = a1;
                        for (int k = 0; k < B; ++k) {
                            const float* g = wg + k * (2 * B) + half;
                            const __m256 w0 = _mm256_loadu_ps(g);
                            const __m256 w1 = _mm256_loadu_ps(g + 8);
                            const __m256 x0 = _mm256_broadcast_ss(z_arr[0] + k);
                            const __m256 x1 = _mm256_broadcast_ss(z_arr[1] + k);
                            const __m256 x2 = _mm256_broadcast_ss(z_arr[2] + k);
                            const __m256 x3 = _mm256_broadcast_ss(z_arr[3] + k);
                            a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                            b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                            c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                            d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                        }
                        const __m256 zf = _mm256_setzero_ps();
                        _mm256_store_ps(g_arr[0] + half, _mm256_max_ps(a0, zf)); _mm256_store_ps(g_arr[0] + half + 8, _mm256_max_ps(a1, zf));
                        _mm256_store_ps(g_arr[1] + half, _mm256_max_ps(b0, zf)); _mm256_store_ps(g_arr[1] + half + 8, _mm256_max_ps(b1, zf));
                        _mm256_store_ps(g_arr[2] + half, _mm256_max_ps(c0, zf)); _mm256_store_ps(g_arr[2] + half + 8, _mm256_max_ps(c1, zf));
                        _mm256_store_ps(g_arr[3] + half, _mm256_max_ps(d0, zf)); _mm256_store_ps(g_arr[3] + half + 8, _mm256_max_ps(d1, zf));
                    }
                    for (int half = 0; half < B; half += 16) {
                        __m256 a0 = _mm256_loadu_ps(bg + B + half), a1 = _mm256_loadu_ps(bg + B + half + 8);
                        __m256 b0 = a0, b1 = a1, c0 = a0, c1 = a1, d0 = a0, d1 = a1;
                        for (int k = 0; k < B; ++k) {
                            const float* g = wg + k * (2 * B) + B + half;
                            const __m256 w0 = _mm256_loadu_ps(g);
                            const __m256 w1 = _mm256_loadu_ps(g + 8);
                            const __m256 x0 = _mm256_broadcast_ss(z_arr[0] + k);
                            const __m256 x1 = _mm256_broadcast_ss(z_arr[1] + k);
                            const __m256 x2 = _mm256_broadcast_ss(z_arr[2] + k);
                            const __m256 x3 = _mm256_broadcast_ss(z_arr[3] + k);
                            a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                            b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                            c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                            d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                        }
                        _mm256_store_ps(g_arr[0] + half, _mm256_mul_ps(_mm256_load_ps(g_arr[0] + half), a0));
                        _mm256_store_ps(g_arr[0] + half + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[0] + half + 8), a1));
                        _mm256_store_ps(g_arr[1] + half, _mm256_mul_ps(_mm256_load_ps(g_arr[1] + half), b0));
                        _mm256_store_ps(g_arr[1] + half + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[1] + half + 8), b1));
                        _mm256_store_ps(g_arr[2] + half, _mm256_mul_ps(_mm256_load_ps(g_arr[2] + half), c0));
                        _mm256_store_ps(g_arr[2] + half + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[2] + half + 8), c1));
                        _mm256_store_ps(g_arr[3] + half, _mm256_mul_ps(_mm256_load_ps(g_arr[3] + half), d0));
                        _mm256_store_ps(g_arr[3] + half + 8, _mm256_mul_ps(_mm256_load_ps(g_arr[3] + half + 8), d1));
                    }
                    const float* bp = blk.b_proj.data();
                    const float* wp = blk.w_proj_T.data();
                    for (int half = 0; half < B; half += 16) {
                        const __m256 bp0 = _mm256_loadu_ps(bp + half), bp1 = _mm256_loadu_ps(bp + half + 8);
                        __m256 a0 = _mm256_add_ps(_mm256_load_ps(z_arr[0] + half), bp0), a1 = _mm256_add_ps(_mm256_load_ps(z_arr[0] + half + 8), bp1);
                        __m256 b0 = _mm256_add_ps(_mm256_load_ps(z_arr[1] + half), bp0), b1 = _mm256_add_ps(_mm256_load_ps(z_arr[1] + half + 8), bp1);
                        __m256 c0 = _mm256_add_ps(_mm256_load_ps(z_arr[2] + half), bp0), c1 = _mm256_add_ps(_mm256_load_ps(z_arr[2] + half + 8), bp1);
                        __m256 d0 = _mm256_add_ps(_mm256_load_ps(z_arr[3] + half), bp0), d1 = _mm256_add_ps(_mm256_load_ps(z_arr[3] + half + 8), bp1);
                        for (int k = 0; k < B; ++k) {
                            const float* p = wp + k * B + half;
                            const __m256 w0 = _mm256_loadu_ps(p);
                            const __m256 w1 = _mm256_loadu_ps(p + 8);
                            const __m256 x0 = _mm256_broadcast_ss(g_arr[0] + k);
                            const __m256 x1 = _mm256_broadcast_ss(g_arr[1] + k);
                            const __m256 x2 = _mm256_broadcast_ss(g_arr[2] + k);
                            const __m256 x3 = _mm256_broadcast_ss(g_arr[3] + k);
                            a0 = _mm256_fmadd_ps(x0, w0, a0); a1 = _mm256_fmadd_ps(x0, w1, a1);
                            b0 = _mm256_fmadd_ps(x1, w0, b0); b1 = _mm256_fmadd_ps(x1, w1, b1);
                            c0 = _mm256_fmadd_ps(x2, w0, c0); c1 = _mm256_fmadd_ps(x2, w1, c1);
                            d0 = _mm256_fmadd_ps(x3, w0, d0); d1 = _mm256_fmadd_ps(x3, w1, d1);
                        }
                        _mm256_store_ps(z_arr[0] + half, a0); _mm256_store_ps(z_arr[0] + half + 8, a1);
                        _mm256_store_ps(z_arr[1] + half, b0); _mm256_store_ps(z_arr[1] + half + 8, b1);
                        _mm256_store_ps(z_arr[2] + half, c0); _mm256_store_ps(z_arr[2] + half + 8, c1);
                        _mm256_store_ps(z_arr[3] + half, d0); _mm256_store_ps(z_arr[3] + half + 8, d1);
                    }
                }

                sk0 = _mm256_load_ps(sk_arr[0]); sk1 = _mm256_load_ps(sk_arr[1]);
                sk2 = _mm256_load_ps(sk_arr[2]); sk3 = _mm256_load_ps(sk_arr[3]);
                const float* wo = hd.w_out_T8.data();
                for (int k = 0; k < B; ++k) {
                    const __m256 w = _mm256_loadu_ps(wo + k * 8);
                    sk0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[0] + k), w, sk0);
                    sk1 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[1] + k), w, sk1);
                    sk2 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[2] + k), w, sk2);
                    sk3 = _mm256_fmadd_ps(_mm256_broadcast_ss(z_arr[3] + k), w, sk3);
                }
                out0 = logits8_to_probs5_avx2(sk0);
                out1 = logits8_to_probs5_avx2(sk1);
                out2 = logits8_to_probs5_avx2(sk2);
                out3 = logits8_to_probs5_avx2(sk3);
                return;
            }
        }
#endif
        out0 = eval_from_h0_raw(h0_0, head_idx);
        out1 = eval_from_h0_raw(h0_1, head_idx);
        out2 = eval_from_h0_raw(h0_2, head_idx);
        out3 = eval_from_h0_raw(h0_3, head_idx);
    }

    static inline void qgemv_u8_i8(
        const QuantLinear& ql, const uint8_t* __restrict x_u8,
        float* __restrict dst, bool add_to_dst, bool apply_relu)
    {
        const int in_dim = ql.in_dim;
        const int out_dim = ql.out_dim;
        const int n4 = in_dim >> 2;
        const int8_t* __restrict wp = ql.w_packed.data();
        const float* __restrict sc = ql.scale.data();
        const float* __restrict bs = ql.bias.data();
#if defined(BGBOT_HNFL_AVX2)
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256 zero = _mm256_setzero_ps();
        const int32_t* __restrict x32 = reinterpret_cast<const int32_t*>(x_u8);
        int j = 0;
        for (; j + 63 < out_dim; j += 64) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            for (int k4 = 0; k4 < n4; ++k4) {
                const __m256i vx = _mm256_set1_epi32(x32[k4]);
                const int8_t* r = wp + (k4 * out_dim + j) * 4;
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r))),       ones16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 32))),  ones16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 64))),  ones16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 96))),  ones16));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 128))), ones16));
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 160))), ones16));
                a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 192))), ones16));
                a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 224))), ones16));
            }
            __m256i accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            for (int t = 0; t < 8; ++t) {
                const int off = j + t * 8;
                __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(accs[t]), _mm256_loadu_ps(sc + off), _mm256_loadu_ps(bs + off));
                if (add_to_dst) f = _mm256_add_ps(f, _mm256_loadu_ps(dst + off));
                if (apply_relu) f = _mm256_max_ps(f, zero);
                _mm256_storeu_ps(dst + off, f);
            }
        }
        if (j + 47 < out_dim && (out_dim - j) == 48) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256(), a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            for (int k4 = 0; k4 < n4; ++k4) {
                const __m256i vx = _mm256_set1_epi32(x32[k4]);
                const int8_t* r = wp + (k4 * out_dim + j) * 4;
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r))),       ones16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 32))),  ones16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 64))),  ones16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 96))),  ones16));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 128))), ones16));
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 160))), ones16));
            }
            __m256i accs[6] = {a0, a1, a2, a3, a4, a5};
            for (int t = 0; t < 6; ++t) {
                const int off = j + t * 8;
                __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(accs[t]), _mm256_loadu_ps(sc + off), _mm256_loadu_ps(bs + off));
                if (add_to_dst) f = _mm256_add_ps(f, _mm256_loadu_ps(dst + off));
                if (apply_relu) f = _mm256_max_ps(f, zero);
                _mm256_storeu_ps(dst + off, f);
            }
            j += 48;
        }
        for (; j + 31 < out_dim; j += 32) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            for (int k4 = 0; k4 < n4; ++k4) {
                const __m256i vx = _mm256_set1_epi32(x32[k4]);
                const int8_t* r = wp + (k4 * out_dim + j) * 4;
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r))),      ones16));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 32))), ones16));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 64))), ones16));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 96))), ones16));
            }
            __m256i accs[4] = {a0, a1, a2, a3};
            for (int t = 0; t < 4; ++t) {
                const int off = j + t * 8;
                __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(accs[t]), _mm256_loadu_ps(sc + off), _mm256_loadu_ps(bs + off));
                if (add_to_dst) f = _mm256_add_ps(f, _mm256_loadu_ps(dst + off));
                if (apply_relu) f = _mm256_max_ps(f, zero);
                _mm256_storeu_ps(dst + off, f);
            }
        }
        for (; j < out_dim; j += 8) {
            __m256i a0 = _mm256_setzero_si256();
            for (int k4 = 0; k4 < n4; ++k4) {
                const __m256i vx = _mm256_set1_epi32(x32[k4]);
                const int8_t* r = wp + (k4 * out_dim + j) * 4;
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r))), ones16));
            }
            __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_loadu_ps(sc + j), _mm256_loadu_ps(bs + j));
            if (add_to_dst) f = _mm256_add_ps(f, _mm256_loadu_ps(dst + j));
            if (apply_relu) f = _mm256_max_ps(f, zero);
            _mm256_storeu_ps(dst + j, f);
        }
#else
        for (int o = 0; o < out_dim; ++o) {
            int32_t acc = 0;
            for (int k4 = 0; k4 < n4; ++k4) {
                const int8_t* w4 = wp + (k4 * out_dim + o) * 4;
                const uint8_t* x4 = x_u8 + (k4 << 2);
                acc += static_cast<int32_t>(x4[0]) * w4[0]
                     + static_cast<int32_t>(x4[1]) * w4[1]
                     + static_cast<int32_t>(x4[2]) * w4[2]
                     + static_cast<int32_t>(x4[3]) * w4[3];
            }
            float val = bs[o] + sc[o] * static_cast<float>(acc);
            if (add_to_dst) val += dst[o];
            if (apply_relu) val = (std::max)(0.0f, val);
            dst[o] = val;
        }
#endif
    }

    static inline void quantize_f32_to_u8_127(const float* __restrict src, uint8_t* __restrict dst, int n, float mul_scale) {
#if defined(BGBOT_HNFL_AVX2)
        const __m256 vm = _mm256_set1_ps(mul_scale);
        const __m256 zf = _mm256_setzero_ps();
        const __m256 hi = _mm256_set1_ps(127.0f);
        int j = 0;
        for (; j + 31 < n; j += 32) {
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + j),      vm), zf), hi));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + j + 8),  vm), zf), hi));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + j + 16), vm), zf), hi));
            const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src + j + 24), vm), zf), hi));
            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            const __m256i u8  = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j), u8);
        }
        for (; j < n; ++j) {
            const float v = std::clamp(src[j] * mul_scale, 0.0f, 127.0f);
            dst[j] = static_cast<uint8_t>(std::nearbyint(v));
        }
#else
        for (int j = 0; j < n; ++j) {
            const float v = std::clamp(src[j] * mul_scale, 0.0f, 127.0f);
            dst[j] = static_cast<uint8_t>(std::nearbyint(v));
        }
#endif
    }

    inline std::array<float, NUM_OUTPUTS> eval_from_qstem_raw(
        const int16_t* __restrict qstem, int head_idx = 0) const
    {
        const int S = stem_pairs_;
        alignas(32) uint8_t h0_u8[512];
#if defined(BGBOT_HNFL_AVX2)
        const __m256i z16 = _mm256_setzero_si256();
        const __m256i c4080 = _mm256_set1_epi16(4080);
        int j = 0;
        for (; j + 31 < S; j += 32) {
            __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qstem + j)),          z16), c4080);
            __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qstem + j + 16)),     z16), c4080);
            __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qstem + S + j)),      z16), c4080);
            __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qstem + S + j + 16)), z16), c4080);
            __m256i p0 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u0, 3), _mm256_slli_epi16(v0, 2)), 7);
            __m256i p1 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u1, 3), _mm256_slli_epi16(v1, 2)), 7);
            __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(h0_u8 + j), pk);
        }
        for (; j < S; j += 16) {
            __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qstem + j)),     z16), c4080);
            __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qstem + S + j)), z16), c4080);
            __m256i p0 = _mm256_srli_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(u0, 3), _mm256_slli_epi16(v0, 2)), 7);
            __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, z16), 0xD8);
            _mm_store_si128(reinterpret_cast<__m128i*>(h0_u8 + j), _mm256_castsi256_si128(pk));
        }
#else
        for (int j = 0; j < S; ++j) {
            const int16_t u = std::clamp<int16_t>(qstem[j], 0, 4080);
            const int16_t v = std::clamp<int16_t>(qstem[S + j], 0, 4080);
            const int16_t p = mulhrs_q15_scalar(static_cast<int16_t>(u << 3), static_cast<int16_t>(v << 2));
            h0_u8[j] = static_cast<uint8_t>(p >> 7);
        }
#endif
        return eval_from_h0_u8_raw(h0_u8, head_idx);
    }

    inline std::array<float, NUM_OUTPUTS> eval_from_h0_u8_raw(
        const uint8_t* __restrict h0_u8, int head_idx = 0) const
    {
        const auto& qh = qheads_[(head_idx >= 0 && head_idx < n_heads_) ? head_idx : 0];
        const int B = bottleneck_;
        alignas(32) float logits8[8];
        qgemv_u8_i8(qh.q_skip, h0_u8, logits8, false, false);
        if (B > 0) {
            alignas(32) float z_f32[256];
            alignas(32) uint8_t z_u8[256];
            alignas(32) float uv_f32[512];
            alignas(32) float g_f32[256];
            alignas(32) uint8_t g_u8[256];
            qgemv_u8_i8(qh.q_down, h0_u8, z_f32, false, true);
            for (int b = 0; b < n_blocks_; ++b) {
                quantize_f32_to_u8_127(z_f32, z_u8, B, 63.5f);
                qgemv_u8_i8(qh.blocks[b].q_gate, z_u8, uv_f32, false, false);
#if defined(BGBOT_HNFL_AVX2)
                const __m256 zf = _mm256_setzero_ps();
                const __m256 two = _mm256_set1_ps(2.0f);
                const __m256 qtr = _mm256_set1_ps(0.25f);
                for (int k = 0; k < B; k += 8) {
                    const __m256 uc = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(uv_f32 + k), zf), two);
                    const __m256 vc = _mm256_min_ps(_mm256_max_ps(_mm256_load_ps(uv_f32 + B + k), zf), two);
                    _mm256_store_ps(g_f32 + k, _mm256_mul_ps(qtr, _mm256_mul_ps(uc, vc)));
                }
#else
                for (int k = 0; k < B; ++k) {
                    const float uc = std::clamp(uv_f32[k], 0.0f, 2.0f);
                    const float vc = std::clamp(uv_f32[B + k], 0.0f, 2.0f);
                    g_f32[k] = 0.25f * uc * vc;
                }
#endif
                quantize_f32_to_u8_127(g_f32, g_u8, B, 127.0f);
                qgemv_u8_i8(qh.blocks[b].q_proj, g_u8, z_f32, true, false);
            }
            quantize_f32_to_u8_127(z_f32, z_u8, B, 63.5f);
            qgemv_u8_i8(qh.q_out, z_u8, logits8, true, false);
        }

        float mlog = logits8[0];
        for (int o = 1; o < 6; ++o) if (logits8[o] > mlog) mlog = logits8[o];
#if defined(BGBOT_HNFL_AVX2)
        logits8[6] = mlog - 88.0f;
        logits8[7] = mlog - 88.0f;
        __m256 vp = exp256_ps(_mm256_sub_ps(_mm256_load_ps(logits8), _mm256_set1_ps(mlog)));
        alignas(32) float p6[8];
        _mm256_store_ps(p6, vp);
#else
        float p6[6];
        for (int o = 0; o < 6; ++o) p6[o] = std::exp(logits8[o] - mlog);
#endif
        const float inv = 1.0f / (p6[0] + p6[1] + p6[2] + p6[3] + p6[4] + p6[5]);
        const float q0 = p6[0] * inv;
        const float q1 = p6[1] * inv;
        const float q2 = p6[2] * inv;
        const float q4 = p6[4] * inv;
        const float q5 = p6[5] * inv;
        return {q0 + q1 + q2, q0 + q1, q0, q4 + q5, q5};
    }

private:
    bool is_quantized_ = false;
    int n_globals_ = 0;
    int stem_pairs_ = 96;
    int stem_width_ = 192;
    int bottleneck_ = 32;
    int n_blocks_ = 1;
    int n_heads_ = 1;
    bool classify_regime27_ = false;

    std::vector<float> e_table_; // [808, stem_width_]
    std::vector<float> w0_T_;    // [n_globals_, stem_width_]
    std::vector<float> b0_;      // [stem_width_]
    std::vector<Head> heads_;

    std::vector<int16_t> e_table_q_; // [808, stem_width_]
    std::vector<int16_t> w0_T_q_;    // [n_globals_, stem_width_]
    std::vector<int16_t> b0_q_;      // [stem_width_]
    std::vector<QuantHead> qheads_;

#if defined(BGBOT_HNFL_AVX2)
    static inline __m256 exp256_ps(__m256 x) {
        x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f)),
                          _mm256_set1_ps(-87.3365447505531f));
        const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
        __m256 fx = _mm256_fmadd_ps(x, log2ef, _mm256_set1_ps(0.5f));
        __m256 flr = _mm256_floor_ps(fx);
        x = _mm256_fnmadd_ps(flr, _mm256_set1_ps(0.693359375f), x);
        x = _mm256_fnmadd_ps(flr, _mm256_set1_ps(-2.12194440e-4f), x);

        __m256 y = _mm256_set1_ps(1.9875691500e-4f);
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
        y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));

        __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(flr), _mm256_set1_epi32(0x7f));
        __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
        return _mm256_mul_ps(y, pow2n);
    }
#endif

    static inline void add_vec_simd(float* __restrict dst, const float* __restrict src, int n) {
#if defined(BGBOT_HNFL_AVX2)
        int j = 0;
        for (; j + 31 < n; j += 32) {
            _mm256_storeu_ps(dst + j,      _mm256_add_ps(_mm256_loadu_ps(dst + j),      _mm256_loadu_ps(src + j)));
            _mm256_storeu_ps(dst + j + 8,  _mm256_add_ps(_mm256_loadu_ps(dst + j + 8),  _mm256_loadu_ps(src + j + 8)));
            _mm256_storeu_ps(dst + j + 16, _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), _mm256_loadu_ps(src + j + 16)));
            _mm256_storeu_ps(dst + j + 24, _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), _mm256_loadu_ps(src + j + 24)));
        }
        for (; j < n; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j)));
        }
#elif defined(BGBOT_HNFL_NEON)
        int j = 0;
        for (; j + 15 < n; j += 16) {
            vst1q_f32(dst + j,      vaddq_f32(vld1q_f32(dst + j),      vld1q_f32(src + j)));
            vst1q_f32(dst + j + 4,  vaddq_f32(vld1q_f32(dst + j + 4),  vld1q_f32(src + j + 4)));
            vst1q_f32(dst + j + 8,  vaddq_f32(vld1q_f32(dst + j + 8),  vld1q_f32(src + j + 8)));
            vst1q_f32(dst + j + 12, vaddq_f32(vld1q_f32(dst + j + 12), vld1q_f32(src + j + 12)));
        }
        for (; j < n; j += 4) {
            vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vld1q_f32(src + j)));
        }
#else
        for (int j = 0; j < n; ++j) dst[j] += src[j];
#endif
    }

    static inline void add_diff_vec_simd(float* __restrict dst, const float* __restrict add_src,
                                         const float* __restrict sub_src, int n)
    {
#if defined(BGBOT_HNFL_AVX2)
        int j = 0;
        for (; j + 31 < n; j += 32) {
            _mm256_storeu_ps(dst + j,      _mm256_add_ps(_mm256_loadu_ps(dst + j),      _mm256_sub_ps(_mm256_loadu_ps(add_src + j),      _mm256_loadu_ps(sub_src + j))));
            _mm256_storeu_ps(dst + j + 8,  _mm256_add_ps(_mm256_loadu_ps(dst + j + 8),  _mm256_sub_ps(_mm256_loadu_ps(add_src + j + 8),  _mm256_loadu_ps(sub_src + j + 8))));
            _mm256_storeu_ps(dst + j + 16, _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), _mm256_sub_ps(_mm256_loadu_ps(add_src + j + 16), _mm256_loadu_ps(sub_src + j + 16))));
            _mm256_storeu_ps(dst + j + 24, _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), _mm256_sub_ps(_mm256_loadu_ps(add_src + j + 24), _mm256_loadu_ps(sub_src + j + 24))));
        }
        for (; j < n; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_sub_ps(_mm256_loadu_ps(add_src + j), _mm256_loadu_ps(sub_src + j))));
        }
#elif defined(BGBOT_HNFL_NEON)
        int j = 0;
        for (; j + 15 < n; j += 16) {
            vst1q_f32(dst + j,      vaddq_f32(vld1q_f32(dst + j),      vsubq_f32(vld1q_f32(add_src + j),      vld1q_f32(sub_src + j))));
            vst1q_f32(dst + j + 4,  vaddq_f32(vld1q_f32(dst + j + 4),  vsubq_f32(vld1q_f32(add_src + j + 4),  vld1q_f32(sub_src + j + 4))));
            vst1q_f32(dst + j + 8,  vaddq_f32(vld1q_f32(dst + j + 8),  vsubq_f32(vld1q_f32(add_src + j + 8),  vld1q_f32(sub_src + j + 8))));
            vst1q_f32(dst + j + 12, vaddq_f32(vld1q_f32(dst + j + 12), vsubq_f32(vld1q_f32(add_src + j + 12), vld1q_f32(sub_src + j + 12))));
        }
        for (; j < n; j += 4) {
            vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vsubq_f32(vld1q_f32(add_src + j), vld1q_f32(sub_src + j))));
        }
#else
        for (int j = 0; j < n; ++j) dst[j] += add_src[j] - sub_src[j];
#endif
    }

    static inline void accumulate_sparse_cols_simd(
        const float* __restrict W_T, int width,
        const int* __restrict cols, const float* __restrict vals, int count,
        float* __restrict dst)
    {
#if defined(BGBOT_HNFL_AVX2)
        int j = 0;
        for (; j + 63 < width; j += 64) {
            __m256 a0 = _mm256_loadu_ps(dst + j);
            __m256 a1 = _mm256_loadu_ps(dst + j + 8);
            __m256 a2 = _mm256_loadu_ps(dst + j + 16);
            __m256 a3 = _mm256_loadu_ps(dst + j + 24);
            __m256 a4 = _mm256_loadu_ps(dst + j + 32);
            __m256 a5 = _mm256_loadu_ps(dst + j + 40);
            __m256 a6 = _mm256_loadu_ps(dst + j + 48);
            __m256 a7 = _mm256_loadu_ps(dst + j + 56);
            for (int c = 0; c < count; ++c) {
                const __m256 v = _mm256_broadcast_ss(vals + c);
                const float* w = W_T + cols[c] * width + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 56), a7);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
            _mm256_storeu_ps(dst + j + 32, a4);
            _mm256_storeu_ps(dst + j + 40, a5);
            _mm256_storeu_ps(dst + j + 48, a6);
            _mm256_storeu_ps(dst + j + 56, a7);
        }
        for (; j + 31 < width; j += 32) {
            __m256 a0 = _mm256_loadu_ps(dst + j);
            __m256 a1 = _mm256_loadu_ps(dst + j + 8);
            __m256 a2 = _mm256_loadu_ps(dst + j + 16);
            __m256 a3 = _mm256_loadu_ps(dst + j + 24);
            for (int c = 0; c < count; ++c) {
                const __m256 v = _mm256_broadcast_ss(vals + c);
                const float* w = W_T + cols[c] * width + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
        }
        for (; j < width; j += 8) {
            __m256 a0 = _mm256_loadu_ps(dst + j);
            for (int c = 0; c < count; ++c) {
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(vals + c), _mm256_loadu_ps(W_T + cols[c] * width + j), a0);
            }
            _mm256_storeu_ps(dst + j, a0);
        }
#elif defined(BGBOT_HNFL_NEON)
        int j = 0;
        for (; j + 15 < width; j += 16) {
            float32x4_t a0 = vld1q_f32(dst + j);
            float32x4_t a1 = vld1q_f32(dst + j + 4);
            float32x4_t a2 = vld1q_f32(dst + j + 8);
            float32x4_t a3 = vld1q_f32(dst + j + 12);
            for (int c = 0; c < count; ++c) {
                const float32x4_t v = vdupq_n_f32(vals[c]);
                const float* w = W_T + cols[c] * width + j;
                a0 = vfmaq_f32(a0, v, vld1q_f32(w));
                a1 = vfmaq_f32(a1, v, vld1q_f32(w + 4));
                a2 = vfmaq_f32(a2, v, vld1q_f32(w + 8));
                a3 = vfmaq_f32(a3, v, vld1q_f32(w + 12));
            }
            vst1q_f32(dst + j,      a0);
            vst1q_f32(dst + j + 4,  a1);
            vst1q_f32(dst + j + 8,  a2);
            vst1q_f32(dst + j + 12, a3);
        }
        for (; j < width; j += 4) {
            float32x4_t a0 = vld1q_f32(dst + j);
            for (int c = 0; c < count; ++c) {
                a0 = vfmaq_f32(a0, vdupq_n_f32(vals[c]), vld1q_f32(W_T + cols[c] * width + j));
            }
            vst1q_f32(dst + j, a0);
        }
#else
        for (int c = 0; c < count; ++c) {
            const float* w0 = W_T + cols[c] * width;
            const float v0 = vals[c];
            for (int j = 0; j < width; ++j) dst[j] += v0 * w0[j];
        }
#endif
    }

    static inline void gemv_colmajor_reg_simd(
        const float* __restrict W_T, const float* __restrict bias,
        const float* __restrict x, int in_dim, int out_dim,
        float* __restrict dst, bool apply_relu, bool add_to_dst)
    {
#if defined(BGBOT_HNFL_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        // Fast single-pass register-tiled specialization for out_dim == 48 (6 YMM regs, B=24 w_gate)
        if (out_dim == 48) {
            __m256 a0 = _mm256_loadu_ps(bias);
            __m256 a1 = _mm256_loadu_ps(bias + 8);
            __m256 a2 = _mm256_loadu_ps(bias + 16);
            __m256 a3 = _mm256_loadu_ps(bias + 24);
            __m256 a4 = _mm256_loadu_ps(bias + 32);
            __m256 a5 = _mm256_loadu_ps(bias + 40);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(dst + 24));
                a4 = _mm256_add_ps(a4, _mm256_loadu_ps(dst + 32));
                a5 = _mm256_add_ps(a5, _mm256_loadu_ps(dst + 40));
            }
            int k = 0;
            for (; k + 1 < in_dim; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = W_T + k * 48;
                const float* w1 = w0 + 48;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                a3 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 24), a3);
                a4 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 32), a4);
                a5 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 40), a5);
                a0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      a0);
                a1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), a2);
                a3 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 24), a3);
                a4 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 32), a4);
                a5 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 40), a5);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * 48;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 40), a5);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero); a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero); a3 = _mm256_max_ps(a3, zero);
                a4 = _mm256_max_ps(a4, zero); a5 = _mm256_max_ps(a5, zero);
            }
            _mm256_storeu_ps(dst,      a0); _mm256_storeu_ps(dst + 8,  a1);
            _mm256_storeu_ps(dst + 16, a2); _mm256_storeu_ps(dst + 24, a3);
            _mm256_storeu_ps(dst + 32, a4); _mm256_storeu_ps(dst + 40, a5);
            return;
        }
        // Fast single-pass register-tiled specialization for out_dim == 24 (3 YMM regs, B=24 w_down/w_proj)
        if (out_dim == 24) {
            __m256 a0 = _mm256_loadu_ps(bias);
            __m256 a1 = _mm256_loadu_ps(bias + 8);
            __m256 a2 = _mm256_loadu_ps(bias + 16);
            __m256 b0 = _mm256_setzero_ps();
            __m256 b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps();
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + 16));
            }
            int k = 0;
            for (; k + 1 < in_dim; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = W_T + k * 24;
                const float* w1 = w0 + 24;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                b0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      b0);
                b1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  b1);
                b2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), b2);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * 24;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
            }
            a0 = _mm256_add_ps(a0, b0);
            a1 = _mm256_add_ps(a1, b1);
            a2 = _mm256_add_ps(a2, b2);
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero);
                a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero);
            }
            _mm256_storeu_ps(dst,      a0);
            _mm256_storeu_ps(dst + 8,  a1);
            _mm256_storeu_ps(dst + 16, a2);
            return;
        }
        // Fast single-pass dual-bank 8-YMM specialization for out_dim == 32 (B=32 w_down/w_proj):
        // hides Raptor Lake / Zen 4-cycle FMA latency across two accumulator banks (a0..a3 + b0..b3).
        if (out_dim == 32) {
            __m256 a0 = _mm256_loadu_ps(bias);
            __m256 a1 = _mm256_loadu_ps(bias + 8);
            __m256 a2 = _mm256_loadu_ps(bias + 16);
            __m256 a3 = _mm256_loadu_ps(bias + 24);
            __m256 b0 = _mm256_setzero_ps();
            __m256 b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps();
            __m256 b3 = _mm256_setzero_ps();
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(dst + 24));
            }
            int k = 0;
            for (; k + 1 < in_dim; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = W_T + k * 32;
                const float* w1 = w0 + 32;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                a3 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 24), a3);
                b0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      b0);
                b1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  b1);
                b2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), b2);
                b3 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 24), b3);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * 32;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 24), a3);
            }
            a0 = _mm256_add_ps(a0, b0);
            a1 = _mm256_add_ps(a1, b1);
            a2 = _mm256_add_ps(a2, b2);
            a3 = _mm256_add_ps(a3, b3);
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero); a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero); a3 = _mm256_max_ps(a3, zero);
            }
            _mm256_storeu_ps(dst,      a0); _mm256_storeu_ps(dst + 8,  a1);
            _mm256_storeu_ps(dst + 16, a2); _mm256_storeu_ps(dst + 24, a3);
            return;
        }
        int j = 0;
        for (; j + 63 < out_dim; j += 64) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            __m256 a1 = _mm256_loadu_ps(bias + j + 8);
            __m256 a2 = _mm256_loadu_ps(bias + j + 16);
            __m256 a3 = _mm256_loadu_ps(bias + j + 24);
            __m256 a4 = _mm256_loadu_ps(bias + j + 32);
            __m256 a5 = _mm256_loadu_ps(bias + j + 40);
            __m256 a6 = _mm256_loadu_ps(bias + j + 48);
            __m256 a7 = _mm256_loadu_ps(bias + j + 56);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + j + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + j + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(dst + j + 24));
                a4 = _mm256_add_ps(a4, _mm256_loadu_ps(dst + j + 32));
                a5 = _mm256_add_ps(a5, _mm256_loadu_ps(dst + j + 40));
                a6 = _mm256_add_ps(a6, _mm256_loadu_ps(dst + j + 48));
                a7 = _mm256_add_ps(a7, _mm256_loadu_ps(dst + j + 56));
            }
            int k = 0;
            for (; k + 1 < in_dim; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = W_T + k * out_dim + j;
                const float* w1 = w0 + out_dim;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                a3 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 24), a3);
                a4 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 32), a4);
                a5 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 40), a5);
                a6 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 48), a6);
                a7 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 56), a7);
                a0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      a0);
                a1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), a2);
                a3 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 24), a3);
                a4 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 32), a4);
                a5 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 40), a5);
                a6 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 48), a6);
                a7 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 56), a7);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * out_dim + j;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 56), a7);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero); a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero); a3 = _mm256_max_ps(a3, zero);
                a4 = _mm256_max_ps(a4, zero); a5 = _mm256_max_ps(a5, zero);
                a6 = _mm256_max_ps(a6, zero); a7 = _mm256_max_ps(a7, zero);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
            _mm256_storeu_ps(dst + j + 32, a4);
            _mm256_storeu_ps(dst + j + 40, a5);
            _mm256_storeu_ps(dst + j + 48, a6);
            _mm256_storeu_ps(dst + j + 56, a7);
        }
        for (; j + 31 < out_dim; j += 32) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            __m256 a1 = _mm256_loadu_ps(bias + j + 8);
            __m256 a2 = _mm256_loadu_ps(bias + j + 16);
            __m256 a3 = _mm256_loadu_ps(bias + j + 24);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + j + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + j + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(dst + j + 24));
            }
            int k = 0;
            for (; k + 1 < in_dim; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = W_T + k * out_dim + j;
                const float* w1 = w0 + out_dim;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                a3 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 24), a3);
                a0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      a0);
                a1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), a2);
                a3 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 24), a3);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * out_dim + j;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 24), a3);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero); a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero); a3 = _mm256_max_ps(a3, zero);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
        }
        for (; j + 15 < out_dim; j += 16) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            __m256 a1 = _mm256_loadu_ps(bias + j + 8);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + j + 8));
            }
            int k = 0;
            for (; k + 3 < in_dim; k += 4) {
                const float* w0 = W_T + k * out_dim + j;
                const float* w1 = w0 + out_dim;
                const float* w2 = w1 + out_dim;
                const float* w3 = w2 + out_dim;
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const __m256 vx2 = _mm256_broadcast_ss(x + k + 2);
                const __m256 vx3 = _mm256_broadcast_ss(x + k + 3);
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),     a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8), a1);
                a0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),     a0);
                a1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8), a1);
                a0 = _mm256_fmadd_ps(vx2, _mm256_loadu_ps(w2),     a0);
                a1 = _mm256_fmadd_ps(vx2, _mm256_loadu_ps(w2 + 8), a1);
                a0 = _mm256_fmadd_ps(vx3, _mm256_loadu_ps(w3),     a0);
                a1 = _mm256_fmadd_ps(vx3, _mm256_loadu_ps(w3 + 8), a1);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * out_dim + j;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),     a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8), a1);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero);
                a1 = _mm256_max_ps(a1, zero);
            }
            _mm256_storeu_ps(dst + j,     a0);
            _mm256_storeu_ps(dst + j + 8, a1);
        }
        for (; j < out_dim; j += 8) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            if (add_to_dst) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
            for (int k = 0; k < in_dim; ++k) {
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(x + k), _mm256_loadu_ps(W_T + k * out_dim + j), a0);
            }
            if (apply_relu) a0 = _mm256_max_ps(a0, zero);
            _mm256_storeu_ps(dst + j, a0);
        }
#elif defined(BGBOT_HNFL_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 15 < out_dim; j += 16) {
            float32x4_t a0 = vld1q_f32(bias + j);
            float32x4_t a1 = vld1q_f32(bias + j + 4);
            float32x4_t a2 = vld1q_f32(bias + j + 8);
            float32x4_t a3 = vld1q_f32(bias + j + 12);
            if (add_to_dst) {
                a0 = vaddq_f32(a0, vld1q_f32(dst + j));
                a1 = vaddq_f32(a1, vld1q_f32(dst + j + 4));
                a2 = vaddq_f32(a2, vld1q_f32(dst + j + 8));
                a3 = vaddq_f32(a3, vld1q_f32(dst + j + 12));
            }
            for (int k = 0; k < in_dim; ++k) {
                const float32x4_t vx = vdupq_n_f32(x[k]);
                const float* w = W_T + k * out_dim + j;
                a0 = vfmaq_f32(a0, vx, vld1q_f32(w));
                a1 = vfmaq_f32(a1, vx, vld1q_f32(w + 4));
                a2 = vfmaq_f32(a2, vx, vld1q_f32(w + 8));
                a3 = vfmaq_f32(a3, vx, vld1q_f32(w + 12));
            }
            if (apply_relu) {
                a0 = vmaxq_f32(a0, zero);
                a1 = vmaxq_f32(a1, zero);
                a2 = vmaxq_f32(a2, zero);
                a3 = vmaxq_f32(a3, zero);
            }
            vst1q_f32(dst + j,      a0);
            vst1q_f32(dst + j + 4,  a1);
            vst1q_f32(dst + j + 8,  a2);
            vst1q_f32(dst + j + 12, a3);
        }
        for (; j < out_dim; j += 4) {
            float32x4_t a0 = vld1q_f32(bias + j);
            if (add_to_dst) a0 = vaddq_f32(a0, vld1q_f32(dst + j));
            for (int k = 0; k < in_dim; ++k) {
                a0 = vfmaq_f32(a0, vdupq_n_f32(x[k]), vld1q_f32(W_T + k * out_dim + j));
            }
            if (apply_relu) a0 = vmaxq_f32(a0, zero);
            vst1q_f32(dst + j, a0);
        }
#else
        for (int j = 0; j < out_dim; ++j) {
            float acc = bias[j] + (add_to_dst ? dst[j] : 0.0f);
            for (int k = 0; k < in_dim; ++k) acc += x[k] * W_T[k * out_dim + j];
            dst[j] = apply_relu ? (std::max)(0.0f, acc) : acc;
        }
#endif
    }

    static inline void run_block_fp32_reg_simd(const ResBlock& blk, int d, float* __restrict x) {
#if defined(BGBOT_HNFL_AVX2)
        if (d == 24) {
            const __m256 zero = _mm256_setzero_ps();
            const float* bg = blk.b_gate.data();
            const float* wg = blk.w_gate_T.data();
            __m256 a0 = _mm256_loadu_ps(bg);
            __m256 a1 = _mm256_loadu_ps(bg + 8);
            __m256 a2 = _mm256_loadu_ps(bg + 16);
            __m256 a3 = _mm256_loadu_ps(bg + 24);
            __m256 a4 = _mm256_loadu_ps(bg + 32);
            __m256 a5 = _mm256_loadu_ps(bg + 40);
            __m256 b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero;
            for (int k = 0; k < 24; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = wg + k * 48;
                const float* w1 = w0 + 48;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                a3 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 24), a3);
                a4 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 32), a4);
                a5 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 40), a5);
                b0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      b0);
                b1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  b1);
                b2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), b2);
                b3 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 24), b3);
                b4 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 32), b4);
                b5 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 40), b5);
            }
            alignas(32) float g[24];
            _mm256_store_ps(g,      _mm256_mul_ps(_mm256_max_ps(_mm256_add_ps(a0, b0), zero), _mm256_add_ps(a3, b3)));
            _mm256_store_ps(g + 8,  _mm256_mul_ps(_mm256_max_ps(_mm256_add_ps(a1, b1), zero), _mm256_add_ps(a4, b4)));
            _mm256_store_ps(g + 16, _mm256_mul_ps(_mm256_max_ps(_mm256_add_ps(a2, b2), zero), _mm256_add_ps(a5, b5)));
            gemv_colmajor_reg_simd(blk.w_proj_T.data(), blk.b_proj.data(), g, 24, 24, x, false, true);
            return;
        }
#endif
        alignas(32) float uv[512];
        gemv_colmajor_reg_simd(blk.w_gate_T.data(), blk.b_gate.data(), x, d, 2 * d, uv, false, false);
        alignas(32) float g[256];
#if defined(BGBOT_HNFL_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < d; j += 8) {
            __m256 u = _mm256_max_ps(_mm256_load_ps(uv + j), zero);
            __m256 v = _mm256_load_ps(uv + d + j);
            _mm256_store_ps(g + j, _mm256_mul_ps(u, v));
        }
#elif defined(BGBOT_HNFL_NEON)
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int j = 0; j < d; j += 4) {
            float32x4_t u = vmaxq_f32(vld1q_f32(uv + j), zero);
            float32x4_t v = vld1q_f32(uv + d + j);
            vst1q_f32(g + j, vmulq_f32(u, v));
        }
#else
        for (int j = 0; j < d; ++j) g[j] = (std::max)(0.0f, uv[j]) * uv[d + j];
#endif
        gemv_colmajor_reg_simd(blk.w_proj_T.data(), blk.b_proj.data(), g, d, d, x, false, true);
    }
};

} // namespace bgbot

#include "bgbot/cubeful_nnue.h"

namespace bgbot {

// ============================================================================
// Stage 12 / PC-DOVN Strategy: HybridNNUE-Funnel (+ optional .pcfn Direct Cubeful Net)
// ============================================================================
class HybridFunnelStrategy : public Strategy {
public:
    HybridFunnelStrategy(const std::string& race_path,
                         const std::string& contact_path,
                         CubeVigModel cube_vig = CubeVigModel::BranchNet,
                         const std::string& pcfn_path = "")
        : cube_vig_(cube_vig)
    {
        init_from_paths(race_path, contact_path, pcfn_path);
    }

    HybridFunnelStrategy(const std::vector<std::string>& weight_paths,
                         const std::vector<int>& /*hidden_sizes*/ = {},
                         CubeVigModel cube_vig = CubeVigModel::BranchNet)
        : cube_vig_(cube_vig)
    {
        if (weight_paths.size() != 2 && weight_paths.size() != 3) {
            throw std::invalid_argument(
                "HybridFunnelStrategy expects 2 or 3 weight paths ([purerace.hnfl, contact.hnfl, optional cubeful.pcfn]), got " +
                std::to_string(weight_paths.size()));
        }
        init_from_paths(weight_paths[0], weight_paths[1],
                        weight_paths.size() == 3 ? weight_paths[2] : std::string());
    }

    CubeVigModel cube_vig_model() const override { return cube_vig_; }
    bool is_stage12_funnel() const override { return true; }
    uint64_t eval_identity() const override {
        return Strategy::eval_identity() ^ (cfg_epoch_ * 0x9e3779b97f4a7c15ULL);
    }

    bool has_pc_dovn() const { return pc_dovn_ != nullptr && cube_vig_ == CubeVigModel::BranchNet; }
    bool has_pc_dovn_weights() const { return pc_dovn_ != nullptr; }
    const PcDovnModel* pc_dovn() const { return pc_dovn_.get(); }

    bool keep_cubeful_in_rollout_trials() const { return has_pc_dovn() && keep_in_rollout_trials_; }
    void set_keep_in_rollout_trials(bool v) { keep_in_rollout_trials_ = v; ++cfg_epoch_; }

    bool score_film_enabled() const {
        if (!pc_dovn_) return false;
        return (score_film_override_ >= 0) ? (score_film_override_ != 0) : pc_dovn_->has_score_film_weights();
    }
    void set_score_film_enabled(bool v) { score_film_override_ = v ? 1 : 0; ++cfg_epoch_; }

    bool canonical_1ply_checker() const {
        return (canonical_1ply_override_ >= 0)
            ? (canonical_1ply_override_ != 0)
            : (pc_dovn_ ? pc_dovn_->default_canonical_1ply_checker() : false);
    }
    void set_canonical_1ply_checker(bool v) { canonical_1ply_override_ = v ? 1 : 0; ++cfg_epoch_; }

    PcRoutingMode active_routing_mode() const {
        if (routing_mode_override_ >= 0) return static_cast<PcRoutingMode>(routing_mode_override_);
        return pc_dovn_ ? pc_dovn_->routing_mode() : PcRoutingMode::Hard20H;
    }
    void set_routing_mode_override(int mode) { routing_mode_override_ = mode; ++cfg_epoch_; }

    // Clone only the evaluator policy (shares race_net_, contact_net_, pc_dovn_ with zero weight copy).
    std::shared_ptr<HybridFunnelStrategy> with_janowski_vig() const {
        auto sibling = std::make_shared<HybridFunnelStrategy>(*this);
        sibling->cube_vig_ = CubeVigModel::Janowski;
        return sibling;
    }

    const HybridNNUENet& race_net() const { return *race_net_; }
    const HybridNNUENet& contact_net() const { return *contact_net_; }
    bool has_backgame_net() const { return backgame_net_ != nullptr; }
    const HybridNNUENet& backgame_net() const { return *backgame_net_; }
    const HybridNNUENet* backgame_net_ptr() const { return backgame_net_.get(); }

    inline bool is_backgame_head(int contact_head) const {
        return backgame_net_ != nullptr && contact_head >= 13;
    }

    inline int local_head_for(int contact_head) const {
        return is_backgame_head(contact_head) ? (contact_head - 13) : contact_head;
    }

    inline const HybridNNUENet& net_for_contact_head(int contact_head) const {
        return is_backgame_head(contact_head) ? *backgame_net_ : *contact_net_;
    }

    inline int total_contact_heads() const {
        return contact_net_->n_heads() + (backgame_net_ ? backgame_net_->n_heads() : 0);
    }

    // Settle mathematically certain next-roll opponent bearoffs on post-move boards
    // so cubeless and cubeful 1P endpoints share identical exact terminal awards.
    static inline int certain_opp_award_post_move(const Board& b) {
        const int opp_off = opponent_borne_off(b);
        if (opp_off < 13 || b[0] != 0) return 0;
        if (opp_off == 13 && b[24] != -2) return 0;
        if (opp_off == 14 && b[24] != -1
            && !(b[23] == -1 && b[24] <= 1)
            && !(b[22] == -1 && b[23] <= 1 && b[24] <= 1)) return 0;
        if (opp_off != 13 && opp_off != 14) return 0;
        if (player_borne_off(b) > 0) return 1;
        bool p_in_opp_home = false;
        for (int pt = 19; pt <= 24; ++pt) {
            if (b[pt] > 0) { p_in_opp_home = true; break; }
        }
        return (b[25] != 0 || p_in_opp_home) ? 3 : 2;
    }

    void bound_nn_probs(std::array<float, NUM_OUTPUTS>& probs, const Board& board) const {
        const int award = certain_opp_award_post_move(board);
        if (award != 0) {
            probs = terminal_probs(static_cast<GameResult>(-award));
            return;
        }
        clamp_probs_to_board(probs, board);
    }

    inline int head_for_contact(const Board& b) const {
        const int nh = total_contact_heads();
        if (nh <= 1) return 0;
        if (nh <= 6) return hnfl_detail::classify_contact_regime6(b);
        if (nh >= 27) return hnfl_detail::classify_contact_regime27(b);
        return hnfl_detail::classify_contact_regime20(b);
    }

    // Unified index: 0 = PureRace, 1..n_heads = contact specialist head + 1
    inline int head_index_for(const Board& b) const {
        return is_race(b) ? 0 : (1 + head_for_contact(b));
    }

    // Root-pinning: pins entire N-ply search trees rooted in a Snake position
    // to the Contain/Snake head (5 on 6-head layout, 18 on 20/27-head layout).
    int root_pin_for(const Board& root) const override {
        if (root_pinned_.empty() || is_race(root)) return -1;
        const int tot_nh = total_contact_heads();
        const int snake_head = (tot_nh >= 20) ? 18 : 5;
        if (tot_nh >= 6 && snake_category(root)) {
            if (std::find(root_pinned_.begin(), root_pinned_.end(), snake_head) != root_pinned_.end()) {
                return snake_head;
            }
        }
        return -1;
    }

    void set_root_pinned(std::vector<int> indices) { root_pinned_ = std::move(indices); }
    const std::vector<int>& root_pinned() const { return root_pinned_; }

    std::array<float, NUM_OUTPUTS> probs_with_contact_head(const Board& board, int contact_head) const {
        return evaluate_probs_routed(board, false, contact_head);
    }

    std::array<float, NUM_OUTPUTS> probs_with_head_index(const Board& board, int idx) const {
        if (idx <= 0 || is_race(board)) return evaluate_probs_routed(board, true, 0);
        return evaluate_probs_routed(board, false, idx - 1);
    }

    // Fast 1-ply batch candidate evaluator: evaluates all candidates incrementally from `pre_move_board`
    // using the parent's head for mover probabilities AND simultaneously computes canonical endpoint
    // probabilities from the exact same stem (~40 ns extra when crossing a plan boundary!).
    template <typename BearoffT>
    inline void evaluate_1ply_candidates_with_canonical(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        const BearoffT* bearoff_db,
        std::array<float, NUM_OUTPUTS>* mover_probs_out,
        std::array<float, NUM_OUTPUTS>* canonical_probs_out) const
    {
        const int n = static_cast<int>(candidates.size());
        if (n <= 0) return;

        const bool pre_race = is_race(pre_move_board);
        const bool canon_only = canonical_1ply_checker() || (active_routing_mode() != PcRoutingMode::Hard20H);
        const int parent_cont_head = (pre_race || canon_only) ? -1 : head_for_contact(pre_move_board);
        const bool cache_vig = (cube_vig_ == CubeVigModel::BranchNet);
        const bool cache_race_vig = cache_vig && has_pc_dovn() && pc_dovn_->has_race_spline();
        const PcRoutingMode rmode = active_routing_mode();

        bool has_race_base = false;
        bool has_cont_base = false;
        bool has_bg_base = false;
        alignas(32) float race_stem[1024], race_inp[160];
        alignas(32) float cont_stem[1024], cont_inp[160];
        alignas(32) float bg_stem[1024], bg_inp[160];

        for (int i = 0; i < n; ++i) {
            const Board& ep = candidates[i];
            if (bearoff_db && bearoff_db->is_bearoff(ep)) {
                auto p = bearoff_db->lookup_probs(ep, /*post_move=*/true);
                mover_probs_out[i] = p;
                canonical_probs_out[i] = p;
                continue;
            }
            const auto gr = check_game_over(ep);
            if (gr != GameResult::NOT_OVER) {
                auto p = terminal_probs(gr);
                mover_probs_out[i] = p;
                canonical_probs_out[i] = p;
                continue;
            }
            if (is_race(ep)) {
                if (!has_race_base) {
                    race_net_->save_stem_base(pre_move_board, race_stem, race_inp, false);
                    has_race_base = true;
                }
                auto p = race_net_->forward_board_delta(ep, pre_move_board, race_stem, race_inp, 0, cache_race_vig);
                bound_nn_probs(p, ep);
                mover_probs_out[i] = p;
                canonical_probs_out[i] = p;
            } else if (!backgame_net_) {
                if (!has_cont_base) {
                    contact_net_->save_stem_base(pre_move_board, cont_stem, cont_inp, false);
                    has_cont_base = true;
                }
                if (rmode != PcRoutingMode::Hard20H) {
                    alignas(32) float h0_ep[256];
                    contact_net_->forward_board_delta(
                        ep, pre_move_board, cont_stem, cont_inp, -1, true, nullptr, nullptr, h0_ep);
                    const float* h0_p = nullptr;
                    const float* g44_p = nullptr;
                    get_post_move_h0_and_g44_ptrs(ep, h0_p, g44_p);
                    auto p = eval_contact_smooth_h0(ep, h0_p, g44_p, -1);
                    bound_nn_probs(p, ep);
                    mover_probs_out[i] = p;
                    canonical_probs_out[i] = p;
                } else {
                    std::array<float, NUM_OUTPUTS> canon{};
                    auto p = contact_net_->forward_board_delta(
                        ep, pre_move_board, cont_stem, cont_inp,
                        parent_cont_head, cache_vig, nullptr, canon_only ? nullptr : &canon);
                    bound_nn_probs(p, ep);
                    if (canon_only) {
                        canon = p;
                    } else {
                        bound_nn_probs(canon, ep);
                    }
                    mover_probs_out[i] = p;
                    canonical_probs_out[i] = canon;
                }
            } else {
                const auto ensure_sub_base = [&](bool want_bg) -> std::pair<float*, float*> {
                    if (want_bg) {
                        if (!has_bg_base) {
                            backgame_net_->save_stem_base(pre_move_board, bg_stem, bg_inp, false);
                            has_bg_base = true;
                        }
                        return {bg_stem, bg_inp};
                    }
                    if (!has_cont_base) {
                        contact_net_->save_stem_base(pre_move_board, cont_stem, cont_inp, false);
                        has_cont_base = true;
                    }
                    return {cont_stem, cont_inp};
                };

                std::array<float, NUM_OUTPUTS> p{}, canon{};
                if (parent_cont_head >= 0 && !is_backgame_head(parent_cont_head)) {
                    // Fast fused single-pass path on 96.9% of contact rolls: compute h0 + canon_h from O(diff_pts) meta!
                    auto [st_p, in_p] = ensure_sub_base(false);
                    int canon_h = parent_cont_head;
                    alignas(32) float h0_tmp[512];
                    contact_net_->forward_board_delta(
                        ep, pre_move_board, st_p, in_p, parent_cont_head, cache_vig, &canon_h, nullptr, h0_tmp);
                    p = contact_net_->eval_from_h0_raw(h0_tmp, parent_cont_head);
                    if (!is_backgame_head(canon_h)) {
                        canon = (canon_h == parent_cont_head)
                            ? p
                            : contact_net_->eval_from_h0_raw(h0_tmp, canon_h);
                    } else {
                        auto [cst, cinp] = ensure_sub_base(true);
                        canon = backgame_net_->forward_board_delta(
                            ep, pre_move_board, cst, cinp, local_head_for(canon_h), cache_vig);
                    }
                } else {
                    const int canon_h = head_for_contact(ep);
                    const int mover_h = (parent_cont_head >= 0) ? parent_cont_head : canon_h;
                    const bool mover_bg = is_backgame_head(mover_h);
                    const bool canon_bg = is_backgame_head(canon_h);
                    if (mover_bg == canon_bg) {
                        const HybridNNUENet& net = mover_bg ? *backgame_net_ : *contact_net_;
                        auto [st_p, in_p] = ensure_sub_base(mover_bg);
                        const int lm = local_head_for(mover_h);
                        const int lc = local_head_for(canon_h);
                        if (lm == lc) {
                            p = canon = net.forward_board_delta(
                                ep, pre_move_board, st_p, in_p, lm, cache_vig);
                        } else {
                            alignas(32) float h0_tmp[512];
                            net.forward_board_delta(
                                ep, pre_move_board, st_p, in_p, lm, cache_vig, nullptr, nullptr, h0_tmp);
                            p = net.eval_from_h0_raw(h0_tmp, lm);
                            canon = net.eval_from_h0_raw(h0_tmp, lc);
                        }
                    } else {
                        const HybridNNUENet& mnet = mover_bg ? *backgame_net_ : *contact_net_;
                        const HybridNNUENet& cnet = canon_bg ? *backgame_net_ : *contact_net_;
                        auto [mst, minp] = ensure_sub_base(mover_bg);
                        auto [cst, cinp] = ensure_sub_base(canon_bg);
                        p = mnet.forward_board_delta(
                            ep, pre_move_board, mst, minp, local_head_for(mover_h), false);
                        canon = cnet.forward_board_delta(
                            ep, pre_move_board, cst, cinp, local_head_for(canon_h), cache_vig);
                    }
                }
                bound_nn_probs(p, ep);
                bound_nn_probs(canon, ep);
                mover_probs_out[i] = p;
                canonical_probs_out[i] = canon;
            }
        }
    }

    // Zero-recompute O(1) lookup of post-move (h0[160], g44[44]) already computed by contact_net_
    // right before every cube-vig evaluation (~3 ns pointer hit; falls back to full compute on miss).
    inline void get_post_move_h0_and_g44_ptrs(
        const Board& post_move_board,
        const float*& h0_ptr,
        const float*& g44_ptr) const
    {
        const HybridNNUENet* cnet = contact_net_.get();
        if (const auto* hit = cnet->lookup_h0_cache(post_move_board)) {
            h0_ptr = hit->h0;
            g44_ptr = hit->g44;
            return;
        }
        alignas(32) float h0_tmp[256];
        alignas(32) float g44_tmp[48];
        cnet->compute_h0_and_g44(post_move_board, h0_tmp, g44_tmp);
        if (const auto* saved = cnet->record_h0_cache(post_move_board, g44_tmp, h0_tmp)) {
            h0_ptr = saved->h0;
            g44_ptr = saved->g44;
            return;
        }
        alignas(32) static thread_local float h0_fb[256];
        alignas(32) static thread_local float g44_fb[48];
        std::memcpy(h0_fb, h0_tmp, cnet->stem_pairs() * sizeof(float));
        std::memcpy(g44_fb, g44_tmp, hnfl_detail::CONTACT44_GLOBALS * sizeof(float));
        h0_ptr = h0_fb;
        g44_ptr = g44_fb;
    }

    inline void get_h0_and_g44(const Board& post_move_board, float* __restrict h0_out,
                               float* __restrict g44_out) const
    {
        const float* h0_p = nullptr;
        const float* g44_p = nullptr;
        get_post_move_h0_and_g44_ptrs(post_move_board, h0_p, g44_p);
        std::memcpy(h0_out, h0_p, contact_net_->stem_pairs() * sizeof(float));
        std::memcpy(g44_out, g44_p, hnfl_detail::CONTACT44_GLOBALS * sizeof(float));
    }

    inline void get_post_move_race_h0_and_g6_ptrs(
        const Board& post_move_board,
        const float*& h0_ptr,
        const float*& g6_ptr) const
    {
        const HybridNNUENet* rnet = race_net_.get();
        if (const auto* hit = rnet->lookup_h0_cache(post_move_board)) {
            h0_ptr = hit->h0;
            g6_ptr = hit->g44;
            return;
        }
        alignas(32) float h0_tmp[256];
        alignas(32) float g6_tmp[48]{};
        rnet->compute_h0_and_g44(post_move_board, h0_tmp, g6_tmp);
        if (const auto* saved = rnet->record_h0_cache(post_move_board, g6_tmp, h0_tmp)) {
            h0_ptr = saved->h0;
            g6_ptr = saved->g44;
            return;
        }
        alignas(32) static thread_local float r_h0_fb[256];
        alignas(32) static thread_local float r_g6_fb[16];
        std::memcpy(r_h0_fb, h0_tmp, rnet->stem_pairs() * sizeof(float));
        std::memcpy(r_g6_fb, g6_tmp, hnfl_detail::RACE6_GLOBALS * sizeof(float));
        h0_ptr = r_h0_fb;
        g6_ptr = r_g6_fb;
    }

    // Apply Score-FiLM tilt to post-move mover probabilities when nonstandard score/Jacoby incentives apply.
    inline void apply_post_move_score_film(
        const Board& post_move_board,
        std::array<float, NUM_OUTPUTS>& mover_probs,
        const CubeInfo& mover_ci) const
    {
        if (!score_film_enabled() || is_race(post_move_board)) return;
        if (check_game_over(post_move_board) != GameResult::NOT_OVER) return;
        if (certain_opp_award_post_move(post_move_board) != 0) return;
        const auto& film = pc_dovn_->get_compiled_score_film(mover_ci);
        if (!film.active) return;
        const float* h0_p = nullptr;
        const float* g44_p = nullptr;
        get_post_move_h0_and_g44_ptrs(post_move_board, h0_p, g44_p);
        pc_dovn_->apply_score_film_tilt(mover_probs, h0_p, g44_p, film);
        clamp_probs_to_board(mover_probs, post_move_board);
    }

    // Direct PC-DOVN pre-roll cubeful evaluation (~25 ns total from cached h0 + ~6 ns/branch OptionSpline16)
    inline FittedCubeVig evaluate_pc_dovn_cube(
        const Board& roller_board,
        const std::array<float, NUM_OUTPUTS>& raw_roller_probs,
        const CubeInfo& roller_ci,
        bool need_take,
        ridge_detail::BoardFacts& facts) const
    {
        const GameResult over = check_game_over(roller_board);
        if (over != GameResult::NOT_OVER ||
            ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board)) != 0)
        {
            alignas(32) float dummy_ub[16]{};
            return pc_dovn_->evaluate_cube_vig(roller_board, raw_roller_probs, roller_ci, need_take, dummy_ub, facts);
        }

        const Board post_b = flip(roller_board);
        const bool race = is_race(roller_board);
        alignas(32) float u_B[16];
        std::array<float, NUM_OUTPUTS> eff_roller_probs = raw_roller_probs;

        if (!race) {
            const float* h0_p = nullptr;
            const float* g44_p = nullptr;
            get_post_move_h0_and_g44_ptrs(post_b, h0_p, g44_p);
            pc_dovn_->compute_u_board_contact(h0_p, g44_p, u_B);
            if (score_film_enabled()) {
                const auto& film = pc_dovn_->get_compiled_score_film(flip_cube_perspective(roller_ci));
                if (film.active) {
                    auto mover_p = invert_probs(raw_roller_probs);
                    pc_dovn_->apply_score_film_tilt(mover_p, h0_p, g44_p, film);
                    clamp_probs_to_board(mover_p, post_b);
                    eff_roller_probs = invert_probs(mover_p);
                }
            }
        } else {
            const float* h0_r = nullptr;
            const float* g6_p = nullptr;
            get_post_move_race_h0_and_g6_ptrs(post_b, h0_r, g6_p);
            pc_dovn_->compute_u_board_race(h0_r, g6_p, u_B);
        }
        return pc_dovn_->evaluate_cube_vig(roller_board, eff_roller_probs, roller_ci, need_take, u_B, facts);
    }

    inline std::array<float, NUM_OUTPUTS> eval_contact_smooth_h0(
        const Board& b, const float* __restrict h0, const float* __restrict g44, int explicit_head_idx) const
    {
        if (explicit_head_idx >= 0) {
            return contact_net_->eval_from_h0_raw(h0, explicit_head_idx);
        }
        const PcRoutingMode rmode = active_routing_mode();
        if (rmode == PcRoutingMode::MarginBlend20H && contact_net_->n_heads() >= 20) {
            int h1 = 0, h2 = 0;
            float alpha = 0.0f;
            hnfl_detail::classify_contact_regime20_margin_blend(b, h1, h2, alpha);
            auto p1 = contact_net_->eval_from_h0_raw(h0, h1);
            if (alpha <= 1e-5f || h1 == h2) return p1;
            auto p2 = contact_net_->eval_from_h0_raw(h0, h2);
            const float w1 = 1.0f - alpha;
            for (int k = 0; k < NUM_OUTPUTS; ++k) p1[k] = w1 * p1[k] + alpha * p2[k];
            return p1;
        }
        if (rmode == PcRoutingMode::SoftExpertsNH && pc_dovn_) {
            const int nh = (std::min)(contact_net_->n_heads(), static_cast<int>(pc_dovn_->header().n_contact_heads));
            float weights[32];
            pc_dovn_->compute_soft_expert_weights(h0, g44, weights);
            std::array<float, NUM_OUTPUTS> acc{};
            float w_sum = 0.f;
            for (int h = 0; h < nh; ++h) {
                if (weights[h] < 0.015f) continue;
                auto ph = contact_net_->eval_from_h0_raw(h0, h);
                for (int k = 0; k < NUM_OUTPUTS; ++k) acc[k] += weights[h] * ph[k];
                w_sum += weights[h];
            }
            if (w_sum > 1e-6f) {
                const float inv = 1.0f / w_sum;
                for (int k = 0; k < NUM_OUTPUTS; ++k) acc[k] *= inv;
                return acc;
            }
        }
        return contact_net_->eval_from_h0_raw(h0, head_for_contact(b));
    }

    double evaluate(const Board& board, bool pre_move_is_race) const override {
        auto probs = evaluate_probs(board, pre_move_is_race);
        return compute_equity(probs);
    }

    std::array<float, NUM_OUTPUTS> evaluate_probs(
        const Board& board, bool /*pre_move_is_race*/) const override
    {
        return evaluate_probs_routed(board, is_race(board), -1);
    }

    std::array<float, NUM_OUTPUTS> evaluate_probs(
        const Board& board, const Board& pre_move_board) const override
    {
        if (is_race(board)) {
            return evaluate_probs_routed(board, true, 0);
        }
        if (canonical_1ply_checker() || active_routing_mode() != PcRoutingMode::Hard20H) {
            return evaluate_probs_routed(board, false, -1);
        }
        const int h_idx = is_race(pre_move_board)
                        ? head_for_contact(board)
                        : head_for_contact(pre_move_board);
        return evaluate_probs_routed(board, false, h_idx);
    }

    int best_move_index(const std::vector<Board>& candidates,
                        bool /*pre_move_is_race*/) const override
    {
        const int n = static_cast<int>(candidates.size());
        if (n <= 1) return 0;
        double eqs_stack[128];
        std::vector<double> eqs_heap;
        double* eqs = (n <= 128) ? eqs_stack : (eqs_heap.resize(n), eqs_heap.data());
        return batch_evaluate_candidates_equity(candidates, candidates[0], eqs);
    }

    int best_move_index(const std::vector<Board>& candidates,
                        const Board& pre_move_board) const override
    {
        const int n = static_cast<int>(candidates.size());
        if (n <= 1) return 0;
        double eqs_stack[128];
        std::vector<double> eqs_heap;
        double* eqs = (n <= 128) ? eqs_stack : (eqs_heap.resize(n), eqs_heap.data());
        return batch_evaluate_candidates_equity(candidates, pre_move_board, eqs);
    }

    int evaluate_candidates_equity(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities) const override
    {
        return batch_evaluate_candidates_equity(candidates, pre_move_board, equities);
    }

    int batch_evaluate_candidates_equity(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities) const override
    {
        return batch_evaluate_candidates_equity_probs(candidates, pre_move_board, equities, nullptr);
    }

    int batch_evaluate_candidates_equity_probs(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities,
        std::array<float, NUM_OUTPUTS>* probs_out) const override
    {
        return eval_candidates_cached_impl(candidates, pre_move_board, equities, probs_out, nullptr);
    }

    int batch_evaluate_candidates_best_prob(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities,
        std::array<float, NUM_OUTPUTS>* best_probs_out) const override
    {
        return eval_candidates_cached_impl(candidates, pre_move_board, equities, nullptr, best_probs_out);
    }

    void evaluate_indexed_candidates_probs(
        const std::vector<Board>& cands,
        const int* idxs,
        int n,
        const Board& node_board,
        uint64_t node_id,
        int node_depth,
        std::array<float, NUM_OUTPUTS>* out,
        int pinned = -1) const override
    {
        if (n <= 0) return;

        struct SearchDepthSlot {
            const HybridNNUENet* race_ptr = nullptr;
            const HybridNNUENet* cont_ptr = nullptr;
            const HybridNNUENet* bg_ptr = nullptr;
            uint64_t cont_node_id = 0;
            uint64_t bg_node_id = 0;
            uint64_t race_node_id = 0;
            uint64_t node_tag_id = 0;
            bool node_is_bg = false;
            alignas(32) float cont_stem[1024];
            alignas(32) float cont_inp[160];
            alignas(32) float bg_stem[1024];
            alignas(32) float bg_inp[160];
            alignas(32) float race_stem[1024];
            alignas(32) float race_inp[160];
        };
        static thread_local std::vector<SearchDepthSlot> tls_depths;
        if (static_cast<int>(tls_depths.size()) <= node_depth) {
            tls_depths.resize(node_depth + 1);
        }
        auto& slot = tls_depths[node_depth];
        if (slot.race_ptr != race_net_.get() || slot.cont_ptr != contact_net_.get() ||
            slot.bg_ptr != backgame_net_.get()) {
            slot.race_ptr = race_net_.get();
            slot.cont_ptr = contact_net_.get();
            slot.bg_ptr = backgame_net_.get();
            slot.cont_node_id = 0;
            slot.bg_node_id = 0;
            slot.race_node_id = 0;
            slot.node_tag_id = 0;
        }
        if (backgame_net_ && slot.node_tag_id != node_id) {
            slot.node_tag_id = node_id;
            slot.node_is_bg = (pinned >= 0)
                ? is_backgame_head(pinned)
                : (!is_race(node_board) && is_backgame_head(head_for_contact(node_board)));
        }

        const bool save_vig = (cube_vig_ == CubeVigModel::BranchNet);
        const bool save_race_vig = save_vig && has_pc_dovn() && pc_dovn_->has_race_spline();
        const PcRoutingMode rmode = active_routing_mode();
        const bool bg_ok = (!backgame_net_ || (!backgame_net_->is_quantized() && backgame_net_->stem_pairs() <= 256));
        if (n >= 4 && !race_net_->is_quantized() && !contact_net_->is_quantized() &&
            race_net_->stem_pairs() <= 256 && contact_net_->stem_pairs() <= 256 && bg_ok &&
            (rmode == PcRoutingMode::Hard20H || pinned >= 0))
        {
            alignas(32) float h0_tile[16][256];
            int race_slots[16], race_cidx[16];
            int cont_slots[16], cont_cidx[16], cont_heads[16];
            int bg_slots[16], bg_cidx[16], bg_heads[16];

            for (int ts = 0; ts < n; ts += 16) {
                const int te = (ts + 16 < n) ? (ts + 16) : n;
                int n_race = 0, n_cont = 0, n_bg = 0;

                // Pass 1: Compute all stem deltas -> h0_tile (keeps e_table & w0_T hot in L1D without Head eviction!)
                for (int j = ts; j < te; ++j) {
                    const int slot_k = j - ts;
                    const int idx = idxs[j];
                    const Board& c = cands[idx];
                    if (is_race(c)) {
                        if (slot.race_node_id != node_id) {
                            race_net_->save_stem_base(node_board, slot.race_stem, slot.race_inp);
                            slot.race_node_id = node_id;
                        }
                        race_net_->forward_board_delta(
                            c, node_board, slot.race_stem, slot.race_inp, 0, save_race_vig, nullptr, nullptr, h0_tile[slot_k]);
                        race_slots[n_race] = slot_k;
                        race_cidx[n_race++] = idx;
                    } else if (!backgame_net_) {
                        if (slot.cont_node_id != node_id) {
                            contact_net_->save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                            slot.cont_node_id = node_id;
                        }
                        int h_res = pinned;
                        contact_net_->forward_board_delta(
                            c, node_board, slot.cont_stem, slot.cont_inp, pinned, save_vig,
                            (pinned < 0) ? &h_res : nullptr, nullptr, h0_tile[slot_k]);
                        cont_slots[n_cont] = slot_k;
                        cont_cidx[n_cont] = idx;
                        cont_heads[n_cont++] = h_res;
                    } else if (pinned < 0 && !slot.node_is_bg) {
                        // Zero-overhead single-pass delta + regime classification on 96.9% of 2-ply leaves!
                        if (slot.cont_node_id != node_id) {
                            contact_net_->save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                            slot.cont_node_id = node_id;
                        }
                        int h_global = 0;
                        contact_net_->forward_board_delta(
                            c, node_board, slot.cont_stem, slot.cont_inp, -1, save_vig,
                            &h_global, nullptr, h0_tile[slot_k]);
                        if (!is_backgame_head(h_global)) {
                            cont_slots[n_cont] = slot_k;
                            cont_cidx[n_cont] = idx;
                            cont_heads[n_cont++] = h_global;
                        } else {
                            if (slot.bg_node_id != node_id) {
                                backgame_net_->save_stem_base(node_board, slot.bg_stem, slot.bg_inp);
                                slot.bg_node_id = node_id;
                            }
                            const int h_local = local_head_for(h_global);
                            backgame_net_->forward_board_delta(
                                c, node_board, slot.bg_stem, slot.bg_inp, h_local, save_vig,
                                nullptr, nullptr, h0_tile[slot_k]);
                            bg_slots[n_bg] = slot_k;
                            bg_cidx[n_bg] = idx;
                            bg_heads[n_bg++] = h_local;
                        }
                    } else {
                        const int h_global = (pinned >= 0) ? pinned : head_for_contact(c);
                        const int h_local = local_head_for(h_global);
                        if (is_backgame_head(h_global)) {
                            if (slot.bg_node_id != node_id) {
                                backgame_net_->save_stem_base(node_board, slot.bg_stem, slot.bg_inp);
                                slot.bg_node_id = node_id;
                            }
                            backgame_net_->forward_board_delta(
                                c, node_board, slot.bg_stem, slot.bg_inp, h_local, save_vig,
                                nullptr, nullptr, h0_tile[slot_k]);
                            bg_slots[n_bg] = slot_k;
                            bg_cidx[n_bg] = idx;
                            bg_heads[n_bg++] = h_local;
                        } else {
                            if (slot.cont_node_id != node_id) {
                                contact_net_->save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                                slot.cont_node_id = node_id;
                            }
                            contact_net_->forward_board_delta(
                                c, node_board, slot.cont_stem, slot.cont_inp, h_local, save_vig,
                                nullptr, nullptr, h0_tile[slot_k]);
                            cont_slots[n_cont] = slot_k;
                            cont_cidx[n_cont] = idx;
                            cont_heads[n_cont++] = h_local;
                        }
                    }
                }

                // Pass 2a: 4-way register-blocked PureRace head evaluation
                int r = 0;
                for (; r + 3 < n_race; r += 4) {
                    race_net_->eval_from_h0_batch4(
                        h0_tile[race_slots[r]], h0_tile[race_slots[r + 1]],
                        h0_tile[race_slots[r + 2]], h0_tile[race_slots[r + 3]],
                        0,
                        out[race_cidx[r]], out[race_cidx[r + 1]],
                        out[race_cidx[r + 2]], out[race_cidx[r + 3]]);
                }
                for (; r < n_race; ++r) {
                    out[race_cidx[r]] = race_net_->eval_from_h0_raw(h0_tile[race_slots[r]], 0);
                }
                for (int k = 0; k < n_race; ++k) {
                    bound_nn_probs(out[race_cidx[k]], cands[race_cidx[k]]);
                }

                // Pass 2b/2c: Group contact & backgame candidates by head and run 4-way register-blocked heads
                const auto eval_grouped_batch4 = [&](const HybridNNUENet& net, int count,
                                                     int* slots_arr, int* cidx_arr, int* heads_arr) {
                    if (count <= 0) return;
                    bool all_same = true;
                    const int h_first = heads_arr[0];
                    for (int k = 1; k < count; ++k) {
                        if (heads_arr[k] != h_first) { all_same = false; break; }
                    }
                    if (!all_same) {
                        for (int a = 1; a < count; ++a) {
                            const int kh = heads_arr[a], ks = slots_arr[a], kc = cidx_arr[a];
                            int b = a - 1;
                            while (b >= 0 && heads_arr[b] > kh) {
                                heads_arr[b + 1] = heads_arr[b];
                                slots_arr[b + 1] = slots_arr[b];
                                cidx_arr[b + 1] = cidx_arr[b];
                                --b;
                            }
                            heads_arr[b + 1] = kh;
                            slots_arr[b + 1] = ks;
                            cidx_arr[b + 1] = kc;
                        }
                    }
                    int k = 0;
                    while (k < count) {
                        const int h_cur = heads_arr[k];
                        int e = k + 1;
                        while (e < count && heads_arr[e] == h_cur) ++e;
                        for (; k + 3 < e; k += 4) {
                            net.eval_from_h0_batch4(
                                h0_tile[slots_arr[k]], h0_tile[slots_arr[k + 1]],
                                h0_tile[slots_arr[k + 2]], h0_tile[slots_arr[k + 3]],
                                h_cur,
                                out[cidx_arr[k]], out[cidx_arr[k + 1]],
                                out[cidx_arr[k + 2]], out[cidx_arr[k + 3]]);
                        }
                        for (; k < e; ++k) {
                            out[cidx_arr[k]] = net.eval_from_h0_raw(h0_tile[slots_arr[k]], h_cur);
                        }
                    }
                    for (int m = 0; m < count; ++m) {
                        bound_nn_probs(out[cidx_arr[m]], cands[cidx_arr[m]]);
                    }
                };
                eval_grouped_batch4(*contact_net_, n_cont, cont_slots, cont_cidx, cont_heads);
                if (n_bg > 0 && backgame_net_) {
                    eval_grouped_batch4(*backgame_net_, n_bg, bg_slots, bg_cidx, bg_heads);
                }
            }
            return;
        }

        for (int j = 0; j < n; ++j) {
            const int idx = idxs[j];
            const Board& c = cands[idx];
            if (is_race(c)) {
                if (slot.race_node_id != node_id) {
                    race_net_->save_stem_base(node_board, slot.race_stem, slot.race_inp);
                    slot.race_node_id = node_id;
                }
                out[idx] = race_net_->forward_board_delta(
                    c, node_board, slot.race_stem, slot.race_inp, 0, save_race_vig);
            } else if (!backgame_net_) {
                if (slot.cont_node_id != node_id) {
                    contact_net_->save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                    slot.cont_node_id = node_id;
                }
                if (pinned < 0 && rmode != PcRoutingMode::Hard20H) {
                    alignas(32) float h0_c[256];
                    contact_net_->forward_board_delta(
                        c, node_board, slot.cont_stem, slot.cont_inp, -1, true, nullptr, nullptr, h0_c);
                    const float* h0_p = nullptr;
                    const float* g44_p = nullptr;
                    get_post_move_h0_and_g44_ptrs(c, h0_p, g44_p);
                    out[idx] = eval_contact_smooth_h0(c, h0_p, g44_p, -1);
                } else {
                    out[idx] = contact_net_->forward_board_delta(
                        c, node_board, slot.cont_stem, slot.cont_inp, pinned, save_vig);
                }
            } else if (pinned < 0 && !slot.node_is_bg && !contact_net_->is_quantized()) {
                if (slot.cont_node_id != node_id) {
                    contact_net_->save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                    slot.cont_node_id = node_id;
                }
                int h_global = 0;
                alignas(32) float h0_tmp[512];
                contact_net_->forward_board_delta(
                    c, node_board, slot.cont_stem, slot.cont_inp, -1, save_vig, &h_global, nullptr, h0_tmp);
                if (!is_backgame_head(h_global)) {
                    out[idx] = contact_net_->eval_from_h0_raw(h0_tmp, h_global);
                } else {
                    if (slot.bg_node_id != node_id) {
                        backgame_net_->save_stem_base(node_board, slot.bg_stem, slot.bg_inp);
                        slot.bg_node_id = node_id;
                    }
                    out[idx] = backgame_net_->forward_board_delta(
                        c, node_board, slot.bg_stem, slot.bg_inp, local_head_for(h_global), save_vig);
                }
            } else {
                const int h_global = (pinned >= 0) ? pinned : head_for_contact(c);
                const int h_local = local_head_for(h_global);
                if (is_backgame_head(h_global)) {
                    if (slot.bg_node_id != node_id) {
                        backgame_net_->save_stem_base(node_board, slot.bg_stem, slot.bg_inp);
                        slot.bg_node_id = node_id;
                    }
                    out[idx] = backgame_net_->forward_board_delta(
                        c, node_board, slot.bg_stem, slot.bg_inp, h_local, save_vig);
                } else {
                    if (slot.cont_node_id != node_id) {
                        contact_net_->save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                        slot.cont_node_id = node_id;
                    }
                    out[idx] = contact_net_->forward_board_delta(
                        c, node_board, slot.cont_stem, slot.cont_inp, h_local, save_vig);
                }
            }
            bound_nn_probs(out[idx], c);
        }
    }

private:
    std::shared_ptr<const HybridNNUENet> race_net_;
    std::shared_ptr<const HybridNNUENet> contact_net_;
    std::shared_ptr<const HybridNNUENet> backgame_net_;
    std::shared_ptr<const PcDovnModel> pc_dovn_;
    CubeVigModel cube_vig_ = CubeVigModel::BranchNet;
    std::vector<int> root_pinned_;
    bool keep_in_rollout_trials_ = true;
    int score_film_override_ = -1;
    int canonical_1ply_override_ = -1;
    int routing_mode_override_ = -1;
    uint64_t cfg_epoch_ = 0;

    void init_from_paths(const std::string& race_path, const std::string& contact_path,
                         const std::string& pcfn_path = "") {
        init_escape_tables();
        auto r = std::make_shared<HybridNNUENet>();
        r->load(race_path);
        race_net_ = std::move(r);

        std::ifstream cf(contact_path, std::ios::binary);
        if (!cf) throw std::runtime_error("Cannot open HybridNNUE file: " + contact_path);
        uint32_t peek_magic = 0;
        cf.read(reinterpret_cast<char*>(&peek_magic), 4);
        if (!cf) throw std::runtime_error("Truncated HybridNNUE file: " + contact_path);

        auto c = std::make_shared<HybridNNUENet>();
        if (peek_magic == HybridNNUENet::HNF2_MAGIC) {
            auto bg = std::make_shared<HybridNNUENet>();
            c->load_stream(cf, contact_path);
            bg->load_stream(cf, contact_path);
            if (c->n_heads() != 13) {
                throw std::runtime_error("HNF2 contact block must have 13 standard heads (0..12) in " + contact_path);
            }
            c->set_classify_regime27((c->n_heads() + bg->n_heads()) >= 27);
            contact_net_ = std::move(c);
            backgame_net_ = std::move(bg);
        } else {
            cf.seekg(0);
            c->load_stream(cf, contact_path);
            contact_net_ = std::move(c);
            backgame_net_.reset();
        }

        if (!pcfn_path.empty()) {
            auto p = std::make_shared<PcDovnModel>();
            p->load(pcfn_path);
            if (static_cast<int>(p->header().cont_stem_pairs) != contact_net_->stem_pairs()) {
                throw std::runtime_error("PCFN cont_stem_pairs mismatch with contact .hnfl");
            }
            pc_dovn_ = std::move(p);
        }

        const int tot_nh = total_contact_heads();
        if (tot_nh >= 6 && !std::getenv("BGSAGE_NO_ROOT_ROUTING")) {
            if (!pc_dovn_ || pc_dovn_->routing_mode() != PcRoutingMode::SoftExpertsNH) {
                root_pinned_ = {(tot_nh >= 20) ? 18 : 5};
            }
        }
    }

    struct PreMoveCacheSlot {
        const HybridNNUENet* race_ptr = nullptr;
        const HybridNNUENet* cont_ptr = nullptr;
        const HybridNNUENet* bg_ptr = nullptr;
        Board board{};
        uint64_t stamp = 0;
        bool valid = false;
        bool pre_race = false;
        int shared_h_idx = -1;
        bool has_race = false;
        bool has_cont = false;
        bool has_bg = false;
        alignas(32) float race_stem[1024], race_inp[160];
        alignas(32) float cont_stem[1024], cont_inp[160];
        alignas(32) float bg_stem[1024], bg_inp[160];
    };

    struct PreMoveCacheRing {
        static constexpr int N_SLOTS = 8;
        std::array<PreMoveCacheSlot, N_SLOTS> slots{};
        uint64_t clock = 0;
    };

    static inline PreMoveCacheRing& tls_pm_ring() {
        static thread_local PreMoveCacheRing ring;
        return ring;
    }

    std::array<float, NUM_OUTPUTS> evaluate_probs_routed(
        const Board& board, bool route_race, int explicit_head_idx) const
    {
        GameResult res = check_game_over(board);
        if (res != GameResult::NOT_OVER) return terminal_probs(res);

        struct ThreadSlot {
            const HybridNNUENet* net_ptr = nullptr;
            int canon_head = -1;
            uint64_t stamp = 0;
            Board base{};
            alignas(32) float stem[1024];
            alignas(32) float inp[160];
        };
        static constexpr int N_TLS = 4;
        static thread_local std::array<ThreadSlot, N_TLS> tls_slots;
        static thread_local uint64_t tls_clock = 0;

        int global_h = 0;
        int canon_h = 0;
        if (!route_race) {
            if (explicit_head_idx >= 0) {
                global_h = explicit_head_idx;
                canon_h = -1;
            } else {
                canon_h = head_for_contact(board);
                global_h = canon_h;
            }
        }
        const bool use_bg = (!route_race && is_backgame_head(global_h));
        const int local_h = route_race ? 0 : local_head_for(global_h);
        const HybridNNUENet* net_p = route_race
            ? race_net_.get()
            : (use_bg ? backgame_net_.get() : contact_net_.get());
        const HybridNNUENet& net = *net_p;
        const bool cache_h0 = (cube_vig_ == CubeVigModel::BranchNet) &&
                              (!route_race || (has_pc_dovn() && pc_dovn_->has_race_spline()));
        const PcRoutingMode rmode = active_routing_mode();
        const bool smooth_cont = (!route_race && !backgame_net_ && explicit_head_idx < 0 && rmode != PcRoutingMode::Hard20H);
        std::array<float, NUM_OUTPUTS> probs;

        // 1. Exact-board hit only in 4-slot ThreadSlot cache (pure function of (board, head),
        //    strictly 0-ULP invariant across thread count and call history!)
        for (int s = 0; s < N_TLS; ++s) {
            auto& tls = tls_slots[s];
            if (tls.net_ptr != net_p || tls.base != board) continue;
            tls.stamp = ++tls_clock;
            if (smooth_cont) {
                alignas(32) float h0_loc[256];
                net.stem_to_h0(tls.stem, h0_loc);
                if (cache_h0) net.record_h0_cache(board, tls.inp, h0_loc);
                probs = eval_contact_smooth_h0(board, h0_loc, tls.inp, -1);
                bound_nn_probs(probs, board);
                return probs;
            }
            if (!route_race && canon_h >= 0) tls.canon_head = canon_h;
            probs = net.eval_from_stem_raw(tls.stem, local_h, cache_h0 ? &board : nullptr, tls.inp);
            bound_nn_probs(probs, board);
            return probs;
        }

        // 2. Cache miss: evict LRU slot in tls_slots
        int victim = 0;
        uint64_t min_st = tls_slots[0].stamp;
        for (int s = 1; s < N_TLS; ++s) {
            if (tls_slots[s].stamp < min_st) { min_st = tls_slots[s].stamp; victim = s; }
        }
        auto& tls = tls_slots[victim];
        tls.net_ptr = net_p;
        tls.canon_head = smooth_cont ? -1 : canon_h;
        tls.stamp = ++tls_clock;
        tls.base = board;
        net.save_stem_base(board, tls.stem, tls.inp, cache_h0);
        if (smooth_cont) {
            alignas(32) float h0_loc[256];
            net.stem_to_h0(tls.stem, h0_loc);
            if (cache_h0) net.record_h0_cache(board, tls.inp, h0_loc);
            probs = eval_contact_smooth_h0(board, h0_loc, tls.inp, -1);
        } else {
            probs = net.eval_from_stem_raw(tls.stem, local_h, cache_h0 ? &board : nullptr, tls.inp);
        }
        bound_nn_probs(probs, board);
        return probs;
    }

    inline int eval_candidates_cached_impl(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        double* equities,
        std::array<float, NUM_OUTPUTS>* probs_out,
        std::array<float, NUM_OUTPUTS>* best_probs_out) const
    {
        const int n = static_cast<int>(candidates.size());
        if (n == 0) return -1;

        // 8-slot MRU cache preserves parent stems across multi-ply recursion depths (2T/3T MultiPlyStrategy!)
        auto& ring = tls_pm_ring();
        int slot_idx = -1;
        int victim = 0;
        uint64_t min_st = ring.slots[0].stamp;
        for (int s = 0; s < PreMoveCacheRing::N_SLOTS; ++s) {
            const auto& sl = ring.slots[s];
            if (sl.valid && sl.race_ptr == race_net_.get() && sl.cont_ptr == contact_net_.get() &&
                sl.bg_ptr == backgame_net_.get() && sl.board == pre_move_board) {
                slot_idx = s;
                break;
            }
            if (!sl.valid) {
                victim = s;
                min_st = 0;
            } else if (sl.stamp < min_st) {
                min_st = sl.stamp;
                victim = s;
            }
        }
        if (slot_idx < 0) {
            slot_idx = victim;
            auto& pm_init = ring.slots[slot_idx];
            pm_init.race_ptr = race_net_.get();
            pm_init.cont_ptr = contact_net_.get();
            pm_init.bg_ptr = backgame_net_.get();
            pm_init.board = pre_move_board;
            pm_init.valid = true;
            pm_init.pre_race = is_race(pre_move_board);
            pm_init.shared_h_idx = pm_init.pre_race ? -1 : head_for_contact(pre_move_board);
            pm_init.has_race = false;
            pm_init.has_cont = false;
            pm_init.has_bg = false;
        }
        auto& pm = ring.slots[slot_idx];
        pm.stamp = ++ring.clock;

        double best_val = -1e30;
        int best_idx = 0;
        std::array<float, NUM_OUTPUTS> best_p{};

        const bool save_vig = (probs_out != nullptr && cube_vig_ == CubeVigModel::BranchNet);
        const bool save_race_vig = save_vig && has_pc_dovn() && pc_dovn_->has_race_spline();
        const PcRoutingMode rmode = active_routing_mode();
        const int eff_shared_h = (canonical_1ply_checker() || rmode != PcRoutingMode::Hard20H) ? -1 : pm.shared_h_idx;
        const bool bg_ok = (!backgame_net_ || (!backgame_net_->is_quantized() && backgame_net_->stem_pairs() <= 256));
        if (n >= 4 && !race_net_->is_quantized() && !contact_net_->is_quantized() &&
            race_net_->stem_pairs() <= 256 && contact_net_->stem_pairs() <= 256 && bg_ok &&
            rmode == PcRoutingMode::Hard20H)
        {
            alignas(32) float h0_tile[16][256];
            std::array<float, NUM_OUTPUTS> tile_p[16];
            int race_slots[16];
            int cont_slots[16], cont_heads[16];
            int bg_slots[16], bg_heads[16];

            for (int ts = 0; ts < n; ts += 16) {
                const int te = (ts + 16 < n) ? (ts + 16) : n;
                int n_race = 0, n_cont = 0, n_bg = 0;

                for (int i = ts; i < te; ++i) {
                    const int slot_k = i - ts;
                    const auto& c = candidates[i];
                    GameResult gr = check_game_over(c);
                    if (gr != GameResult::NOT_OVER) {
                        tile_p[slot_k] = terminal_probs(gr);
                    } else if (is_race(c)) {
                        if (!pm.has_race) {
                            race_net_->save_stem_base(pm.board, pm.race_stem, pm.race_inp);
                            pm.has_race = true;
                        }
                        race_net_->forward_board_delta(
                            c, pm.board, pm.race_stem, pm.race_inp, 0, save_race_vig, nullptr, nullptr, h0_tile[slot_k]);
                        race_slots[n_race++] = slot_k;
                    } else if (!backgame_net_) {
                        if (!pm.has_cont) {
                            contact_net_->save_stem_base(pm.board, pm.cont_stem, pm.cont_inp);
                            pm.has_cont = true;
                        }
                        int h_res = eff_shared_h;
                        contact_net_->forward_board_delta(
                            c, pm.board, pm.cont_stem, pm.cont_inp, eff_shared_h, save_vig,
                            (eff_shared_h < 0) ? &h_res : nullptr, nullptr, h0_tile[slot_k]);
                        cont_slots[n_cont] = slot_k;
                        cont_heads[n_cont++] = h_res;
                    } else {
                        const int h_global = (pm.shared_h_idx >= 0) ? pm.shared_h_idx : head_for_contact(c);
                        const int h_local = local_head_for(h_global);
                        if (is_backgame_head(h_global)) {
                            if (!pm.has_bg) {
                                backgame_net_->save_stem_base(pm.board, pm.bg_stem, pm.bg_inp);
                                pm.has_bg = true;
                            }
                            backgame_net_->forward_board_delta(
                                c, pm.board, pm.bg_stem, pm.bg_inp, h_local, save_vig,
                                nullptr, nullptr, h0_tile[slot_k]);
                            bg_slots[n_bg] = slot_k;
                            bg_heads[n_bg++] = h_local;
                        } else {
                            if (!pm.has_cont) {
                                contact_net_->save_stem_base(pm.board, pm.cont_stem, pm.cont_inp);
                                pm.has_cont = true;
                            }
                            contact_net_->forward_board_delta(
                                c, pm.board, pm.cont_stem, pm.cont_inp, h_local, save_vig,
                                nullptr, nullptr, h0_tile[slot_k]);
                            cont_slots[n_cont] = slot_k;
                            cont_heads[n_cont++] = h_local;
                        }
                    }
                }

                int r = 0;
                for (; r + 3 < n_race; r += 4) {
                    race_net_->eval_from_h0_batch4(
                        h0_tile[race_slots[r]], h0_tile[race_slots[r + 1]],
                        h0_tile[race_slots[r + 2]], h0_tile[race_slots[r + 3]],
                        0,
                        tile_p[race_slots[r]], tile_p[race_slots[r + 1]],
                        tile_p[race_slots[r + 2]], tile_p[race_slots[r + 3]]);
                }
                for (; r < n_race; ++r) {
                    tile_p[race_slots[r]] = race_net_->eval_from_h0_raw(h0_tile[race_slots[r]], 0);
                }
                for (int k = 0; k < n_race; ++k) {
                    const int sk = race_slots[k];
                    bound_nn_probs(tile_p[sk], candidates[ts + sk]);
                }

                const auto eval_tile_group = [&](const HybridNNUENet& net, int count,
                                                 int* slots_arr, int* heads_arr, bool sort_heads) {
                    if (count <= 0) return;
                    if (sort_heads) {
                        for (int a = 1; a < count; ++a) {
                            const int kh = heads_arr[a], ks = slots_arr[a];
                            int b = a - 1;
                            while (b >= 0 && heads_arr[b] > kh) {
                                heads_arr[b + 1] = heads_arr[b];
                                slots_arr[b + 1] = slots_arr[b];
                                --b;
                            }
                            heads_arr[b + 1] = kh;
                            slots_arr[b + 1] = ks;
                        }
                    }
                    int k = 0;
                    while (k < count) {
                        const int h_cur = heads_arr[k];
                        int e = k + 1;
                        while (e < count && heads_arr[e] == h_cur) ++e;
                        for (; k + 3 < e; k += 4) {
                            net.eval_from_h0_batch4(
                                h0_tile[slots_arr[k]], h0_tile[slots_arr[k + 1]],
                                h0_tile[slots_arr[k + 2]], h0_tile[slots_arr[k + 3]],
                                h_cur,
                                tile_p[slots_arr[k]], tile_p[slots_arr[k + 1]],
                                tile_p[slots_arr[k + 2]], tile_p[slots_arr[k + 3]]);
                        }
                        for (; k < e; ++k) {
                            tile_p[slots_arr[k]] = net.eval_from_h0_raw(h0_tile[slots_arr[k]], h_cur);
                        }
                    }
                    for (int m = 0; m < count; ++m) {
                        const int sk = slots_arr[m];
                        bound_nn_probs(tile_p[sk], candidates[ts + sk]);
                    }
                };
                eval_tile_group(*contact_net_, n_cont, cont_slots, cont_heads,
                                (!backgame_net_ ? (eff_shared_h < 0) : (pm.shared_h_idx < 0)));
                if (n_bg > 0 && backgame_net_) {
                    eval_tile_group(*backgame_net_, n_bg, bg_slots, bg_heads, pm.shared_h_idx < 0);
                }

                for (int i = ts; i < te; ++i) {
                    const auto& p = tile_p[i - ts];
                    if (probs_out) probs_out[i] = p;
                    const double eq = compute_equity(p);
                    if (equities) equities[i] = eq;
                    if (eq > best_val) {
                        best_val = eq;
                        best_idx = i;
                        if (best_probs_out) best_p = p;
                    }
                }
            }
            if (best_probs_out) *best_probs_out = best_p;
            return best_idx;
        }

        for (int i = 0; i < n; ++i) {
            const auto& c = candidates[i];
            GameResult gr = check_game_over(c);
            std::array<float, NUM_OUTPUTS> p;
            if (gr != GameResult::NOT_OVER) {
                p = terminal_probs(gr);
            } else if (is_race(c)) {
                if (!pm.has_race) {
                    race_net_->save_stem_base(pm.board, pm.race_stem, pm.race_inp);
                    pm.has_race = true;
                }
                p = race_net_->forward_board_delta(c, pm.board, pm.race_stem, pm.race_inp, 0, save_race_vig);
                bound_nn_probs(p, c);
            } else if (!backgame_net_) {
                if (!pm.has_cont) {
                    contact_net_->save_stem_base(pm.board, pm.cont_stem, pm.cont_inp);
                    pm.has_cont = true;
                }
                if (rmode != PcRoutingMode::Hard20H) {
                    alignas(32) float h0_c[256];
                    contact_net_->forward_board_delta(
                        c, pm.board, pm.cont_stem, pm.cont_inp, -1, true, nullptr, nullptr, h0_c);
                    const float* h0_p = nullptr;
                    const float* g44_p = nullptr;
                    get_post_move_h0_and_g44_ptrs(c, h0_p, g44_p);
                    p = eval_contact_smooth_h0(c, h0_p, g44_p, -1);
                } else {
                    p = contact_net_->forward_board_delta(
                        c, pm.board, pm.cont_stem, pm.cont_inp, eff_shared_h, save_vig);
                }
                bound_nn_probs(p, c);
            } else {
                const int h_global = (pm.shared_h_idx >= 0) ? pm.shared_h_idx : head_for_contact(c);
                const int h_local = local_head_for(h_global);
                if (is_backgame_head(h_global)) {
                    if (!pm.has_bg) {
                        backgame_net_->save_stem_base(pm.board, pm.bg_stem, pm.bg_inp);
                        pm.has_bg = true;
                    }
                    p = backgame_net_->forward_board_delta(
                        c, pm.board, pm.bg_stem, pm.bg_inp, h_local, save_vig);
                } else {
                    if (!pm.has_cont) {
                        contact_net_->save_stem_base(pm.board, pm.cont_stem, pm.cont_inp);
                        pm.has_cont = true;
                    }
                    p = contact_net_->forward_board_delta(
                        c, pm.board, pm.cont_stem, pm.cont_inp, h_local, save_vig);
                }
                bound_nn_probs(p, c);
            }
            if (probs_out) probs_out[i] = p;
            const double eq = compute_equity(p);
            if (equities) equities[i] = eq;
            if (eq > best_val) {
                best_val = eq;
                best_idx = i;
                if (best_probs_out) best_p = p;
            }
        }
        if (best_probs_out) *best_probs_out = best_p;
        return best_idx;
    }
};

} // namespace bgbot
