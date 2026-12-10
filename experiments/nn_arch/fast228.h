// SPDX-License-Identifier: MPL-2.0
// Fast C++ header for Fast228 single-pass board encoding (~75-85 ns/board),
// shared across Python batch encoding (GPU training) and C++ AVX2 CPU inference!
#pragma once

#include "bgbot/types.h"
#include "bgbot/board.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace nn_exp {

constexpr int FAST228_INPUTS = 228;

inline int popcnt32(uint32_t x) {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
}

inline uint32_t reverse24(uint32_t m) {
    // Reverse bits 0..23 (maps point p [bit p-1] to opponent view point 25-p [bit 24-p])
    m = ((m >> 1) & 0x55555555u) | ((m & 0x55555555u) << 1);
    m = ((m >> 2) & 0x33333333u) | ((m & 0x33333333u) << 2);
    m = ((m >> 4) & 0x0F0F0F0Fu) | ((m & 0x0F0F0F0Fu) << 4);
    m = ((m >> 8) & 0x00FF00FFu) | ((m & 0x00FF00FFu) << 8);
    m = (m >> 16) | (m << 16);
    return (m >> 8) & 0xFFFFFFu;
}

// Precomputed 12-bit blocker mask -> number of rolls (out of 36) escaping >= 12 pips
// Matches back_escapes from point 19..24 (escape to <= 15).
struct FastEscapeTable {
    uint8_t counts[6][4096];

    FastEscapeTable() {
        // For a back checker at point `back` in {19..24}, bit `b` (0..11) of mask
        // is 1 iff point `(back - 12 + b)` is blocked by opponent (`<= -2`).
        // Thus step `d` from `back` lands on `back - d`, which corresponds to bit `12 - d`.
        for (int back = 19; back <= 24; ++back) {
            const int target = 15;  // escape to <= 15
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
                            // Try d1 first, then d2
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

static constexpr float k_pt_feat[16][4] = {
    {0.f, 0.f, 0.f, 0.f},    {1.f, 0.f, 0.f, 0.f},    {1.f, 1.f, 0.f, 0.f},    {1.f, 1.f, 1.f, 0.f},
    {1.f, 1.f, 1.f, 0.5f},   {1.f, 1.f, 1.f, 1.0f},   {1.f, 1.f, 1.f, 1.5f},   {1.f, 1.f, 1.f, 2.0f},
    {1.f, 1.f, 1.f, 2.5f},   {1.f, 1.f, 1.f, 3.0f},   {1.f, 1.f, 1.f, 3.5f},   {1.f, 1.f, 1.f, 4.0f},
    {1.f, 1.f, 1.f, 4.5f},   {1.f, 1.f, 1.f, 5.0f},   {1.f, 1.f, 1.f, 5.5f},   {1.f, 1.f, 1.f, 6.0f},
};

inline int ctz32(uint32_t x) {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(x);
#endif
}

// Shared helper computing the 32 O(1) tactical globals into g[0..31]
inline void compute_fast228_globals_only(
    const bgbot::Board& b,
    int p_bar, int o_bar, int p_on, int o_on,
    int p_pips, int o_pips, int p_pips2, int o_pips2,
    uint32_t p_occ, uint32_t p_made, uint32_t p_blot,
    uint32_t o_occ, uint32_t o_made, uint32_t o_blot,
    int p_back, int o_min_pt, int p_back_cnt, int o_back_cnt,
    float* __restrict g)
{
    const bool race = (p_bar == 0 && o_bar == 0 && p_back < o_min_pt);
    const float contact_span = race ? 0.0f : static_cast<float>(std::max(0, p_back - o_min_pt)) * (1.0f / 24.0f);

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

// Single-pass fused encoder producing all 228 inputs (196 Tesauro + 32 O(1) tacticals).
inline void compute_fast228_inputs(const bgbot::Board& b, float* __restrict out) {
    const int p_bar = b[25];
    const int o_bar = b[0];
    int p_pips = p_bar * 25;
    int o_pips = o_bar * 25;
    int p_pips2 = p_bar * 625;
    int o_pips2 = o_bar * 625;
    int p_on = p_bar;
    int o_on = o_bar;
    uint32_t p_occ = 0, p_made = 0, p_blot = 0;
    uint32_t o_occ = 0, o_made = 0, o_blot = 0;
    int p_back = (p_bar > 0) ? 25 : 0;
    int o_min_pt = (o_bar > 0) ? 0 : 25;
    int p_back_cnt = p_bar;
    int o_back_cnt = o_bar;

    for (int i = 0; i < 24; ++i) {
        const int p = i + 1;
        const int v = b[p];
        const uint32_t bit = 1u << i;
        float* p_dst = out + 4 * i;
        float* o_dst = out + 98 + 4 * i;

        if (v > 0) {
            const int cv = (v > 15) ? 15 : v;
            const float* row = k_pt_feat[cv];
            p_dst[0] = row[0]; p_dst[1] = row[1]; p_dst[2] = row[2]; p_dst[3] = row[3];
            o_dst[0] = 0.f;    o_dst[1] = 0.f;    o_dst[2] = 0.f;    o_dst[3] = 0.f;

            p_on += v;
            p_pips += v * p;
            p_pips2 += v * p * p;
            p_occ |= bit;
            if (v >= 2) p_made |= bit;
            else        p_blot |= bit;
            p_back = p;
            if (p >= 19) p_back_cnt += v;
        } else if (v < 0) {
            const int av = -v;
            const int cv = (av > 15) ? 15 : av;
            const float* row = k_pt_feat[cv];
            p_dst[0] = 0.f;    p_dst[1] = 0.f;    p_dst[2] = 0.f;    p_dst[3] = 0.f;
            o_dst[0] = row[0]; o_dst[1] = row[1]; o_dst[2] = row[2]; o_dst[3] = row[3];

            const int op = 25 - p;
            o_on += av;
            o_pips += av * op;
            o_pips2 += av * op * op;
            o_occ |= bit;
            if (av >= 2) o_made |= bit;
            else         o_blot |= bit;
            if (p < o_min_pt) o_min_pt = p;
            if (p <= 6) o_back_cnt += av;
        } else {
            p_dst[0] = 0.f; p_dst[1] = 0.f; p_dst[2] = 0.f; p_dst[3] = 0.f;
            o_dst[0] = 0.f; o_dst[1] = 0.f; o_dst[2] = 0.f; o_dst[3] = 0.f;
        }
    }

    const int p_off = 15 - p_on;
    const int o_off = 15 - o_on;
    out[96]  = static_cast<float>(p_bar) * 0.5f;
    out[97]  = static_cast<float>(p_off) * (1.0f / 15.0f);
    out[194] = static_cast<float>(o_bar) * 0.5f;
    out[195] = static_cast<float>(o_off) * (1.0f / 15.0f);

    compute_fast228_globals_only(
        b, p_bar, o_bar, p_on, o_on, p_pips, o_pips, p_pips2, o_pips2,
        p_occ, p_made, p_blot, o_occ, o_made, o_blot,
        p_back, o_min_pt, p_back_cnt, o_back_cnt, out + 196);
}

// Ultra-fast incremental delta extractor (~40 ns): never writes the 192 unchanged
// point floats, only touches points where board[p] != base[p] + the 32 tactical globals!
inline int fast228_deltas(const bgbot::Board& b, const bgbot::Board& base,
                          const float* __restrict saved_inputs,
                          int* __restrict delta_idx, float* __restrict delta_val) {
    const int p_bar = b[25];
    const int o_bar = b[0];
    int p_pips = p_bar * 25;
    int o_pips = o_bar * 25;
    int p_pips2 = p_bar * 625;
    int o_pips2 = o_bar * 625;
    int p_on = p_bar;
    int o_on = o_bar;
    uint32_t p_occ = 0, p_made = 0, p_blot = 0;
    uint32_t o_occ = 0, o_made = 0, o_blot = 0;
    int p_back = (p_bar > 0) ? 25 : 0;
    int o_min_pt = (o_bar > 0) ? 0 : 25;
    int p_back_cnt = p_bar;
    int o_back_cnt = o_bar;

    int n = 0;
    const float* zrow = k_pt_feat[0];
    for (int i = 0; i < 24; ++i) {
        const int p = i + 1;
        const int v = b[p];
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
        } else if (v < 0) {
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

        if (v != base[p]) {
            const float* prow = (v > 0) ? k_pt_feat[(v > 15) ? 15 : v] : zrow;
            const float* orow = (v < 0) ? k_pt_feat[(-v > 15) ? 15 : -v] : zrow;
            const int p0 = 4 * i;
            for (int k = 0; k < 4; ++k) {
                float d = prow[k] - saved_inputs[p0 + k];
                if (d != 0.0f) { delta_idx[n] = p0 + k; delta_val[n++] = d; }
            }
            const int o0 = 98 + 4 * i;
            for (int k = 0; k < 4; ++k) {
                float d = orow[k] - saved_inputs[o0 + k];
                if (d != 0.0f) { delta_idx[n] = o0 + k; delta_val[n++] = d; }
            }
        }
    }

    const float bar_off[4] = {
        static_cast<float>(p_bar) * 0.5f,
        static_cast<float>(15 - p_on) * (1.0f / 15.0f),
        static_cast<float>(o_bar) * 0.5f,
        static_cast<float>(15 - o_on) * (1.0f / 15.0f)
    };
    constexpr int bo_idx[4] = {96, 97, 194, 195};
    for (int k = 0; k < 4; ++k) {
        float d = bar_off[k] - saved_inputs[bo_idx[k]];
        if (d != 0.0f) { delta_idx[n] = bo_idx[k]; delta_val[n++] = d; }
    }

    float g[32];
    compute_fast228_globals_only(
        b, p_bar, o_bar, p_on, o_on, p_pips, o_pips, p_pips2, o_pips2,
        p_occ, p_made, p_blot, o_occ, o_made, o_blot,
        p_back, o_min_pt, p_back_cnt, o_back_cnt, g);

    for (int k = 0; k < 32; ++k) {
        float d = g[k] - saved_inputs[196 + k];
        if (d != 0.0f) { delta_idx[n] = 196 + k; delta_val[n++] = d; }
    }
    return n;
}

// ============================================================================
// HybridNNUE-Funnel helpers:
//   - compute_race6_globals: 6 O(1) pure-race scalars in ~15 ns
//   - compute_contact32_globals: 32 O(1) contact tactical scalars in ~45 ns
//   - compute_contact44_globals: 44 O(1) contact + backgame/containment scalars in ~60 ns
//     (adds exact O(1) p/o spare timing, backbone, backg, backg1, contain, acontain)
// ============================================================================
constexpr int RACE6_GLOBALS = 6;
constexpr int CONTACT32_GLOBALS = 32;
constexpr int CONTACT44_GLOBALS = 44;

// Precomputed 4 KB table matching GNUbg anEscapes[0..4095] (rolls out of 36 escaping 12-pt mask)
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

// Exact player spare timing (anchors excluded behind opponent's rearmost checker, home crunch subtracted)
inline int player_spare_timing_o1(const bgbot::Board& b, int p_bar, int o_min_pt) {
    int t = 24 * p_bar;
    int no = p_bar;
    const int anchor_lo = std::max(13, o_min_pt + 1);
    for (int pt = 24; pt >= anchor_lo; --pt) {
        const int c = b[pt];
        if (c > 0 && c != 2) {
            const int n = (c > 2) ? (c - 2) : 1;
            no += n;
            t += (pt - 1) * n;
        }
    }
    const int mid_hi = std::min(24, anchor_lo - 1);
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

// Exact mirror of player_spare_timing_o1 for opponent without allocating flip(b)
inline int opp_spare_timing_o1(const bgbot::Board& b, int o_bar, int o_opp_min) {
    int t = 24 * o_bar;
    int no = o_bar;
    const int anchor_lo = std::max(13, o_opp_min + 1);
    for (int op = 24; op >= anchor_lo; --op) {
        const int raw = b[25 - op];
        const int c = (raw < 0) ? -raw : 0;
        if (c > 0 && c != 2) {
            const int n = (c > 2) ? (c - 2) : 1;
            no += n;
            t += (op - 1) * n;
        }
    }
    const int mid_hi = std::min(24, anchor_lo - 1);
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

// Exact GNUbg backbone_from_mask (~4 ns, iterates only over set bits of made_mask)
inline float player_backbone_o1(const bgbot::Board& b, uint32_t p_made) {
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

inline float opp_backbone_o1(const bgbot::Board& b, uint32_t o_made_rev) {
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
    const bgbot::Board& b,
    int p_bar, int o_bar,
    uint32_t p_made, uint32_t o_made,
    int p_back, int o_min_pt,
    int p_back_cnt, int o_back_cnt,
    float* __restrict g_extra)
{
    const int p_opp_anc = popcnt32(p_made & (0x3Fu << 18));
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);

    // 1. Exact spare timing (normalized / 100)
    const int o_opp_min = (p_bar > 0) ? 0 : ((p_back > 0) ? (25 - p_back) : 25);
    g_extra[0] = static_cast<float>(player_spare_timing_o1(b, p_bar, o_min_pt)) * (1.0f / 100.0f);
    g_extra[1] = static_cast<float>(opp_spare_timing_o1(b, o_bar, o_opp_min)) * (1.0f / 100.0f);

    // 2. Exact backbone connectivity
    const uint32_t o_made_rev = reverse24(o_made);
    g_extra[2] = player_backbone_o1(b, p_made);
    g_extra[3] = opp_backbone_o1(b, o_made_rev);

    // 3. Exact 2+-anchor backgame mass (backg) & 1-anchor holding mass (backg1)
    g_extra[4] = (p_opp_anc > 1) ? (static_cast<float>(p_back_cnt - 3) * 0.25f) : 0.0f;
    g_extra[5] = (o_opp_anc > 1) ? (static_cast<float>(o_back_cnt - 3) * 0.25f) : 0.0f;
    g_extra[6] = (p_opp_anc == 1) ? (static_cast<float>(p_back_cnt) * 0.125f) : 0.0f;
    g_extra[7] = (o_opp_anc == 1) ? (static_cast<float>(o_back_cnt) * 0.125f) : 0.0f;

    // 4. Full containment & active containment (4 KB L1 table)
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

    // Active containment: blockade points strictly in front of opponent's actual rearmost checker
    const int o_rear_in_p = (o_bar > 0) ? 0 : o_min_pt; // 0..25 in player view (smaller = deeper trapped)
    const int p_rear_in_o = (p_bar > 0) ? 0 : ((p_back > 0) ? (25 - p_back) : 25);
    int p_act_esc = 36;
    if (o_rear_in_p <= 9) {
        const int lim = std::min(24, 25 - std::max(1, o_rear_in_p));
        for (int gnubg_i = 15; gnubg_i < lim; ++gnubg_i) {
            const int pe = clut.esc0[(p_made >> (24 - gnubg_i)) & 4095u];
            if (pe < p_act_esc) p_act_esc = pe;
        }
    }
    int o_act_esc = 36;
    if (p_rear_in_o <= 9) {
        const int lim = std::min(24, 25 - std::max(1, p_rear_in_o));
        for (int gnubg_i = 15; gnubg_i < lim; ++gnubg_i) {
            const int oe = clut.esc0[(o_made_rev >> (24 - gnubg_i)) & 4095u];
            if (oe < o_act_esc) o_act_esc = oe;
        }
    }
    g_extra[10] = static_cast<float>(36 - p_act_esc) * (1.0f / 36.0f);
    g_extra[11] = static_cast<float>(36 - o_act_esc) * (1.0f / 36.0f);
}

inline void compute_race6_globals(const bgbot::Board& b, int& p_on_out, int& o_on_out, float* __restrict g) {
    const int p_bar = b[25];
    const int o_bar = b[0];
    int p_on = p_bar, o_on = o_bar;
    int p_pips = p_bar * 25, o_pips = o_bar * 25;
    int p_pips2 = p_bar * 625, o_pips2 = o_bar * 625;

    for (int p = 1; p <= 24; ++p) {
        const int v = b[p];
        if (v > 0) {
            p_on += v;
            p_pips += v * p;
            p_pips2 += v * p * p;
        } else if (v < 0) {
            const int av = -v;
            const int op = 25 - p;
            o_on += av;
            o_pips += av * op;
            o_pips2 += av * op * op;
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

inline void compute_contact32_globals(const bgbot::Board& b, int& p_on_out, int& o_on_out, float* __restrict g) {
    const int p_bar = b[25];
    const int o_bar = b[0];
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
    compute_fast228_globals_only(
        b, p_bar, o_bar, p_on, o_on, p_pips, o_pips, p_pips2, o_pips2,
        p_occ, p_made, p_blot, o_occ, o_made, o_blot,
        p_back, o_min_pt, p_back_cnt, o_back_cnt, g);
}

inline void compute_contact44_globals(const bgbot::Board& b, int& p_on_out, int& o_on_out, float* __restrict g) {
    const int p_bar = b[25];
    const int o_bar = b[0];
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
    compute_fast228_globals_only(
        b, p_bar, o_bar, p_on, o_on, p_pips, o_pips, p_pips2, o_pips2,
        p_occ, p_made, p_blot, o_occ, o_made, o_blot,
        p_back, o_min_pt, p_back_cnt, o_back_cnt, g);
    compute_contact12_extra_o1(
        b, p_bar, o_bar, p_made, o_made, p_back, o_min_pt, p_back_cnt, o_back_cnt, g + 32);
}

} // namespace nn_exp
