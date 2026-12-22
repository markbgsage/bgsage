// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// A board split into its two sides, one byte per point, each side seen from its
// own ace point. Every count the DCFN v6 contact globals and regime router need
// is then a bit mask or one byte dot product instead of a loop over the board.
#pragma once

#include "encoding.h"
#include "neural_net.h"
#include "types.h"
#include <algorithm>
#include <array>
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace bgbot {

struct CheckerHalf {
    alignas(32) uint8_t n[32];  // n[i]: own checkers on own point i + 1; n[24]: the bar
    uint32_t occupied, made, spares3;  // points with >= 1, 2, 3 checkers, ace point at bit 0
    uint32_t enemy, enemy_made;        // the other side's points, in this side's numbering
    int on, pips;                      // checkers left, and their pips (25 from the bar)
    int home, outfield, back;          // points 1-6, points 7-12, points 19-24 plus the bar
    int bar() const { return n[24]; }
};

struct CheckerHalves { CheckerHalf player, opponent; };

namespace halves_detail {

inline int popcount(uint32_t x) {
#if defined(_MSC_VER) && defined(_M_X64)
    return static_cast<int>(__popcnt(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    int n = 0;
    for (; x; x &= x - 1) ++n;
    return n;
#endif
}

// One-based position of the highest set bit; zero for an empty mask.
inline int top_point(uint32_t x) {
    if (!x) return 0;
#if defined(_MSC_VER)
    unsigned long i;
    _BitScanReverse(&i, x);
    return static_cast<int>(i) + 1;
#else
    return 32 - __builtin_clz(x);
#endif
}

using Weights = std::array<int8_t, 32>;

inline constexpr Weights k_points = [] {
    Weights w{};
    for (int i = 0; i < 25; ++i) w[i] = static_cast<int8_t>(i + 1);
    return w;
}();

// 32 zero bytes, then 32 ones: loading at 32 - k selects bytes k and above.
inline constexpr std::array<uint8_t, 64> k_from = [] {
    std::array<uint8_t, 64> m{};
    for (int i = 32; i < 64; ++i) m[i] = 0xff;
    return m;
}();

#if defined(__AVX2__)
inline __m256i load(const CheckerHalf& h) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(h.n)); }
inline __m256i load(const Weights& w) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.data())); }
inline __m256i from(int k) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_from.data() + 32 - k)); }
inline int byte_sum(__m256i x) {
    const __m256i s = _mm256_sad_epu8(x, _mm256_setzero_si256());
    const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    return _mm_cvtsi128_si32(h) + _mm_extract_epi32(h, 2);
}
inline int dot(__m256i counts, const Weights& w) {
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(counts, load(w)), _mm256_set1_epi16(1));
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1)));
}
inline int dot(const CheckerHalf& h, const Weights& w) { return dot(load(h), w); }
#else
inline int dot(const CheckerHalf& h, const Weights& w) {
    int s = 0;
    for (int i = 0; i < 32; ++i) s += h.n[i] * w[i];
    return s;
}
#endif

// Runs of made points among own points 13-24 (bit 0 is point 13).
struct FarPrime { uint8_t length, low, last_low; };  // lowest and highest run of the longest length
inline const std::array<FarPrime, 4096>& far_primes() {
    static const auto table = [] {
        std::array<FarPrime, 4096> t{};
        for (int m = 0; m < 4096; ++m) {
            int run = 0, best = 0, low = 25, last = 25;
            for (int i = 0; i < 12; ++i) {
                run = (m >> i) & 1 ? run + 1 : 0;
                if (run > best) { best = run; low = 13 + i - run + 1; }
                if (run && run >= best) last = 13 + i - run + 1;
            }
            t[m] = {static_cast<uint8_t>(best), static_cast<uint8_t>(low), static_cast<uint8_t>(last)};
        }
        return t;
    }();
    return table;
}

} // namespace halves_detail

// Checkers on own points k + 1 and above, the bar included.
inline int checkers_from(const CheckerHalf& h, int k) {
#if defined(__AVX2__)
    return halves_detail::byte_sum(_mm256_and_si256(halves_detail::load(h), halves_detail::from(k)));
#else
    int s = 0;
    for (int i = k; i < 25; ++i) s += h.n[i];
    return s;
#endif
}

inline halves_detail::FarPrime far_prime(const CheckerHalf& h) {
    return halves_detail::far_primes()[h.made >> 12];
}

inline void split_checkers(const Board& b, CheckerHalves& out) {
    CheckerHalf& p = out.player;
    CheckerHalf& o = out.opponent;
#if defined(__AVX2__)
    const auto points = [&](int i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + i)); };
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi8(1), two = _mm256_set1_epi8(2);
    const __m256i lo = _mm256_packs_epi32(points(1), points(9)), hi = _mm256_packs_epi32(points(17), zero);
    // packs works within lanes: put the eight 4-byte groups back in point order.
    const __m256i s = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    const __m256i r = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(s, 0xc9),
        _mm256_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0, 7,6,5,4,3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1));
    const auto mask = [](__m256i x) { return static_cast<uint32_t>(_mm256_movemask_epi8(x)); };
    const auto fill = [&](CheckerHalf& h, __m256i signed_view, __m256i other_view, int bar) {
        const __m256i mine = _mm256_max_epi8(signed_view, zero);
        const __m256i n = _mm256_or_si256(mine, _mm256_setr_epi64x(0, 0, 0, bar));
        _mm256_store_si256(reinterpret_cast<__m256i*>(h.n), n);
        h.occupied = mask(_mm256_cmpgt_epi8(mine, zero));
        h.made = mask(_mm256_cmpgt_epi8(mine, one));
        h.spares3 = mask(_mm256_cmpgt_epi8(mine, two));
        h.enemy = mask(_mm256_cmpgt_epi8(other_view, zero));
        h.enemy_made = mask(_mm256_cmpgt_epi8(other_view, one));
        // Sum the home board, the outer board and the back points separately.
        const __m256i groups = _mm256_sad_epu8(_mm256_shuffle_epi8(n, _mm256_setr_epi8(
            0,1,2,3,4,5,-1,-1, 6,7,8,9,10,11,-1,-1, 2,3,4,5,6,7,8,-1, 0,1,-1,-1,-1,-1,-1,-1)), zero);
        alignas(32) int64_t sums[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums), groups);
        h.home = static_cast<int>(sums[0]);
        h.outfield = static_cast<int>(sums[1]);
        h.back = static_cast<int>(sums[2]);
        h.on = halves_detail::byte_sum(n);
        h.pips = halves_detail::dot(n, halves_detail::k_points);
    };
    fill(p, s, _mm256_sub_epi8(zero, s), b[25]);
    fill(o, _mm256_sub_epi8(zero, r), r, b[0]);
#else
    out = {};
    p.n[24] = static_cast<uint8_t>(b[25]);
    o.n[24] = static_cast<uint8_t>(b[0]);
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) p.n[i] = static_cast<uint8_t>(v);
        else if (v < 0) o.n[23 - i] = static_cast<uint8_t>(-v);
    }
    const auto fill = [](CheckerHalf& h, const CheckerHalf& other) {
        for (int i = 0; i < 24; ++i) {
            h.occupied |= static_cast<uint32_t>(h.n[i] >= 1) << i;
            h.made |= static_cast<uint32_t>(h.n[i] >= 2) << i;
            h.spares3 |= static_cast<uint32_t>(h.n[i] >= 3) << i;
            h.enemy |= static_cast<uint32_t>(other.n[23 - i] >= 1) << i;
            h.enemy_made |= static_cast<uint32_t>(other.n[23 - i] >= 2) << i;
        }
        for (int i = 0; i < 25; ++i) {
            h.on += h.n[i];
            h.pips += h.n[i] * (i + 1);
            if (i < 6) h.home += h.n[i];
            else if (i < 12) h.outfield += h.n[i];
            else if (i >= 18) h.back += h.n[i];
        }
    };
    fill(p, o);
    fill(o, p);
#endif
}

// The 80 contact globals of compute_contact_aux_bg80.
void encode_contact_bg80(const CheckerHalves& halves, float* out80);

// ---- Structural categories (the same rules as neural_net.cpp) ----

inline bool is_containment_escaper(const CheckerHalf& escaper, const CheckerHalf& holder) {
    if (15 - escaper.on < CONTAINMENT_E_OFF_MIN) return false;
    const int rear = holder.bar() ? 25 : halves_detail::top_point(holder.occupied);
    const int stragglers = checkers_from(escaper, std::max(6, 25 - rear));
    return stragglers >= 1 && stragglers <= CONTAINMENT_STRAGGLERS_MAX;
}

inline bool holds_snake(const CheckerHalf& holder, const CheckerHalf& trapped) {
    const auto prime = far_prime(holder);
    return prime.length >= SNAKE_PRIME_MIN_POINTS && trapped.home >= SNAKE_MIN_HOME &&
           checkers_from(trapped, 25 - prime.low) >= 1;
}

inline bool has_massive_structure(const CheckerHalf& h) {
    const int anchors = halves_detail::popcount(h.made >> 18);
    return anchors >= MASSIVE_MIN_ANCHORS && (anchors >= MASSIVE_ALT_ANCHORS || h.back >= MASSIVE_BACK_MIN);
}

// classify_contact_game_plan() for side `me`.
inline GamePlan contact_game_plan(const CheckerHalf& me, const CheckerHalf& other) {
    using halves_detail::popcount;
    const uint32_t enemy_blots = me.enemy & ~me.enemy_made;
    const auto pip_ratio = [&] { return 2.0 * (me.pips - other.pips) / (me.pips + other.pips); };
    if (other.back == 0) {
        if (me.pips < other.pips) return GamePlan::RACING;
        if (me.back > 1) return GamePlan::ANCHORING;
        return other.on < me.on && !(me.enemy & 0x1fffu) ? GamePlan::ATTACKING : GamePlan::RACING;
    }
    if (me.pips < other.pips) {
        const int zone = me.home + me.outfield;
        if ((zone == me.on && me.outfield < 4) || zone < 8) return GamePlan::RACING;
        if (popcount(me.enemy_made & 0x3fu) >= 2) return GamePlan::RACING;
        if (other.bar() > 0) return GamePlan::ATTACKING;
        if (const uint32_t blots = enemy_blots & 0x3fu) {
            const uint32_t lowest = blots & (0u - blots);
            return (me.occupied & 0x3fu) > 2 * lowest - 1 ? GamePlan::ATTACKING : GamePlan::RACING;
        }
        if (me.back >= 2) return GamePlan::ATTACKING;
        if (const int rear = halves_detail::top_point(me.enemy & 0x1fu)) {
            const uint32_t m = (me.made >> rear) & ((1u << (11 - rear)) - 1u);
            if (m & (m >> 1) & (m >> 2)) return GamePlan::PRIMING;
        }
        return GamePlan::RACING;
    }
    if (me.on < other.on && !me.bar() && !(me.occupied >> 12)) return GamePlan::RACING;
    if (popcount(me.made & 0x3fu) < 4 && (me.made & 0x7u) && (me.occupied & 0x38u) != 0x38u) {
        if (pip_ratio() <= 0.1) return GamePlan::ATTACKING;
        return me.back < 2 ? GamePlan::RACING : GamePlan::ANCHORING;
    }
    const auto can_attack = [&] { return (other.bar() > 0 || (enemy_blots & 0xfffu)) && pip_ratio() <= 0.1; };
    if (me.enemy_made & 0x38u) {
        if (me.back >= 2) return GamePlan::ANCHORING;
        return can_attack() ? GamePlan::ATTACKING : GamePlan::RACING;
    }
    if (popcount(me.occupied & 0xff8u) >= 4 || popcount(me.occupied & 0xf0u) >= 3) return GamePlan::PRIMING;
    if (can_attack()) return GamePlan::ATTACKING;
    return me.back >= 2 ? GamePlan::ANCHORING : GamePlan::PRIMING;
}

// The 20-way contact regime of classify_contact_regime20().
inline int contact_regime20(const CheckerHalves& halves) {
    const CheckerHalf& p = halves.player;
    const CheckerHalf& o = halves.opponent;
    if (holds_snake(p, o) || holds_snake(o, p)) return 18;
    if (is_containment_escaper(o, p) || is_containment_escaper(p, o)) return 17;
    const GamePlan plan = contact_game_plan(p, o), other_plan = contact_game_plan(o, p);
    const bool player_behind = p.pips > o.pips;
    const CheckerHalf& holder = player_behind ? p : o;
    const CheckerHalf& runner = player_behind ? o : p;
    if (p.pips != o.pips && halves_detail::popcount(holder.made >> 18) >= 2) {
        if (has_massive_structure(holder)) return 19;
        if ((player_behind ? plan : other_plan) == GamePlan::ANCHORING &&
            (player_behind ? other_plan : plan) == GamePlan::RACING) {
            // Anchor k bits up from the opponent's 6-point is 6 - k deep.
            const uint32_t anchors = holder.made >> 18;
            if (halves_detail::popcount(anchors & 0x38u) >= 2) return 13 + static_cast<int>(BackgameCategory::DEEP);
            if (halves_detail::popcount(anchors) == 2 && !(anchors & 0x30u))
                return 13 + static_cast<int>(BackgameCategory::DOUBLE_ANCHOR);
            return 13 + static_cast<int>(BackgameCategory::MIDDLE);
        }
        if (runner.back >= 1 && 15 - runner.on <= 2) return 16;
    }
    static constexpr int k_pair_to_head13[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 10, 10};
    return k_pair_to_head13[std::clamp(game_plan_pair_index(plan, other_plan), 0, 15)];
}

} // namespace bgbot
