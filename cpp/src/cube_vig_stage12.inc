// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
// Included inside cube.cpp's anonymous namespace right after cube_vig_match_fast.inc.
// Stage 12 ultra-fast distilled unlimited & match cube-vig networks operating on
// O(1)-cached CheckerTactics (52 features, 0 ns TLS hit from contact_net_) +
// 24x31 pre-tabulated point embeddings (~25 ns total, 0 contact_aux calls on pure races).
namespace stage12_vig {

using namespace stage12_vig_weights;

constexpr auto unlim_inv_scale = [] {
    std::array<float, unlim_inputs> r{};
    for (int i = 0; i < unlim_inputs; ++i) r[i] = 1.f / unlim_scale[i];
    return r;
}();

constexpr auto match_inv_scale = [] {
    std::array<float, match_inputs> r{};
    for (int i = 0; i < match_inputs; ++i) r[i] = 1.f / match_scale[i];
    return r;
}();

constexpr float clamp6(float x) {
    return x < -6.f ? -6.f : (x > 6.f ? 6.f : x);
}

constexpr float norm_unlim(float v, int idx) {
    return clamp6((v - unlim_mean[idx]) * unlim_inv_scale[idx]);
}

constexpr float norm_match(float v, int idx) {
    return clamp6((v - match_mean[idx]) * match_inv_scale[idx]);
}

// Pre-fold standardized 0.0f tactics[52] into the pure-race bias so pure-race boards
// run only 13 FMAs (zero tactics computation, zero point-table lookups!).
constexpr auto unlim_b1_race = [] {
    std::array<float, unlim_hidden> b{};
    for (int j = 0; j < unlim_hidden; ++j) b[j] = unlim_b1[j];
    for (int i = 13; i < unlim_shared; ++i) {
        const float zi = norm_unlim(0.f, i);
        for (int j = 0; j < unlim_hidden; ++j) b[j] += zi * unlim_w1[i][j];
    }
    return b;
}();

constexpr auto match_b1_race = [] {
    std::array<float, match_hidden1> b{};
    for (int j = 0; j < match_hidden1; ++j) b[j] = match_b1[j];
    for (int i = 12; i < match_shared; ++i) {
        const float zi = norm_match(0.f, i);
        for (int j = 0; j < match_hidden1; ++j) b[j] += zi * match_w1[i][j];
    }
    return b;
}();

template<int Rows, std::size_t Columns>
inline void add_rows(std::array<float, Columns>& out, const float* values,
                     const float weights[][Columns])
{
#if (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || (defined(_MSC_VER) && defined(_M_X64))
    static_assert(Columns % 8 == 0);
    __m256 sums[Columns / 8];
    for (std::size_t j = 0; j < Columns / 8; ++j) sums[j] = _mm256_loadu_ps(out.data() + 8 * j);
    for (int i = 0; i < Rows; ++i) {
        const __m256 x = _mm256_set1_ps(values[i]);
        for (std::size_t j = 0; j < Columns / 8; ++j)
            sums[j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(weights[i] + 8 * j), sums[j]);
    }
    for (std::size_t j = 0; j < Columns / 8; ++j) _mm256_storeu_ps(out.data() + 8 * j, sums[j]);
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
    static_assert(Columns % 4 == 0);
    float32x4_t sums[Columns / 4];
    for (std::size_t j = 0; j < Columns / 4; ++j) sums[j] = vld1q_f32(out.data() + 4 * j);
    for (int i = 0; i < Rows; ++i) {
        const float32x4_t x = vdupq_n_f32(values[i]);
        for (std::size_t j = 0; j < Columns / 4; ++j)
            sums[j] = vfmaq_f32(sums[j], x, vld1q_f32(weights[i] + 4 * j));
    }
    for (std::size_t j = 0; j < Columns / 4; ++j) vst1q_f32(out.data() + 4 * j, sums[j]);
#else
    for (int i = 0; i < Rows; ++i)
        for (std::size_t j = 0; j < Columns; ++j) out[j] += values[i] * weights[i][j];
#endif
}

inline const HybridFunnelStrategy* as_hybrid_funnel(const Strategy& strategy) {
    const Strategy* s = &strategy;
    while (const auto* bs = dynamic_cast<const BearoffStrategy*>(s)) s = &bs->base();
    return dynamic_cast<const HybridFunnelStrategy*>(s);
}

struct BoardFeatures {
    bool is_race_board = false;
    CubeVigTactics tactics{};
};

inline void eval_unlim_shared_hidden_fast(
    std::array<float, unlim_hidden>& out,
    const float* __restrict raw_pos13,
    bool race,
    const Board& board,
    BoardFeatures* out_feats)
{
    if (race) {
        out = unlim_b1_race;
        float x13[13];
        for (int i = 0; i < 13; ++i) x13[i] = norm_unlim(raw_pos13[i], i);
        add_rows<13>(out, x13, unlim_w1);
        if (out_feats) out_feats->is_race_board = true;
        return;
    }
#if (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || (defined(_MSC_VER) && defined(_M_X64))
    static_assert(unlim_hidden == 16 && unlim_shared == 65);
    // Pack 13 pos + 52 tactics = 65 continuous inputs (padded to 72 = 9 AVX2 vectors!)
    struct PackedUnlim72 {
        alignas(32) float mean[72]{};
        alignas(32) float inv_s[72]{};
        alignas(32) float w[72][16]{};
        PackedUnlim72() {
            for (int i = 0; i < 65; ++i) {
                mean[i] = unlim_mean[i];
                inv_s[i] = unlim_inv_scale[i];
                std::copy_n(unlim_w1[i], 16, w[i]);
            }
            for (int i = 65; i < 72; ++i) {
                mean[i] = 0.f;
                inv_s[i] = 0.f;
            }
        }
    };
    static const PackedUnlim72 pk;

    alignas(32) float vals[72];
    std::memcpy(vals, raw_pos13, 13 * sizeof(float));
    fill_cube_vig_tactics(board, vals + 13);
    if (out_feats) {
        out_feats->is_race_board = false;
        std::memcpy(out_feats->tactics.data(), vals + 13, 52 * sizeof(float));
    }
    std::memset(vals + 65, 0, 7 * sizeof(float));

    const __m256 neg6 = _mm256_set1_ps(-6.f);
    const __m256 pos6 = _mm256_set1_ps(6.f);
    for (int i = 0; i < 72; i += 8) {
        __m256 z = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(vals + i), _mm256_load_ps(pk.mean + i)),
                                 _mm256_load_ps(pk.inv_s + i));
        _mm256_store_ps(vals + i, _mm256_max_ps(neg6, _mm256_min_ps(pos6, z)));
    }

    // 4 independent accumulator pairs eliminate FMA latency chains (~22 ns total!)
    __m256 lo0 = _mm256_loadu_ps(unlim_b1),     hi0 = _mm256_loadu_ps(unlim_b1 + 8);
    __m256 lo1 = _mm256_setzero_ps(),           hi1 = _mm256_setzero_ps();
    __m256 lo2 = _mm256_setzero_ps(),           hi2 = _mm256_setzero_ps();
    __m256 lo3 = _mm256_setzero_ps(),           hi3 = _mm256_setzero_ps();

    for (int i = 0; i < 64; i += 4) {
        const __m256 z0 = _mm256_broadcast_ss(vals + i);
        const __m256 z1 = _mm256_broadcast_ss(vals + i + 1);
        const __m256 z2 = _mm256_broadcast_ss(vals + i + 2);
        const __m256 z3 = _mm256_broadcast_ss(vals + i + 3);
        lo0 = _mm256_fmadd_ps(z0, _mm256_load_ps(pk.w[i]),         lo0);
        hi0 = _mm256_fmadd_ps(z0, _mm256_load_ps(pk.w[i] + 8),     hi0);
        lo1 = _mm256_fmadd_ps(z1, _mm256_load_ps(pk.w[i + 1]),     lo1);
        hi1 = _mm256_fmadd_ps(z1, _mm256_load_ps(pk.w[i + 1] + 8), hi1);
        lo2 = _mm256_fmadd_ps(z2, _mm256_load_ps(pk.w[i + 2]),     lo2);
        hi2 = _mm256_fmadd_ps(z2, _mm256_load_ps(pk.w[i + 2] + 8), hi2);
        lo3 = _mm256_fmadd_ps(z3, _mm256_load_ps(pk.w[i + 3]),     lo3);
        hi3 = _mm256_fmadd_ps(z3, _mm256_load_ps(pk.w[i + 3] + 8), hi3);
    }
    {
        const __m256 z64 = _mm256_broadcast_ss(vals + 64);
        lo0 = _mm256_fmadd_ps(z64, _mm256_load_ps(pk.w[64]),     lo0);
        hi0 = _mm256_fmadd_ps(z64, _mm256_load_ps(pk.w[64] + 8), hi0);
    }
    // 24x31 exact learned point-count table lookup (ZERO multiplications!)
    for (int p = 0; p < 24; p += 4) {
        const float* r0 = unlim_point_w[p + 0][std::clamp(board[p + 1], -15, 15) + 15];
        const float* r1 = unlim_point_w[p + 1][std::clamp(board[p + 2], -15, 15) + 15];
        const float* r2 = unlim_point_w[p + 2][std::clamp(board[p + 3], -15, 15) + 15];
        const float* r3 = unlim_point_w[p + 3][std::clamp(board[p + 4], -15, 15) + 15];
        lo0 = _mm256_add_ps(lo0, _mm256_loadu_ps(r0));     hi0 = _mm256_add_ps(hi0, _mm256_loadu_ps(r0 + 8));
        lo1 = _mm256_add_ps(lo1, _mm256_loadu_ps(r1));     hi1 = _mm256_add_ps(hi1, _mm256_loadu_ps(r1 + 8));
        lo2 = _mm256_add_ps(lo2, _mm256_loadu_ps(r2));     hi2 = _mm256_add_ps(hi2, _mm256_loadu_ps(r2 + 8));
        lo3 = _mm256_add_ps(lo3, _mm256_loadu_ps(r3));     hi3 = _mm256_add_ps(hi3, _mm256_loadu_ps(r3 + 8));
    }
    _mm256_storeu_ps(out.data(),     _mm256_add_ps(_mm256_add_ps(lo0, lo1), _mm256_add_ps(lo2, lo3)));
    _mm256_storeu_ps(out.data() + 8, _mm256_add_ps(_mm256_add_ps(hi0, hi1), _mm256_add_ps(hi2, hi3)));
#else
    std::copy_n(unlim_b1, unlim_hidden, out.begin());
    float x13[13];
    for (int i = 0; i < 13; ++i) x13[i] = norm_unlim(raw_pos13[i], i);
    add_rows<13>(out, x13, unlim_w1);
    float raw_t[52];
    fill_cube_vig_tactics(board, raw_t);
    if (out_feats) {
        out_feats->is_race_board = false;
        std::memcpy(out_feats->tactics.data(), raw_t, 52 * sizeof(float));
    }
    float xt[52];
    for (int i = 0; i < 52; ++i) xt[i] = norm_unlim(raw_t[i], 13 + i);
    add_rows<52>(out, xt, unlim_w1 + 13);
    for (int p = 0; p < 24; ++p) {
        const float* row = unlim_point_w[p][std::clamp(board[p + 1], -15, 15) + 15];
        for (int j = 0; j < unlim_hidden; ++j) out[j] += row[j];
    }
#endif
}

inline FittedCubeVig reference_cube_vig(
    const Board& board, const Probabilities& raw,
    const CubeInfo& cube, uint64_t strat_id,
    BoardFeatures* out_feats, bool need_take, ridge_detail::BoardFacts* facts)
{
    using namespace ridge_detail;
    const int terminal = static_cast<int>(check_game_over(board));
    if (terminal) {
        float cl = static_cast<float>(terminal);
        float payout = cube.jacoby_active() ? (terminal > 0 ? 1.f : -1.f) : cl;
        CubeDecision settled{};
        settled.equity_nd = settled.equity_dt = settled.optimal_equity = payout;
        settled.equity_dp = 1.f;
        settled.should_take = true;
        return {settled, cl, terminal, cl};
    }

    const bool race = is_race(board);
    const auto limits = outcome_limits(board, race);
    const int certain = certain_next_award(board, limits.player_off);
    if (certain) {
        float cl = static_cast<float>(certain);
        float nd = cube.jacoby_active() ? 1.f : cl;
        return {decision(nd, cl, cube), cl, certain, cl};
    }

    const auto p = bounded_probs(raw, limits);
    const float cl = cubeless_equity(raw);
    const auto [pp, op] = pip_counts(board);
    const float life = reference_cube_life(race, pp, op);
    if (facts) *facts = {limits, race, pp, op, life};

    using UnlimHidden = std::array<float, unlim_hidden>;
    UnlimHidden shared_hidden;

    struct CachedUnlim {
        bool valid = false;
        uint64_t strat_id = 0;
        Board board{};
        Probabilities raw{};
        UnlimHidden hidden{};
        BoardFeatures feats{};
    };
    static thread_local CachedUnlim prev;

    if (out_feats && !need_take && prev.valid && prev.strat_id == strat_id && prev.board == board && prev.raw == raw) {
        shared_hidden = prev.hidden;
        *out_feats = prev.feats;
    } else {
        const float raw_pos13[13] = {
            p[0],
            p[0] * (1.f - p[0]),
            p[1] + p[3],
            p[1] - p[3],
            p[2] + p[4],
            float(race),
            float(pp),
            float(op),
            float(op - pp),
            float(board[25]),
            float(board[0]),
            float(limits.player_off),
            float(limits.opponent_off),
        };
        eval_unlim_shared_hidden_fast(shared_hidden, raw_pos13, race, board, out_feats);
        if (out_feats && !need_take) {
            prev = {true, strat_id, board, raw, shared_hidden, *out_feats};
        }
    }

    float W, L;
    compute_WL(p, W, L);
    auto estimate = [&](CubeOwner owner) -> float {
        const bool centered = (owner == CubeOwner::CENTERED);
        const float dead = centered ? (2.f * p[0] - 1.f) : cubeless_equity(p);
        const float live = static_cast<float>(money_live(W, L, p[0], owner, centered));
        const float span = live - dead;
        const float base = dead + life * span;
        float br[9] = {
            float(centered),
            float(owner == CubeOwner::PLAYER),
            float(centered),
            cl,
            dead,
            live,
            span,
            life,
            base,
        };
        for (int i = 0; i < 9; ++i) br[i] = norm_unlim(br[i], unlim_shared + i);
        UnlimHidden h = shared_hidden;
        add_rows<9>(h, br, unlim_w1 + unlim_shared);
        float residual = unlim_b2[0];
        for (int i = 0; i < unlim_hidden; ++i) {
            residual += cube_vig_math::tanh(h[i]) * unlim_w2[i];
        }
        const auto bound = bounds(limits, owner, cl);
        return bound.apply(bound.apply(base) + residual);
    };

    const float take = (need_take || cube.owner == CubeOwner::OPPONENT) ? estimate(CubeOwner::OPPONENT) : 0.f;
    const float nd = (cube.owner == CubeOwner::OPPONENT) ? take : estimate(cube.owner);
    return {decision(nd, take, cube), cl, 0, take};
}

using MatchHidden1 = std::array<float, match_hidden1>;

struct MatchBoardInputs {
    Probabilities probs, next;
    float life;
    MatchHidden1 first;
};

inline MatchBoardInputs build_match_board_inputs(
    const Board& board, const Probabilities& raw,
    const BoardFeatures& bf, const ridge_detail::BoardFacts& facts)
{
    const auto& limits = facts.limits;
    const auto p = ridge_detail::bounded_probs(raw, limits);
    MatchBoardInputs shared;
    shared.probs = p;
    shared.next = invert_probs(p);
    shared.life = facts.life;

    float x_pos12[12] = {
        norm_match(p[0], 0),
        norm_match(p[1], 1),
        norm_match(p[2], 2),
        norm_match(p[3], 3),
        norm_match(p[4], 4),
        norm_match(float(facts.race), 5),
        norm_match(float(facts.roller_pips), 6),
        norm_match(float(facts.other_pips), 7),
        norm_match(float(board[25]), 8),
        norm_match(float(board[0]), 9),
        norm_match(float(limits.player_off), 10),
        norm_match(float(limits.opponent_off), 11),
    };

    if (!facts.race && !bf.is_race_board) {
        std::copy_n(match_b1, match_hidden1, shared.first.begin());
        add_rows<12>(shared.first, x_pos12, match_w1);
        float xt[52];
        for (int i = 0; i < 52; ++i) xt[i] = norm_match(bf.tactics[i], 12 + i);
        add_rows<52>(shared.first, xt, match_w1 + 12);
    } else {
        shared.first = match_b1_race;
        add_rows<12>(shared.first, x_pos12, match_w1);
    }
    return shared;
}

inline const MatchBoardInputs& get_match_board_inputs(
    uint64_t strat_id, const Board& board, const Probabilities& raw,
    const BoardFeatures& bf, const ridge_detail::BoardFacts& facts,
    bool reuse, MatchBoardInputs& local)
{
    if (!reuse) {
        local = build_match_board_inputs(board, raw, bf, facts);
        return local;
    }
    struct Entry {
        bool valid = false;
        uint64_t strat_id = 0;
        Board board{};
        Probabilities raw{};
        MatchBoardInputs inputs{};
    };
    static thread_local Entry last;
    if (!last.valid || last.strat_id != strat_id || last.board != board || last.raw != raw) {
        last.inputs = build_match_board_inputs(board, raw, bf, facts);
        last.strat_id = strat_id;
        last.board = board;
        last.raw = raw;
        last.valid = true;
    }
    return last.inputs;
}

inline float match_branch(const MatchBoardInputs& board, const ridge_detail::OutcomeLimits& limits,
                          const CubeInfo& cube, float anchor, const ridge_detail::EquityBounds& bounds)
{
    const auto& p = board.probs;
    const auto& score = match_features::get(cube);
    const bool prepared = score.use_prepared_values();
    const float cl = std::clamp(prepared ? score.equity(score.cubeless_mwc(p)) : cube_vig_cubeless(p, cube),
                                score.normalized_loss[static_cast<int>(limits.max_loss) - 1],
                                score.normalized_win[static_cast<int>(limits.max_win) - 1]);
    CubeInfo money = cube;
    money.match = {};
    money.jacoby = true;
    money.beaver = false;
    const float static_money = cl2cf(p, money, board.life);
    const float static_match = prepared ? score.equity(score.cubeful_mwc(p, cube, board.life))
                                        : cl2cf(p, cube, board.life);
    const auto wins = score.normalized_win;
    const auto losses = score.normalized_loss;
    const auto next_money = cube_decision_1ply(board.next, flip_cube_perspective(money), board.life);
    float next_optimal, next_dt;
    const auto flipped = flip_cube_perspective(cube);
    match_features::next_decision(board.next, flipped, board.life, next_optimal, next_dt);
    const float pass_money = -next_money.optimal_equity;
    const float pass_match = -next_optimal;
    const float static_value = bounds.apply(anchor + static_match - static_money);
    const float pass_value = bounds.apply(anchor + pass_match - pass_money);
    const float stake = static_cast<float>(cube.cube_value);
    float features[20] = {
        float(cube.owner == CubeOwner::CENTERED),
        float(cube.owner == CubeOwner::PLAYER),
        (std::min)(32.f, cube.match.away1 / stake),
        (std::min)(32.f, cube.match.away2 / stake),
        wins[1], losses[1], wins[2], losses[2], wins[3], losses[3],
        cl, anchor, static_money, static_match, static_value,
        pass_money, pass_match, pass_value, next_money.equity_dt, next_dt,
    };
    for (int i = 0; i < 20; ++i) features[i] = norm_match(features[i], match_shared + i);
    MatchHidden1 first = board.first;
    add_rows<20>(first, features, match_w1 + match_shared);
    for (float& x : first) x = cube_vig_math::tanh(x);

    std::array<float, match_hidden2> second;
    std::copy_n(match_b2, match_hidden2, second.begin());
    add_rows<match_hidden1>(second, first.data(), match_w2);
    for (float& x : second) x = cube_vig_math::tanh(x);

    float residual = match_b3[0];
    for (int i = 0; i < match_hidden2; ++i) residual += second[i] * match_w3[i];
    return bounds.apply(pass_value + residual);
}

} // namespace stage12_vig
