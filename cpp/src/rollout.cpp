// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bgbot/rollout.h"
#include "bgbot/cube_vig_ridge.h"
#include "bgbot/rollout_vr.h"
#include "bgbot/multipy.h"
#include "bgbot/cube.h"
#include "bgbot/match_equity.h"
#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/encoding.h"
#include "bgbot/bearoff.h"
#include "bgbot/neural_net.h"
#include "bgbot/hybrid_nnue.h"
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>
#include <limits>
#include <thread>
#include <atomic>
#include <string>

// Define ROLLOUT_PROFILE to enable lightweight per-phase timing counters.
// #define ROLLOUT_PROFILE
#ifdef ROLLOUT_PROFILE
#include <chrono>
namespace rollout_profile {
    static std::atomic<int64_t> vr_time_ns{0};
    static std::atomic<int64_t> trunc_time_ns{0};
    static std::atomic<int64_t> cube_time_ns{0};
    static std::atomic<int64_t> movegen_time_ns{0};
    static std::atomic<int64_t> bmi_time_ns{0};
    static std::atomic<int64_t> trial_count{0};

    void reset() {
        vr_time_ns = 0; trunc_time_ns = 0; cube_time_ns = 0;
        movegen_time_ns = 0; bmi_time_ns = 0; trial_count = 0;
    }
    void print() {
        int64_t n = trial_count.load();
        printf("  Profile: vr=%.1fms bmi=%.1fms trunc=%.1fms cube=%.1fms movegen=%.1fms trials=%lld\n",
               vr_time_ns / 1e6, bmi_time_ns / 1e6, trunc_time_ns / 1e6, cube_time_ns / 1e6,
               movegen_time_ns / 1e6, (long long)n);
    }
}
#define ROLLOUT_TIMER_START auto _rp_timer = std::chrono::high_resolution_clock::now()
#define ROLLOUT_TIMER_ADD(counter) rollout_profile::counter.fetch_add( \
    std::chrono::duration_cast<std::chrono::nanoseconds>( \
        std::chrono::high_resolution_clock::now() - _rp_timer).count(), \
    std::memory_order_relaxed)
#else
namespace rollout_profile {
    inline void reset() {}
    inline void print() {}
}
#define ROLLOUT_TIMER_START (void)0
#define ROLLOUT_TIMER_ADD(counter) (void)0
#endif

namespace bgbot {

// ======================== Static Data ========================

const std::array<RolloutStrategy::DiceRoll, 21> RolloutStrategy::ALL_ROLLS = {{
    {1,1,1}, {2,2,1}, {3,3,1}, {4,4,1}, {5,5,1}, {6,6,1},
    {1,2,2}, {1,3,2}, {1,4,2}, {1,5,2}, {1,6,2},
    {2,3,2}, {2,4,2}, {2,5,2}, {2,6,2},
    {3,4,2}, {3,5,2}, {3,6,2},
    {4,5,2}, {4,6,2},
    {5,6,2}
}};

namespace {
constexpr std::array<std::array<int, 7>, 7> kOrderedRollToIndex = {{
    {-1, -1, -1, -1, -1, -1, -1},
    {-1,  0,  6,  7,  8,  9, 10},
    {-1,  6,  1, 11, 12, 13, 14},
    {-1,  7, 11,  2, 15, 16, 17},
    {-1,  8, 12, 15,  3, 18, 19},
    {-1,  9, 13, 16, 18,  4, 20},
    {-1, 10, 14, 17, 19, 20,  5},
}};

int trial_chunk_size(int depth, int trials, int workers) {
    // Full games vary widely in length. Let each idle worker take the next
    // game, as for short truncated batches with few trials per worker.
    return depth <= 0 || trials / workers < 32 ? 1 : 8;
}

int trial_report_interval(int depth, int trials, int workers) {
    // Full-game workers claim individual paths, but a caller can publish
    // every progress event. Keep updates at least eight paths apart in
    // parallel full rollouts, including each batch of an adaptive cube call.
    const int minimum = depth <= 0 && workers > 1 ? 8 : 1;
    return std::max(minimum, trials / 100);
}

// ---- Recorded-rollout helpers (record_paths) ----

constexpr float kRecNaN = std::numeric_limits<float>::quiet_NaN();

// Mover-relative cube owner: 0 centred, 1 mover, 2 opponent.
inline int8_t rec_owner_code(CubeOwner o) {
    return o == CubeOwner::CENTERED ? 0 : (o == CubeOwner::PLAYER ? 1 : 2);
}

// Starting-mover-relative owner: 0 centred, +1 starting mover, -1 the other.
inline int8_t rec_sp_owner(CubeOwner o, bool mover_is_sp) {
    if (o == CubeOwner::CENTERED) return 0;
    return ((o == CubeOwner::PLAYER) == mover_is_sp) ? 1 : -1;
}

// A cube decision's ND/DT/DP in the recording's units: money equity per
// current cube as decided; match values (mwc2eq'd by the decision code) back
// to the mover's MWC.
inline std::array<float, 3> rec_cube_values(const CubeDecision& cd, const CubeInfo& cube) {
    if (cube.is_money()) return {cd.equity_nd, cd.equity_dt, cd.equity_dp};
    const int a1 = cube.match.away1, a2 = cube.match.away2, cv = cube.cube_value;
    const bool craw = cube.match.is_crawford;
    return {eq2mwc(cd.equity_nd, a1, a2, cv, craw),
            eq2mwc(cd.equity_dt, a1, a2, cv, craw),
            eq2mwc(cd.equity_dp, a1, a2, cv, craw)};
}

// A rollout may reuse clamped probabilities from the move-one cache. The
// fitted model uses the canonical cubeless anchor (the same
// pre-roll NN / bearoff evaluation as the public cube action).
CubeDecision trial_cube_decision(const Board& board, std::array<float, NUM_OUTPUTS>& probs,
                                 const CubeInfo& cube, const Strategy& base, float x) {
    if (!fitted_cube_vig_supported(cube, base.cube_vig_model()))
        return cube_decision_1ply(probs, cube, cube.cube_x_override >= 0.f ? cube.cube_x_override : x);
    probs = invert_probs(base.evaluate_probs(flip(board), is_race(board)));
    return evaluate_cube_vig_1ply(board, probs, cube, base, x);
}

// Both sides of the roll-luck control use the same probability-only Janowski
// approximation. Its role here is variance reduction; eligible trial moves
// and decisions are selected by the configured board-aware model.
float rollout_post_value(const std::array<float, NUM_OUTPUTS>& probs, const CubeInfo& cube,
                         float cube_x, GameResult result, int basis_cube) {
    const float cf = post_move_cubeful_equity_1ply(probs, cube, cube_x, result);
    if (cube.is_money()) return cf * cube.cube_value / basis_cube;
    return eq2mwc(cf, cube.match.away1, cube.match.away2, cube.cube_value, cube.match.is_crawford);
}

// A reported checker value uses the selected evaluation policy. Roll luck
// itself continues to use the paired control above for both terms.
float recorded_post_value(const Board& board, std::array<float, NUM_OUTPUTS>& probs,
                          const CubeInfo& cube, float x, GameResult result, int basis,
                          const Strategy& base) {
    if (!fitted_cube_vig_supported(cube, base.cube_vig_model()))
        return rollout_post_value(probs, cube, x, result, basis);
    const float cf = evaluate_checker_vig_1ply(board, probs, cube, base, x);
    if (cube.is_money()) return cf * cube.cube_value / basis;
    return eq2mwc(cf, cube.match.away1, cube.match.away2, cube.cube_value, cube.match.is_crawford);
}

// A nested checker rollout can enter the same generator on the same worker
// while its caller still holds a candidate index. An active frame owns its
// buffer. Sequential frames reuse the idle allocation on this worker.
template<class T>
class TrialMoveScratch {
    inline static thread_local std::unique_ptr<T> idle_;
    std::unique_ptr<T> storage_ = std::move(idle_);
public:
    TrialMoveScratch() {
        if (!storage_) storage_ = std::make_unique<T>();
    }
    ~TrialMoveScratch() { idle_ = std::move(storage_); }
    T& get() { return *storage_; }
};

} // namespace

// ======================== Cache Management ========================

// The same board can occur in several trials even after the opening rolls.
// The VR policy depends on the board and the active selection cubes. The base
// evaluator and bearoff database are fixed for the lifetime of this table.
struct RolloutStrategy::VarianceReductionCache {
    static constexpr int capacity = 2048;
    using Probabilities = std::array<std::array<float, NUM_OUTPUTS>, Move0Cache::N_ROLLS>;
    using Picks = std::array<int, Move0Cache::N_ROLLS>;

    struct Entry {
        Board board;
        std::array<CubeInfo, 4> cubes;
        int cube_count;
        float cube_x;
        Probabilities probabilities;
        Picks picks;
        std::array<GameResult, Move0Cache::N_ROLLS> results;
    };
    std::array<std::atomic<uint8_t>, capacity> state;
    std::array<Entry, capacity> entries;

    VarianceReductionCache() {
        for (auto& slot : state) slot.store(0, std::memory_order_relaxed);
    }

    static size_t slot_for(const Board& board) {
        return rollout_board_hash(board) & (capacity - 1);
    }

    static bool same_cube(const CubeInfo& a, const CubeInfo& b) {
        return a.cube_value == b.cube_value && a.owner == b.owner &&
            a.match.away1 == b.match.away1 && a.match.away2 == b.match.away2 &&
            a.match.is_crawford == b.match.is_crawford &&
            a.cube_x_override == b.cube_x_override && a.jacoby == b.jacoby &&
            a.beaver == b.beaver && a.max_cube_value == b.max_cube_value;
    }

    const Entry* lookup(size_t slot, const Board& board, const CubeInfo* cubes,
                        int cube_count, float cube_x) const {
        if (state[slot].load(std::memory_order_acquire) != 2) return nullptr;
        const Entry& entry = entries[slot];
        if (entry.board != board || entry.cube_count != cube_count || entry.cube_x != cube_x)
            return nullptr;
        for (int b = 0; b < cube_count; ++b) {
            if (!same_cube(entry.cubes[b], cubes[b])) return nullptr;
        }
        return &entry;
    }

    void publish(size_t slot, const Board& board, const CubeInfo* cubes, int cube_count,
                 float cube_x, const Probabilities& probabilities, const Picks& picks,
                 const std::array<GameResult, Move0Cache::N_ROLLS>& results) {
        // Every slot has a single writer; a concurrent fill or a collision
        // leaves the original evaluation intact. Published data is immutable.
        uint8_t empty = 0;
        if (!state[slot].compare_exchange_strong(empty, 1, std::memory_order_relaxed)) return;
        Entry& entry = entries[slot];
        entry.board = board;
        entry.cube_count = cube_count;
        for (int b = 0; b < cube_count; ++b) entry.cubes[b] = cubes[b];
        entry.cube_x = cube_x;
        entry.probabilities = probabilities;
        entry.picks = picks;
        entry.results = results;
        state[slot].store(2, std::memory_order_release);
    }
};

RolloutStrategy::Move1Cache::Move1Cache(const RolloutConfig& config) {
    for (int i = 0; i < Move0Cache::N_ROLLS; ++i) {
        state[i].store(0, std::memory_order_relaxed);
        cd_state[i].store(0, std::memory_order_relaxed);
    }
    // Allocate once per rollout. Short or low-trial runs have limited reuse.
    if (config.enable_vr && config.truncation_depth > 2 && config.n_trials >= 288) {
        vr_cache = std::make_unique<VarianceReductionCache>();
    }
}

RolloutStrategy::Move1Cache::~Move1Cache() = default;

void RolloutStrategy::clear_internal_caches() const {
    // Clear thread-local PosCache (shared by all MultiPlyStrategy instances
    // on this thread). This prevents state accumulation across independent
    // positions that could lead to memory corruption with deep decision plies.
    if (auto* mps = dynamic_cast<MultiPlyStrategy*>(checker_strat_.get())) {
        mps->clear_cache();
    }
    // Other strategies share the same thread_local cache, but clearing
    // it separately is a no-op since clear_cache() memsets the shared cache.

    // Also clear the cross-thread shared position cache.
    if (shared_pos_cache_) {
        shared_pos_cache_->clear();
    }

    // Clear this thread's cubeful evaluation cache (pool threads clear
    // their own at the start of each parallel rollout dispatch).
    clear_cubeful_eval_cache();
}

// Helper: propagate bearoff DB to a Strategy that may be MultiPly or Rollout.
static void propagate_bearoff_db(Strategy* strat, const BearoffDB* db) {
    if (!strat) return;
    if (auto* mps = dynamic_cast<MultiPlyStrategy*>(strat)) {
        mps->set_bearoff_db(db);
    } else if (auto* rs = dynamic_cast<RolloutStrategy*>(strat)) {
        rs->set_bearoff_db(db);
    }
}

void RolloutStrategy::set_bearoff_db(const BearoffDB* db) {
    bearoff_db_ = db;
    // Create bearoff-wrapped version of base_ for cubeful evaluations
    // (cubeful_equity_nply needs a 1-ply strategy with bearoff support).
    if (db && db->is_loaded()) {
        base_bearoff_ = std::make_shared<BearoffStrategy>(base_, db);
    } else {
        base_bearoff_ = nullptr;
    }
    // Propagate to all internal strategies so N-ply evaluations use exact
    // bearoff probs at their 1-ply leaf nodes.
    propagate_bearoff_db(checker_strat_.get(), db);
    propagate_bearoff_db(checker_late_strat_.get(), db);
    propagate_bearoff_db(truncation_strat_.get(), db);
    if (cube_inner_rollout_) cube_inner_rollout_->set_bearoff_db(db);
    if (cube_late_inner_rollout_) cube_late_inner_rollout_->set_bearoff_db(db);
}

void RolloutStrategy::set_move_filter(std::shared_ptr<Strategy> filter) {
    move_filter_ = filter;
    // Propagate to MultiPlyStrategy instances used for checker play
    auto propagate = [&](Strategy* strat) {
        if (auto* mps = dynamic_cast<MultiPlyStrategy*>(strat)) {
            mps->set_move_prefilter(filter);
        }
    };
    propagate(checker_strat_.get());
    propagate(checker_late_strat_.get());
    propagate(truncation_strat_.get());
}

// ======================== Cancellation ========================

void RolloutStrategy::cancel() {
    owned_cancel_flag_.store(true, std::memory_order_relaxed);
    config_.cancel_flag = &owned_cancel_flag_;
}

void RolloutStrategy::reset_cancel() {
    owned_cancel_flag_.store(false, std::memory_order_relaxed);
    config_.cancel_flag = &owned_cancel_flag_;
}

bool RolloutStrategy::is_cancelled() const {
    return config_.cancel_flag &&
           config_.cancel_flag->load(std::memory_order_relaxed);
}

// ======================== Constructor ========================

// Helper: build a Strategy from a TrialEvalConfig.
// Returns base for 1-ply, MultiPlyStrategy for N-ply, or a child RolloutStrategy
// for truncated rollout (single-threaded, lightweight).
static std::shared_ptr<Strategy> build_eval_strategy(
    const TrialEvalConfig& eval,
    int effective_ply,
    const std::shared_ptr<Strategy>& base,
    const std::shared_ptr<Strategy>& filter_base,
    const MoveFilter& internal_filter)
{
    if (eval.is_rollout()) {
        // Truncated rollout: create child RolloutStrategy with n_threads=1
        RolloutConfig inner;
        inner.n_trials = eval.rollout_trials;
        inner.truncation_depth = eval.rollout_depth;
        inner.decision_ply = eval.rollout_ply;
        inner.n_threads = 1;
        inner.enable_vr = true;
        inner.seed = 42;
        if (filter_base) {
            return std::make_shared<RolloutStrategy>(base, filter_base, inner);
        }
        return std::make_shared<RolloutStrategy>(base, inner);
    }

    int ply = eval.is_set() ? eval.ply : effective_ply;
    if (ply > 1) {
        if (filter_base) {
            return std::make_shared<MultiPlyStrategy>(
                base, filter_base, ply, internal_filter);
        }
        return std::make_shared<MultiPlyStrategy>(
            base, ply, internal_filter);
    }
    return base;
}

// Resolve a TrialEvalConfig, applying defaults from legacy fields.
static TrialEvalConfig resolve_cube_eval_config(
    const TrialEvalConfig& cfg, int default_ply)
{
    if (cfg.is_set()) return cfg;
    TrialEvalConfig resolved;
    resolved.ply = default_ply;
    return resolved;
}

// Helper: build all per-purpose strategies for rollout internals.
// If filter_base is provided, creates hybrid MultiPlyStrategy (fast filter + accurate leaf).
static void build_rollout_strategies(
    const std::shared_ptr<Strategy>& base,
    const std::shared_ptr<Strategy>& filter_base,
    const RolloutConfig& config,
    std::shared_ptr<Strategy>& checker_strat,
    std::shared_ptr<Strategy>& checker_late_strat,
    TrialEvalConfig& cube_eval_config,
    TrialEvalConfig& cube_late_eval_config,
    std::shared_ptr<RolloutStrategy>& cube_inner_rollout,
    std::shared_ptr<RolloutStrategy>& cube_late_inner_rollout,
    std::shared_ptr<Strategy>& truncation_strat)
{
    MoveFilter internal_filter = {2, 0.03f};

    // Resolve effective ply values from legacy fields
    int checker_ply = config.decision_ply;
    int checker_late_ply_eff = (config.late_ply >= 1) ? config.late_ply : config.decision_ply;

    // Build checker strategies
    checker_strat = build_eval_strategy(
        config.checker, checker_ply, base, filter_base, internal_filter);

    // Build late checker strategy (share if same config)
    if (!config.checker_late.is_set() && !config.checker.is_set()
        && checker_late_ply_eff == checker_ply) {
        checker_late_strat = checker_strat;
    } else {
        checker_late_strat = build_eval_strategy(
            config.checker_late.is_set() ? config.checker_late : config.checker,
            checker_late_ply_eff, base, filter_base, internal_filter);
    }

    // Resolve cube eval configs (cube defaults to decision_ply to match checker play)
    cube_eval_config = resolve_cube_eval_config(config.cube, checker_ply);
    cube_late_eval_config = resolve_cube_eval_config(
        config.cube_late.is_set() ? config.cube_late : config.cube,
        checker_late_ply_eff);

    // Build inner rollout strategies for truncated rollout cube decisions
    auto make_inner_rollout = [&](const TrialEvalConfig& cfg)
            -> std::shared_ptr<RolloutStrategy> {
        if (!cfg.is_rollout()) return nullptr;
        RolloutConfig inner;
        inner.n_trials = cfg.rollout_trials;
        inner.truncation_depth = cfg.rollout_depth;
        inner.decision_ply = cfg.rollout_ply;
        inner.n_threads = 1;
        inner.enable_vr = true;
        inner.seed = 42;
        if (filter_base) {
            return std::make_shared<RolloutStrategy>(base, filter_base, inner);
        }
        return std::make_shared<RolloutStrategy>(base, inner);
    };
    cube_inner_rollout = make_inner_rollout(cube_eval_config);
    cube_late_inner_rollout = make_inner_rollout(cube_late_eval_config);

    // Truncation evaluation strategy. N-ply truncation evaluations go
    // through the cubeful evaluation engine (cube_eval.cpp) inside
    // run_trial_unified — the fused cubeful walk and the dead-cube cubeless
    // walk — so the only direct evaluate_probs use left is the 1-ply case,
    // which is just the base strategy.
    truncation_strat = base;
}

// Clone only the evaluator policy. S11 checker weights and any bearoff DB
// remain shared with the caller. Child rollouts inherit this trial base.
static std::shared_ptr<Strategy> trial_base(std::shared_ptr<Strategy> base, const RolloutConfig& config) {
    if (!base || base->cube_vig_model() == CubeVigModel::Janowski || config.uses_selected_cube_vig())
        return base;
    if (auto s11 = std::dynamic_pointer_cast<BackgameAwarePairStrategy>(base))
        return s11->with_janowski_vig();
    if (auto hf = std::dynamic_pointer_cast<HybridFunnelStrategy>(base)) {
        if (hf->keep_cubeful_in_rollout_trials()) return base;
        return hf->with_janowski_vig();
    }
    if (auto bearoff = std::dynamic_pointer_cast<BearoffStrategy>(base)) {
        return std::make_shared<BearoffStrategy>(trial_base(bearoff->shared_base(), config), &bearoff->db());
    }
    return base;
}

RolloutStrategy::RolloutStrategy(std::shared_ptr<Strategy> base, RolloutConfig config)
    : RolloutStrategy(std::move(base), nullptr, config) {}

RolloutStrategy::RolloutStrategy(std::shared_ptr<Strategy> base,
                                 std::shared_ptr<Strategy> filter_base,
                                 RolloutConfig config)
    : base_(trial_base(std::move(base), config))
    , config_(config)
    , cached_max_moves_((config.truncation_depth > 0)
                       ? config.truncation_depth + 10
                       : 200)
{
    build_rollout_strategies(base_, trial_base(std::move(filter_base), config), config_,
                             checker_strat_, checker_late_strat_,
                             cube_eval_config_, cube_late_eval_config_,
                             cube_inner_rollout_, cube_late_inner_rollout_,
                             truncation_strat_);

    // Effective truncation ply (for N-ply cubeful evaluation at truncation)
    truncation_ply_ = (config_.truncation_ply >= 1) ? config_.truncation_ply : config_.decision_ply;

    // VR enabled flag
    vr_enabled_ = config_.enable_vr;

    if (config_.n_trials > 0 && cached_max_moves_ > 0) {
        generate_stratified_dice(
            config_.n_trials, cached_max_moves_, config_.seed, cached_dice_);
    }

    if (rollout_thread_count(config_.n_trials) > 1) {
        shared_pos_cache_ = std::make_unique<SharedPosCache>();
    }
}

// ======================== Stratified Dice (GNUbg-style) ========================

void RolloutStrategy::PerArray::init(uint32_t s) {
    if (seed == static_cast<int>(s)) return;

    // Use a simple PRNG to generate permutations (equivalent to GNUbg's ISAAC)
    std::mt19937 rng(s);

    for (int i = 0; i < 6; ++i) {
        // j starts at i (no need for permutations below the diagonal)
        for (int j = i; j < 128; ++j) {
            // Initialize identity permutation
            for (uint8_t k = 0; k < 36; ++k) {
                perm[i][j][k] = k;
            }
            // Fisher-Yates shuffle
            for (int k = 0; k < 35; ++k) {
                int r = rng() % (36 - k);
                std::swap(perm[i][j][k], perm[i][j][k + r]);
            }
        }
    }
    seed = static_cast<int>(s);
}

void RolloutStrategy::generate_stratified_dice(
    int n_trials, int max_moves, uint32_t seed,
    std::vector<std::vector<std::pair<int,int>>>& dice_out)
{
    dice_out.resize(n_trials);

    // Initialize hierarchical permutation array
    PerArray pa;
    pa.seed = -1;
    pa.init(seed);

    for (int t = 0; t < n_trials; ++t) {
        dice_out[t].resize(max_moves);

        // Per-trial RNG for rolls beyond the stratified range
        std::mt19937 trial_rng(seed + static_cast<uint32_t>(t) * 1000003u + 7u);
        std::uniform_int_distribution<int> die(1, 6);

        for (int m = 0; m < max_moves; ++m) {
            if (m < 128) {
                // Quasi-random: compose hierarchical permutations.
                // For 36^N trials, the first N rolls are jointly stratified.
                // Level i uses turn=m and composes from the previous level's output.
                unsigned int j = 0;
                unsigned int k = 1;  // 36^i
                int max_level = std::min(5, m);
                for (int i = 0; i <= max_level; ++i) {
                    j = pa.perm[i][m][((t / k) + j) % 36];
                    k *= 36;
                }
                dice_out[t][m] = {static_cast<int>(j / 6) + 1,
                                  static_cast<int>(j % 6) + 1};
            } else {
                // Beyond 128 turns: truly random
                dice_out[t][m] = {die(trial_rng), die(trial_rng)};
            }
        }
    }
}

// ======================== Cubeless N-Ply Selection ========================

// A dead money cube: cube_is_dead() is true, so the cubeful evaluation
// engine bypasses Janowski everywhere and its tree reduces exactly to a
// cubeless N-ply evaluation.
static const CubeInfo& dead_cube_info()
{
    static const CubeInfo dead = [] {
        CubeInfo c;
        c.cube_value = 1;
        c.max_cube_value = 1;
        return c;
    }();
    return dead;
}

// Cubeless N-ply move selection for trial moves. When the strategy is a
// MultiPlyStrategy, route through best_move_index_cubeful_multi with a
// single dead cube — with the cube dead, its 1-ply filter scores by plain
// cubeless equity and its rescore runs the batched cubeful evaluation
// engine (cube_eval.cpp) as a cubeless N-ply tree. Other strategies
// (1-ply base, child truncated-rollout evaluators) keep their own
// best_move_index.
static int cubeless_best_move_index(const Strategy& strat,
                                    const std::vector<Board>& candidates,
                                    const Board& pre_move_board)
{
    if (dynamic_cast<const MultiPlyStrategy*>(&strat)) {
        int pick = 0;
        strat.best_move_index_cubeful_multi(candidates, pre_move_board,
                                            &dead_cube_info(), 1,
                                            0.0f, &pick);
        return pick;
    }
    return strat.best_move_index(candidates, pre_move_board);
}

// ======================== VR Helper ========================

// Rollout branches share one played board, chosen by the first live cube.
// The static S11 selector ranks each cube independently. A deeper selector
// can use the other cubes when filtering moves for that first branch.
static int shared_board_move(const Strategy& strat, const std::vector<Board>& candidates,
                             const Board& board, const CubeInfo* cubes, int count, float cube_x) {
    if (count > 1 && fitted_cube_vig_supported(cubes[0], strat.cube_vig_model())) {
        const Strategy& checker = typeid(strat) == typeid(BearoffStrategy)
            ? static_cast<const BearoffStrategy&>(strat).base() : strat;
        if (typeid(checker) == typeid(BackgameAwarePairStrategy) ||
            typeid(checker) == typeid(HybridFunnelStrategy)) count = 1;
    }
    std::array<int, 4> picks{};
    strat.best_move_index_cubeful_multi(candidates, board, cubes, count, cube_x, picks.data());
    return picks[0];
}

// Evaluate probs of the best move for a given roll, from the MOVER's perspective.
// Returns evaluate_probs(chosen, board) for the best chosen move.
// Uses the provided strategy for both move selection and evaluation.
std::array<float, NUM_OUTPUTS> RolloutStrategy::best_move_probs(
    const Board& board, int d1, int d2,
    const Strategy& strat) const
{
    TrialMoveScratch<std::vector<Board>> scratch;
    auto& candidates = scratch.get();
    possible_boards(board, d1, d2, candidates);
    return best_move_probs_for_candidates(board, candidates, strat);
}

int RolloutStrategy::rollout_thread_count(int n_trials) const
{
    int n_threads = config_.n_threads;
    if (n_threads <= 0) {
        n_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (n_threads <= 0) n_threads = 1;

        // Truncated rollouts with N-ply move selection share many early-tree
        // subproblems. Keeping them on one worker preserves thread-local
        // MultiPly caches and is often faster than splitting the trials.
        // Allow opt-in via config_.parallelize_trials; default stays serial
        // to preserve cache locality and historical behavior.
        if (!config_.parallelize_trials && config_.truncation_depth > 0 && config_.decision_ply > 1) {
            n_threads = 1;
        }
    }

    n_threads = std::min(n_threads, n_trials);
    return std::max(1, n_threads);
}

std::array<float, NUM_OUTPUTS> RolloutStrategy::best_move_probs_for_candidates(
    const Board& board, const std::vector<Board>& candidates,
    const Strategy& strat, int* best_index,
    const CubeInfo* sel_cubes, int n_sel_cubes, float sel_cube_x) const
{
    // VR CONTRACT (see header): when the trial picks its move by cubeful
    // equity, rank candidates here by the SAME criterion, using the SAME
    // function the trial calls. Ranking cubelessly while the trial plays
    // the cubeful-best move gives luck a non-zero mean, which biases the
    // result without bound (it is what produced negative rolled-out
    // backgammon probabilities in decided races).
    if (sel_cubes && n_sel_cubes > 0 && candidates.size() > 1) {
        int idx = shared_board_move(strat, candidates, board, sel_cubes, std::min(n_sel_cubes, 4), sel_cube_x);
        if (idx < 0 || idx >= static_cast<int>(candidates.size())) idx = 0;
        if (best_index) *best_index = idx;
        GameResult tr = check_game_over(candidates[idx]);
        if (tr != GameResult::NOT_OVER) return terminal_probs(tr);
        auto probs = strat.evaluate_probs(candidates[idx], board);
        clamp_probs_to_board(probs, candidates[idx]);
        return probs;
    }

    if (candidates.empty()) {
        if (best_index) *best_index = -1;
        // No legal moves: pass. Probs describe `board` itself (the player
        // skipped their move), so clamp against `board`.
        auto probs = strat.evaluate_probs(board, board);
        clamp_probs_to_board(probs, board);
        return probs;
    }

    if (candidates.size() == 1) {
        GameResult r = check_game_over(candidates[0]);
        if (best_index) *best_index = 0;
        if (r != GameResult::NOT_OVER) {
            return terminal_probs(r);
        }
        auto probs = strat.evaluate_probs(candidates[0], board);
        clamp_probs_to_board(probs, candidates[0]);
        return probs;
    }

    // Fast batch path when using base_ (1-ply) or base_bearoff_ (1-ply
    // wrapped with the bearoff DB) directly.
    //
    // VR DB consistency (critical): when the bearoff DB is engaged, the actual
    // trial move is selected by the configured checker strategy. At N-ply that
    // strategy short-circuits bearoff leaves to the exact DB, so it plays the
    // DB-OPTIMAL move. The VR mean must use the SAME move, or luck =
    // (actual − mean) is biased. Selecting the best candidate with the raw NN
    // here (batch_evaluate_candidates_best_prob) and merely DB-correcting that
    // candidate's probs can pick a DB-suboptimal move whose DB value is < the
    // DB-optimal move actually played, so luck skews positive and the
    // VR-corrected result skews low (observed: a bearoff cube rollout reporting
    // P(win)=0.72 vs the exact 0.78). So when any candidate is in DB range,
    // rank candidates by exact DB equity (NN equity for any non-bearoff
    // boundary candidate) to match actual play. With no bearoff candidate, the
    // raw-NN fast path is already correct for VR (the trial plays the NN/N-ply
    // move and the mean uses the same), so it is kept unchanged.
    const bool is_base = (&strat == base_.get());
    const bool is_base_bearoff = (base_bearoff_ && &strat == base_bearoff_.get());
    if (is_base || is_base_bearoff) {
        if (is_base_bearoff && bearoff_db_) {
            bool all_bearoff = true, any_bearoff = false;
            for (const auto& c : candidates) {
                if (bearoff_db_->is_bearoff(c)) any_bearoff = true;
                else all_bearoff = false;
            }
            if (any_bearoff) {
                // NN equities are only needed for non-bearoff boundary
                // candidates; pure-bearoff positions skip the NN entirely.
                thread_local std::vector<double> nn_eq;
                if (!all_bearoff) {
                    nn_eq.resize(candidates.size());
                    base_->batch_evaluate_candidates_equity(
                        candidates, board, nn_eq.data());
                }
                double best_eq = -1e30;
                int best_db_idx = 0;
                for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
                    double eq;
                    GameResult gr = check_game_over(candidates[i]);
                    if (gr != GameResult::NOT_OVER) {
                        eq = static_cast<double>(static_cast<int>(gr));
                    } else if (bearoff_db_->is_bearoff(candidates[i])) {
                        auto p = bearoff_db_->lookup_probs(
                            candidates[i], /*post_move=*/true);
                        clamp_probs_to_board(p, candidates[i]);
                        eq = compute_equity(p);
                    } else {
                        eq = nn_eq[i];
                    }
                    if (eq > best_eq) { best_eq = eq; best_db_idx = i; }
                }
                std::array<float, NUM_OUTPUTS> best_probs{};
                GameResult gr = check_game_over(candidates[best_db_idx]);
                if (gr != GameResult::NOT_OVER) {
                    best_probs = terminal_probs(gr);
                } else if (bearoff_db_->is_bearoff(candidates[best_db_idx])) {
                    best_probs = bearoff_db_->lookup_probs(
                        candidates[best_db_idx], /*post_move=*/true);
                    clamp_probs_to_board(best_probs, candidates[best_db_idx]);
                } else {
                    best_probs = base_->evaluate_probs(
                        candidates[best_db_idx], board);
                    clamp_probs_to_board(best_probs, candidates[best_db_idx]);
                }
                if (best_index) *best_index = best_db_idx;
                return best_probs;
            }
        }
        std::array<float, NUM_OUTPUTS> best_probs{};
        int idx = base_->batch_evaluate_candidates_best_prob(
            candidates, board, nullptr, &best_probs);
        if (idx >= 0 && idx < static_cast<int>(candidates.size())) {
            clamp_probs_to_board(best_probs, candidates[idx]);
        }
        if (best_index) *best_index = idx;
        return best_probs;
    }

    // Non-base strategy (e.g. MultiPly N-ply): generous 1-ply pre-filter
    // to avoid evaluating clearly terrible candidates at expensive N-ply depth.
    // Threshold is 2x wider than TINY (0.08) to virtually never drop a good move.
    constexpr double VR_FILTER_THRESHOLD = 0.12;
    constexpr int VR_FILTER_MAX = 8;

    thread_local std::vector<double> eq_buf;
    eq_buf.resize(candidates.size());
    base_->batch_evaluate_candidates_equity(candidates, board, eq_buf.data());

    double best_1ply = -1e30;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (eq_buf[i] > best_1ply) best_1ply = eq_buf[i];
    }

    // Collect survivors within threshold
    thread_local std::vector<std::pair<double, int>> ranked;
    ranked.clear();
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (eq_buf[i] >= best_1ply - VR_FILTER_THRESHOLD) {
            ranked.push_back({eq_buf[i], static_cast<int>(i)});
        }
    }

    // If too many, sort and keep top VR_FILTER_MAX
    if (static_cast<int>(ranked.size()) > VR_FILTER_MAX) {
        std::partial_sort(ranked.begin(), ranked.begin() + VR_FILTER_MAX,
                          ranked.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        ranked.resize(VR_FILTER_MAX);
    }

    // Evaluate survivors at N-ply
    double best_eq = -1e30;
    std::array<float, NUM_OUTPUTS> best_probs = {};
    int best_original_idx = ranked.empty() ? 0 : ranked[0].second;

    for (const auto& [eq0, idx] : ranked) {
        GameResult r = check_game_over(candidates[idx]);
        std::array<float, NUM_OUTPUTS> probs;
        double eq;
        if (r != GameResult::NOT_OVER) {
            probs = terminal_probs(r);
            eq = static_cast<double>(static_cast<int>(r));
        } else {
            probs = strat.evaluate_probs(candidates[idx], board);
            clamp_probs_to_board(probs, candidates[idx]);
            eq = compute_equity(probs);
        }
        if (eq > best_eq) {
            best_eq = eq;
            best_probs = probs;
            best_original_idx = idx;
        }
    }

    if (best_index) *best_index = best_original_idx;
    return best_probs;
}

void RolloutStrategy::prefill_move0_cache(
    const Board& start_board, Move0Cache& cache, int n_threads,
    SharedPosCache* shared, const CubeInfo* select_cubes, int n_select_cubes) const
{
    // Move0 uses checker strategy for move selection.
    // This also warms the per-thread cubeful evaluation cache that later
    // trial-move selection and truncation evaluation hit.
    const auto& current_strat = *checker_strat_;

    // When cube-aware selection is active, precompute cube_x once for the
    // start board (cube_efficiency's current impl is position-only, so this
    // is exact). cube_x is currently unused at N-ply (the cubeful tree
    // computes leaf cube_x per leaf), but passed for interface consistency.
    const bool cube_aware = (select_cubes != nullptr && n_select_cubes > 0);
    float cube_x_stamp = 0.0f;
    if (cube_aware) {
        std::array<float, NUM_OUTPUTS> dummy{};
        auto [pp, op] = pip_counts(start_board);
        cube_x_stamp = cube_efficiency(dummy, is_race(start_board), pp, op, base_->cube_vig_model(), !select_cubes[0].is_money());
    }

    auto compute_roll = [&](int roll_idx) {
        if (shared) MultiPlyStrategy::set_shared_cache(shared);
        cache.chosen[roll_idx] = choose_move0(start_board, roll_idx, current_strat,
                                              select_cubes, n_select_cubes,
                                              cube_x_stamp, nullptr);
        cache.state[roll_idx].store(2, std::memory_order_release);
        if (shared) MultiPlyStrategy::set_shared_cache(nullptr);
    };

    const int workers = std::min<int>(Move0Cache::N_ROLLS, std::max(1, n_threads));
    if (workers <= 1) {
        for (int i = 0; i < Move0Cache::N_ROLLS; ++i) {
            compute_roll(i);
        }
    } else {
        multipy_parallel_for(Move0Cache::N_ROLLS, workers, compute_roll);
    }
}

Board RolloutStrategy::choose_move0(
    const Board& start_board, int roll_idx, const Strategy& strat,
    const CubeInfo* select_cubes, int n_select_cubes, float cube_x_stamp,
    RecordOpening* opening) const
{
    TrialMoveScratch<std::vector<Board>> scratch;
    auto& candidates = scratch.get();
    candidates.clear();
    possible_boards_unsorted(start_board,
                             ALL_ROLLS[roll_idx].d1,
                             ALL_ROLLS[roll_idx].d2,
                             candidates);

    const bool cube_aware = (select_cubes != nullptr && n_select_cubes > 0);
    // Recording only: the N-ply selection's own scores.
    std::vector<MultiPlyStrategy::ScoredCandidate> scores;
    const MultiPlyStrategy* scored_strat =
        opening ? dynamic_cast<const MultiPlyStrategy*>(&strat) : nullptr;

    Board chosen;
    int chosen_idx = -1;
    if (candidates.empty()) {
        chosen = start_board;
    } else if (candidates.size() == 1) {
        chosen_idx = 0;
    } else if (cube_aware) {
        // Multi-cube cubeful BMI: matches the trial loop's call exactly
        // so the cache value is byte-identical to per-trial recomputation.
        // Store the result for cubes[0] (the ND/shared-board pick).
        if (scored_strat) {
            std::array<int, 4> picks{};
            scored_strat->best_move_index_cubeful_multi_scored(
                candidates, start_board, select_cubes, n_select_cubes,
                cube_x_stamp, picks.data(), &scores);
            chosen_idx = picks[0];
        } else {
            chosen_idx = shared_board_move(strat, candidates, start_board, select_cubes, n_select_cubes, cube_x_stamp);
        }
    } else if (&strat == base_.get()) {
        chosen_idx = base_->best_move_index(candidates, start_board);
    } else {
        // Matches the trial loop's cubeless fallback exactly so the
        // cache value is byte-identical to per-trial recomputation.
        chosen_idx = cubeless_best_move_index(strat, candidates, start_board);
    }
    if (chosen_idx >= 0) chosen = candidates[chosen_idx];

    if (opening) {
        // Step-0 data for this roll. The play is scored as the selection
        // scored it; its 1-ply post-move value is the static evaluation the
        // trial loop's VR uses for every later step.
        const Strategy& vr_base = base_bearoff_ ? *base_bearoff_ : *base_;
        opening->n_legal[roll_idx] = static_cast<uint16_t>(candidates.size());
        opening->cands[roll_idx].clear();
        if (chosen_idx >= 0) {
            // Without N-ply scores (a 1-ply checker, or a forced play) the
            // candidates are scored at 1-ply by the trial loop's static
            // evaluator, exact for in-range boards, so the played row agrees
            // with probs_after below. A 1-ply checker picks with the raw net,
            // so on an all-bearoff roll its pick stays first even where the
            // DB prefers another play.
            record_candidates(candidates, chosen_idx, &scores,
                              base_bearoff_ ? bearoff_db_ : nullptr,
                              start_board, opening->cube, opening->cube_x,
                              opening->cands[roll_idx]);
        }
        std::array<float, NUM_OUTPUTS> p;
        const GameResult r = check_game_over(chosen);
        if (r != GameResult::NOT_OVER) {
            p = terminal_probs(r);
        } else {
            p = vr_base.evaluate_probs(chosen, start_board);
            clamp_probs_to_board(p, chosen);
        }
        opening->value_after[roll_idx] = recorded_post_value(
            chosen, p, opening->cube, opening->cube_x, r, opening->basis_cube, vr_base);
        opening->probs_after[roll_idx] = p;
    }
    return chosen;
}

void RolloutStrategy::record_candidates(
    const std::vector<Board>& candidates, int chosen_idx,
    const std::vector<MultiPlyStrategy::ScoredCandidate>* scores,
    const BearoffDB* exact_db,
    const Board& pre_move_board, const CubeInfo& cube, float cube_x,
    std::vector<RecordedCandidate>& out) const
{
    const int n = static_cast<int>(candidates.size());
    if (n <= 0 || chosen_idx < 0 || chosen_idx >= n) return;

    thread_local std::vector<MultiPlyStrategy::ScoredCandidate> own;
    const std::vector<MultiPlyStrategy::ScoredCandidate>* sc = scores;
    if (!sc || static_cast<int>(sc->size()) != n) {
        // 1-ply cubeful scores, by the same batched (delta) evaluation and
        // cubeful rule as the default cube-aware selection (Strategy::
        // best_move_index_cubeful_multi). With `exact_db`, in-range boards
        // take their exact probabilities, as BearoffStrategy gives them.
        thread_local std::vector<std::array<float, NUM_OUTPUTS>> probs;
        thread_local std::vector<double> eq;
        probs.resize(n);
        eq.resize(n);
        base_->batch_evaluate_candidates_equity_probs(
            candidates, pre_move_board, eq.data(), probs.data());
        own.resize(n);
        for (int i = 0; i < n; ++i) {
            const GameResult result = check_game_over(candidates[i]);
            if (exact_db && result == GameResult::NOT_OVER &&
                exact_db->is_bearoff(candidates[i])) {
                probs[i] = exact_db->lookup_probs(candidates[i], /*post_move=*/true);
            }
            clamp_probs_to_board(probs[i], candidates[i]);
            auto& s = own[i];
            const Strategy& base = base_bearoff_ ? *base_bearoff_ : *base_;
            s.value = recorded_post_value(candidates[i], probs[i], cube, cube_x, result,
                                          cube.cube_value, base);
            s.probs = probs[i];
            const bool exact = result != GameResult::NOT_OVER ||
                               (exact_db && exact_db->is_bearoff(candidates[i]));
            s.ply = exact ? RECORD_PLY_EXACT : 1;
            s.survivor = (i == chosen_idx);
        }
        sc = &own;
    }

    // Played move first; then the rest of the final pick's field, then the
    // candidates the screen cut, each group best first (ties on cubeless).
    thread_local std::vector<int> order;
    order.clear();
    for (int i = 0; i < n; ++i) {
        if (i != chosen_idx) order.push_back(i);
    }
    const int k = std::min(RECORD_TOP_K - 1, static_cast<int>(order.size()));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
        [&](int a, int b) {
            const auto& sa = (*sc)[a];
            const auto& sb = (*sc)[b];
            if (sa.survivor != sb.survivor) return sa.survivor;
            if (sa.value != sb.value) return sa.value > sb.value;
            const float ca = cubeless_equity(sa.probs), cb = cubeless_equity(sb.probs);
            if (ca != cb) return ca > cb;
            return a < b;
        });
    auto emit = [&](int i) {
        RecordedCandidate rc;
        rc.board = candidates[i];
        rc.equity = (*sc)[i].value;
        rc.probs = (*sc)[i].probs;
        rc.ply = (*sc)[i].ply;
        out.push_back(rc);
    };
    emit(chosen_idx);
    for (int j = 0; j < k; ++j) emit(order[j]);
}

void RolloutStrategy::evaluate_vr_rolls(
    const Board& board, const std::array<std::vector<Board>, 21>& candidates,
    const CubeInfo* cubes, int cube_count, float cube_x, std::array<int, 21>& picks,
    std::array<std::array<float, NUM_OUTPUTS>, 21>& probabilities,
    std::array<GameResult, 21>& results) const
{
    if (!try_rollout_vr_rolls(*base_, bearoff_db_, board, candidates, cubes, cube_count,
                              cube_x, picks, probabilities)) {
        const Strategy& evaluator = base_bearoff_ ? *base_bearoff_ : *base_;
        for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
            probabilities[i] = best_move_probs_for_candidates(
                board, candidates[i], evaluator, &picks[i], cubes, cube_count, cube_x);
        }
    }
    for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
        results[i] = picks[i] < 0 ? GameResult::NOT_OVER : check_game_over(candidates[i][picks[i]]);
    }
}

void RolloutStrategy::populate_move1_cache_entry(
    const Move0Cache& move0_cache, int first_roll_idx, Move1Cache::Entry& entry,
    const CubeInfo* select_cubes, int n_select_cubes, bool is_match) const
{

    const Board& move0_chosen = move0_cache.chosen[first_roll_idx];
    const Board move1_board = flip(move0_chosen);
    entry.race = is_race(move1_board);

    // For cube-aware selection at move 1, flip every cube state's perspective
    // to match move1_board (current mover at move 1 is the opponent-of-move-0-
    // mover). The flipped cubes remain valid for the cache's lifetime
    // (per-rollout). Multi-cube path is used so the BMI call matches the
    // trial loop's multi call exactly.
    const bool cube_aware = (select_cubes != nullptr && n_select_cubes > 0);
    std::array<CubeInfo, 4> m1_cubes;
    if (cube_aware) {
        for (int i = 0; i < n_select_cubes && i < 4; ++i) {
            m1_cubes[i] = flip_cube_perspective(select_cubes[i]);
        }
    }

    // Move1 uses 1-ply for move selection. The VR averaging over many trials
    // makes higher-ply move selection unnecessary here. When the bearoff DB
    // is set, use the DB-wrapped 1-ply (base_bearoff_) so move-1 evaluations
    // are DB-exact at bearoff positions.
    const Board opp_board = flip(move1_board);
    // mover_probs are always 1-ply (used for 1-ply Janowski cube decisions and
    // as fallback). When cube strategy is N-ply or rollout, the trial code
    // bypasses these cached probs and calls cube_decision_nply or
    // cubeful_cube_decision directly.
    // Use bearoff DB for exact probs when available. For non-bearoff,
    // use base_bearoff_ if set so any 1-ply leaves that happen to be
    // bearoff are evaluated exactly.
    if (bearoff_db_ && bearoff_db_->is_bearoff(move1_board)) {
        entry.mover_probs = bearoff_db_->lookup_probs(move1_board);
    } else {
        const Strategy& mover_strat = base_bearoff_ ? *base_bearoff_ : *base_;
        entry.mover_probs = invert_probs(mover_strat.evaluate_probs(opp_board, opp_board));
    }
    // mover_probs is the pre-roll cubeless prob from the mover's POV at
    // move1_board. Clamp against move1_board so impossible outcomes are
    // exactly zero (matters when the mover already has bearoff progress
    // or contact has broken).
    clamp_probs_to_board(entry.mover_probs, move1_board);
    {
        auto [pp, op] = pip_counts(move1_board);
        entry.cube_x = cube_efficiency(entry.mover_probs, entry.race, pp, op, base_->cube_vig_model(), is_match);
    }

    TrialMoveScratch<std::array<std::vector<Board>, 21>> scratch;
    auto& reply_candidates = scratch.get();
    for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
        possible_boards_unsorted(move1_board, ALL_ROLLS[i].d1, ALL_ROLLS[i].d2,
                                 reply_candidates[i]);
    }
    const CubeInfo* cubes = cube_aware ? m1_cubes.data() : nullptr;
    evaluate_vr_rolls(move1_board, reply_candidates, cubes, n_select_cubes, entry.cube_x,
                      entry.best_candidate_idx, entry.roll_best_probs, entry.roll_results);
    for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
        const int pick = entry.best_candidate_idx[i];
        entry.chosen[i] = pick < 0 ? move1_board : reply_candidates[i][pick];
    }

    // Opt-in: play half-move 1 with the strategy the trial loop would use
    // there, by the same rule it uses (cube-aware when the trial selects
    // cube-aware). VR above stays 1-ply, so only the played board changes.
    if (config_.move1_full_ply) {
        const Strategy& strat = (1 >= config_.ultra_late_threshold) ? *base_
            : (1 >= config_.late_threshold ? *checker_late_strat_ : *checker_strat_);
        if (&strat != base_.get()) {
            const int n_cubes = std::min(n_select_cubes, 4);
            for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
                const auto& cands = reply_candidates[i];
                if (cands.size() < 2) continue;
                int pick = 0;
                if (cube_aware) {
                    pick = shared_board_move(strat, cands, move1_board, m1_cubes.data(), n_cubes, entry.cube_x);
                } else {
                    pick = cubeless_best_move_index(strat, cands, move1_board);
                }
                entry.chosen[i] = cands[pick];
            }
        }
    }

    entry.cl_mean_probs = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
        for (int k = 0; k < NUM_OUTPUTS; ++k) {
            entry.cl_mean_probs[k] += ALL_ROLLS[i].weight * entry.roll_best_probs[i][k];
        }
    }
    for (int k = 0; k < NUM_OUTPUTS; ++k) {
        entry.cl_mean_probs[k] /= 36.0;
    }
    entry.cl_mean_eq =
        2.0 * entry.cl_mean_probs[0] - 1.0 +
        entry.cl_mean_probs[1] - entry.cl_mean_probs[3] +
        entry.cl_mean_probs[2] - entry.cl_mean_probs[4];
}

void RolloutStrategy::prefill_move1_cache(
    const Move0Cache& move0_cache, Move1Cache& cache, int n_threads,
    SharedPosCache* shared, const CubeInfo* select_cubes, int n_select_cubes) const
{
    auto populate_entry = [&](int roll_idx) {
        if (shared) MultiPlyStrategy::set_shared_cache(shared);
        populate_move1_cache_entry(move0_cache, roll_idx, cache.entries[roll_idx],
                                   select_cubes, n_select_cubes, select_cubes && !select_cubes[0].is_money());
        cache.state[roll_idx].store(2, std::memory_order_release);
        if (shared) MultiPlyStrategy::set_shared_cache(nullptr);
    };

    const int workers = std::min<int>(Move0Cache::N_ROLLS, std::max(1, n_threads));
    if (workers <= 1) {
        for (int i = 0; i < Move0Cache::N_ROLLS; ++i) {
            populate_entry(i);
        }
    } else {
        multipy_parallel_for(Move0Cache::N_ROLLS, workers, populate_entry);
    }
}

// End-of-game test gating the dead-cube retry of the cube-decision screen
// (see run_trial_unified, Phase 1). True only when the game is close enough to
// over that the cube is effectively dead — both sides down to at most two
// checkers (bar included) and at least one side within 24 pips. That is the
// regime where an automatic cube life can overvalue holding on a last roll.
static bool is_endgame_cube_position(const Board& board) {
    // Bars are stored as non-negative counts: index 25 = mover, index 0 = opp.
    int mover = board[25];
    int opp   = board[0];
    for (int i = 1; i <= 24; ++i) {
        if (board[i] > 0)      mover += board[i];
        else if (board[i] < 0) opp   -= board[i];
        if (mover > 2 || opp > 2) return false;
    }
    auto [player_pips, opp_pips] = pip_counts(board);
    return player_pips <= 24 || opp_pips <= 24;
}

// ======================== Unified Trial Function ========================
//
// Single function for both cubeless (n_branches=0) and cubeful (n_branches>0)
// rollout modes. When all branches have dead cubes (cube_is_dead), all cubeful
// overhead is skipped — zero performance cost vs a dedicated cubeless function.
//
// STARTING CONVENTIONS:
//   start_post_move=true: post-move position (opponent moves first).
//     Board flipped at start. SP parity: is_sp = (move_num % 2 == 1).
//     Used by: run_trials_parallel → rollout_position → evaluate_probs.
//   start_post_move=false: pre-roll position (SP moves first).
//     No flip. SP parity: is_sp = (move_num % 2 == 0).
//     Used by: cubeful_cube_decision.
//
// VR OPTIMIZATION: VR always uses 1-ply (base_) regardless of decision ply.
// Luck = (actual - mean), both at 1-ply, so biases cancel. Eliminates ~90%
// of N-ply evaluations (21 rolls × N-ply → 21 rolls × 1-ply batch).
//
// STRATIFICATION OPTIMIZATION: When n_trials % 36 == 0, the first roll is
// fully stratified, so VR luck at move 0 sums to zero — skip VR on move 0.
//
// Returns: TrialResult with cubeless VR-corrected probs and equity (always).
// Side effect: sets branches[b].final_equity for each active branch.
RolloutStrategy::TrialResult RolloutStrategy::run_trial_unified(
    const Board& start_board,
    bool start_post_move,
    CubefulBranch branches[], int n_branches,
    const std::pair<int,int>* dice_seq,
    int max_moves,
    Move0Cache* move0_cache,
    Move1Cache* move1_cache,
    RecordedTrial* rec,
    const RecordOpening* rec_opening) const
{
    TrialMoveScratch<std::array<std::vector<Board>, 21>> scratch;
    auto& move_candidates = scratch.get();

    // Recording (record_paths only; rec == nullptr everywhere else, and every
    // hook below is gated on it). rec_on: steps are being recorded, i.e.
    // branches[0] (the recorded game) is live. rec_cont: branches[0] was
    // passed and branches[1] continues the board for cubeless accounting.
    bool rec_on = (rec != nullptr);
    bool rec_cont = false;
    RecordedStep rs;
    CubeInfo rec_cube_before;
    std::vector<MultiPlyStrategy::ScoredCandidate> rec_scores;  // stays empty unless recording

    // Even with a fixed stake, match checker play, VR and settlements need
    // the score. The internal cubeless money trial retains its fast path.
    const bool is_match = n_branches > 0 && !branches[0].cube.is_money();
    bool cube_active = is_match;
    for (int b = 0; b < n_branches; ++b) {
        if (!cube_is_dead(branches[b].cube)) { cube_active = true; break; }
    }

    // The first active branch drives cube-aware checker selection. Prefill
    // uses the opening cubes, and later VR picks use the current cubes.
    const bool use_cubeful_select =
        (config_.cubeful_trial_moves && cube_active && n_branches > 0);

    // Cubeful-late threshold: stop using cube-aware selection at half-moves
    // >= this value, falling back to cubeless BMI. Defaults to
    // ultra_late_threshold (no separate fallback); set lower for full
    // rollouts where ultra_late=9999 keeps cubeful active for ~50 half-moves.
    const int cubeful_late_threshold =
        (config_.cubeful_late_threshold > 0)
            ? config_.cubeful_late_threshold
            : config_.ultra_late_threshold;

    // Starting convention
    Board board;
    int sp_parity_offset;
    if (start_post_move) {
        board = flip(start_board);
        sp_parity_offset = 1;
        // Flip each branch's cube perspective: when start_post_move=true, the
        // input cube is from the post-move mover's (SP's) perspective, but
        // the trial loop maintains branches[b].cube in the *current mover's*
        // perspective. After the board flip above, the current mover (at move 0)
        // is the opponent, so each branch's cube must be flipped to match.
        // Phase 6's per-move flip then keeps it in sync for subsequent moves.
        for (int b = 0; b < n_branches; ++b) {
            branches[b].cube.owner = flip_owner(branches[b].cube.owner);
            if (is_match) {
                std::swap(branches[b].cube.match.away1,
                          branches[b].cube.match.away2);
            }
        }
    } else {
        board = start_board;
        sp_parity_offset = 0;
    }

    // Cubeless VR luck tracking (per-prob component, SP perspective)
    std::array<double, NUM_OUTPUTS> cl_accumulated_luck = {0, 0, 0, 0, 0};
    double cl_scalar_eq_luck = 0.0;
    bool vr_enabled = vr_enabled_;
    int truncation = (config_.truncation_depth > 0) ? config_.truncation_depth : 9999;
    int move0_roll_idx = -1;

    // Recording: the recorded game ends by a pass at this step. Its cubeful
    // result is final (`sp_val`, at the cube before the offer). The board
    // plays on under branches[1] -- the doubled cube, owned by the taker --
    // for the trial's cubeless accounting only.
    auto rec_record_pass = [&](const Board& pre_roll, bool mover_is_sp, double sp_val) {
        const CubeInfo& c = branches[0].cube;
        rs.cube_action = 4;
        rs.board_after = pre_roll;
        rs.die1 = rs.die2 = 0;
        rs.probs_after = {kRecNaN, kRecNaN, kRecNaN, kRecNaN, kRecNaN};
        rs.value_after = kRecNaN;
        rs.luck = 0.0;
        rs.luck_cl = {0, 0, 0, 0, 0};
        rs.luck_valid = false;
        rs.cand_count = 0;
        rs.n_legal = 0;
        rec->steps.push_back(rs);
        rec->end_kind = 2;
        rec->winner = mover_is_sp ? 1 : -1;
        rec->multiplier = 1;
        rec->jacoby_single = false;
        rec->final_cube = c.cube_value;
        rec->final_owner = rec_sp_owner(c.owner, mover_is_sp);
        rec->offered_cube = 2 * c.cube_value;
        rec->raw = sp_val;
        rec_on = false;
        rec_cont = true;
        CubefulBranch& cont = branches[1];
        cont.cube = c;
        cont.cube.cube_value = 2 * c.cube_value;
        cont.cube.owner = CubeOwner::OPPONENT;
        cont.basis_cube = branches[0].basis_cube;
        cont.vr_luck = 0.0;
        cont.final_equity = 0.0;
        cont.finished = false;
    };

    for (int move_num = 0; move_num < truncation && move_num < max_moves; ++move_num) {
        const Move1Cache::Entry* move1_entry = nullptr;
        if (move1_cache && move_num == 1 && move0_roll_idx >= 0 &&
            move0_roll_idx < Move0Cache::N_ROLLS) {
            int s = move1_cache->state[move0_roll_idx].load(std::memory_order_acquire);
            if (s == 2) {
                move1_entry = &move1_cache->entries[move0_roll_idx];
            } else {
                int expected = 0;
                if (move1_cache->state[move0_roll_idx].compare_exchange_strong(
                        expected, 1, std::memory_order_acq_rel)) {
                    // On-demand populate. When use_cubeful_select is on, pass
                    // ALL active-branch cubes in MOVE-0 mover's perspective so
                    // the BMI call matches the trial loop's multi call.
                    // At move_num==1, Phase 6 has already flipped each branch's
                    // cube to MOVE-1 mover perspective; flip back here.
                    // populate_move1_cache_entry re-flips internally to align
                    // with move 1's candidates (two flips = identity).
                    std::array<CubeInfo, 4> sel_storage;
                    const CubeInfo* sel = nullptr;
                    int n_sel = 0;
                    if (use_cubeful_select && n_branches > 0) {
                        for (int b = 0; b < n_branches && b < 4; ++b) {
                            if (!branches[b].finished) {
                                sel_storage[n_sel++] = flip_cube_perspective(branches[b].cube);
                            }
                        }
                        sel = (n_sel > 0) ? sel_storage.data() : nullptr;
                    }
                    populate_move1_cache_entry(*move0_cache, move0_roll_idx,
                                               move1_cache->entries[move0_roll_idx],
                                               sel, n_sel, is_match);
                    move1_cache->state[move0_roll_idx].store(2, std::memory_order_release);
                    move1_entry = &move1_cache->entries[move0_roll_idx];
                } else {
                    while (move1_cache->state[move0_roll_idx].load(std::memory_order_acquire) != 2) {
                        std::this_thread::yield();
                    }
                    move1_entry = &move1_cache->entries[move0_roll_idx];
                }
            }
        }

        bool is_sp_turn = (move_num % 2 == sp_parity_offset);
        bool race = move1_entry ? move1_entry->race : is_race(board);
        bool is_late = (move_num >= config_.late_threshold);
        float cube_x = 0.0f;
        bool cube_x_ready = false;

        if (rec_on) {
            rs = RecordedStep{};
            rec_cube_before = branches[0].cube;
            rs.cube_value_before = rs.cube_value_after = branches[0].cube.cube_value;
            rs.cube_owner_before = rs.cube_owner_after = rec_owner_code(branches[0].cube.owner);
            rs.cd_values = {kRecNaN, kRecNaN, kRecNaN};
            rs.cd_probs = {kRecNaN, kRecNaN, kRecNaN, kRecNaN, kRecNaN};
            rec_scores.clear();
        }

        // Phase 1: Cube check (cubeful only, skip on move 0)
        if (cube_active && move_num > 0) {
            // Determine cube evaluation mode for this move.
            //
            // Cube take/pass decisions are evaluated at the configured cube
            // strategy (decision_ply) for the ENTIRE trial. Unlike checker-play
            // move selection, they are NOT dropped to 1-ply at the late /
            // ultra-late thresholds. Rationale: the trial's outcome is scored
            // by the N-ply truncation at decision_ply, so deciding take/pass at
            // a shallower ply creates a decision-vs-evaluation mismatch — the
            // opponent takes doubles that a consistent-depth evaluation would
            // pass, and the deeper continuation then over-credits the doubler.
            // Under Jacoby with a centered cube this is visible as a No-Double
            // equity above the +1.0 cash ceiling (impossible: while the cube is
            // centered the doubler can realize at most the cash). Checker play
            // can still drop to 1-ply late (its quality is diluted by trial
            // averaging); cube decisions cannot.
            //
            // To keep this affordable, the N-ply cube path below runs a cheap
            // 1-ply screen and only escalates branches the screen flags as
            // doubles to the deep decision_ply recursion (see there) — so the
            // common no-double moves never pay for the deep eval.
            const TrialEvalConfig* cube_cfg = &cube_eval_config_;
            bool use_cube_1ply = (cube_cfg->ply <= 1 && !cube_cfg->is_rollout());

            if (use_cube_1ply) {
                // Direct 1-ply cube decision using the trial evaluator.
                std::array<float, NUM_OUTPUTS> mover_probs;
                if (move1_entry) {
                    mover_probs = move1_entry->mover_probs;
                    cube_x = move1_entry->cube_x;
                    cube_x_ready = true;
                } else if (bearoff_db_ && bearoff_db_->is_bearoff(board)) {
                    mover_probs = bearoff_db_->lookup_probs(board);
                    auto [pp, op] = pip_counts(board);
                    cube_x = cube_efficiency(mover_probs, race, pp, op, base_->cube_vig_model(), is_match);
                    cube_x_ready = true;
                } else {
                    Board opp_board = flip(board);
                    auto opp_probs = base_->evaluate_probs(opp_board, opp_board);
                    mover_probs = invert_probs(opp_probs);
                    auto [pp, op] = pip_counts(board);
                    cube_x = cube_efficiency(mover_probs, race, pp, op, base_->cube_vig_model(), is_match);
                    cube_x_ready = true;
                }
                // mover_probs are pre-roll probs from the current mover's POV
                // at `board`. Clamp before applying Janowski.
                clamp_probs_to_board(mover_probs, board);

                for (int b = 0; b < n_branches; ++b) {
                    if (branches[b].finished) continue;
                    if (!can_double(branches[b].cube)) continue;
                    CubeDecision cd = trial_cube_decision(board, mover_probs, branches[b].cube,
                                                         base_bearoff_ ? *base_bearoff_ : *base_, cube_x);
                    const bool rec_this = rec_on && b == 0;
                    if (rec_this) {
                        rs.can_double = true;
                        rs.cd_values = rec_cube_values(cd, branches[0].cube);
                        rs.cd_probs = mover_probs;
                        rs.cd_ply = (bearoff_db_ && bearoff_db_->is_bearoff(board))
                            ? RECORD_PLY_EXACT : 1;
                        rs.cube_action = !cd.should_double ? 1
                            : (cd.is_beaver ? 3 : (cd.should_take ? 2 : 4));
                    }
                    if (cd.should_double) {
                        if (cd.is_beaver) {
                            branches[b].cube.cube_value *= 4;
                            branches[b].cube.owner = CubeOwner::OPPONENT;
                        } else if (cd.should_take) {
                            branches[b].cube.cube_value *= 2;
                            branches[b].cube.owner = CubeOwner::OPPONENT;
                        } else {
                            double sp_val;
                            if (is_match) {
                                float mwc = dp_mwc(
                                    branches[b].cube.match.away1,
                                    branches[b].cube.match.away2,
                                    branches[b].cube.cube_value,
                                    branches[b].cube.match.is_crawford);
                                sp_val = is_sp_turn ? static_cast<double>(mwc)
                                                    : (1.0 - static_cast<double>(mwc));
                            } else {
                                sp_val = static_cast<double>(branches[b].cube.cube_value)
                                         / branches[b].basis_cube;
                                if (!is_sp_turn) sp_val = -sp_val;
                            }
                            branches[b].final_equity = sp_val - branches[b].vr_luck;
                            branches[b].finished = true;
                            if (rec_this) rec_record_pass(board, is_sp_turn, sp_val);
                        }
                        if (rec_this && rec_on) {
                            rs.cube_value_after = branches[0].cube.cube_value;
                            rs.cube_owner_after = rec_owner_code(branches[0].cube.owner);
                        }
                    }
                }
            } else {
                // N-ply or rollout cube decision (proper cubeful evaluation)
                MoveFilter cube_filter = {2, 0.03f};
                const RolloutStrategy* cube_rollout = nullptr;
                if (cube_cfg->is_rollout()) {
                    // cube_cfg is always the (non-late) cube config now, so use
                    // the matching non-late inner rollout for consistency.
                    cube_rollout = cube_inner_rollout_.get();
                }

                // Also compute 1-ply cube_x for the cubeful VR mean later
                if (!cube_x_ready) {
                    if (move1_entry) {
                        cube_x = move1_entry->cube_x;
                    } else {
                        // Probs not computed in this branch; current cube_efficiency
                        // impl ignores them. When the ML-based formula lands, compute
                        // probs here or plumb them through.
                        std::array<float, NUM_OUTPUTS> dummy_probs{};
                        auto [pp, op] = pip_counts(board);
                        cube_x = cube_efficiency(dummy_probs, race, pp, op, base_->cube_vig_model(), is_match);
                    }
                    cube_x_ready = true;
                }

                // --- Batch-friendly path for N-ply cubeful cube decisions ---
                //
                // When cube_rollout is null (i.e. the cube evaluator is plain
                // N-ply cubeful, not a truncated rollout), all branches with
                // can_double=true share the same board and N-ply evaluator,
                // differing only in cube state.  Collect them and evaluate in
                // a single cube_decision_nply_multi call that shares move
                // selection and NN evaluations across branches.
                //
                // For the truncated-rollout cube evaluator (cube_rollout != null)
                // we keep the per-branch loop because each inner rollout has
                // its own dice sequence and state; batching is not trivial.
                CubeDecision cds[8];
                int cd_branch[8];
                int n_cd = 0;

                if (cube_rollout == nullptr) {
                    // 1-ply screen + escalate. A branch is sent to the deep
                    // decision_ply cube recursion only when a cheap 1-ply
                    // decision already wants to double; branches the screen
                    // clears keep their cube unchanged (no double). This keeps
                    // the deep recursion off the common no-double moves (it
                    // dominates the cost on contact positions where the cube
                    // stays live for many moves).
                    //
                    // The screen is a COST filter, not a decision: a false
                    // negative silently overrides the configured cube evaluator
                    // and freezes that branch's cube for the rest of the trial.
                    // That is NOT a conservative under-count in any direction —
                    // a missed double belongs to whichever side is on roll, so
                    // it can inflate or deflate the reported equity.
                    //
                    // Screening at the position's cube_x alone produces exactly
                    // such false negatives, most sharply in near-terminal races:
                    // the historical race formula floored x at 0.6, but a last-roll
                    // bearoff has an effectively DEAD cube, and Janowski's
                    // live-cube term then badly overvalues HOLDING it. Worked
                    // example — a 7-vs-6-pip bearoff, cube owned by the mover at
                    // 63.9% wins: 1-ply says ND +0.47 / DT +0.34 (no double)
                    // while the true cubeful answer is ND +0.278 / DT +0.556 (a
                    // clear double). The gap is 0.13, so no epsilon tolerance on
                    // the screen would catch it; the redouble was simply never
                    // evaluated, and the cube froze for the rest of the trial.
                    //
                    // So in the endgame a branch the cube_x screen clears is
                    // retried at a dead cube (x = 0), which MAXIMIZES the
                    // doubling advantage min(DT, DP) − ND over x:
                    // DT = 2·cl2cf(OPPONENT, x) falls as x rises (the taker's
                    // cube gets livelier) while ND = cl2cf(owner, x) rises when
                    // the mover owns the cube. The two screens can therefore
                    // only disagree one way — x = 0 wanting a double the
                    // position's x does not — so a branch both clear wants no
                    // double at ANY cube efficiency in [0, 1].
                    //
                    // The retry is closed-form on probs already in hand (no
                    // extra NN evaluation), but the escalations it ADMITS are
                    // not free: a dead cube says "double whenever ahead", so
                    // running it unconditionally puts the deep recursion on
                    // roughly every move the mover leads — measured at ~1.5-1.7x
                    // wall-clock across the three cubeful rollout benchmarks.
                    // is_endgame_cube_position() confines it to the positions
                    // whose cube is genuinely near-dead (<= 2 checkers a side,
                    // one side within 24 pips), which is where the mispricing
                    // lives; mid-game positions keep the cube_x-only screen,
                    // with cube_x already resolved above for the VR mean.
                    std::array<float, NUM_OUTPUTS> screen_probs;
                    bool screen_ready = false;
                    // Endgame test for the dead-cube retry: board-only, so it
                    // is computed at most once per move, not per branch.
                    bool endgame = false, endgame_ready = false;
                    CubeInfo cubes_in[8];
                    for (int b = 0; b < n_branches; ++b) {
                        if (branches[b].finished) continue;
                        if (!can_double(branches[b].cube)) continue;
                        if (!screen_ready) {
                            if (move1_entry) {
                                screen_probs = move1_entry->mover_probs;
                            } else if (bearoff_db_ && bearoff_db_->is_bearoff(board)) {
                                screen_probs = bearoff_db_->lookup_probs(board);
                            } else {
                                Board opp_board = flip(board);
                                auto opp_probs =
                                    base_->evaluate_probs(opp_board, opp_board);
                                screen_probs = invert_probs(opp_probs);
                            }
                            clamp_probs_to_board(screen_probs, board);
                            screen_ready = true;
                        }
                        CubeDecision cd1 =
                            trial_cube_decision(board, screen_probs, branches[b].cube,
                                                base_bearoff_ ? *base_bearoff_ : *base_, cube_x);
                        if (rec_on && b == 0) {
                            // Screen-only until the escalation below replaces it.
                            rs.can_double = true;
                            rs.cd_values = rec_cube_values(cd1, branches[0].cube);
                            rs.cd_probs = screen_probs;
                            rs.cd_ply = (bearoff_db_ && bearoff_db_->is_bearoff(board))
                                ? RECORD_PLY_EXACT : 1;
                            rs.cube_action = 1;
                        }
                        if (!cd1.should_double) {
                            if (!endgame_ready) {
                                endgame = is_endgame_cube_position(board);
                                endgame_ready = true;
                            }
                            if (!endgame) continue;  // screen: no double
                            // Retry at a dead cube (x = 0), which maximizes the
                            // doubling advantage — see above.
                            CubeDecision cd0 = cube_decision_1ply(
                                screen_probs, branches[b].cube, 0.0f);
                            if (!cd0.should_double) continue;  // screen: no double
                        }
                        cd_branch[n_cd] = b;
                        cubes_in[n_cd]  = branches[b].cube;
                        ++n_cd;
                    }
                    if (n_cd > 0) {
                        const Strategy& cf_base = base_bearoff_ ? *base_bearoff_ : *base_;
                        {
                            // Shared per-first-roll decision cache at move 1
                            // (board and branch cube states are deterministic
                            // across trials there — see Move1Cache::cd*).
                            bool served = false;
                            if (move_num == 1 && move1_cache &&
                                move0_roll_idx >= 0 &&
                                move0_roll_idx < Move0Cache::N_ROLLS &&
                                n_branches <= 2) {
                                auto& cdst = move1_cache->cd_state[move0_roll_idx];
                                int st = cdst.load(std::memory_order_acquire);
                                if (st != 2) {
                                    int expected = 0;
                                    if (cdst.compare_exchange_strong(
                                            expected, 1,
                                            std::memory_order_acq_rel)) {
                                        CubeDecision tmp[8];
                                        cube_decision_nply_multi(
                                            board, cubes_in, n_cd, cf_base,
                                            cube_cfg->ply, tmp, cube_filter,
                                            1 /*serial*/, move_filter_.get(),
                                            /*deep_prefilter=*/true);
                                        uint8_t mask = 0;
                                        for (int k = 0; k < n_cd; ++k) {
                                            int b = cd_branch[k];
                                            move1_cache->cd[move0_roll_idx][b] = tmp[k];
                                            move1_cache->cd_fp[move0_roll_idx][b] =
                                                cube_state_fingerprint(&cubes_in[k], 1);
                                            mask |= static_cast<uint8_t>(1u << b);
                                        }
                                        move1_cache->cd_mask[move0_roll_idx] = mask;
                                        cdst.store(2, std::memory_order_release);
                                        for (int k = 0; k < n_cd; ++k) cds[k] = tmp[k];
                                        served = true;
                                    } else {
                                        while (cdst.load(std::memory_order_acquire) != 2) {
                                            std::this_thread::yield();
                                        }
                                        st = 2;
                                    }
                                }
                                if (!served && st == 2) {
                                    bool ok = true;
                                    for (int k = 0; k < n_cd; ++k) {
                                        int b = cd_branch[k];
                                        if (!(move1_cache->cd_mask[move0_roll_idx] &
                                              (1u << b)) ||
                                            move1_cache->cd_fp[move0_roll_idx][b] !=
                                                cube_state_fingerprint(&cubes_in[k], 1)) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if (ok) {
                                        for (int k = 0; k < n_cd; ++k) {
                                            cds[k] = move1_cache->cd[move0_roll_idx][cd_branch[k]];
                                        }
                                        served = true;
                                    }
                                }
                            }
                            if (!served) {
                                cube_decision_nply_multi(
                                    board, cubes_in, n_cd, cf_base,
                                    cube_cfg->ply, cds, cube_filter,
                                    1 /*serial*/, move_filter_.get(),
                                    /*deep_prefilter=*/true);
                            }
                        }
                    }
                } else {
                    // Truncated-rollout cube decisions: still per-branch.
                    for (int b = 0; b < n_branches; ++b) {
                        if (branches[b].finished) continue;
                        if (!can_double(branches[b].cube)) continue;

                        CubeDecision cd = {};
                        auto cfr = cube_rollout->cubeful_cube_decision(
                            board, branches[b].cube);
                        if (branches[b].cube.is_money()) {
                            float nd_eq = static_cast<float>(cfr.nd_equity);
                            cd.equity_nd = nd_eq;
                            cd.equity_dp = 1.0f;
                            cd.equity_dt = static_cast<float>(cfr.effective_dt(branches[b].cube));
                            cd.is_beaver = cfr.is_beaver(branches[b].cube);
                            float best = std::min(cd.equity_dt, cd.equity_dp);
                            cd.should_double = (best > cd.equity_nd);
                            cd.should_take = (cd.equity_dt <= cd.equity_dp);
                        } else {
                            float nd_m = static_cast<float>(cfr.nd_equity);
                            float dt_m = static_cast<float>(cfr.dt_equity);
                            float dp_m = dp_mwc(
                                branches[b].cube.match.away1,
                                branches[b].cube.match.away2,
                                branches[b].cube.cube_value,
                                branches[b].cube.match.is_crawford);
                            float best = std::min(dt_m, dp_m);
                            cd.should_double = (best > nd_m);
                            cd.should_take = (dt_m <= dp_m);
                            cd.equity_nd = nd_m;
                            cd.equity_dt = dt_m;
                            cd.equity_dp = dp_m;
                        }
                        cd_branch[n_cd] = b;
                        cds[n_cd]       = cd;
                        ++n_cd;
                    }
                }

                // Apply decisions.  Each branch's decision depends only on its
                // own cube state + board, so order of application doesn't
                // matter.
                for (int k = 0; k < n_cd; ++k) {
                    int b = cd_branch[k];
                    const CubeDecision& cd = cds[k];
                    const bool rec_this = rec_on && b == 0;
                    if (rec_this) {
                        rs.cd_values = rec_cube_values(cd, branches[0].cube);
                        rs.cd_ply = static_cast<uint8_t>(cube_cfg->ply);
                        rs.cube_action = !cd.should_double ? 1
                            : (cd.is_beaver ? 3 : (cd.should_take ? 2 : 4));
                    }
                    if (!cd.should_double) continue;
                    if (cd.is_beaver) {
                        branches[b].cube.cube_value *= 4;
                        branches[b].cube.owner = CubeOwner::OPPONENT;
                    } else if (cd.should_take) {
                        branches[b].cube.cube_value *= 2;
                        branches[b].cube.owner = CubeOwner::OPPONENT;
                    } else {
                        double sp_val;
                        if (is_match) {
                            float mwc = dp_mwc(
                                branches[b].cube.match.away1,
                                branches[b].cube.match.away2,
                                branches[b].cube.cube_value,
                                branches[b].cube.match.is_crawford);
                            sp_val = is_sp_turn ? static_cast<double>(mwc)
                                                : (1.0 - static_cast<double>(mwc));
                        } else {
                            sp_val = static_cast<double>(branches[b].cube.cube_value)
                                     / branches[b].basis_cube;
                            if (!is_sp_turn) sp_val = -sp_val;
                        }
                        branches[b].final_equity = sp_val - branches[b].vr_luck;
                        branches[b].finished = true;
                        if (rec_this) rec_record_pass(board, is_sp_turn, sp_val);
                    }
                    if (rec_this && rec_on) {
                        rs.cube_value_after = branches[0].cube.cube_value;
                        rs.cube_owner_after = rec_owner_code(branches[0].cube.owner);
                    }
                }
            } // end N-ply / rollout cube path

            // Check if all branches finished (all D/P'd)
            bool all_done = true;
            for (int b = 0; b < n_branches; ++b) {
                if (!branches[b].finished) { all_done = false; break; }
            }
            if (all_done) {
                // All branches D/P'd — use 1-ply pre-roll cubeless probs
                Board opp_board_early = flip(board);
                const Strategy& early_strat =
                    base_bearoff_ ? *base_bearoff_ : *base_;
                auto opp_probs_early = early_strat.evaluate_probs(opp_board_early, opp_board_early);
                auto early_probs = invert_probs(opp_probs_early);
                // early_probs are pre-roll probs from the current mover's POV
                // at `board`. Clamp against board before perspective conversion.
                clamp_probs_to_board(early_probs, board);
                std::array<float, NUM_OUTPUTS> sp_probs;
                if (is_sp_turn) {
                    sp_probs = early_probs;
                } else {
                    sp_probs = invert_probs(early_probs);
                }
                double raw_eq = compute_equity(sp_probs);
                std::array<float, NUM_OUTPUTS> vr_probs;
                for (int k = 0; k < NUM_OUTPUTS; ++k)
                    vr_probs[k] = static_cast<float>(sp_probs[k] - cl_accumulated_luck[k]);
                if (rec) {
                    for (int k = 0; k < NUM_OUTPUTS; ++k) rec->cl_raw[k] = sp_probs[k];
                }
                return {vr_probs, raw_eq - cl_scalar_eq_luck, raw_eq - cl_scalar_eq_luck};
            }
        }

        // Phase 2: Generate moves + compute actual dice index
        int d1 = dice_seq[move_num].first;
        int d2 = dice_seq[move_num].second;
        int a_die = d1, b_die = d2;
        if (a_die > b_die) std::swap(a_die, b_die);
        int actual_idx = kOrderedRollToIndex[a_die][b_die];
        if (actual_idx < 0) actual_idx = 0;

        // Ultra-late: for moves deep in the trial, drop to 1-ply move
        // selection AND skip VR. Rollout averaging over many trials dilutes
        // both move-selection quality and per-move VR contribution at depth.
        // 1-ply lets us reuse the VR best-candidate pick (zero extra cost).
        const int ultra_late_threshold = config_.ultra_late_threshold;
        // Skip VR at move 0 (stratified) and at ultra-late moves that aren't
        // multiples of 2 (thinned VR). Compute VR at moves 1,2,4,6 only (skip 3,5).
        // Since E[luck] = 0, skipping moves doesn't bias the estimate, just increases
        // variance — but that increase is only NEGLIGIBLE when the trial count is
        // high. At low trial counts (e.g. 1T's 72-path truncated rollouts) the extra
        // variance dominates the estimate; because PR is one-sided (error >= 0),
        // higher variance directly INFLATES the measured error (most visibly in match
        // play, where decisions are sharper). So only thin VR when there are enough
        // trials for the "negligible variance" assumption to actually hold. (2T/3T
        // and full rollouts use ultra_late_threshold=9999 and never reach this path.)
        constexpr int kVrThinningMinTrials = 288;
        bool skip_vr_this_move = (move_num == 0 && config_.n_trials % 36 == 0)
                               || (move_num >= ultra_late_threshold && (move_num % 2 == 1)
                                   && config_.n_trials >= kVrThinningMinTrials);
        bool do_vr = vr_enabled && !skip_vr_this_move;

        // Per-move gate for cube-aware selection. Defined here (rather than in
        // Phase 4) because the Phase 3 VR mean must rank candidates by the same
        // rule Phase 4 uses to pick the played move.
        const bool use_cubeful_select_now =
            use_cubeful_select && (move_num < cubeful_late_threshold);

        // Phase 3: VR mean — always use base_ (1-ply) for efficiency.
        // Checker play strategy for move selection (N-ply or truncated rollout).
        const auto& current_strat =
            (move_num >= config_.ultra_late_threshold ? *base_
               : (is_late ? *checker_late_strat_ : *checker_strat_));
        bool using_base = (&current_strat == base_.get());
        bool can_reuse_vr_idx = do_vr;

        std::array<std::array<float, NUM_OUTPUTS>, 21> roll_best_probs;
        std::array<int, 21> best_candidate_idx{};
        std::array<GameResult, 21> roll_results;
        if (cube_active && !cube_x_ready) {
            if (move1_entry) {
                cube_x = move1_entry->cube_x;
            } else {
                // Probs not yet computed in this branch; current cube_efficiency
                // impl ignores them. Revisit when ML-based formula lands.
                std::array<float, NUM_OUTPUTS> dummy_probs{};
                auto [pp, op] = pip_counts(board);
                cube_x = cube_efficiency(dummy_probs, race, pp, op, base_->cube_vig_model(), is_match);
            }
            cube_x_ready = true;
        }

        ROLLOUT_TIMER_START;
        std::array<CubeInfo, 4> vr_sel_cubes;
        int vr_n_sel = 0;
        if (do_vr && !move1_entry && use_cubeful_select_now) {
            for (int b = 0; b < n_branches; ++b) {
                if (!branches[b].finished) vr_sel_cubes[vr_n_sel++] = branches[b].cube;
            }
        }
        const CubeInfo* vr_sel_ptr = vr_n_sel ? vr_sel_cubes.data() : nullptr;
        auto* cache = do_vr && !move1_entry && move1_cache ? move1_cache->vr_cache.get() : nullptr;
        const size_t slot = cache ? VarianceReductionCache::slot_for(board) : 0;
        const auto* entry = cache ? cache->lookup(slot, board, vr_sel_ptr, vr_n_sel, cube_x) : nullptr;

        // Only the played roll needs legal boards on a VR hit. Generate it
        // in the same canonical die order used when the indices were saved.
        if (!move1_entry) {
            if (do_vr && !entry) {
                for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
                    possible_boards_unsorted(board, ALL_ROLLS[i].d1, ALL_ROLLS[i].d2,
                                             move_candidates[i]);
                }
            } else {
                const auto& roll = ALL_ROLLS[actual_idx];
                possible_boards_unsorted(board, do_vr ? roll.d1 : d1, do_vr ? roll.d2 : d2,
                                         move_candidates[actual_idx]);
            }
        }

        // Per-branch cubeful VR mean (only when cube_active)
        double mean_cf_branch[3]{};
        // Cubeless VR mean
        std::array<double, NUM_OUTPUTS> cl_mean_probs = {0, 0, 0, 0, 0};
        double cl_mean_eq = 0.0;

        if (do_vr) {
            if (move1_entry) {
                roll_best_probs = move1_entry->roll_best_probs;
                roll_results = move1_entry->roll_results;
                best_candidate_idx = move1_entry->best_candidate_idx;
                cl_mean_probs = move1_entry->cl_mean_probs;
                cl_mean_eq = move1_entry->cl_mean_eq;
            } else {
                if (entry) {
                    roll_best_probs = entry->probabilities;
                    roll_results = entry->results;
                    best_candidate_idx = entry->picks;
                } else {
                    evaluate_vr_rolls(board, move_candidates, vr_sel_ptr, vr_n_sel, cube_x,
                                      best_candidate_idx, roll_best_probs, roll_results);
                    if (cache) {
                        cache->publish(slot, board, vr_sel_ptr, vr_n_sel, cube_x,
                                       roll_best_probs, best_candidate_idx, roll_results);
                    }
                }

                // Cubeless VR mean (always computed)
                for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
                    for (int k = 0; k < NUM_OUTPUTS; ++k)
                        cl_mean_probs[k] += ALL_ROLLS[i].weight * roll_best_probs[i][k];
                }
                for (int k = 0; k < NUM_OUTPUTS; ++k) cl_mean_probs[k] /= 36.0;
                cl_mean_eq = 2.0*cl_mean_probs[0]-1.0 + cl_mean_probs[1]-cl_mean_probs[3]
                             + cl_mean_probs[2]-cl_mean_probs[4];
            }

            // Per-branch cubeful VR mean (only when cube_active)
            if (cube_active) {
                for (int b = 0; b < n_branches; ++b) {
                    if (branches[b].finished) continue;
                    double mean_cf = 0.0;
                    for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
                        const double val = rollout_post_value(roll_best_probs[i], branches[b].cube,
                            cube_x, roll_results[i], branches[b].basis_cube);
                        mean_cf += ALL_ROLLS[i].weight * val;
                    }
                    mean_cf_branch[b] = mean_cf / 36.0;
                }
            }
        }

        ROLLOUT_TIMER_ADD(vr_time_ns);
#ifdef ROLLOUT_PROFILE
        auto _rp_bmi_timer = std::chrono::high_resolution_clock::now();
#endif

        // Phase 4: Pick best move for actual roll.
        // Move selection uses the full decision strategy (N-ply when applicable).
        //
        // The opening roll and reply have precomputed boards. For later
        // cube-aware play the first unfinished branch chooses for the
        // shared board. At base strength the VR index can supply that move.
        Board chosen;
        bool used_move0_cache = false;
        // Recording: which rule chose the play (scored the same way below).
        enum RecSource { REC_NONE, REC_MOVE1, REC_FORCED, REC_VR, REC_MOVE0, REC_BMI };
        RecSource rec_src = REC_NONE;
        int rec_pick = -1;
        if (use_cubeful_select_now) {
            // Cube-aware selection. The Move0Cache and Move1Cache are now
            // cube-stamped (populated with cubeful-best chosen[] under
            // branches[0]'s cube state at prefill time), so we can reuse them
            // here exactly like the cubeless path. The cache stamping
            // assumes ND-branch drives selection, matching the shared-board
            // MVP that applies picks[0] to the trial.
            const auto& candidates = move_candidates[actual_idx];
            if (move1_entry) {
                // Move 1: cache stores cubeful-best chosen[]; use directly.
                chosen = move1_entry->chosen[actual_idx];
                rec_src = REC_MOVE1;
            } else if (candidates.empty()) {
                chosen = board;
            } else if (candidates.size() == 1) {
                chosen = candidates[0];
                rec_src = REC_FORCED;
                rec_pick = 0;
            } else if (do_vr && using_base && !(move_num == 0 && move0_cache) &&
                       (!base_bearoff_ || std::any_of(candidates.begin(), candidates.end(),
                           [&](const Board& c) { return !bearoff_db_->is_bearoff(c); }))) {
                // The opening cache determines the board used by its reply
                // table. At later rolls the DB wrapper delegates mixed or
                // outside-DB ranking to the raw checker strategy.
                chosen = candidates[best_candidate_idx[actual_idx]];
                rec_src = REC_VR;
                rec_pick = best_candidate_idx[actual_idx];
            } else if (move0_cache && move_num == 0) {
                rec_src = REC_MOVE0;
                // Move 0: try cube-stamped cache. CAS to claim/populate. The
                // fallback BMI call matches the prefill: multi-cube with all
                // active branches' cubes (in move-0 mover perspective).
                int s = move0_cache->state[actual_idx].load(std::memory_order_acquire);
                if (s == 2) {
                    chosen = move0_cache->chosen[actual_idx];
                    used_move0_cache = true;
                } else {
                    int expected = 0;
                    if (move0_cache->state[actual_idx].compare_exchange_strong(
                            expected, 1, std::memory_order_acq_rel)) {
                        std::array<CubeInfo, 4> active_cubes;
                        int n_active = 0;
                        for (int b = 0; b < n_branches && b < 4; ++b) {
                            if (!branches[b].finished) {
                                active_cubes[n_active++] = branches[b].cube;
                            }
                        }
                        if (n_active == 0) {
                            chosen = candidates[cubeless_best_move_index(
                                current_strat, candidates, board)];
                        } else {
                            int pick = shared_board_move(current_strat, candidates, board, active_cubes.data(), n_active, cube_x);
                            chosen = candidates[pick];
                        }
                        move0_cache->chosen[actual_idx] = chosen;
                        move0_cache->state[actual_idx].store(2, std::memory_order_release);
                        used_move0_cache = true;
                    } else {
                        while (move0_cache->state[actual_idx].load(std::memory_order_acquire) != 2) {
                            std::this_thread::yield();
                        }
                        chosen = move0_cache->chosen[actual_idx];
                        used_move0_cache = true;
                    }
                }
            } else {
                // No cache or move > 1: fresh cubeful BMI per the original
                // shared-board MVP — gather active cubes and dispatch.
                std::array<CubeInfo, 3> active_cubes;
                int n_active = 0;
                for (int b = 0; b < n_branches; ++b) {
                    if (!branches[b].finished) {
                        active_cubes[n_active++] = branches[b].cube;
                    }
                }
                if (n_active == 0) {
                    chosen = candidates[cubeless_best_move_index(
                        current_strat, candidates, board)];
                } else {
                    const MultiPlyStrategy* scored_strat = rec_on
                        ? dynamic_cast<const MultiPlyStrategy*>(&current_strat) : nullptr;
                    int pick;
                    if (scored_strat) {
                        std::array<int, 3> picks{};
                        scored_strat->best_move_index_cubeful_multi_scored(
                            candidates, board,
                            active_cubes.data(), n_active, cube_x,
                            picks.data(), &rec_scores);
                        pick = picks[0];
                    } else {
                        pick = shared_board_move(current_strat, candidates, board, active_cubes.data(), n_active, cube_x);
                    }
                    chosen = candidates[pick];
                    rec_src = REC_BMI;
                    rec_pick = pick;
                }
            }
        } else if (move1_entry) {
            chosen = move1_entry->chosen[actual_idx];
        } else {
            const auto& candidates = move_candidates[actual_idx];
            if (move0_cache && move_num == 0 && !using_base) {
            int s = move0_cache->state[actual_idx].load(std::memory_order_acquire);
            if (s == 2) {
                chosen = move0_cache->chosen[actual_idx];
                used_move0_cache = true;
            } else {
                int expected = 0;
                if (move0_cache->state[actual_idx].compare_exchange_strong(
                        expected, 1, std::memory_order_acq_rel)) {
                    if (candidates.empty()) {
                        chosen = board;
                    } else if (candidates.size() == 1) {
                        chosen = candidates[0];
                    } else {
                        chosen = candidates[cubeless_best_move_index(
                            current_strat, candidates, board)];
                    }
                    move0_cache->chosen[actual_idx] = chosen;
                    move0_cache->state[actual_idx].store(2, std::memory_order_release);
                    used_move0_cache = true;
                } else {
                    while (move0_cache->state[actual_idx].load(std::memory_order_acquire) != 2) {
                        std::this_thread::yield();
                    }
                    chosen = move0_cache->chosen[actual_idx];
                    used_move0_cache = true;
                }
            }
        }

            if (!used_move0_cache) {
                if (candidates.empty()) {
                    chosen = board;
                } else if (candidates.size() == 1) {
                    chosen = candidates[0];
                } else if (using_base) {
                    if (can_reuse_vr_idx && best_candidate_idx[actual_idx] >= 0 &&
                        best_candidate_idx[actual_idx] < static_cast<int>(candidates.size())) {
                        chosen = candidates[best_candidate_idx[actual_idx]];
                    } else {
                        chosen = candidates[base_->best_move_index(candidates, board)];
                    }
                } else {
                    chosen = candidates[cubeless_best_move_index(
                        current_strat, candidates, board)];
                }
            }
        }
#ifdef ROLLOUT_PROFILE
        rollout_profile::bmi_time_ns.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::high_resolution_clock::now() - _rp_bmi_timer).count(),
            std::memory_order_relaxed);
#endif
        if (move_num == 0) move0_roll_idx = actual_idx;

        // Recording: the play and the candidates, scored by the rule that
        // chose it (the cube it was chosen under, the same evaluator).
        if (rec_on) {
            rs.board_after = chosen;
            rs.die1 = static_cast<uint8_t>(d1);
            rs.die2 = static_cast<uint8_t>(d2);
            const size_t cand_begin = rec->cands.size();
            const BearoffDB* vr_exact = base_bearoff_ ? bearoff_db_ : nullptr;
            const auto& cands_now = move_candidates[actual_idx];
            switch (rec_src) {
            case REC_MOVE0:
                rs.n_legal = rec_opening->n_legal[actual_idx];
                rec->cands.insert(rec->cands.end(),
                                  rec_opening->cands[actual_idx].begin(),
                                  rec_opening->cands[actual_idx].end());
                break;
            case REC_MOVE1: {
                // The reply table was built at 1-ply, stamped with the cube
                // from before this turn's cube decision.
                std::vector<Board> c1;
                possible_boards_unsorted(board, ALL_ROLLS[actual_idx].d1,
                                         ALL_ROLLS[actual_idx].d2, c1);
                rs.n_legal = static_cast<uint16_t>(c1.size());
                const auto it = std::find(c1.begin(), c1.end(), chosen);
                if (it != c1.end()) {
                    record_candidates(c1, static_cast<int>(it - c1.begin()), nullptr,
                                      vr_exact, board, rec_cube_before,
                                      move1_entry->cube_x, rec->cands);
                }
                break;
            }
            case REC_FORCED:
            case REC_VR:
                rs.n_legal = static_cast<uint16_t>(cands_now.size());
                record_candidates(cands_now, rec_pick, nullptr, vr_exact,
                                  board, branches[0].cube, cube_x, rec->cands);
                break;
            case REC_BMI:
                rs.n_legal = static_cast<uint16_t>(cands_now.size());
                // N-ply: the selection's own scores (`vr_exact` is unused
                // then). 1-ply (an all-bearoff roll, which the raw net
                // picks): scored like the VR path, exact for in-range boards,
                // so the played row agrees with this step's probs_after. The
                // raw net's pick stays first even where the DB prefers
                // another play.
                record_candidates(cands_now, rec_pick, &rec_scores, vr_exact,
                                  board, branches[0].cube, cube_x, rec->cands);
                break;
            case REC_NONE:
                rs.n_legal = 0;
                break;
            }
            rs.cand_count = static_cast<uint8_t>(rec->cands.size() - cand_begin);
        }

        // Phase 4b: VR luck computation
        if (do_vr) {
            std::array<float, NUM_OUTPUTS> actual_probs;
            // The move-1 cache supplies its static control even when deeper play
            // selected a different board. The terminal tag must belong to those probs.
            const GameResult actual_result = move1_entry ? roll_results[actual_idx] : check_game_over(chosen);
            if (move1_entry) {
                actual_probs = move1_entry->roll_best_probs[actual_idx];
            } else if (using_base &&
                       best_candidate_idx[actual_idx] >= 0 &&
                       best_candidate_idx[actual_idx] <
                           static_cast<int>(move_candidates[actual_idx].size()) &&
                       chosen == move_candidates[actual_idx]
                                     [best_candidate_idx[actual_idx]]) {
                // The played board matches the VR winner, so use its
                // already-clamped probabilities.
                actual_probs = roll_best_probs[actual_idx];
            } else {
                // Evaluate a deeper policy's play, or a different base
                // pick, at the same static strength as the VR mean.
                // Use base_bearoff_ when the bearoff DB is set so the VR
                // actual is DB-exact at bearoff (matching the VR mean above).
                if (actual_result != GameResult::NOT_OVER) {
                    actual_probs = terminal_probs(actual_result);
                } else {
                    const Strategy& vr_base =
                        base_bearoff_ ? *base_bearoff_ : *base_;
                    actual_probs = vr_base.evaluate_probs(chosen, board);
                    // Clamp against `chosen` (the post-move board these
                    // probs describe) so VR actual matches the clamped VR
                    // mean from best_move_probs_for_candidates.
                    clamp_probs_to_board(actual_probs, chosen);
                }
            }

            // Per-branch cubeful VR luck (only when cube_active)
            if (cube_active) {
                for (int b = 0; b < n_branches; ++b) {
                    if (branches[b].finished) continue;
                    const double actual_val = rollout_post_value(actual_probs, branches[b].cube,
                        cube_x, actual_result, branches[b].basis_cube);
                    double luck = actual_val - mean_cf_branch[b];
                    if (is_sp_turn) {
                        branches[b].vr_luck += luck;
                    } else {
                        branches[b].vr_luck -= luck;
                    }
                }
            }

            // Cubeless VR luck (always computed)
            std::array<double, NUM_OUTPUTS> luck_mover;
            for (int k = 0; k < NUM_OUTPUTS; ++k)
                luck_mover[k] = actual_probs[k] - cl_mean_probs[k];
            double actual_eq = compute_equity(actual_probs);
            double luck_eq = actual_eq - cl_mean_eq;

            // Cross-map luck to SP perspective
            if (is_sp_turn) {
                for (int k = 0; k < NUM_OUTPUTS; ++k)
                    cl_accumulated_luck[k] += luck_mover[k];
                cl_scalar_eq_luck += luck_eq;
            } else {
                cl_accumulated_luck[0] -= luck_mover[0];
                cl_accumulated_luck[1] += luck_mover[3];
                cl_accumulated_luck[2] += luck_mover[4];
                cl_accumulated_luck[3] += luck_mover[1];
                cl_accumulated_luck[4] += luck_mover[2];
                cl_scalar_eq_luck -= luck_eq;
            }

            // Recording: ROLL luck, not the play luck above. It values the
            // 1-ply-best play of the actual roll (the VR fan's pick) against
            // the fan's mean, so it has zero mean given the position at any
            // checker ply; where the played board is the VR pick (always at
            // 1-ply) it equals the engine's luck bit for bit.
            if (rec_on || rec_cont) {
                const auto& roll_p = roll_best_probs[actual_idx];
                std::array<double, NUM_OUTPUTS> roll_mover;
                for (int k = 0; k < NUM_OUTPUTS; ++k)
                    roll_mover[k] = roll_p[k] - cl_mean_probs[k];
                std::array<double, NUM_OUTPUTS> roll_sp;
                if (is_sp_turn) {
                    roll_sp = roll_mover;
                } else {
                    roll_sp = {-roll_mover[0], roll_mover[3], roll_mover[4],
                               roll_mover[1], roll_mover[2]};
                }
                if (rec_on) {
                    const CubefulBranch& br = branches[0];
                    const double roll_val = rollout_post_value(roll_p, br.cube, cube_x,
                                                               roll_results[actual_idx], br.basis_cube);
                    const Strategy& base = base_bearoff_ ? *base_bearoff_ : *base_;
                    const double played_val = recorded_post_value(chosen, actual_probs, br.cube, cube_x,
                                                                  actual_result, br.basis_cube, base);
                    const double luck = roll_val - mean_cf_branch[0];
                    rs.luck = is_sp_turn ? luck : -luck;
                    rs.luck_cl = roll_sp;
                    rs.luck_valid = true;
                    rs.probs_after = actual_probs;
                    rs.value_after = static_cast<float>(
                        is_sp_turn ? played_val : (is_match ? 1.0 - played_val : -played_val));
                } else {
                    for (int k = 0; k < NUM_OUTPUTS; ++k) rec->cl_cont_luck[k] += roll_sp[k];
                }
            }
        }

        if (rec_on) {
            if (move_num == 0) {
                // No VR at move 0 (stratified first roll): the opening table.
                // The move-0 prefill writes this roll's row before it
                // publishes the roll's entry (release), and in the parallel
                // driver trials start before every roll is published. The
                // REC_MOVE0 path above has already waited for the entry, but
                // a forced play (a dance, or any single legal play) took
                // another branch, so wait here whichever rule chose the play.
                if (move0_cache) {
                    while (move0_cache->state[actual_idx].load(std::memory_order_acquire) != 2) {
                        std::this_thread::yield();
                    }
                }
                rs.probs_after = rec_opening->probs_after[actual_idx];
                rs.value_after = rec_opening->value_after[actual_idx];
                rs.luck = rec_opening->luck[actual_idx];
                rs.luck_cl = rec_opening->luck_cl[actual_idx];
                rs.luck_valid = false;
            }
            rec->steps.push_back(rs);
        }

        // Phase 5: Terminal check
        GameResult result = check_game_over(chosen);
        if (result != GameResult::NOT_OVER) {
            auto t_probs = terminal_probs(result);

            // Cubeful branch terminal (only when cube_active)
            if (cube_active) {
                double mover_eq_full = compute_equity(t_probs);
                for (int b = 0; b < n_branches; ++b) {
                    if (branches[b].finished) continue;
                    double sp_val;
                    if (is_match) {
                        float mwc = cubeless_value(t_probs, branches[b].cube);
                        sp_val = is_sp_turn ? static_cast<double>(mwc)
                                            : (1.0 - static_cast<double>(mwc));
                    } else {
                        double mover_eq = branches[b].cube.jacoby_active()
                            ? (2.0 * t_probs[0] - 1.0) : mover_eq_full;
                        double points = mover_eq * branches[b].cube.cube_value;
                        sp_val = points / branches[b].basis_cube;
                        if (!is_sp_turn) sp_val = -sp_val;
                    }
                    branches[b].final_equity = sp_val - branches[b].vr_luck;
                    branches[b].finished = true;
                    if (rec_on && b == 0) {
                        rec->end_kind = 1;
                        rec->winner = is_sp_turn ? 1 : -1;
                        rec->multiplier = static_cast<uint8_t>(std::abs(static_cast<int>(result)));
                        rec->jacoby_single = branches[0].cube.jacoby_active() &&
                                             rec->multiplier > 1;
                        rec->final_cube = branches[0].cube.cube_value;
                        rec->final_owner = rec_sp_owner(branches[0].cube.owner, is_sp_turn);
                        rec->offered_cube = 0;
                        rec->raw = sp_val;
                    }
                }
            } else if (n_branches > 0) {
                // Dead-cube branches: cubeful = cubeless * scaling
                std::array<float, NUM_OUTPUTS> sp_probs_t;
                if (is_sp_turn) { sp_probs_t = t_probs; }
                else { sp_probs_t = invert_probs(t_probs); }
                double raw_sp = compute_equity(sp_probs_t);
                double vr_sp = raw_sp - cl_scalar_eq_luck;
                for (int b = 0; b < n_branches; ++b) {
                    if (branches[b].finished) continue;
                    branches[b].final_equity = vr_sp
                        * branches[b].cube.cube_value / branches[b].basis_cube;
                    branches[b].finished = true;
                }
            }

            // Cubeless terminal: convert to SP probs, VR correct
            std::array<float, NUM_OUTPUTS> sp_probs;
            if (is_sp_turn) { sp_probs = t_probs; }
            else { sp_probs = invert_probs(t_probs); }
            double raw_eq = compute_equity(sp_probs);
            std::array<float, NUM_OUTPUTS> vr_probs;
            for (int k = 0; k < NUM_OUTPUTS; ++k)
                vr_probs[k] = static_cast<float>(sp_probs[k] - cl_accumulated_luck[k]);
            if (rec) {
                for (int k = 0; k < NUM_OUTPUTS; ++k) rec->cl_raw[k] = sp_probs[k];
            }
            return {vr_probs, raw_eq - cl_scalar_eq_luck, raw_eq - cl_scalar_eq_luck};
        }

        // Phase 6: Flip board + cube ownership
        board = flip(chosen);
        if (cube_active) {
            for (int b = 0; b < n_branches; ++b) {
                if (!branches[b].finished) {
                    branches[b].cube.owner = flip_owner(branches[b].cube.owner);
                    if (is_match) {
                        std::swap(branches[b].cube.match.away1,
                                  branches[b].cube.match.away2);
                    }
                }
            }
        }
    }

    // Truncation: evaluate the position at the truncation point.
    // `board` is from the next mover's perspective (after Phase 6 flip).
    // `flip(board)` = last mover's post-move board.
    ROLLOUT_TIMER_START;
    Board last_mover_board = flip(board);
    int trunc_move = std::min(truncation, max_moves);
    bool trunc_race = is_race(last_mover_board);
    const auto& trunc_strat = *truncation_strat_;

    // SP parity at truncation: last mover at trunc_move-1.
    bool last_mover_is_sp = ((trunc_move - 1) % 2 == sp_parity_offset);

    // Recording: the recorded game reached the move cap. Its result is the
    // truncation estimate; the cube is held in the NEXT mover's perspective.
    auto rec_settle_cap = [&](double sp_val) {
        rec->end_kind = 3;
        rec->winner = 0;
        rec->multiplier = 0;
        rec->jacoby_single = false;
        rec->final_cube = branches[0].cube.cube_value;
        rec->final_owner = rec_sp_owner(branches[0].cube.owner, !last_mover_is_sp);
        rec->offered_cube = 0;
        rec->raw = sp_val;
    };

    // Fused N-ply truncation: when any cube branch is live and the
    // truncation ply is > 1, ONE cubeful tree walk produces both the
    // per-branch cubeful equities and the trial's cubeless probs (the probs
    // are accumulated through the same traversal — see cube_eval.cpp). The
    // 21-roll tree is evaluated serially here; rollout parallelism is across
    // trials. All active branches share the truncation board, so they are
    // batched into a single call and differ only in cube state.
    std::array<float, NUM_OUTPUTS> last_mover_probs;
    bool cubeful_done = false;
    if (cube_active && truncation_ply_ > 1) {
        int active_idx[8];
        CubeInfo active_cubes[8];
        int n_active = 0;
        for (int b = 0; b < n_branches; ++b) {
            if (branches[b].finished) continue;
            active_idx[n_active] = b;
            active_cubes[n_active] = branches[b].cube;
            ++n_active;
        }
        if (n_active > 0) {
            float cfs[8];
            std::array<float, NUM_OUTPUTS> tree_probs{};
            const Strategy& cf_strat = base_bearoff_ ? *base_bearoff_ : *base_;
            cubeful_equity_nply_multi(
                board, active_cubes, n_active, cf_strat,
                truncation_ply_, cfs, MoveFilters::TINY,
                1 /*serial*/, move_filter_.get(),
                false, &tree_probs, /*deep_prefilter=*/true);
            // tree_probs are pre-roll probs in the NEXT mover's perspective;
            // invert to the last mover's POV and clamp (the convention of
            // the cubeless truncation output below).
            last_mover_probs = invert_probs(tree_probs);
            clamp_probs_to_board(last_mover_probs, last_mover_board);

            for (int k = 0; k < n_active; ++k) {
                int b = active_idx[k];
                float cf = cfs[k];
                double sp_val;
                if (is_match) {
                    float mwc = eq2mwc(cf,
                        branches[b].cube.match.away1,
                        branches[b].cube.match.away2,
                        branches[b].cube.cube_value,
                        branches[b].cube.match.is_crawford);
                    sp_val = last_mover_is_sp ? (1.0 - static_cast<double>(mwc))
                                              : static_cast<double>(mwc);
                } else {
                    double points = cf * branches[b].cube.cube_value;
                    sp_val = points / branches[b].basis_cube;
                    if (last_mover_is_sp) sp_val = -sp_val;
                }
                if (rec_on && b == 0) rec_settle_cap(sp_val);
                branches[b].final_equity = sp_val - branches[b].vr_luck;
                branches[b].finished = true;
            }
            cubeful_done = true;
        }
    }

    if (!cubeful_done) {
        if (bearoff_db_ && bearoff_db_->is_bearoff(last_mover_board)) {
            // Exact DB probs for bearoff truncation positions.
            last_mover_probs =
                bearoff_db_->lookup_probs(last_mover_board, /*post_move=*/true);
        } else if (truncation_ply_ > 1) {
            // Cubeless N-ply truncation through the cubeful evaluation
            // engine: a single dead cube reduces the tree to a cubeless
            // N-ply evaluation, with the probs accumulated through the same
            // batched walk the fused cubeful truncation above uses.
            float cf_unused;
            std::array<float, NUM_OUTPUTS> tree_probs{};
            const Strategy& cf_strat = base_bearoff_ ? *base_bearoff_ : *base_;
            cubeful_equity_nply_multi(
                board, &dead_cube_info(), 1, cf_strat,
                truncation_ply_, &cf_unused, MoveFilters::TINY,
                1 /*serial*/, move_filter_.get(),
                false, &tree_probs, /*deep_prefilter=*/true);
            // tree_probs are pre-roll probs in the next mover's perspective;
            // invert to the last mover's POV (the convention below).
            last_mover_probs = invert_probs(tree_probs);
        } else {
            last_mover_probs =
                trunc_strat.evaluate_probs(last_mover_board, last_mover_board);
        }
        // Sanity-clamp the truncation probabilities against `last_mover_board`
        // so impossible outcomes (gammon/backgammon when the player has borne
        // off, backgammon when contact has been broken and no checker is in
        // the danger zone) are exactly zero. This is the canonical "amend the
        // cubeless probabilities at the truncation point" behavior — the
        // resulting probs feed both the cubeless VR-corrected return and the
        // 1-ply Janowski branch of the cubeful truncation path.
        clamp_probs_to_board(last_mover_probs, last_mover_board);
    }
    ROLLOUT_TIMER_ADD(trunc_time_ns);
#ifdef ROLLOUT_PROFILE
    rollout_profile::trial_count.fetch_add(1, std::memory_order_relaxed);
#endif

    // At a 1-ply truncation the next player has yet to decide whether to
    // double. Use the last mover's checker probabilities for that decision.
    if (!cubeful_done && cube_active) {
        {
            auto [last_pp, last_op] = pip_counts(last_mover_board);
            float trunc_x = cube_efficiency(last_mover_probs, trunc_race, last_pp, last_op, base_->cube_vig_model(), is_match);
            for (int b = 0; b < n_branches; ++b) {
                if (branches[b].finished) continue;
                // Cube is from next mover's perspective; flip to last mover's
                CubeInfo last_cube = branches[b].cube;
                last_cube.owner = flip_owner(last_cube.owner);
                if (is_match) {
                    std::swap(last_cube.match.away1, last_cube.match.away2);
                }
                const Strategy& base = base_bearoff_ ? *base_bearoff_ : *base_;
                const double value = recorded_post_value(last_mover_board, last_mover_probs,
                    last_cube, trunc_x, GameResult::NOT_OVER, branches[b].basis_cube, base);
                const double sp_val = last_mover_is_sp ? value : (is_match ? 1.0 - value : -value);
                if (rec_on && b == 0) rec_settle_cap(sp_val);
                branches[b].final_equity = sp_val - branches[b].vr_luck;
                branches[b].finished = true;
            }
        }
    } else if (!cubeful_done && n_branches > 0) {
        // Dead-cube branches at truncation
        std::array<float, NUM_OUTPUTS> sp_probs_t;
        if (last_mover_is_sp) { sp_probs_t = last_mover_probs; }
        else { sp_probs_t = invert_probs(last_mover_probs); }
        double raw_sp = compute_equity(sp_probs_t);
        double vr_sp = raw_sp - cl_scalar_eq_luck;
        for (int b = 0; b < n_branches; ++b) {
            if (branches[b].finished) continue;
            branches[b].final_equity = vr_sp
                * branches[b].cube.cube_value / branches[b].basis_cube;
            branches[b].finished = true;
        }
    }

    // Cubeless truncation: convert to SP perspective, VR correct
    std::array<float, NUM_OUTPUTS> sp_probs;
    if (last_mover_is_sp) { sp_probs = last_mover_probs; }
    else { sp_probs = invert_probs(last_mover_probs); }
    double raw_eq = compute_equity(sp_probs);
    std::array<float, NUM_OUTPUTS> vr_probs;
    for (int k = 0; k < NUM_OUTPUTS; ++k)
        vr_probs[k] = static_cast<float>(sp_probs[k] - cl_accumulated_luck[k]);
    if (rec) {
        for (int k = 0; k < NUM_OUTPUTS; ++k) rec->cl_raw[k] = sp_probs[k];
    }
    return {vr_probs, raw_eq - cl_scalar_eq_luck, raw_eq - cl_scalar_eq_luck};
}

// ======================== Parallel Trial Execution ========================

RolloutResult RolloutStrategy::run_trials_parallel(
    const Board& board,
    RolloutProgressCallback progress) const
{
    // Clear thread-local N-ply cache on the calling thread. Pool threads are
    // cleared inside their lambda. This prevents stale entries from other
    // strategies (which share the same persistent thread pool) from persisting
    // across independent rollout evaluations.
    MultiPlyStrategy::get_cache().clear();
    clear_cubeful_eval_cache();

    const int n_trials = config_.n_trials;
    const int max_moves = (config_.truncation_depth > 0)
        ? config_.truncation_depth + 10  // extra buffer for safety
        : 200;  // generous upper bound for full games

    // Use cached stratified dice generated at construction for this strategy.
    // This preserves deterministic output while avoiding repeated allocation
    // and shuffle work in repeated benchmark loops.
    if (cached_dice_.empty() || cached_max_moves_ != max_moves) {
        cached_dice_.clear();
        cached_max_moves_ = max_moves;
        generate_stratified_dice(n_trials, max_moves, config_.seed, cached_dice_);
    }
    const auto& all_dice = cached_dice_;

    // Determine thread count
    int n_threads = rollout_thread_count(n_trials);
    const int chunk_size = trial_chunk_size(config_.truncation_depth, n_trials, n_threads);

    // Move-0 and Move-1 shared caches: all trials share the same starting
    // position, so first two moves can be precomputed and shared.
    Move0Cache move0_cache;
    Move1Cache move1_cache(config_);
    const bool uses_move1_cache =
        (config_.truncation_depth == 0) || (config_.truncation_depth > 1);

    // For the cubeless path, start_post_move=true means the board is flipped
    // at the start of run_trial_unified. Prefill with the flipped board.
    prefill_move0_cache(flip(board), move0_cache, n_threads);
    if (uses_move1_cache) {
        prefill_move1_cache(move0_cache, move1_cache, n_threads);
    }

    // Fast path: n_threads == 1 can accumulate directly without trial buffers.
    if (n_threads == 1) {
        RolloutResult result;
        std::array<double, NUM_OUTPUTS> sum_probs = {0, 0, 0, 0, 0};
        std::array<double, NUM_OUTPUTS> sum_probs_sq = {0, 0, 0, 0, 0};
        double sum_eq = 0.0, sum_eq_sq = 0.0;
        double sum_svr_eq = 0.0, sum_svr_eq_sq = 0.0;

        const int report_interval = progress
            ? trial_report_interval(config_.truncation_depth, n_trials, n_threads) : 0;
        for (int t = 0; t < n_trials; ++t) {
            auto r = run_trial_unified(board, true, nullptr, 0, all_dice[t].data(), max_moves,
                                       &move0_cache, &move1_cache);
            double eq = r.equity;
            for (int k = 0; k < NUM_OUTPUTS; ++k) {
                double v = r.probs[k];
                sum_probs[k] += v;
                sum_probs_sq[k] += v * v;
            }
            sum_eq += eq;
            sum_eq_sq += eq * eq;
            sum_svr_eq += r.scalar_vr_equity;
            sum_svr_eq_sq += r.scalar_vr_equity * r.scalar_vr_equity;
            if (report_interval && ((t + 1) % report_interval == 0 || t + 1 == n_trials)) {
                progress(t + 1, n_trials);
            }
        }

        for (int k = 0; k < NUM_OUTPUTS; ++k) {
            result.mean_probs[k] = static_cast<float>(sum_probs[k] / n_trials);
        }

        for (int k = 0; k < NUM_OUTPUTS; ++k) {
            double mean_k = sum_probs[k] / n_trials;
            double var_k = (sum_probs_sq[k] / n_trials) - (mean_k * mean_k);
            if (var_k < 0) var_k = 0;
            result.prob_std_errors[k] = static_cast<float>(std::sqrt(var_k / n_trials));
        }

        result.equity = sum_eq / n_trials;
        double var_eq = (sum_eq_sq / n_trials) - (result.equity * result.equity);
        if (var_eq < 0) var_eq = 0;
        result.std_error = std::sqrt(var_eq / n_trials);

        result.scalar_vr_equity = sum_svr_eq / n_trials;
        double var_svr = (sum_svr_eq_sq / n_trials) - (result.scalar_vr_equity * result.scalar_vr_equity);
        if (var_svr < 0) var_svr = 0;
        result.scalar_vr_se = std::sqrt(var_svr / n_trials);
        return result;
    }

    // Allocate per-trial results
    std::vector<TrialResult> trial_results(n_trials);

    {
        // Unified threading: same threads do combined move0+move1 prefill (already done
        // above for serial) then trials with work-stealing. SharedPosCache enables
        // cross-thread N-ply cache sharing. For dp==1, all strategies are 1-ply so
        // SharedPosCache/unified threading have minimal overhead.
        if (!shared_pos_cache_) {
            shared_pos_cache_ = std::make_unique<SharedPosCache>();
        }
        if (shared_pos_cache_->inserts.load(std::memory_order_relaxed) >=
            (SharedPosCache::CAPACITY * 3) / 4) {
            shared_pos_cache_->clear();
        }
        SharedPosCache* shared_cache = shared_pos_cache_.get();
        std::atomic<int> next_trial{0};
        std::atomic<int> completed_trials{0};
        const int report_interval = progress
            ? trial_report_interval(config_.truncation_depth, n_trials, n_threads) : 0;

        // Use persistent thread pool to avoid thread churn. Creating
        // ephemeral threads per rollout exhausts Windows TLS slots and
        // fragments memory after thousands of create/destroy cycles.
        multipy_parallel_run(n_threads, [&]() {
            // Clear thread-local N-ply cache to prevent stale entries from
            // previous evaluations (other strategies sharing the same pool
            // threads) from accumulating and causing memory corruption.
            MultiPlyStrategy::get_cache().clear();
            clear_cubeful_eval_cache();
            MultiPlyStrategy::set_shared_cache(shared_cache);
            int start;
            while ((start = next_trial.fetch_add(chunk_size, std::memory_order_relaxed))
                   < n_trials) {
                // Check cancellation between trial chunks
                if (config_.cancel_flag &&
                    config_.cancel_flag->load(std::memory_order_relaxed)) {
                    break;
                }
                int end = std::min(start + chunk_size, n_trials);
                for (int t = start; t < end; ++t) {
                    trial_results[t] = run_trial_unified(
                        board, true, nullptr, 0,
                        all_dice[t].data(), max_moves,
                        &move0_cache, &move1_cache);
                }
                if (report_interval) {
                    int done = completed_trials.fetch_add(end - start, std::memory_order_relaxed) + (end - start);
                    if (done % report_interval < chunk_size || done >= n_trials) {
                        progress(std::min(done, n_trials), n_trials);
                    }
                }
            }
            MultiPlyStrategy::set_shared_cache(nullptr);
        });

        // Check if cancelled after trial loop completes
        if (is_cancelled()) {
            throw RolloutCancelled();
        }
    }

    RolloutResult result;
    std::array<double, NUM_OUTPUTS> sum_probs = {0, 0, 0, 0, 0};
    std::array<double, NUM_OUTPUTS> sum_probs_sq = {0, 0, 0, 0, 0};
    double sum_eq = 0.0, sum_eq_sq = 0.0;
    double sum_svr_eq = 0.0, sum_svr_eq_sq = 0.0;

    for (int t = 0; t < n_trials; ++t) {
        double eq = trial_results[t].equity;
        for (int k = 0; k < NUM_OUTPUTS; ++k) {
            double v = trial_results[t].probs[k];
            sum_probs[k] += v;
            sum_probs_sq[k] += v * v;
        }
        sum_eq += eq;
        sum_eq_sq += eq * eq;
        sum_svr_eq += trial_results[t].scalar_vr_equity;
        sum_svr_eq_sq += trial_results[t].scalar_vr_equity * trial_results[t].scalar_vr_equity;
    }

    // Mean probabilities (per-prob VR corrected)
    for (int k = 0; k < NUM_OUTPUTS; ++k) {
        result.mean_probs[k] = static_cast<float>(sum_probs[k] / n_trials);
    }

    // Per-probability standard errors
    for (int k = 0; k < NUM_OUTPUTS; ++k) {
        double mean_k = sum_probs[k] / n_trials;
        double var_k = (sum_probs_sq[k] / n_trials) - (mean_k * mean_k);
        if (var_k < 0) var_k = 0;
        result.prob_std_errors[k] = static_cast<float>(std::sqrt(var_k / n_trials));
    }

    // Equity from per-prob VR corrected probs
    result.equity = sum_eq / n_trials;
    double var_eq = (sum_eq_sq / n_trials) - (result.equity * result.equity);
    if (var_eq < 0) var_eq = 0;
    result.std_error = std::sqrt(var_eq / n_trials);

    // Scalar equity VR
    result.scalar_vr_equity = sum_svr_eq / n_trials;
    double var_svr = (sum_svr_eq_sq / n_trials) - (result.scalar_vr_equity * result.scalar_vr_equity);
    if (var_svr < 0) var_svr = 0;
    result.scalar_vr_se = std::sqrt(var_svr / n_trials);

    return result;
}

// ======================== Cubeful Cube Decision ========================

void RolloutStrategy::run_cubeful_trials(
    const Board& pre_roll_board,
    const CubefulBranch* templates, int n_templates,
    const CubeInfo* select_cubes, int n_select_cubes,
    double* branch_equity,
    TrialResult* cubeless,
    RecordedTrial* recorded,
    RecordOpening* opening,
    RolloutProgressCallback progress) const
{
    // Clear thread-local N-ply cache (same rationale as run_trials_parallel).
    MultiPlyStrategy::get_cache().clear();
    clear_cubeful_eval_cache();

    const int n_trials = config_.n_trials;
    const int max_moves = (config_.truncation_depth > 0)
        ? config_.truncation_depth + 10 : 200;

    // Ensure stratified dice are generated
    if (cached_dice_.empty() || cached_max_moves_ != max_moves) {
        cached_dice_.clear();
        cached_max_moves_ = max_moves;
        generate_stratified_dice(n_trials, max_moves, config_.seed, cached_dice_);
    }
    const auto& all_dice = cached_dice_;

    // Determine thread count
    int n_threads = rollout_thread_count(n_trials);
    const int chunk_size = trial_chunk_size(config_.truncation_depth, n_trials, n_threads);

    Move0Cache move0_cache;
    Move1Cache move1_cache(config_);
    const bool uses_move1_cache =
        (config_.truncation_depth == 0) || (config_.truncation_depth > 1);

    // One trial: fresh copies of the branch templates, results by index.
    auto run_trial = [&](int t) {
        CubefulBranch branches[3] = {};
        for (int b = 0; b < n_templates; ++b) branches[b] = templates[b];
        cubeless[t] = run_trial_unified(
            pre_roll_board, false, branches, n_templates,
            all_dice[t].data(), max_moves, &move0_cache, &move1_cache,
            recorded ? &recorded[t] : nullptr, opening);
        for (int b = 0; b < n_templates; ++b)
            branch_equity[t * n_templates + b] = branches[b].final_equity;
    };

    const int report_interval = progress
        ? trial_report_interval(config_.truncation_depth, n_trials, n_threads) : 0;

    // Precompute the cube-x stamp for the move-0 cube-aware selection
    // (cube_efficiency's current impl is position-only, so this is exact).
    auto move0_cube_x = [&]() {
        float cube_x_stamp = 0.0f;
        if (select_cubes) {
            std::array<float, NUM_OUTPUTS> dummy{};
            auto [pp, op] = pip_counts(pre_roll_board);
            cube_x_stamp = cube_efficiency(dummy, is_race(pre_roll_board), pp, op, base_->cube_vig_model(), !select_cubes[0].is_money());
        }
        return cube_x_stamp;
    };

    if (n_threads == 1) {
        // Serial: prefill + trials on a single thread (PosCache stays warm)
        const float cube_x_stamp = move0_cube_x();
        for (int i = 0; i < Move0Cache::N_ROLLS; ++i) {
            move0_cache.chosen[i] = choose_move0(pre_roll_board, i, *checker_strat_,
                                                 select_cubes, n_select_cubes,
                                                 cube_x_stamp, opening);
            move0_cache.state[i].store(2, std::memory_order_release);
        }
        if (uses_move1_cache) {
            for (int i = 0; i < Move0Cache::N_ROLLS; ++i) {
                populate_move1_cache_entry(move0_cache, i, move1_cache.entries[i],
                                           select_cubes, n_select_cubes, !templates[0].cube.is_money());
                move1_cache.state[i].store(2, std::memory_order_release);
            }
        }
        for (int t = 0; t < n_trials; ++t) {
            run_trial(t);
            if (report_interval && ((t + 1) % report_interval == 0 || t + 1 == n_trials)) {
                progress(t + 1, n_trials);
            }
        }
        return;
    }

    // Unified threading: same threads do combined move0+move1 prefill then
    // trials. This keeps thread-local PosCache warm across all phases.
    // Move0 and move1 for the same roll index are done back-to-back by the
    // same thread (no barrier needed — move1[r] only depends on move0[r]).
    // After all 21 entries are done, threads proceed to trial work-stealing.
    if (!shared_pos_cache_) {
        shared_pos_cache_ = std::make_unique<SharedPosCache>();
    }
    if (shared_pos_cache_->inserts.load(std::memory_order_relaxed) >=
        (SharedPosCache::CAPACITY * 3) / 4) {
        shared_pos_cache_->clear();
    }
    SharedPosCache* shared_cache = shared_pos_cache_.get();
    std::atomic<int> next_roll{0};
    std::atomic<int> next_trial{0};
    std::atomic<int> completed_trials{0};

    // Precompute move0 strategy selection (same for all rolls).
    const Strategy* m0_strat = checker_strat_.get();

    // Reserve every scheduled entry before any worker can start a trial.
    // Otherwise an early trial can claim an entry that a prefill worker
    // is still writing and publish partially accumulated VR probabilities.
    for (int r = 0; r < Move0Cache::N_ROLLS; ++r) {
        move0_cache.state[r].store(1, std::memory_order_relaxed);
        if (uses_move1_cache) {
            move1_cache.state[r].store(1, std::memory_order_relaxed);
        }
    }

    // Use persistent thread pool — same rationale as cubeless path.
    multipy_parallel_run(n_threads, [&]() {
        // Clear thread-local N-ply cache (same as cubeless path).
        MultiPlyStrategy::get_cache().clear();
        clear_cubeful_eval_cache();
        MultiPlyStrategy::set_shared_cache(shared_cache);

        // Phase 1+2: Combined move0 + move1 prefill per roll.
        // When cube-aware selection is on, prefill calls the SAME multi-
        // cube BMI as the trial loop, with the template cubes — guarantees
        // chosen[] is byte-identical to per-trial recomputation.
        const float cube_x_stamp = move0_cube_x();

        int r;
        while ((r = next_roll.fetch_add(1, std::memory_order_relaxed)) < 21) {
            // A recorded roll's step-0 data is written before its entry is
            // published (release); trials read it after the acquire.
            move0_cache.chosen[r] = choose_move0(pre_roll_board, r, *m0_strat,
                                                 select_cubes, n_select_cubes,
                                                 cube_x_stamp, opening);
            move0_cache.state[r].store(2, std::memory_order_release);

            if (uses_move1_cache) {
                populate_move1_cache_entry(move0_cache, r, move1_cache.entries[r],
                                           select_cubes, n_select_cubes, !templates[0].cube.is_money());
                move1_cache.state[r].store(2, std::memory_order_release);
            }
        }

        // Trials can start before all rolls finish. Each waits only for
        // its own reserved entries to be published by the prefill worker.

        // Phase 3: Trials (work-stealing)
        int start;
        while ((start = next_trial.fetch_add(chunk_size, std::memory_order_relaxed))
               < n_trials) {
            // Check cancellation between trial chunks
            if (config_.cancel_flag &&
                config_.cancel_flag->load(std::memory_order_relaxed)) {
                break;
            }
            int end = std::min(start + chunk_size, n_trials);
            for (int t = start; t < end; ++t) {
                run_trial(t);
            }
            if (report_interval) {
                int done = completed_trials.fetch_add(end - start, std::memory_order_relaxed) + (end - start);
                if (done % report_interval < chunk_size || done >= n_trials) {
                    progress(std::min(done, n_trials), n_trials);
                }
            }
        }

        MultiPlyStrategy::set_shared_cache(nullptr);
    });

    // Check if cancelled after trial loop completes
    if (is_cancelled()) {
        throw RolloutCancelled();
    }
}

// VR-corrected trials can lie outside the probability simplex. Bound the
// completed estimate on its own board, after pooling all trials and computing
// their sampling errors. The scalar VR diagnostic and cubeful branch values
// are separate estimates and retain their original values.
static void bound_rollout_probs(RolloutResult& result, const Board& board, const Strategy& base) {
    if (const auto* model = dynamic_cast<const BackgameAwarePairStrategy*>(&base)) {
        const auto raw = result.mean_probs;
        model->bound_nn_probs(result.mean_probs, board);
        if (result.mean_probs != raw) result.equity = compute_equity(result.mean_probs);
    } else if (const auto* hf = dynamic_cast<const HybridFunnelStrategy*>(&base)) {
        const auto raw = result.mean_probs;
        hf->bound_nn_probs(result.mean_probs, board);
        if (result.mean_probs != raw) result.equity = compute_equity(result.mean_probs);
    }
}

int RolloutStrategy::cube_decision_branches(const CubeInfo& cube,
                                           std::array<CubefulBranch, 3>& branches) {
    branches[0].cube = cube;
    branches[0].basis_cube = cube.cube_value;
    if (cube_is_dead(cube)) return 1;
    branches[1] = branches[0];
    branches[1].cube.cube_value *= 2;
    branches[1].cube.owner = CubeOwner::OPPONENT;
    // With no cap an ordinary take and a beaver are scale-equivalent.
    // A cap breaks that symmetry since a beaver uses another available turn.
    if (!cube.max_cube_value || !can_beaver(cube)) return 2;
    branches[2] = branches[1];
    branches[2].cube.cube_value *= 2;
    return 3;
}

RolloutStrategy::CubefulRolloutResult RolloutStrategy::cubeful_cube_decision(
    const Board& pre_roll_board,
    const CubeInfo& cube,
    RolloutProgressCallback progress) const
{
    const int n_trials = config_.n_trials;

    // Branch templates
    std::array<CubefulBranch, 3> templates{};
    const int n_branches = cube_decision_branches(cube, templates);

    // Prefill with the same cube states as the trial loop. The ND branch
    // controls checker play while its shared trajectory remains active.
    std::array<CubeInfo, 3> select_cubes_for_cache{templates[0].cube, templates[1].cube, templates[2].cube};
    const CubeInfo* select_cubes_ptr = nullptr;
    int n_select_cubes = 0;
    if (config_.cubeful_trial_moves) {
        select_cubes_ptr = select_cubes_for_cache.data();
        n_select_cubes = n_branches;
    }

    // Per-trial results: ND/DT cubeful equities and the VR-corrected
    // cubeless probs from the same game.
    std::vector<double> branch_equity(static_cast<size_t>(n_trials) * n_branches);
    std::vector<TrialResult> trial_cubeless(n_trials);
    run_cubeful_trials(pre_roll_board, templates.data(), n_branches, select_cubes_ptr, n_select_cubes,
                       branch_equity.data(), trial_cubeless.data(),
                       nullptr, nullptr, std::move(progress));

    // Aggregate results: cubeful equities + cubeless probs (all from same trials)
    double sum_nd = 0, sum_nd_sq = 0;
    double sum_dt = 0, sum_dt_sq = 0;
    double sum_db = 0, sum_db_sq = 0;
    double sum_nd_dt = 0, sum_nd_db = 0;  // cross terms: branch covariances
    std::array<double, NUM_OUTPUTS> sum_probs = {0,0,0,0,0};
    std::array<double, NUM_OUTPUTS> sum_probs_sq = {0,0,0,0,0};
    double sum_cl_eq = 0, sum_cl_eq_sq = 0;

    for (int t = 0; t < n_trials; ++t) {
        double nd = branch_equity[n_branches * t];
        double dt = n_branches > 1 ? branch_equity[n_branches * t + 1] : nd;
        if (n_branches == 3) {
            double db = branch_equity[n_branches * t + 2];
            sum_db += db; sum_db_sq += db * db;
            sum_nd_db += nd * db;
        }
        sum_nd += nd; sum_nd_sq += nd * nd;
        sum_dt += dt; sum_dt_sq += dt * dt;
        sum_nd_dt += nd * dt;

        for (int k = 0; k < NUM_OUTPUTS; ++k) {
            double v = trial_cubeless[t].probs[k];
            sum_probs[k] += v;
            sum_probs_sq[k] += v * v;
        }
        double eq = trial_cubeless[t].equity;
        sum_cl_eq += eq;
        sum_cl_eq_sq += eq * eq;
    }

    CubefulRolloutResult result;
    result.nd_equity = sum_nd / n_trials;
    double var_nd = (sum_nd_sq / n_trials) - (result.nd_equity * result.nd_equity);
    if (var_nd < 0) var_nd = 0;
    result.nd_se = std::sqrt(var_nd / n_trials);

    result.dt_equity = sum_dt / n_trials;
    double var_dt = (sum_dt_sq / n_trials) - (result.dt_equity * result.dt_equity);
    if (var_dt < 0) var_dt = 0;
    result.dt_se = std::sqrt(var_dt / n_trials);
    result.db_equity = sum_db / n_trials;
    result.db_se = std::sqrt(std::max(0., sum_db_sq/n_trials - result.db_equity*result.db_equity)/n_trials);
    result.nd_dt_cov = (sum_nd_dt / n_trials - result.nd_equity * result.dt_equity) / n_trials;
    result.nd_db_cov = (sum_nd_db / n_trials - result.nd_equity * result.db_equity) / n_trials;

    // Cubeless: mean probs and SEs from the same trial games
    for (int k = 0; k < NUM_OUTPUTS; ++k) {
        result.cubeless.mean_probs[k] = static_cast<float>(sum_probs[k] / n_trials);
        double mean_k = sum_probs[k] / n_trials;
        double var_k = (sum_probs_sq[k] / n_trials) - (mean_k * mean_k);
        if (var_k < 0) var_k = 0;
        result.cubeless.prob_std_errors[k] = static_cast<float>(std::sqrt(var_k / n_trials));
    }
    result.cubeless.equity = cubeless_equity(result.cubeless.mean_probs);
    double mean_cl = sum_cl_eq / n_trials;
    double var_cl = (sum_cl_eq_sq / n_trials) - (mean_cl * mean_cl);
    if (var_cl < 0) var_cl = 0;
    result.cubeless.std_error = std::sqrt(var_cl / n_trials);
    result.cubeless.scalar_vr_equity = mean_cl;
    result.cubeless.scalar_vr_se = result.cubeless.std_error;

    bound_rollout_probs(result.cubeless, pre_roll_board, *base_);
    return result;
}

// ======================== Recorded Rollout (record_paths) ========================

RolloutStrategy::RecordedPaths RolloutStrategy::record_paths(
    const Board& pre_roll_board,
    const CubeInfo& branch_cube,
    int basis_cube,
    RolloutProgressCallback progress) const
{
    // Preconditions. Each keeps a recorded step's meaning simple: every
    // half-move after move 0 plays at the configured strength, runs VR and
    // selects cube-aware, and games play to completion (or the move cap).
    constexpr int kMaxMoves = 200;   // full-game cap (truncation_depth == 0)
    auto fail = [](const char* why) {
        throw std::invalid_argument(std::string("record_paths: ") + why);
    };
    if (config_.truncation_depth != 0) fail("requires truncation_depth == 0");
    if (config_.ultra_late_threshold < kMaxMoves)
        fail("requires ultra_late_threshold >= 200 (no 1-ply drop-off)");
    if (config_.cubeful_late_threshold != 0 && config_.cubeful_late_threshold < kMaxMoves)
        fail("requires cubeful_late_threshold == 0 or >= 200");
    if (!config_.enable_vr) fail("requires enable_vr");
    if (!config_.cubeful_trial_moves) fail("requires cubeful_trial_moves");
    if (config_.n_trials <= 0 || config_.n_trials % 36 != 0)
        fail("requires n_trials to be a positive multiple of 36");
    if (config_.checker.is_rollout() || config_.checker_late.is_rollout() ||
        cube_eval_config_.is_rollout() || cube_late_eval_config_.is_rollout())
        fail("requires N-ply (not truncated-rollout) checker and cube evaluators");
    if (basis_cube <= 0) fail("requires basis_cube > 0");
    if (cube_is_dead(branch_cube)) fail("requires a live cube (below max_cube_value)");
    if (check_game_over(pre_roll_board) != GameResult::NOT_OVER)
        fail("the position is already over");

    const int n_trials = config_.n_trials;

    // branches[0] plays the recorded game; branches[1] is the continuation
    // that takes over the board after a pass (it starts finished, so until
    // then every branch loop skips it and the trial plays one branch).
    CubefulBranch templates[2] = {};
    templates[0].cube = branch_cube;
    templates[0].basis_cube = basis_cube;
    templates[1] = templates[0];
    templates[1].finished = true;

    // Step 0: the start board's VR fan, once (display-only roll luck).
    RecordOpening opening;
    opening.cube = branch_cube;
    opening.basis_cube = basis_cube;
    {
        std::array<float, NUM_OUTPUTS> dummy{};
        auto [pp, op] = pip_counts(pre_roll_board);
        opening.cube_x = cube_efficiency(dummy, is_race(pre_roll_board), pp, op, base_->cube_vig_model(), !branch_cube.is_money());
    }
    {
        std::array<std::vector<Board>, 21> fan;
        for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
            possible_boards_unsorted(pre_roll_board, ALL_ROLLS[i].d1, ALL_ROLLS[i].d2, fan[i]);
        }
        std::array<int, 21> picks{};
        std::array<std::array<float, NUM_OUTPUTS>, 21> best{};
        std::array<GameResult, 21> results;
        evaluate_vr_rolls(pre_roll_board, fan, &branch_cube, 1, opening.cube_x, picks, best, results);
        std::array<double, 21> val{};
        double mean_cf = 0.0;
        std::array<double, NUM_OUTPUTS> cl_mean = {0, 0, 0, 0, 0};
        for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
            val[i] = rollout_post_value(best[i], branch_cube, opening.cube_x, results[i], basis_cube);
            mean_cf += ALL_ROLLS[i].weight * val[i];
            for (int k = 0; k < NUM_OUTPUTS; ++k) cl_mean[k] += ALL_ROLLS[i].weight * best[i][k];
        }
        mean_cf /= 36.0;
        for (int k = 0; k < NUM_OUTPUTS; ++k) cl_mean[k] /= 36.0;
        for (size_t i = 0; i < ALL_ROLLS.size(); ++i) {
            opening.luck[i] = val[i] - mean_cf;
            for (int k = 0; k < NUM_OUTPUTS; ++k) opening.luck_cl[i][k] = best[i][k] - cl_mean[k];
        }
    }

    RecordedPaths out;
    out.n_trials = n_trials;
    out.seed = config_.seed;
    out.basis_cube = basis_cube;
    out.trials.resize(n_trials);
    for (auto& tr : out.trials) tr.steps.reserve(64);

    std::vector<double> branch_equity(static_cast<size_t>(n_trials) * 2);
    std::vector<TrialResult> trial_cubeless(n_trials);
    run_cubeful_trials(pre_roll_board, templates, 2, &branch_cube, 1,
                       branch_equity.data(), trial_cubeless.data(),
                       out.trials.data(), &opening, std::move(progress));
    return out;
}

RolloutStrategy::CubefulRolloutResult RolloutStrategy::cubeful_cube_decision_batched(
    const Board& pre_roll_board,
    const CubeInfo& cube,
    RolloutProgressCallback progress) const
{
    // Clear thread-local N-ply cache (same rationale as cubeful_cube_decision).
    MultiPlyStrategy::get_cache().clear();
    clear_cubeful_eval_cache();

    const int n_trials = config_.n_trials;
    const int max_moves = (config_.truncation_depth > 0)
        ? config_.truncation_depth + 10 : 200;
    const double target_se = config_.target_se;
    const int max_batches = config_.max_batches > 0 ? config_.max_batches : 1;

    // Branch templates (identical to cubeful_cube_decision).
    std::array<CubefulBranch, 3> templates{};
    const int n_branches = cube_decision_branches(cube, templates);

    struct CubefulTrialResult {
        double nd_equity;
        double dt_equity;
        double db_equity;
        TrialResult cubeless;
    };
    std::vector<CubefulTrialResult> trial_results(n_trials);

    const int n_threads = rollout_thread_count(n_trials);
    const int chunk_size = trial_chunk_size(config_.truncation_depth, n_trials, n_threads);
    const bool uses_move1_cache =
        (config_.truncation_depth == 0) || (config_.truncation_depth > 1);

    std::array<CubeInfo, 3> select_cubes_for_cache{templates[0].cube, templates[1].cube, templates[2].cube};
    const CubeInfo* select_cubes_ptr = nullptr;
    int n_select_cubes = 0;
    if (config_.cubeful_trial_moves) {
        select_cubes_ptr = select_cubes_for_cache.data();
        n_select_cubes = n_branches;
    }

    // Move0/Move1 caches are prefilled ONCE and reused across every batch: they
    // are determined by the board + strategy, independent of the trial dice/seed.
    Move0Cache move0_cache;
    Move1Cache move1_cache(config_);

    if (n_threads > 1 && !shared_pos_cache_) {
        shared_pos_cache_ = std::make_unique<SharedPosCache>();
    }
    if (shared_pos_cache_ &&
        shared_pos_cache_->inserts.load(std::memory_order_relaxed) >=
            (SharedPosCache::CAPACITY * 3) / 4) {
        shared_pos_cache_->clear();
    }
    SharedPosCache* shared_cache = shared_pos_cache_.get();

    // ---- Prefill move0 + move1 once (cube-stamped, byte-identical to the
    //      per-trial recomputation, exactly as cubeful_cube_decision does). ----
    if (n_threads == 1) {
        prefill_move0_cache(pre_roll_board, move0_cache, 1, nullptr,
                            select_cubes_ptr, n_select_cubes);
        if (uses_move1_cache) {
            for (int i = 0; i < Move0Cache::N_ROLLS; ++i) {
                populate_move1_cache_entry(move0_cache, i, move1_cache.entries[i],
                                           select_cubes_ptr, n_select_cubes, !cube.is_money());
                move1_cache.state[i].store(2, std::memory_order_release);
            }
        }
    } else {
        const Strategy* m0_strat = checker_strat_.get();
        std::atomic<int> next_roll{0};
        multipy_parallel_run(n_threads, [&]() {
            MultiPlyStrategy::get_cache().clear();
            clear_cubeful_eval_cache();
            MultiPlyStrategy::set_shared_cache(shared_cache);

            float cube_x_stamp = 0.0f;
            if (select_cubes_ptr) {
                std::array<float, NUM_OUTPUTS> dummy{};
                auto [pp, op] = pip_counts(pre_roll_board);
                cube_x_stamp = cube_efficiency(dummy, is_race(pre_roll_board), pp, op, base_->cube_vig_model(), !cube.is_money());
            }

            int r;
            while ((r = next_roll.fetch_add(1, std::memory_order_relaxed)) < 21) {
                TrialMoveScratch<std::vector<Board>> scratch;
                auto& candidates = scratch.get();
                candidates.clear();
                const auto& roll = ALL_ROLLS[r];
                possible_boards_unsorted(pre_roll_board, roll.d1, roll.d2, candidates);
                Board chosen;
                if (candidates.empty()) {
                    chosen = pre_roll_board;
                } else if (candidates.size() == 1) {
                    chosen = candidates[0];
                } else if (select_cubes_ptr) {
                    int pick = shared_board_move(*m0_strat, candidates, pre_roll_board, select_cubes_ptr,
                                                 n_select_cubes, cube_x_stamp);
                    chosen = candidates[pick];
                } else if (m0_strat == base_.get()) {
                    chosen = candidates[base_->best_move_index(candidates, pre_roll_board)];
                } else {
                    chosen = candidates[cubeless_best_move_index(
                        *m0_strat, candidates, pre_roll_board)];
                }
                move0_cache.chosen[r] = chosen;
                move0_cache.state[r].store(2, std::memory_order_release);

                if (uses_move1_cache) {
                    populate_move1_cache_entry(move0_cache, r, move1_cache.entries[r],
                                               select_cubes_ptr, n_select_cubes, !cube.is_money());
                    move1_cache.state[r].store(2, std::memory_order_release);
                }
            }
            MultiPlyStrategy::set_shared_cache(nullptr);
        });
    }

    // ---- Batch loop: accumulate per-trial stats until the ND-equity SE drops
    //      below target_se (or max_batches is reached). Each batch uses a fresh
    //      seed so the trial paths are independent; the caches above are reused. ----
    double sum_nd = 0, sum_nd_sq = 0;
    double sum_dt = 0, sum_dt_sq = 0;
    double sum_db = 0, sum_db_sq = 0;
    double sum_nd_dt = 0, sum_nd_db = 0;  // cross terms: branch covariances
    std::array<double, NUM_OUTPUTS> sum_probs = {0, 0, 0, 0, 0};
    std::array<double, NUM_OUTPUTS> sum_probs_sq = {0, 0, 0, 0, 0};
    double sum_cl_eq = 0, sum_cl_eq_sq = 0;
    long long total_n = 0;
    int batches_done = 0;
    bool converged = false;

    std::vector<std::vector<std::pair<int, int>>> batch_dice;

    for (int b = 0; b < max_batches; ++b) {
        // Batch 0 uses config_.seed exactly, so a single batch reproduces
        // cubeful_cube_decision; later batches are spread far apart in seed
        // space (golden-ratio step) so trial streams don't overlap.
        const uint32_t batch_seed =
            config_.seed + static_cast<uint32_t>(b) * 0x9E3779B9u;
        generate_stratified_dice(n_trials, max_moves, batch_seed, batch_dice);

        const int report_interval = progress
            ? trial_report_interval(config_.truncation_depth, n_trials, n_threads) : 0;

        if (n_threads == 1) {
            for (int t = 0; t < n_trials; ++t) {
                auto branches = templates;
                trial_results[t].cubeless = run_trial_unified(
                    pre_roll_board, false, branches.data(), n_branches,
                    batch_dice[t].data(), max_moves, &move0_cache, &move1_cache);
                trial_results[t].nd_equity = branches[0].final_equity;
                trial_results[t].dt_equity = n_branches > 1 ? branches[1].final_equity : branches[0].final_equity;
                trial_results[t].db_equity = branches[2].final_equity;
                if (report_interval && ((t + 1) % report_interval == 0 || t + 1 == n_trials)) {
                    progress(t + 1, n_trials);
                }
            }
        } else {
            std::atomic<int> next_trial{0};
            std::atomic<int> completed_trials{0};
            multipy_parallel_run(n_threads, [&]() {
                MultiPlyStrategy::get_cache().clear();
                clear_cubeful_eval_cache();
                MultiPlyStrategy::set_shared_cache(shared_cache);
                int start;
                while ((start = next_trial.fetch_add(chunk_size, std::memory_order_relaxed))
                       < n_trials) {
                    if (config_.cancel_flag &&
                        config_.cancel_flag->load(std::memory_order_relaxed)) {
                        break;
                    }
                    int end = std::min(start + chunk_size, n_trials);
                    for (int t = start; t < end; ++t) {
                        auto branches = templates;
                        trial_results[t].cubeless = run_trial_unified(
                            pre_roll_board, false, branches.data(), n_branches,
                            batch_dice[t].data(), max_moves, &move0_cache, &move1_cache);
                        trial_results[t].nd_equity = branches[0].final_equity;
                        trial_results[t].dt_equity = n_branches > 1 ? branches[1].final_equity : branches[0].final_equity;
                        trial_results[t].db_equity = branches[2].final_equity;
                    }
                    if (report_interval) {
                        int done = completed_trials.fetch_add(end - start, std::memory_order_relaxed) + (end - start);
                        if (done % report_interval < chunk_size || done >= n_trials) {
                            progress(std::min(done, n_trials), n_trials);
                        }
                    }
                }
                MultiPlyStrategy::set_shared_cache(nullptr);
            });
            if (is_cancelled()) {
                throw RolloutCancelled();
            }
        }

        for (int t = 0; t < n_trials; ++t) {
            double nd = trial_results[t].nd_equity;
            double dt = trial_results[t].dt_equity;
            sum_nd += nd; sum_nd_sq += nd * nd;
            sum_dt += dt; sum_dt_sq += dt * dt;
            double db = trial_results[t].db_equity;
            sum_db += db; sum_db_sq += db * db;
            sum_nd_dt += nd * dt;
            sum_nd_db += nd * db;
            for (int k = 0; k < NUM_OUTPUTS; ++k) {
                double v = trial_results[t].cubeless.probs[k];
                sum_probs[k] += v;
                sum_probs_sq[k] += v * v;
            }
            double eq = trial_results[t].cubeless.equity;
            sum_cl_eq += eq;
            sum_cl_eq_sq += eq * eq;
        }
        total_n += n_trials;
        batches_done = b + 1;

        // Gating quantity: ND-equity standard error over all trials so far.
        double nd_mean = sum_nd / total_n;
        double var_nd = (sum_nd_sq / total_n) - (nd_mean * nd_mean);
        if (var_nd < 0) var_nd = 0;
        double nd_se = std::sqrt(var_nd / total_n);
        if (target_se <= 0.0 || nd_se <= target_se) {
            converged = (target_se <= 0.0) || (nd_se <= target_se);
            break;
        }
    }

    // ---- Finalize from accumulated sums / total_n (same formulas as the
    //      single-batch path, with total_n in place of n_trials). ----
    CubefulRolloutResult result;
    result.nd_equity = sum_nd / total_n;
    double var_nd = (sum_nd_sq / total_n) - (result.nd_equity * result.nd_equity);
    if (var_nd < 0) var_nd = 0;
    result.nd_se = std::sqrt(var_nd / total_n);

    result.dt_equity = sum_dt / total_n;
    double var_dt = (sum_dt_sq / total_n) - (result.dt_equity * result.dt_equity);
    if (var_dt < 0) var_dt = 0;
    result.dt_se = std::sqrt(var_dt / total_n);
    result.db_equity = sum_db / total_n;
    result.db_se = std::sqrt(std::max(0., sum_db_sq/total_n - result.db_equity*result.db_equity)/total_n);
    result.nd_dt_cov = (sum_nd_dt / total_n - result.nd_equity * result.dt_equity) / total_n;
    result.nd_db_cov = (sum_nd_db / total_n - result.nd_equity * result.db_equity) / total_n;

    for (int k = 0; k < NUM_OUTPUTS; ++k) {
        double mean_k = sum_probs[k] / total_n;
        result.cubeless.mean_probs[k] = static_cast<float>(mean_k);
        double var_k = (sum_probs_sq[k] / total_n) - (mean_k * mean_k);
        if (var_k < 0) var_k = 0;
        result.cubeless.prob_std_errors[k] = static_cast<float>(std::sqrt(var_k / total_n));
    }
    result.cubeless.equity = cubeless_equity(result.cubeless.mean_probs);
    double mean_cl = sum_cl_eq / total_n;
    double var_cl = (sum_cl_eq_sq / total_n) - (mean_cl * mean_cl);
    if (var_cl < 0) var_cl = 0;
    result.cubeless.std_error = std::sqrt(var_cl / total_n);
    result.cubeless.scalar_vr_equity = mean_cl;
    result.cubeless.scalar_vr_se = result.cubeless.std_error;

    result.n_batches = batches_done;
    result.total_trials = total_n;
    result.se_converged = converged;
    bound_rollout_probs(result.cubeless, pre_roll_board, *base_);
    return result;
}

// ======================== Cubeful Position Rollout (post-move) =============
//
// Returns the rollout-level cubeful equity of a post-move position, including
// the opponent's optimal cube action at the start of their turn. Used by the
// checker-play analyzer to score candidate moves consistently with the
// cube-action analyzer at the same eval level (checker_play_cubeful(M) ==
// -cube_action_optimal_equity(opp_perspective_after_M)).
//
// Implemented as a thin wrapper that flips perspective and delegates to
// cubeful_cube_decision, then collapses ND/DT/DP into opp's optimal action
// (the same logic the cube_decision pybind binding uses). All rollout work
// happens in cubeful_cube_decision; this function only does perspective
// inversion and the cube-action collapse.

namespace {
// Scale a standard error in MWC space to equity space by the local slope of
// mwc2eq around mean_mwc. mwc2eq is piecewise linear, so a small numerical
// derivative is exact within the active segment.
inline float mwc_se_to_eq_se(float mwc_se, float mean_mwc,
                             int away1, int away2, int cube_value,
                             bool is_crawford) {
    float eps = std::max(1e-3f, mwc_se);
    float eq_plus = mwc2eq(mean_mwc + eps, away1, away2, cube_value, is_crawford);
    float eq_minus = mwc2eq(mean_mwc - eps, away1, away2, cube_value, is_crawford);
    float slope = (eq_plus - eq_minus) / (2.0f * eps);
    return std::abs(slope) * mwc_se;
}
} // namespace

RolloutStrategy::CubefulPositionResult RolloutStrategy::cubeful_rollout_position(
    const Board& post_move_board,
    const CubeInfo& cube,
    RolloutProgressCallback progress) const
{
    // Cubeful equity of a post-move position must include the opponent's
    // optimal cube action at the start of their turn — otherwise moves that
    // leave a drop position are scored as if the opponent will not double.
    // This is the rollout analog of cubeful_equity_nply on the flipped opp
    // position used by the multi-ply checker-play path.
    //
    // Implementation: delegate to cubeful_cube_decision on the opp-perspective
    // board, then collapse ND/DT/DP into opp's optimal cube action using the
    // same min-of-double-vs-no-double rule the cube_decision binding applies.
    // SP's cubeful equity is -opp_optimal (perspective flip); cubeless probs
    // come from the same trials, inverted to SP's perspective.

    // Terminal short-circuit: if the post-move board is already decided (the
    // just-moved player has borne off all 15 checkers), the game is over and the
    // cube is irrelevant. Mirror the N-ply engine (cube_eval.cpp ~486), which
    // checks check_game_over at the top of the recursion. Without this guard the
    // code below flips to the opponent and "plays out" the already-decided game,
    // so a WON post-move board is scored as -1.0 (the loser bears its checkers off
    // and "wins" the game back) — a 2.0-equity blunder concentrated in race/bearoff
    // endings. post_move_board is in SP's perspective and terminal_probs /
    // cubeless_equity are SP-relative, so NO inversion is needed here.
    {
        GameResult gr_term = check_game_over(post_move_board);
        if (gr_term != GameResult::NOT_OVER) {
            auto t_probs = terminal_probs(gr_term);
            CubefulPositionResult tr;
            if (cube.is_money()) {
                tr.cubeful_equity = cube.jacoby_active() && !cube_is_dead(cube)
                    ? (2.0 * static_cast<double>(t_probs[0]) - 1.0)
                    : static_cast<double>(cubeless_equity(t_probs));
            } else {
                float mwc = cubeless_value(t_probs, cube);
                tr.cubeful_equity = static_cast<double>(
                    mwc2eq(mwc, cube.match.away1, cube.match.away2,
                           cube.cube_value, cube.match.is_crawford));
            }
            tr.cubeful_se = 0.0;
            tr.cubeless.mean_probs = t_probs;
            tr.cubeless.equity = static_cast<double>(cubeless_equity(t_probs));
            tr.cubeless.std_error = 0.0;
            tr.cubeless.scalar_vr_equity = tr.cubeless.equity;
            tr.cubeless.scalar_vr_se = 0.0;
            return tr;
        }
    }

    // Flip board and cube to opp's perspective. Cube ownership flips because
    // "owner" is relative to the player on roll; in match play the away-score
    // pair also swaps.
    Board opp_board = flip(post_move_board);
    CubeInfo opp_cube = cube;
    opp_cube.owner = flip_owner(opp_cube.owner);
    if (!opp_cube.is_money()) {
        std::swap(opp_cube.match.away1, opp_cube.match.away2);
    }

    // Run the two-branch (ND/DT) cube decision rollout from opp's perspective.
    CubefulRolloutResult cfr = cubeful_cube_decision(opp_board, opp_cube, progress);

    // Compute opp's optimal cube action equity. Mirrors the logic in the
    // pybind cube_decision binding so callers see identical optimal_equity
    // values from cubeful_evaluate_board and cube_decision on the same board.
    //
    // When opp can't legally double (cube is owned by SP or already at
    // max_cube_value, or match-play rules forbid it), only the ND branch is
    // a valid action — opp must just play. The cubeful_cube_decision call
    // above still ran a DT trial, but that DT result represents an illegal
    // cube turn and must NOT be considered. Without this guard, post-move
    // positions where the original SP owns the cube spuriously collapse to
    // -DP = -1.0 because the rollout's noisy dt_equity > 1 makes the DP
    // branch "optimal" even though opp can't actually offer the cube.
    const bool opp_can_double = can_double(opp_cube);
    float optimal_equity;
    double opt_se;
    bool should_double, should_take;
    if (opp_cube.is_money()) {
        float equity_nd = static_cast<float>(cfr.nd_equity);
        float equity_dp = 1.0f;
        float equity_dt = static_cast<float>(cfr.effective_dt(opp_cube));
        if (opp_can_double) {
            float best_double = std::min(equity_dt, equity_dp);
            should_double = (best_double > equity_nd);
            should_take = (equity_dt <= equity_dp);
            optimal_equity = should_double ? best_double : equity_nd;
        } else {
            should_double = false;
            should_take = true;   // not applicable; pick a neutral default
            optimal_equity = equity_nd;
        }

        // SE of the chosen optimal action. DP equity is exactly +1.0 in money
        // (no rollout variance), so D/P contributes zero SE.
        if (should_double && !should_take) {
            opt_se = 0.0;
        } else if (should_double) {
            opt_se = cfr.effective_dt_se(opp_cube);
        } else {
            opt_se = cfr.nd_se;
        }
    } else {
        // Match play: work in MWC, convert to equity at the end.
        int a1 = opp_cube.match.away1, a2 = opp_cube.match.away2;
        int cv = opp_cube.cube_value;
        bool craw = opp_cube.match.is_crawford;
        float nd_m = static_cast<float>(cfr.nd_equity);
        float dt_m = static_cast<float>(cfr.dt_equity);
        float dp_m = dp_mwc(a1, a2, cv, craw);

        float optimal_mwc;
        if (opp_can_double) {
            bool auto_double = (!craw && a1 > 1 && a2 == 1);
            float best_mwc = std::min(dt_m, dp_m);
            should_double = auto_double || (best_mwc > nd_m);
            should_take = (dt_m <= dp_m);
            optimal_mwc = should_double ? best_mwc : nd_m;
        } else {
            should_double = false;
            should_take = true;
            optimal_mwc = nd_m;
        }
        optimal_equity = mwc2eq(optimal_mwc, a1, a2, cv, craw);

        float opt_mwc_se;
        if (should_double && !should_take) {
            opt_mwc_se = 0.0f;
        } else if (should_double) {
            opt_mwc_se = static_cast<float>(cfr.dt_se);
        } else {
            opt_mwc_se = static_cast<float>(cfr.nd_se);
        }
        opt_se = mwc_se_to_eq_se(opt_mwc_se, optimal_mwc, a1, a2, cv, craw);
    }

    // Assemble result: SP's cubeful is -opp_optimal; cubeless probs invert.
    CubefulPositionResult result;
    result.cubeful_equity = -static_cast<double>(optimal_equity);
    result.cubeful_se = opt_se;

    // invert_probs swaps gammon/backgammon indices 1<->3, 2<->4 and reflects
    // P(win); the per-prob SEs use the same swap (var(1-X)=var(X) so index 0
    // SE is unchanged).
    result.cubeless.mean_probs = invert_probs(cfr.cubeless.mean_probs);
    result.cubeless.prob_std_errors[0] = cfr.cubeless.prob_std_errors[0];
    result.cubeless.prob_std_errors[1] = cfr.cubeless.prob_std_errors[3];
    result.cubeless.prob_std_errors[2] = cfr.cubeless.prob_std_errors[4];
    result.cubeless.prob_std_errors[3] = cfr.cubeless.prob_std_errors[1];
    result.cubeless.prob_std_errors[4] = cfr.cubeless.prob_std_errors[2];
    result.cubeless.equity = -cfr.cubeless.equity;
    result.cubeless.std_error = cfr.cubeless.std_error;
    result.cubeless.scalar_vr_equity = -cfr.cubeless.scalar_vr_equity;
    result.cubeless.scalar_vr_se = cfr.cubeless.scalar_vr_se;

    // Inverting a float win probability can round its complement. Keep the
    // nested outcomes valid in the published mover's perspective as well.
    bound_rollout_probs(result.cubeless, post_move_board, *base_);
    return result;
}

// ======================== Public Interface ========================

double RolloutStrategy::evaluate(const Board& board, bool pre_move_is_race) const {
    auto r = rollout_position(board);
    return r.equity;
}

std::array<float, NUM_OUTPUTS> RolloutStrategy::evaluate_probs(
    const Board& board, bool pre_move_is_race) const
{
    auto r = rollout_position(board);
    return r.mean_probs;
}

std::array<float, NUM_OUTPUTS> RolloutStrategy::evaluate_probs(
    const Board& board, const Board& pre_move_board) const
{
    auto r = rollout_position(board);
    return r.mean_probs;
}

RolloutResult RolloutStrategy::rollout_position(
    const Board& board,
    RolloutProgressCallback progress) const
{
    // Terminal short-circuit (cubeless analog of the guard in
    // cubeful_rollout_position): an already-decided board has exact terminal
    // probs. Without this the trial loop plays out an already-lost game from the
    // wrong perspective. Probs are SP-relative; no inversion needed.
    GameResult gr_term = check_game_over(board);
    if (gr_term != GameResult::NOT_OVER) {
        RolloutResult tr;
        tr.mean_probs = terminal_probs(gr_term);
        tr.equity = static_cast<double>(cubeless_equity(tr.mean_probs));
        tr.scalar_vr_equity = tr.equity;
        return tr;
    }
    rollout_profile::reset();
    auto result = run_trials_parallel(board, std::move(progress));
    bound_rollout_probs(result, board, *base_);
    rollout_profile::print();
    return result;
}

int RolloutStrategy::best_move_index(const std::vector<Board>& candidates,
                                      bool pre_move_is_race) const
{
    // Delegate to the Board overload using the first candidate as proxy
    if (candidates.empty()) return 0;
    // No real pre-move board available — use base for filtering
    return base_->best_move_index(candidates, pre_move_is_race);
}

int RolloutStrategy::best_move_index(const std::vector<Board>& candidates,
                                      const Board& pre_move_board) const
{
    const int n = static_cast<int>(candidates.size());
    if (n <= 1) return 0;

    // Clear thread-local N-ply caches between positions.
    // Accumulated cache state from other strategies sharing the same thread
    // pool can cause memory corruption. Always clear — the cost is negligible
    // relative to rollout computation.
    clear_internal_caches();

    // Step 1: Score all candidates at 1-ply for filtering
    std::vector<double> equities(n);
    double best_1ply = -1e30;

    base_->batch_evaluate_candidates_equity(
        candidates, pre_move_board, equities.data());
    for (int i = 0; i < n; ++i) {
        if (equities[i] > best_1ply) best_1ply = equities[i];
    }

    // Step 2: Filter candidates
    std::vector<int> sorted_indices(n);
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(sorted_indices.begin(), sorted_indices.end(),
              [&](int a, int b) { return equities[a] > equities[b]; });

    std::vector<int> survivors;
    survivors.reserve(std::min(n, config_.filter.max_moves));
    for (int idx : sorted_indices) {
        if (static_cast<int>(survivors.size()) >= config_.filter.max_moves) break;
        if (best_1ply - equities[idx] > config_.filter.threshold) break;
        survivors.push_back(idx);
    }

    if (survivors.size() == 1) return survivors[0];

    // Step 3: Rollout each surviving candidate
    double best_rollout = -1e30;
    int best_idx = survivors[0];

    for (int idx : survivors) {
        auto r = rollout_position(candidates[idx]);
        if (r.equity > best_rollout) {
            best_rollout = r.equity;
            best_idx = idx;
        }
    }

    return best_idx;
}

// ========================== Cube-aware best_move_index ==========================
//
// Screen with 1-ply post-move cubeful equity for each cube state. Each
// surviving endpoint then gets a cubeful rollout per cube
// state via cubeful_rollout_position (which already incorporates the
// opponent's optimal cube action). For each cube state, pick the survivor
// with the highest cubeful equity.

int RolloutStrategy::best_move_index_cubeful(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo& ci,
    float cube_x) const
{
    int out = 0;
    best_move_index_cubeful_multi(candidates, pre_move_board, &ci, 1, cube_x, &out);
    return out;
}

void RolloutStrategy::best_move_index_cubeful_multi(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo* cubes,
    int n_cubes,
    float cube_x,
    int* out_indices) const
{
    const int n = static_cast<int>(candidates.size());
    if (n == 0) return;
    if (n_cubes <= 0) return;
    if (n == 1) {
        for (int c = 0; c < n_cubes; ++c) out_indices[c] = 0;
        return;
    }

    clear_internal_caches();

    // Step 1: 1-ply CUBEFUL filter per cube, unioned across cubes — mirrors
    // the fix in MultiPlyStrategy::best_move_index_cubeful_multi. A pure
    // cubeless filter would drop a candidate whose cubeful equity is best
    // for a particular cube state but whose cubeless equity sits more than
    // `threshold` below the cubeless-best (e.g. a match-defensive move at
    // 1-away with cube=2). Per-cube cubeful filtering guarantees each cube's
    // cubeful-1-ply favorite reaches the per-survivor rollout step.

    std::vector<std::array<float, NUM_OUTPUTS>> probs_per(n);
    for (int i = 0; i < n; ++i) {
        GameResult r = check_game_over(candidates[i]);
        if (r != GameResult::NOT_OVER) {
            probs_per[i] = terminal_probs(r);
        } else {
            probs_per[i] = base_->evaluate_probs(candidates[i], pre_move_board);
        }
        clamp_probs_to_board(probs_per[i], candidates[i]);
    }

    std::vector<bool> in_set(n, false);
    std::vector<int> survivors;
    survivors.reserve(std::min(n, config_.filter.max_moves * n_cubes));
    {
        std::vector<std::pair<float, int>> cube_eqs;
        cube_eqs.reserve(n);
        for (int c = 0; c < n_cubes; ++c) {
            cube_eqs.clear();
            for (int i = 0; i < n; ++i) {
                float cf = evaluate_checker_vig_1ply(candidates[i], probs_per[i], cubes[c],
                                                      base_bearoff_ ? *base_bearoff_ : *base_, cube_x);
                cube_eqs.emplace_back(cf, i);
            }
            std::sort(cube_eqs.begin(), cube_eqs.end(),
                      [](const std::pair<float, int>& a,
                         const std::pair<float, int>& b) {
                          return a.first > b.first;
                      });
            float best_cf = cube_eqs[0].first;
            int keep = 0;
            for (const auto& p : cube_eqs) {
                if (keep >= config_.filter.max_moves) break;
                if (best_cf - p.first > config_.filter.threshold) break;
                if (!in_set[p.second]) {
                    in_set[p.second] = true;
                    survivors.push_back(p.second);
                }
                ++keep;
            }
        }
    }

    if (survivors.size() == 1) {
        for (int c = 0; c < n_cubes; ++c) out_indices[c] = survivors[0];
        return;
    }

    // Step 2: per surviving candidate, run cubeful_rollout_position once per
    // cube state. (No sharing across cubes — each call has its own dice and
    // trial state. The cubes generally share structure, so the cube_inner_*
    // path handles them efficiently.)
    const int n_surv = static_cast<int>(survivors.size());
    std::vector<std::vector<double>> cf_equities(n_surv, std::vector<double>(n_cubes));
    for (int i = 0; i < n_surv; ++i) {
        for (int c = 0; c < n_cubes; ++c) {
            auto r = cubeful_rollout_position(candidates[survivors[i]], cubes[c]);
            cf_equities[i][c] = r.cubeful_equity;
        }
    }

    for (int c = 0; c < n_cubes; ++c) {
        double best_cf = -1e30;
        int best_surv_i = 0;
        for (int i = 0; i < n_surv; ++i) {
            if (cf_equities[i][c] > best_cf) {
                best_cf = cf_equities[i][c];
                best_surv_i = i;
            }
        }
        out_indices[c] = survivors[best_surv_i];
    }
}

} // namespace bgbot
