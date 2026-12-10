// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// N-ply cubeful evaluation engine: the evaluate-all-and-decide recursion
// behind cube_decision_nply(_multi), cubeful_equity_nply(_multi),
// cubeful_probs_nply and cubeful_probs_and_equity_nply (declared in cube.h;
// the single-cube wrappers live in cube.cpp and compose the multi entries
// defined here).
//
// Key mechanics (see MULTI-PLY.md for the full specification):
//   * Interior move-picks evaluate all candidates of a roll through a batched
//     delta-evaluation kernel (one pre-roll base per worker and network in
//     both standalone and rollout-internal trees), then
//     pick by 1-ply cubeful equity against the primary cube state.
//   * At plies==2 internal nodes the leaf value of the picked move reuses the
//     pick batch's NN output (leaf = invert(NN(chosen))) � no leaf NN evals.
//   * The cubeless probs of the tree are accumulated through the same
//     traversal and can be returned via probs_out � one walk serves both
//     cubeful equities and cubeless probabilities.
//   * Memoization is a per-thread cache keyed by (board, plies, cci, fTop,
//     cube-state fingerprint); entries stay valid across calls and threads
//     never invalidate each other. clear_cubeful_eval_cache() resets it.
//   * The 21 rolls at the top tree levels run in parallel when the caller
//     passes n_threads > 1 (standalone analytics); rollout-internal calls run
//     serial because trial dispatch already saturates the cores.

#include "bgbot/cube.h"
#include "bgbot/cube_vig_ridge.h"
#include "bgbot/neural_net.h"
#include "bgbot/hybrid_nnue.h"
#include "bgbot/bearoff.h"
#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/encoding.h"
#include "bgbot/match_equity.h"
#include "bgbot/pubeval.h"
#include "bgbot/multipy.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace bgbot {

namespace {

constexpr int EVAL_MAX_CCI = 64;   // matches MAX_CCI in cube.cpp

// Common searches fit on the stack. A wide batch or a deep tree with an
// explicit four-cube branch can expand beyond the ordinary ND/DT pairs.
template<class T, int N>
class CubeScratch {
    T local_[N];
    std::unique_ptr<T[]> wide_;
public:
    T* storage(int count) {
        if (count <= N) return local_;
        wide_ = std::make_unique<T[]>(count);
        return wide_.get();
    }
};

// ======================== Cube-state helpers ========================

float resolve_cube_x_local(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube, const Board& board, bool race, CubeVigModel mode)
{
    if (cube.cube_x_override >= 0.0f) return cube.cube_x_override;
    auto [pp, op] = pip_counts(board);
    return cube_efficiency(probs, race, pp, op, mode, !cube.is_money());
}

int make_cube_pos_local(
    const CubeInfo input[], int cci, bool fTop,
    CubeInfo output[], bool fInvert)
{
    int count = 2 * cci;
    for (int ici = 0, i = 0; ici < cci; ici++) {
        if (input[ici].cube_value > 0) {
            output[i] = fInvert ? flip_cube_perspective(input[ici]) : input[ici];
        } else {
            output[i].cube_value = -1;
        }
        i++;

        if (!fTop && input[ici].cube_value > 0 && can_double(input[ici])) {
            CubeInfo dt = input[ici];
            dt.cube_value = 2 * input[ici].cube_value;
            dt.owner = CubeOwner::OPPONENT;
            output[i] = fInvert ? flip_cube_perspective(dt) : dt;
            if (dt.max_cube_value > 0 && can_beaver(input[ici])) {
                dt.cube_value *= 2;
                output[count++] = fInvert ? flip_cube_perspective(dt) : dt;
            }
        } else {
            output[i].cube_value = -1;
        }
        i++;
    }
    return count;
}

enum class CubeReply { PlayOn, Take, Pass };

struct CubeChoice {
    CubeReply reply;
    float equity;
    float take_scale;
    int branch;
};

CubeChoice choose_cube_reply(int nd_index, int beaver_index, const float* values, const CubeInfo* cubes)
{
    const float nd = values[nd_index];
    int branch = nd_index + 1;
    if (cubes[branch].cube_value <= 0) return {CubeReply::PlayOn, nd, 1.0f, nd_index};
    const CubeInfo& cube = cubes[nd_index];
    float dt = values[branch];
    float scale = 1.0f;
    float dp;
    if (cube.is_money()) {
        scale = cube.max_cube_value == 0 && can_beaver(cube) && dt < 0.0f ? 4.0f : 2.0f;
        dt *= scale;
        if (beaver_index >= 0 && 4.0f * values[beaver_index] < dt) {
            branch = beaver_index;
            scale = 4.0f;
            dt = scale * values[branch];
        }
        dp = 1.0f;
    } else {
        dp = dp_mwc(cube.match.away1, cube.match.away2, cube.cube_value,
                    cube.match.is_crawford);
    }
    if (dt >= nd && dp >= nd) {
        if (dt > dp) return {CubeReply::Pass, dp, scale, branch};
        return {CubeReply::Take, dt, scale, branch};
    }
    return {CubeReply::PlayOn, nd, 1.0f, nd_index};
}

bool expanded_beaver(const CubeInfo* pair) {
    return pair[1].cube_value > 0 && pair[0].max_cube_value > 0 && can_beaver(pair[0]);
}

void get_ecf3_local(
    float arCubeful[], int cci,
    const float arCf[], const CubeInfo aci[])
{
    int next_beaver = 2 * cci;
    for (int i = 0; i < cci; ++i) {
        const int nd = 2 * i;
        const int beaver = expanded_beaver(&aci[nd]) ? next_beaver++ : -1;
        arCubeful[i] = choose_cube_reply(nd, beaver, arCf, aci).equity;
    }
}

// ======================== Per-thread cache ========================
//
// The key incorporates the ordered cube states and evaluator context. Each
// thread owns its lookup table and advances its own generation on clear.

uint64_t fp_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 12) + (h >> 4);
    return h;
}

uint64_t cube_fp_one(uint64_t h, const CubeInfo& c) {
    h = fp_mix(h, static_cast<uint32_t>(c.cube_value));
    h = fp_mix(h, static_cast<int>(c.owner) + 3);
    h = fp_mix(h, static_cast<uint32_t>(c.match.away1) * 131u
                  + static_cast<uint32_t>(c.match.away2));
    h = fp_mix(h, c.match.is_crawford ? 7 : 11);
    h = fp_mix(h, c.jacoby ? 13 : 17);
    h = fp_mix(h, c.beaver ? 19 : 23);
    h = fp_mix(h, static_cast<uint32_t>(c.max_cube_value) + 29);
    uint32_t cube_x_bits;
    static_assert(sizeof(cube_x_bits) == sizeof(c.cube_x_override));
    std::memcpy(&cube_x_bits, &c.cube_x_override, sizeof(cube_x_bits));
    h = fp_mix(h, cube_x_bits);
    return h;
}

uint64_t hash_board64(const Board& b) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 26; ++i) {
        h ^= static_cast<uint32_t>(b[i] + 32);
        h *= 0x100000001b3ULL;
    }
    return h;
}

struct CubefulEvalCacheEntry {
    uint64_t key = 0;
    uint64_t cube_fp = 0;
    Board board{};
    int16_t plies = 0;
    int16_t cci = 0;
    uint8_t ftop = 0;
    uint32_t generation = 0;
    float vals[16];
    float probs[NUM_OUTPUTS];
};

struct CubefulEvalCache {
    static constexpr size_t SIZE = 1 << 15;   // 32768 entries (~7 MB)
    static constexpr size_t MASK = SIZE - 1;
    static constexpr int MAX_PROBE = 4;
    std::vector<CubefulEvalCacheEntry> entries;
    uint32_t generation = 1;

    CubefulEvalCache() : entries(SIZE) {}

    void clear() {
        if (++generation == 0) {
            for (auto& e : entries) e.generation = 0;
            generation = 1;
        }
    }

    bool get(uint64_t key, uint64_t fp, const Board& b, int plies, int cci,
             bool ftop, float* vals, std::array<float, NUM_OUTPUTS>* probs) const
    {
        size_t idx = static_cast<size_t>(key) & MASK;
        for (int p = 0; p < MAX_PROBE; ++p, idx = (idx + 1) & MASK) {
            const auto& e = entries[idx];
            // Inserts stop at the first vacant slot. No occupied slots are removed
            // within a generation, so a vacant slot terminates the probe.
            if (e.generation != generation) return false;
            if (e.key != key) continue;
            if (e.cube_fp != fp || e.plies != plies || e.cci != cci ||
                e.ftop != (ftop ? 1 : 0) || !(e.board == b)) continue;
            for (int i = 0; i < cci; ++i) vals[i] = e.vals[i];
            if (probs) {
                for (int k = 0; k < NUM_OUTPUTS; ++k) (*probs)[k] = e.probs[k];
            }
            return true;
        }
        return false;
    }

    void put(uint64_t key, uint64_t fp, const Board& b, int plies, int cci,
             bool ftop, const float* vals,
             const std::array<float, NUM_OUTPUTS>& probs)
    {
        size_t idx = static_cast<size_t>(key) & MASK;
        size_t target = idx;
        for (int p = 0; p < MAX_PROBE; ++p, idx = (idx + 1) & MASK) {
            const auto& e = entries[idx];
            if (e.generation != generation || e.key == key) { target = idx; break; }
        }
        auto& e = entries[target];
        e.generation = generation;
        e.key = key;
        e.cube_fp = fp;
        e.board = b;
        e.plies = static_cast<int16_t>(plies);
        e.cci = static_cast<int16_t>(cci);
        e.ftop = ftop ? 1 : 0;
        for (int i = 0; i < cci; ++i) e.vals[i] = vals[i];
        for (int k = 0; k < NUM_OUTPUTS; ++k) e.probs[k] = probs[k];
    }
};

thread_local CubefulEvalCache g_cubeful_eval_cache;

std::atomic<int> g_nply_bifurcation_policy{static_cast<int>(NplyBifurcationPolicy::SharedND)};
std::atomic<float> g_nply_bifurcation_margin{0.003f};
std::atomic<uint64_t> g_nply_bifurcation_epoch{0};

uint64_t make_cache_key(const Board& b, uint64_t fp, int plies, int cci, bool ftop) {
    uint64_t h = hash_board64(b);
    h = fp_mix(h, fp);
    h = fp_mix(h, static_cast<uint64_t>(plies) * 0x517cc1b727220a95ULL);
    h = fp_mix(h, static_cast<uint64_t>(cci) * 0x6c62272e07bb0142ULL);
    h = fp_mix(h, ftop ? 0x2545F4914F6CDD1DULL : 0x9E6C63D0876A9ULL);
    const uint64_t pol_ep = g_nply_bifurcation_epoch.load(std::memory_order_relaxed);
    if (pol_ep != 0) h = fp_mix(h, pol_ep * 0x94d049bb133111ebULL);
    if (h == 0) h = 1;
    return h;
}

// Shared PubEval instance for the aggressive deep-node pre-filter.
const PubEval& static_pubeval() {
    static const PubEval pe(PubEval::WeightSource::TESAURO);
    return pe;
}

// ======================== Batched candidate evaluation ========================

// A node may distribute its 21 rolls across workers. Each worker saves a
// dense neural base for the pre-roll board the first time it uses a network
// at this node. Its next roll on the same network applies only input deltas.
// An outer base survives recursive children because their depths differ.
struct DiceNode {
    const Board& board;
    int depth;
    uint64_t id;
};
std::atomic<uint64_t> next_dice_node{1};

struct DiceNetworkBase {
    std::vector<float> hidden, inputs;
    uint64_t node = 0;
};

// Different rolls at one node often admit the same checker play. All those
// rolls have the same primary cube, routing policy and incremental NN base.
struct ScoredEndpoint {
    uint64_t node = 0;
    Board board;
    std::array<float, NUM_OUTPUTS> probs;
    float equity;
    bool dense_checked;
    float dense_equity;
};

template <class S>
void eval_groups_pair(const S& s, const std::vector<Board>& cands,
                      const int* idxs, int n, const DiceNode& node,
                      std::array<float, NUM_OUTPUTS>* out, int pinned = -1)
{
    thread_local std::vector<int> nn_idx_of;
    thread_local std::vector<char> done;
    thread_local std::vector<std::vector<DiceNetworkBase>> by_depth;
    const bool save_tactics = s.cube_vig_model() == CubeVigModel::BranchNet;
    if (static_cast<int>(by_depth.size()) <= node.depth)
        by_depth.resize(node.depth + 1);

    nn_idx_of.resize(n);
    done.assign(n, 0);
    for (int j = 0; j < n; ++j) {
        nn_idx_of[j] = (pinned >= 0 && !is_race(cands[idxs[j]]))
            ? pinned : s.nn_index_for(cands[idxs[j]]);
        if (nn_idx_of[j] >= BLENDED_SENTINEL_BASE) {
            // Blended backgame sentinel (21-NN hybrid): no shared delta-eval
            // base, evaluate directly via the strategy's blend-aware probs.
            out[idxs[j]] = s.probs_with_nn(cands[idxs[j]], nn_idx_of[j]);
            done[j] = 1;
        }
    }

    for (int j = 0; j < n; ++j) {
        if (done[j]) continue;
        const int nidx = nn_idx_of[j];
        if constexpr (std::is_same_v<S, BackgameAwarePairStrategy>) {
            if (nidx == 0 && s.has_hybrid_race()) {
                const HybridNNUENet& hnet = *s.hybrid_race();
                auto& nets = by_depth[node.depth];
                if (static_cast<int>(nets.size()) <= 0) nets.resize(1);
                auto& slot = nets[0];
                const Board& base = node.board;
                if (slot.node != node.id) {
                    slot.hidden.resize(hnet.stem_width());
                    slot.inputs.resize(16);
                    hnet.save_stem_base(base, slot.hidden.data(), slot.inputs.data());
                    slot.node = node.id;
                }
                for (int k = j; k < n; ++k) {
                    if (done[k] || nn_idx_of[k] != 0) continue;
                    out[idxs[k]] = hnet.forward_board_delta(
                        cands[idxs[k]], base, slot.hidden.data(), slot.inputs.data());
                    s.bound_nn_probs(out[idxs[k]], cands[idxs[k]]);
                    done[k] = 1;
                }
                continue;
            }
        }
        const NeuralNetwork& nn = *s.nn(nidx);
        const int ni = nn.n_inputs();
        const int nh = nn.n_hidden();
        auto& nets = by_depth[node.depth];
        if (static_cast<int>(nets.size()) <= nidx) nets.resize(nidx + 1);
        auto& slot = nets[nidx];
        auto& saved_base = slot.hidden;
        auto& saved_inputs = slot.inputs;
        const bool is_pr = (nidx == 0);
        // Only the constructor taking prebuilt pair nets can supply a network
        // that consumes a prefix of its slot's standard encoding.
        const int slot_width = is_pr ? TESAURO_INPUTS : EXTENDED_CONTACT_INPUTS;
        const bool standard_width = !std::is_same_v<S, GamePlanPairStrategy> || ni == slot_width;

        const Board& base = node.board;
        if (slot.node != node.id) {
            saved_base.resize(nh);
            saved_inputs.resize(ni);
            const auto save = [&](const auto& inputs) {
                nn.save_hidden_base(inputs.data(), saved_base.data(), saved_inputs.data());
            };
            if (is_pr) save(compute_tesauro_inputs(base));
            else save(compute_extended_contact_inputs(base));
            slot.node = node.id;
        }
        for (int k = j; k < n; ++k) {
            if (done[k] || nn_idx_of[k] != nidx) continue;
            if (standard_width) {
                out[idxs[k]] = nn.forward_board_from_base(
                    cands[idxs[k]], base, saved_base.data(), saved_inputs.data(), save_tactics);
            } else {
                const auto from_prefix = [&](const auto& inputs) {
                    return nn.forward_from_base(inputs.data(), saved_base.data(), saved_inputs.data());
                };
                out[idxs[k]] = is_pr ? from_prefix(compute_tesauro_inputs(cands[idxs[k]]))
                                     : from_prefix(compute_extended_contact_inputs(cands[idxs[k]]));
            }
            if constexpr (std::is_same_v<S, BackgameAwarePairStrategy>) {
                // This kernel forwards the NN directly, bypassing the strategy's
                // normal candidate evaluation before the interior checker pick.
                s.bound_nn_probs(out[idxs[k]], cands[idxs[k]]);
            }
            done[k] = 1;
        }
    }
}

void eval_each_impl(const Strategy& strat, const std::vector<Board>& cands,
                    const int* idxs, int n, const DiceNode& node,
                    std::array<float, NUM_OUTPUTS>* out, int pinned = -1)
{
    if (n <= 0) return;

    const Strategy* model = &strat;
    while (const auto* bs = dynamic_cast<const BearoffStrategy*>(model)) {
        const BearoffDB& db = bs->db();
        thread_local std::vector<int> rest;
        rest.resize(n);
        int remaining = 0;
        for (int j = 0; j < n; ++j) {
            const int idx = idxs[j];
            const Board& c = cands[idx];
            if (db.is_bearoff(c)) {
                out[idx] = db.lookup_probs(c, /*post_move=*/true);
            } else {
                rest[remaining++] = idx;
            }
        }
        if (remaining == 0) return;
        // An explicitly nested wrapper compacts the surviving indices in place.
        idxs = rest.data();
        n = remaining;
        model = &bs->base();
    }

    if (model->is_stage12_funnel()) {
        model->evaluate_indexed_candidates_probs(
            cands, idxs, n, node.board, node.id, node.depth, out, pinned);
        return;
    }

    if (const auto* bg = dynamic_cast<const BackgameAwarePairStrategy*>(model)) {
        eval_groups_pair(*bg, cands, idxs, n, node, out, pinned);
        return;
    }
    if (const auto* gp = dynamic_cast<const GamePlanPairStrategy*>(model)) {
        eval_groups_pair(*gp, cands, idxs, n, node, out, pinned);
        return;
    }

    // Batched candidate-evaluation hook for general strategies (e.g. HybridNNUE-Funnel).
    model->evaluate_indexed_candidates_probs(
        cands, idxs, n, node.board, node.id, node.depth, out, pinned);
}

// ======================== Core recursion ========================


// Different legal checker moves can reach the same board two turns later.
// Only the 2-ply layer of one 4-ply checker call uses this table. Every
// endpoint starts with the same cube, model, filters and pre-move root pin.
class CheckerSubtrees {
    struct Entry {
        Board board;
        uint64_t cube_fp;
        std::array<float, 4> equities;
        std::array<float, NUM_OUTPUTS> probs;
    };
    struct Shard {
        std::mutex mutex;
        std::unordered_map<uint64_t, Entry> nodes;
    };
    std::array<Shard, 64> shards_;

public:
    bool get(uint64_t key, uint64_t fp, const Board& board, float* equities,
             std::array<float, NUM_OUTPUTS>* probs) {
        auto& shard = shards_[key % shards_.size()];
        std::lock_guard lock(shard.mutex);
        auto it = shard.nodes.find(key);
        if (it == shard.nodes.end() || it->second.cube_fp != fp || it->second.board != board)
            return false;
        std::copy(it->second.equities.begin(), it->second.equities.end(), equities);
        if (probs) *probs = it->second.probs;
        return true;
    }

    void put(uint64_t key, uint64_t fp, const Board& board, const float* equities,
             const std::array<float, NUM_OUTPUTS>& probs) {
        auto& shard = shards_[key % shards_.size()];
        std::lock_guard lock(shard.mutex);
        if (shard.nodes.size() < 128) {
            shard.nodes.try_emplace(key, Entry{board, fp,
                {equities[0], equities[1], equities[2], equities[3]}, probs});
        }
    }
};

struct EvalCtx {
    const Strategy* strategy;
    const Strategy* move_filter;
    int top_plies;       // plies at the entry node — enables the aggressive
                         // PubEval pre-filter at strictly deeper nodes only
    int n_threads = 1;   // top-level roll parallelism (1 = serial; rollout
                         // trial-internal calls are always serial)
    bool deep_prefilter = false;  // aggressive PubEval prune at deep nodes
                                  // (rollout-internal evaluations only)
    int pinned_nn = -1;   // root routing: the net every node uses (-1 = per node)
    CheckerSubtrees* checker = nullptr;
};

// Post-move probs of `board` under root routing: the pinned net when one is
// set and the board still has contact, else the strategy's own routing.
// Exact bearoff positions keep their DB values.
std::array<float, NUM_OUTPUTS> pinned_post_probs(
    const Strategy& strategy, const Board& board, bool race, int pinned)
{
    if (pinned >= 0 && !race) {
        // Callers can nest bearoff strategies. Inspect each database before
        // reaching the pinned pair network, including on dances and forced moves.
        const Strategy* s = &strategy;
        while (const auto* bs = dynamic_cast<const BearoffStrategy*>(s)) {
            if (bs->db().is_bearoff(board)) return strategy.evaluate_probs(board, race);
            s = &bs->base();
        }
        if (const auto* bg = dynamic_cast<const BackgameAwarePairStrategy*>(s))
            return bg->probs_with_nn(board, pinned);
        if (const auto* hf = dynamic_cast<const HybridFunnelStrategy*>(s))
            return hf->probs_with_contact_head(board, pinned);
    }
    return strategy.evaluate_probs(board, race);
}

// A bearoff position reports the database's exact probabilities, as the
// multi-ply search always has (MultiPlyStrategy::evaluate_probs); the tree
// would average its leaf values instead.
bool exact_bearoff_pre_roll(const Strategy& strategy, const Board& board,
                            std::array<float, NUM_OUTPUTS>& pre_roll_probs)
{
    const Board flipped = flip(board);
    const Strategy* s = &strategy;
    while (const auto* bs = dynamic_cast<const BearoffStrategy*>(s)) {
        if (bs->db().is_bearoff(flipped)) {
            auto probs = bs->db().lookup_probs(flipped, /*post_move=*/true);
            clamp_probs_to_board(probs, flipped);
            pre_roll_probs = invert_probs(probs);
            return true;
        }
        s = &bs->base();
    }
    return false;
}

// Compute leaf values from precomputed post-move probs of the previous
// mover's chosen board. `board` is the leaf pre-roll position (leaf mover's
// POV); post_probs == strategy.evaluate_probs(flip(board), ...), i.e. the NN
// output for the previous mover's post-move board � the same NN evaluation
// the parent's pick batch already performed, so plies==2 subtrees evaluate
// their leaves for free.
void leaf_from_post_probs(
    const Board& board,
    const CubeInfo aci_in[], int cci, bool fTop, const Strategy& strategy,
    const std::array<float, NUM_OUTPUTS>& post_probs,
    float arCubeful[],
    std::array<float, NUM_OUTPUTS>* arProbsOut, bool endpoint_routed)
{
    bool race = is_race(board);
    auto pre_roll_probs = invert_probs(post_probs);
    clamp_probs_to_board(pre_roll_probs, board);
    std::array<float, 2> automatic_life{-1.f, -1.f};

    CubeScratch<CubeInfo, EVAL_MAX_CCI * 2> cube_scratch;
    auto* aci = cube_scratch.storage(3 * cci);
    const int expanded_cci = make_cube_pos_local(aci_in, cci, fTop, aci, false);
    CubeScratch<float, EVAL_MAX_CCI * 2> value_scratch;
    auto* arCf = value_scratch.storage(expanded_cci);
    // All expanded states share the canonical board evaluation. Only the
    // reference unlimited rules let us reuse a price across stakes by owner.
    std::array<float, NUM_OUTPUTS> canonical{};
    bool have_canonical = endpoint_routed;
    if (endpoint_routed) canonical = invert_probs(post_probs);
    int exact_outcome = 0;
    bool checked_fixed_award = false;
    std::array<bool, 3> priced{};
    std::array<float, 3> continuation{};
    for (int i = 0; i < expanded_cci; i++) {
        if (aci[i].cube_value <= 0) {
            arCf[i] = 0.0f;
            continue;
        }
        if (cube_is_dead(aci[i])) {
            if (!checked_fixed_award && fitted_cube_vig_supported(aci[i], strategy.cube_vig_model())) {
                exact_outcome = ridge_detail::certain_next_award(board, player_borne_off(board));
                if (exact_outcome) pre_roll_probs = terminal_probs(static_cast<GameResult>(exact_outcome));
                checked_fixed_award = true;
            }
            arCf[i] = cubeless_value(pre_roll_probs, aci[i]);
            continue;
        }
        if (fitted_cube_vig_supported(aci[i], strategy.cube_vig_model())) {
            const CubeInfo& ci = aci[i];
            const int owner = static_cast<int>(ci.owner);
            const bool reference = ridge_cube_vig_supported(ci);
            if (reference && priced[owner]) {
                arCf[i] = continuation[owner];
            } else {
                if (!have_canonical) {
                    canonical = invert_probs(strategy.evaluate_probs(flip(board), race));
                    have_canonical = true;
                }
                // Each expanded state supplies a continuation. get_ecf3_local
                // resolves the immediate offer once, after both branches exist.
                const float eq = fitted_leaf_continuation(board, canonical, pre_roll_probs,
                                                         ci, strategy, exact_outcome);
                arCf[i] = ci.is_money() ? eq : eq2mwc(eq, ci.match.away1, ci.match.away2,
                                                        ci.cube_value, ci.match.is_crawford);
                if (reference) {
                    continuation[owner] = eq;
                    priced[owner] = true;
                }
            }
        } else {
            float& default_x = automatic_life[!aci[i].is_money()];
            if (aci[i].cube_x_override < 0.f && default_x < 0.f)
                default_x = resolve_cube_x_local(pre_roll_probs, aci[i], board, race, strategy.cube_vig_model());
            const float x = aci[i].cube_x_override >= 0.f ? aci[i].cube_x_override : default_x;
            arCf[i] = aci[i].is_money() ? cl2cf_money(pre_roll_probs, aci[i].owner, x, aci[i].jacoby_active())
                                        : cl2cf_match(pre_roll_probs, aci[i], x);
        }
    }

    get_ecf3_local(arCubeful, cci, arCf, aci);
    if (arProbsOut) *arProbsOut = exact_outcome ? terminal_probs(static_cast<GameResult>(exact_outcome)) : pre_roll_probs;
}

// Terminal accumulation for a chosen move that ends the game. `tp` is the
// terminal probs in opp-of-mover POV (already inverted). Writes weighted
// values into arCfLocal[0..expanded_cci-1].
void accumulate_terminal(
    const std::array<float, NUM_OUTPUTS>& tp,
    const CubeInfo aci[], int expanded_cci, int weight,
    float arCfLocal[])
{
    for (int i = 0; i < expanded_cci; i++) {
        if (aci[i].cube_value <= 0) {
            arCfLocal[i] = 0.0f;
            continue;
        }
        if (cube_is_dead(aci[i])) {
            arCfLocal[i] = weight * cubeless_value(tp, aci[i]);
            continue;
        }
        if (aci[i].is_money()) {
            if (aci[i].jacoby_active()) {
                arCfLocal[i] = weight * (2.0f * tp[0] - 1.0f);
            } else {
                arCfLocal[i] = weight * cubeless_equity(tp);
            }
        } else {
            arCfLocal[i] = weight * cubeless_mwc(tp,
                aci[i].match.away1, aci[i].match.away2,
                aci[i].cube_value, aci[i].match.is_crawford);
        }
    }
}

struct DiceRoll21 { int d1, d2, weight; };
constexpr std::array<DiceRoll21, 21> ALL_ROLLS_21 = {{
    {1,1,1}, {2,2,1}, {3,3,1}, {4,4,1}, {5,5,1}, {6,6,1},
    {1,2,2}, {1,3,2}, {1,4,2}, {1,5,2}, {1,6,2},
    {2,3,2}, {2,4,2}, {2,5,2}, {2,6,2},
    {3,4,2}, {3,5,2}, {3,6,2},
    {4,5,2}, {4,6,2},
    {5,6,2}
}};

// Finish an opponent-roll breakdown using the branch chosen before the roll.
void settle_opponent_rolls(
    PlayerRollDetail& detail, int nd, int initial_cube, const CubeInfo* cubes,
    const float* averages, const float* roll_cf, int cci, int stride)
{
    int beaver = -1;
    if (expanded_beaver(&cubes[nd])) {
        beaver = 2 * cci;
        for (int branch = 0; branch < nd; branch += 2)
            beaver += expanded_beaver(&cubes[branch]);
    }
    const auto choice = choose_cube_reply(nd, beaver, averages, cubes);
    if (choice.reply == CubeReply::Pass) {
        detail.opponent_dp = true;
        detail.opponent_rolls.clear();
        return;
    }
    const int branch = choice.branch;
    const auto& cube = cubes[nd];
    for (int r = 0; r < 21; ++r) {
        const float raw = roll_cf[r * stride + branch] / ALL_ROLLS_21[r].weight;
        detail.opponent_rolls[r].cubeful_equity = cube.is_money()
            ? raw * choice.take_scale * cube.cube_value / initial_cube
            : mwc2eq(raw, cube.match.away2, cube.match.away1,
                     cubes[branch].cube_value, cube.match.is_crawford);
    }
}

void cubeful_eval_recursive(
    const Board& board,
    const CubeInfo aciCubePos[],
    int cci,
    const EvalCtx& ctx,
    int plies,
    bool fTop,
    float arCubeful[],
    std::array<float, NUM_OUTPUTS>* arProbsOut,
    bool allow_parallel = false, TwoPlyDetails* details = nullptr, int first_roll = -1)
{
    bool is_money = (cci > 0 && aciCubePos[0].cube_value > 0)
                    ? aciCubePos[0].is_money() : true;

    // Cache lookup — internal nodes only (entries always carry probs).
    // Leaf/terminal nodes are cheap in this engine (leaf NN evals are reused
    // from the parent's pick batch), so caching them would cost more in key
    // hashing than it saves.
    uint64_t fp = 0, key = 0;
    const bool cacheable = plies >= 2 && cci > 0 && cci <= 16;
    // The cache stores subtree totals, so expand nodes that need roll rows.
    const bool can_cache = cacheable && !details;
    if (can_cache) {
        // Seed with the evaluator identity: the per-thread cache (and the
        // SharedPosCache keys derived from it) is shared across all engine
        // callers on a thread, so entries from different models must never
        // collide. The identity is a process-unique monotonic id (never an
        // address — freed strategies' addresses get reused); equivalent
        // wrappers (BearoffStrategy over the same NN and DB) resolve to the same
        // identity and share entries. The deep-prefilter context is folded
        // in too — the same node evaluated with and without the deep prune
        // has different values, so the two contexts must never serve each
        // other's entries.
        fp = 0xcbf29ce484222325ULL
             ^ (ctx.strategy->eval_identity() * 0x9e3779b97f4a7c15ULL)
             ^ (ctx.deep_prefilter ? 0x6a09e667f3bcc909ULL : 0)
             // Root routing changes every value below the root, so a node
             // pinned to one net must never serve an unpinned (or
             // differently pinned) evaluation of the same board.
             ^ (ctx.pinned_nn >= 0
                    ? (static_cast<uint64_t>(ctx.pinned_nn) + 1) * 0xbb67ae8584caa73bULL
                    : 0);
        // A persistent evaluator can see the same node both with and
        // without an entry move filter. Deep pruning also changes when a
        // node at the same remaining ply is visited as the root.
        fp = fp_mix(fp, ctx.move_filter ? ctx.move_filter->eval_identity() : 0);
        if (ctx.deep_prefilter) fp = fp_mix(fp, plies < ctx.top_plies);
        for (int i = 0; i < cci; ++i) fp = cube_fp_one(fp, aciCubePos[i]);
        key = make_cache_key(board, fp, plies, cci, fTop);
        if (g_cubeful_eval_cache.get(key, fp, board, plies, cci, fTop,
                             arCubeful, arProbsOut)) {
            return;
        }
        if (ctx.checker && plies == 2 && cci == 4 &&
            ctx.checker->get(key, fp, board, arCubeful, arProbsOut)) {
            return;
        }
    }

    // Terminal check
    GameResult result = check_game_over(board);
    if (result != GameResult::NOT_OVER) {
        auto t_probs = terminal_probs(result);
        for (int ici = 0; ici < cci; ici++) {
            if (aciCubePos[ici].cube_value <= 0) {
                arCubeful[ici] = 0.0f;
                continue;
            }
            if (cube_is_dead(aciCubePos[ici])) {
                arCubeful[ici] = cubeless_value(t_probs, aciCubePos[ici]);
                continue;
            }
            if (aciCubePos[ici].is_money()) {
                if (aciCubePos[ici].jacoby_active()) {
                    arCubeful[ici] = 2.0f * t_probs[0] - 1.0f;
                } else {
                    arCubeful[ici] = cubeless_equity(t_probs);
                }
            } else {
                arCubeful[ici] = cubeless_mwc(t_probs,
                    aciCubePos[ici].match.away1, aciCubePos[ici].match.away2,
                    aciCubePos[ici].cube_value, aciCubePos[ici].match.is_crawford);
            }
        }
        if (arProbsOut) *arProbsOut = t_probs;
        if (can_cache) {
            g_cubeful_eval_cache.put(key, fp, board, plies, cci, fTop, arCubeful, t_probs);
        }
        return;
    }

    // Leaf node (plies <= 1): single NN evaluation + Janowski.
    if (plies <= 1) {
        Board flipped = flip(board);
        bool race = is_race(board);
        auto post_probs = pinned_post_probs(*ctx.strategy, flipped, race, ctx.pinned_nn);
        std::array<float, NUM_OUTPUTS> pre_out{};
        leaf_from_post_probs(board, aciCubePos, cci, fTop, *ctx.strategy, post_probs,
                             arCubeful, &pre_out, ctx.pinned_nn < 0 || race);
        if (arProbsOut) *arProbsOut = pre_out;
        if (can_cache) {
            g_cubeful_eval_cache.put(key, fp, board, plies, cci, fTop, arCubeful, pre_out);
        }
        return;
    }

    // Dead-cube (cubeless) node sharing across rollout trial threads.
    // When every valid cube state at this node is dead, the node's equities
    // are fully determined by its cubeless probs (arCubeful[i] ==
    // cubeless_equity(probs) for valid slots, 0 for invalidated slots), so
    // the node is shared through the rollout's cross-thread SharedPosCache —
    // the same structure the cubeless N-ply recursion uses. The key is
    // salted so tree-produced entries can never be confused with entries
    // produced by MultiPlyStrategy::evaluate_probs_nply (same cache,
    // different evaluator => not bit-identical values).
    bool all_dead = cacheable && !fTop;
    if (all_dead) {
        for (int i = 0; i < cci; ++i) {
            if (aciCubePos[i].cube_value <= 0) continue;   // invalidated slot
            if (!cube_is_dead(aciCubePos[i])) { all_dead = false; break; }
        }
    }
    SharedPosCache* shared_cache =
        all_dead && !details ? MultiPlyStrategy::get_shared_cache() : nullptr;
    SharedPosCache::Entry* shared_reservation = nullptr;
    if (shared_cache) {
        const uint64_t shared_key = key ^ 0x9e3779b97f4a7c15ULL;
        auto res = shared_cache->lookup_or_reserve(shared_key, 0, board);
        if (res.probs) {
            const auto p = *res.probs;
            for (int i = 0; i < cci; ++i) {
                arCubeful[i] = (aciCubePos[i].cube_value <= 0)
                    ? 0.0f : cubeless_value(p, aciCubePos[i]);
            }
            if (arProbsOut) *arProbsOut = p;
            g_cubeful_eval_cache.put(key, fp, board, plies, cci, fTop,
                                     arCubeful, p);
            return;
        }
        shared_reservation = res.reservation;
    }

    // Internal node: expand cube states, iterate 21 rolls.
    CubeScratch<CubeInfo, EVAL_MAX_CCI * 2> cube_scratch;
    auto* aci = cube_scratch.storage(3 * cci);
    const int expanded_cci = make_cube_pos_local(aciCubePos, cci, fTop, aci, true);

    CubeScratch<float, EVAL_MAX_CCI * 2> value_scratch;
    auto* arCf = value_scratch.storage(expanded_cci);
    std::fill_n(arCf, expanded_cci, 0.0f);
    std::array<float, NUM_OUTPUTS> probsAccum = {};

    static constexpr int MOVE_FILTER_THRESHOLD = 16;
    static constexpr int MOVE_FILTER_KEEP = 15;
    // Deep-node pre-filter (PubEval): nodes strictly below the entry node's
    // ply are averaged over many rolls/trials, so pruning the PubEval-worst
    // candidates costs little accuracy while removing most of the per-node
    // eval work on big candidate sets (doubles rolls generate 30-90 moves).
    // keep=14 prunes only the deep tail, which is almost never the NN-best
    // candidate; tighter settings produce a measurable systematic negative
    // equity bias (weaker simulated play shrinks equities toward zero).
    // Overridable via BGBOT_CUBEFUL_DEEP_THRESHOLD / _KEEP for tuning.
    static const int DEEP_FILTER_THRESHOLD = []() {
        const char* v = std::getenv("BGBOT_CUBEFUL_DEEP_THRESHOLD");
        return v ? std::atoi(v) : 16;
    }();
    static const int DEEP_FILTER_KEEP = []() {
        const char* v = std::getenv("BGBOT_CUBEFUL_DEEP_KEEP");
        return v ? std::atoi(v) : 14;
    }();

    // Race nodes skip the aggressive filter: their candidate evaluations hit
    // the bearoff DB / cheap race NN, so PubEval scoring would cost more than
    // it saves.
    const bool deep_node = ctx.deep_prefilter && (plies < ctx.top_plies)
                           && !is_race(board);
    const Strategy* prefilter = ctx.move_filter;
    int pf_threshold = MOVE_FILTER_THRESHOLD;
    int pf_keep = MOVE_FILTER_KEEP;
    if (deep_node) {
        if (!prefilter) prefilter = &static_pubeval();
        pf_threshold = DEEP_FILTER_THRESHOLD;
        pf_keep = DEEP_FILTER_KEEP;
    }

    const bool capture_player_rolls = details && first_roll < 0;
    if (capture_player_rolls) {
        details->nd_player_rolls.resize(21);
        details->dt_player_rolls.resize(21);
    } else if (details) {
        details->nd_player_rolls[first_roll].opponent_rolls.resize(21);
        details->dt_player_rolls[first_roll].opponent_rolls.resize(21);
    }

    // Per-roll evaluation. Writes the WEIGHTED contribution of roll `r` into
    // rollCf[0..expanded_cci-1] and rollProbs (so serial and parallel
    // execution accumulate the identical floating-point sequence below).
    //
    // Child-level parallelism only pays when there are more threads than the
    // 21 top-level roll tasks; below that it just stacks BLOCKING
    // parallel_for waits inside pool workers (a nested caller sleeps until
    // its queued chunks run), which can exhaust the shared pool and
    // deadlock. Values are thread-count independent (fixed accumulation
    // order), so this is purely a scheduling decision.
    const bool child_parallel = allow_parallel && (plies - 1 > 2)
                                && ctx.n_threads > 21;

    // Each worker can reuse its pre-move hidden sums across all 21 rolls,
    // including the shortlisted moves of a rollout-internal search.
    const DiceNode dice_node{board, plies, next_dice_node.fetch_add(1, std::memory_order_relaxed)};
    auto eval_roll = [&](int r, float* rollCf,
                         std::array<float, NUM_OUTPUTS>& rollProbs) {
        thread_local std::vector<Board> candidates;
        thread_local std::vector<Board> filtered;
        thread_local std::vector<std::array<float, NUM_OUTPUTS>> cand_probs;
        thread_local std::vector<int> live_idx;

        const auto& roll = ALL_ROLLS_21[r];
        const float w = static_cast<float>(roll.weight);
        CubeScratch<float, EVAL_MAX_CCI * 2> local_scratch;
        auto* arCfLocal = local_scratch.storage(expanded_cci);
        auto record_roll = [&](const Board& chosen, bool terminal,
                               const std::array<float, NUM_OUTPUTS>& next_probs) {
            if (capture_player_rolls) {
                auto& nd = details->nd_player_rolls[r];
                auto& dt = details->dt_player_rolls[r];
                for (auto* row : {&nd, &dt}) {
                    row->die1 = roll.d1;
                    row->die2 = roll.d2;
                    row->post_move_board = chosen;
                    row->is_terminal = terminal;
                    row->probs = invert_probs(next_probs);
                }
            } else if (details) {
                auto& nd = details->nd_player_rolls[first_roll].opponent_rolls[r];
                auto& dt = details->dt_player_rolls[first_roll].opponent_rolls[r];
                const OpponentRollDetail row{roll.d1, roll.d2, flip(chosen), 0.0f, next_probs};
                nd = dt = row;
            }
        };

        candidates.clear();
        if (candidates.capacity() < 32) candidates.reserve(32);
        possible_boards_unsorted(board, roll.d1, roll.d2, candidates);
        const int n_cand = static_cast<int>(candidates.size());

        if (n_cand == 0) {
            // Standing pat: flip board, recurse / leaf.
            Board opp_board = flip(board);
            std::array<float, NUM_OUTPUTS> probsTmp{};
            if (plies - 1 <= 1) {
                // Leaf on opp_board. Terminal impossible (board not terminal,
                // no move played). NN eval of flip(opp_board) == board.
                bool lrace = is_race(opp_board);
                auto post = pinned_post_probs(*ctx.strategy, flip(opp_board), lrace, ctx.pinned_nn);
                leaf_from_post_probs(opp_board, aci, expanded_cci, false, *ctx.strategy, post,
                                     arCfLocal, &probsTmp, ctx.pinned_nn < 0 || lrace);
            } else {
                cubeful_eval_recursive(opp_board, aci, expanded_cci, ctx, plies - 1,
                               false, arCfLocal, &probsTmp, child_parallel,
                               capture_player_rolls ? details : nullptr, r);
            }
            for (int i = 0; i < expanded_cci; i++) rollCf[i] = w * arCfLocal[i];
            for (int k = 0; k < NUM_OUTPUTS; k++)
                rollProbs[k] = w * probsTmp[k];
            record_roll(board, false, probsTmp);
            return;
        }

        // Determine eval candidate set (cheap pre-filter for big sets).
        const std::vector<Board>* eval_candidates = &candidates;
        thread_local std::vector<std::pair<double, int>> filter_scores;
        if (prefilter && n_cand > pf_threshold) {
            filter_scores.clear();
            filter_scores.reserve(n_cand);
            bool pre_move_race = is_race(board);
            for (int c = 0; c < n_cand; c++) {
                GameResult gr = check_game_over(candidates[c]);
                double eq = (gr != GameResult::NOT_OVER)
                    ? 1e30
                    : prefilter->evaluate(candidates[c], pre_move_race);
                filter_scores.push_back({-eq, c});
            }
            int keep = std::min(pf_keep, n_cand);
            std::partial_sort(filter_scores.begin(), filter_scores.begin() + keep,
                              filter_scores.end());
            filtered.clear();
            filtered.reserve(keep);
            for (int k = 0; k < keep; k++) {
                filtered.push_back(candidates[filter_scores[k].second]);
            }
            eval_candidates = &filtered;
        }

        const int n_eval = static_cast<int>(eval_candidates->size());
        Board chosen;
        std::array<float, NUM_OUTPUTS> chosen_post_probs{};
        bool chosen_terminal = false;

        if (n_eval == 1) {
            chosen = (*eval_candidates)[0];
            chosen_terminal = (check_game_over(chosen) != GameResult::NOT_OVER);
            // chosen_post_probs unused on this path unless plies-1 <= 1 and
            // non-terminal — compute it lazily below.
        } else {
            // Batched per-candidate probs (terminals get terminal_probs;
            // others per-candidate NN classification — pick convention).
            cand_probs.resize(n_eval);
            thread_local std::vector<float> cf_vals;
            cf_vals.resize(n_eval);
            const bool fitted = fitted_cube_vig_supported(aciCubePos[0], ctx.strategy->cube_vig_model());
            thread_local std::vector<std::array<ScoredEndpoint, 256>> scored_by_depth;
            thread_local std::vector<int> misses;
            thread_local std::vector<unsigned> slots;
            ScoredEndpoint* scored = nullptr;
            if (fitted) {
                if (scored_by_depth.size() <= static_cast<size_t>(plies)) scored_by_depth.resize(plies + 1);
                scored = scored_by_depth[plies].data();
                slots.resize(n_eval);
                misses.clear();
            }
            {
                live_idx.clear();
                live_idx.reserve(n_eval);
                for (int c = 0; c < n_eval; ++c) {
                    const Board& endpoint = (*eval_candidates)[c];
                    if (scored) {
                        const auto hash = hash_board64(endpoint);
                        const unsigned slot = static_cast<unsigned>(hash ^ (hash >> 32)) & 255;
                        slots[c] = slot;
                        const auto& cached = scored[slot];
                        if (cached.node == dice_node.id && cached.board == endpoint) {
                            cand_probs[c] = cached.probs;
                            cf_vals[c] = cached.equity;
                            continue;
                        }
                        misses.push_back(c);
                    }
                    GameResult gr = check_game_over(endpoint);
                    if (gr != GameResult::NOT_OVER) {
                        cand_probs[c] = terminal_probs(gr);
                    } else {
                        live_idx.push_back(c);
                    }
                }
                eval_each_impl(*ctx.strategy, *eval_candidates,
                               live_idx.data(), static_cast<int>(live_idx.size()), dice_node,
                               cand_probs.data(), ctx.pinned_nn);
            }

            // Cubeful pick vs the primary cube state: every interior pick
            // is match/cube-aware without forking the recursion per cube.
            // Ties on the cubeful value are broken by money cubeless equity
            // (pick_best_with_tiebreak in cube.h): at scores where a gammon
            // and a backgammon lose the match alike, EVERY move can score
            // identically, and an arbitrary pick here leaves checkers in the
            // opponent's home board and invents backgammon losses at the leaf.
            const bool reuse_endpoint = ctx.pinned_nn < 0 && fitted;
            const int remaining = scored ? static_cast<int>(misses.size()) : n_eval;
            for (int j = 0; j < remaining; ++j) {
                const int c = scored ? misses[j] : j;
                const Board& cand = (*eval_candidates)[c];
                cf_vals[c] = reuse_endpoint
                    ? checker_vig_from_endpoint_probs(cand, cand_probs[c], aciCubePos[0], *ctx.strategy)
                    : evaluate_checker_vig_1ply(cand, cand_probs[c], aciCubePos[0], *ctx.strategy);
                if (scored) scored[slots[c]] = {dice_node.id, cand, cand_probs[c], cf_vals[c], false, 0.f};
            }
            // Dense and incremental evaluations use the same network but
            // accumulate in a different order. In a near-tie, reproduce the
            // dense canonical evaluation before the usual checker tiebreak.
            if (reuse_endpoint) {
                const float best = *std::max_element(cf_vals.begin(), cf_vals.end());
                const float cutoff = best - 8 * MOVE_TIE_EPSILON;
                if (std::count_if(cf_vals.begin(), cf_vals.end(), [&](float v) { return v >= cutoff; }) > 1) {
                    for (int c = 0; c < n_eval; ++c) {
                        if (cf_vals[c] < cutoff) continue;
                        const Board& cand = (*eval_candidates)[c];
                        auto& cached = scored[slots[c]];
                        const bool same = cached.node == dice_node.id && cached.board == cand;
                        if (same && cached.dense_checked) {
                            cf_vals[c] = cached.dense_equity;
                        } else {
                            cf_vals[c] = evaluate_checker_vig_1ply(cand, cand_probs[c], aciCubePos[0], *ctx.strategy);
                            if (same) {
                                cached.dense_equity = cf_vals[c];
                                cached.dense_checked = true;
                            }
                        }
                    }
                }
            }
            const int local_best =
                pick_best_with_tiebreak(cf_vals.data(), cand_probs.data(), n_eval);
            chosen = (*eval_candidates)[local_best];
            chosen_post_probs = cand_probs[local_best];
            chosen_terminal = (check_game_over(chosen) != GameResult::NOT_OVER);

            // Optional Multi-Ply ND/DT Checker-Trajectory Bifurcation (Experiment 3):
            // Check whether secondary active cube branches (e.g. DT under centered Jacoby or gammon-go match scores)
            // prefer a different checker play than ND (`aciCubePos[0]`).
            const auto bif_pol = static_cast<NplyBifurcationPolicy>(
                g_nply_bifurcation_policy.load(std::memory_order_relaxed));
            const bool check_bif = (details == nullptr) && (expanded_cci > 1) &&
                (bif_pol == NplyBifurcationPolicy::BifurcateAll ||
                 bif_pol == NplyBifurcationPolicy::BifurcateMargin ||
                 (bif_pol == NplyBifurcationPolicy::BifurcateTop && fTop));

            if (check_bif) {
                const float bif_margin = g_nply_bifurcation_margin.load(std::memory_order_relaxed);
                int slot_moves[3 * EVAL_MAX_CCI];
                bool any_diverged = false;
                const CubeInfo& prim_ci = aciCubePos[0];

                struct SecMemo {
                    int cube_value;
                    CubeOwner owner;
                    bool jac_act;
                    int best_move;
                };
                SecMemo memos[16];
                int n_memos = 0;
                thread_local std::vector<float> sec_vals;

                for (int s = 0; s < expanded_cci; ++s) {
                    if (aci[s].cube_value <= 0) {
                        slot_moves[s] = -1;
                        continue;
                    }
                    const CubeInfo mover_ci = flip_cube_perspective(aci[s]);
                    if (mover_ci.cube_value == prim_ci.cube_value &&
                        mover_ci.owner == prim_ci.owner &&
                        mover_ci.jacoby_active() == prim_ci.jacoby_active())
                    {
                        slot_moves[s] = local_best;
                        continue;
                    }
                    int found_pick = -1;
                    for (int m = 0; m < n_memos; ++m) {
                        if (memos[m].cube_value == mover_ci.cube_value &&
                            memos[m].owner == mover_ci.owner &&
                            memos[m].jac_act == mover_ci.jacoby_active())
                        {
                            found_pick = memos[m].best_move;
                            break;
                        }
                    }
                    if (found_pick < 0) {
                        sec_vals.resize(n_eval);
                        const bool sec_fitted = fitted_cube_vig_supported(mover_ci, ctx.strategy->cube_vig_model());
                        const bool sec_reuse = ctx.pinned_nn < 0 && sec_fitted;
                        for (int c = 0; c < n_eval; ++c) {
                            auto p_tmp = cand_probs[c];
                            const Board& cand = (*eval_candidates)[c];
                            sec_vals[c] = sec_reuse
                                ? checker_vig_from_endpoint_probs(cand, p_tmp, mover_ci, *ctx.strategy)
                                : evaluate_checker_vig_1ply(cand, p_tmp, mover_ci, *ctx.strategy);
                        }
                        int sec_best = pick_best_with_tiebreak(sec_vals.data(), cand_probs.data(), n_eval);
                        if (bif_pol == NplyBifurcationPolicy::BifurcateMargin && sec_best != local_best) {
                            if ((sec_vals[sec_best] - sec_vals[local_best]) < bif_margin) {
                                sec_best = local_best;
                            }
                        }
                        found_pick = sec_best;
                        if (n_memos < 16) {
                            memos[n_memos++] = {mover_ci.cube_value, mover_ci.owner, mover_ci.jacoby_active(), found_pick};
                        }
                    }
                    slot_moves[s] = found_pick;
                    if (found_pick != local_best) any_diverged = true;
                }

                if (any_diverged) {
                    for (int s = 0; s < expanded_cci; ++s) arCfLocal[s] = 0.0f;
                    std::array<float, NUM_OUTPUTS> primaryProbs{};
                    bool got_primary_probs = false;
                    bool slot_done[3 * EVAL_MAX_CCI]{};

                    for (int s = 0; s < expanded_cci; ++s) {
                        if (slot_done[s] || slot_moves[s] < 0) continue;
                        const int m_pick = slot_moves[s];
                        CubeInfo sub_aci[3 * EVAL_MAX_CCI];
                        int sub_slots[3 * EVAL_MAX_CCI];
                        int sub_cci = 0;
                        for (int t = s; t < expanded_cci; ++t) {
                            if (!slot_done[t] && slot_moves[t] == m_pick) {
                                sub_aci[sub_cci] = aci[t];
                                sub_slots[sub_cci++] = t;
                                slot_done[t] = true;
                            }
                        }
                        const Board& m_board = (*eval_candidates)[m_pick];
                        const GameResult mgr = check_game_over(m_board);
                        float sub_cf[3 * EVAL_MAX_CCI]{};
                        std::array<float, NUM_OUTPUTS> subProbs{};
                        if (mgr != GameResult::NOT_OVER) {
                            auto tp = invert_probs(terminal_probs(mgr));
                            float sub_w_cf[3 * EVAL_MAX_CCI]{};
                            accumulate_terminal(tp, sub_aci, sub_cci, 1, sub_w_cf);
                            for (int k = 0; k < sub_cci; ++k) sub_cf[k] = sub_w_cf[k];
                            subProbs = tp;
                        } else {
                            Board sub_opp = flip(m_board);
                            if (plies - 1 <= 1) {
                                leaf_from_post_probs(sub_opp, sub_aci, sub_cci, false, *ctx.strategy,
                                                     cand_probs[m_pick], sub_cf, &subProbs, ctx.pinned_nn < 0);
                            } else {
                                cubeful_eval_recursive(sub_opp, sub_aci, sub_cci, ctx, plies - 1,
                                                       false, sub_cf, &subProbs, child_parallel, nullptr, r);
                            }
                        }
                        for (int k = 0; k < sub_cci; ++k) {
                            arCfLocal[sub_slots[k]] = sub_cf[k];
                        }
                        if (m_pick == local_best || !got_primary_probs) {
                            primaryProbs = subProbs;
                            if (m_pick == local_best) got_primary_probs = true;
                        }
                    }
                    for (int i = 0; i < expanded_cci; ++i) rollCf[i] = w * arCfLocal[i];
                    for (int k = 0; k < NUM_OUTPUTS; ++k) rollProbs[k] = w * primaryProbs[k];
                    return;
                }
            }
        }

        if (chosen_terminal) {
            auto tp = invert_probs(terminal_probs(check_game_over(chosen)));
            accumulate_terminal(tp, aci, expanded_cci, roll.weight, rollCf);
            for (int k = 0; k < NUM_OUTPUTS; k++)
                rollProbs[k] = w * tp[k];
            record_roll(chosen, true, tp);
            return;
        }

        Board opp_pre_roll = flip(chosen);
        std::array<float, NUM_OUTPUTS> probsTmp{};
        if (plies - 1 <= 1) {
            if (n_eval == 1) {
                // Forced move: no pick batch ran — evaluate the leaf NN now.
                bool lrace = is_race(opp_pre_roll);
                chosen_post_probs =
                    pinned_post_probs(*ctx.strategy, chosen, lrace, ctx.pinned_nn);
            }
            leaf_from_post_probs(opp_pre_roll, aci, expanded_cci, false, *ctx.strategy,
                                 chosen_post_probs, arCfLocal, &probsTmp, ctx.pinned_nn < 0);
        } else {
            cubeful_eval_recursive(opp_pre_roll, aci, expanded_cci, ctx, plies - 1,
                           false, arCfLocal, &probsTmp, child_parallel,
                               capture_player_rolls ? details : nullptr, r);
        }
        for (int i = 0; i < expanded_cci; i++) rollCf[i] = w * arCfLocal[i];
        for (int k = 0; k < NUM_OUTPUTS; k++)
            rollProbs[k] = w * probsTmp[k];
        record_roll(chosen, false, probsTmp);
    };

    // Roll work varies substantially. At ordinary parallel widths, workers
    // claim rolls starting with the expensive doubles and reduce in fixed
    // dice order. Keep the existing chunk dispatch for small or nested jobs.
    std::array<std::array<float, NUM_OUTPUTS>, 21> roll_probs{};
    CubeScratch<float, 21 * EVAL_MAX_CCI * 2> roll_scratch;
    float* roll_cf = roll_scratch.storage(21 * expanded_cci);

    if (ctx.checker && allow_parallel && ctx.n_threads >= 2 && ctx.n_threads <= 21) {
        // Each checker endpoint owns this many lanes. Its caller may already
        // occupy a pool worker, so it must be able to finish its own rolls.
        multipy_cooperative_for(21, ctx.n_threads, [&](int r) {
            eval_roll(r, roll_cf + r * expanded_cci, roll_probs[r]);
        });
    } else if (allow_parallel && ctx.n_threads >= 4 && ctx.n_threads <= 21) {
        std::atomic<int> next_roll{0};
        multipy_parallel_run(ctx.n_threads, [&] {
            for (int r = next_roll.fetch_add(1, std::memory_order_relaxed); r < 21;
                 r = next_roll.fetch_add(1, std::memory_order_relaxed)) {
                eval_roll(r, roll_cf + r * expanded_cci, roll_probs[r]);
            }
        });
    } else if (allow_parallel && ctx.n_threads > 1) {
        multipy_parallel_for(21, std::min(ctx.n_threads, 21), [&](int r) {
            eval_roll(r, roll_cf + r * expanded_cci, roll_probs[r]);
        });
    } else {
        for (int r = 0; r < 21; ++r) {
            eval_roll(r, roll_cf + r * expanded_cci, roll_probs[r]);
        }
    }

    for (int r = 0; r < 21; ++r) {
        for (int i = 0; i < expanded_cci; i++) arCf[i] += roll_cf[r * expanded_cci + i];
        for (int k = 0; k < NUM_OUTPUTS; k++) probsAccum[k] += roll_probs[r][k];
    }

    // Average over 36 and flip perspective back to current player.
    for (int i = 0; i < expanded_cci; i++) {
        if (is_money) {
            arCf[i] = -arCf[i] / 36.0f;
        } else {
            arCf[i] = 1.0f - arCf[i] / 36.0f;
        }
    }

    // Probs are accumulated unconditionally (cheap — leaves produce them as a
    // byproduct) so cache entries always carry valid probs regardless of
    // whether THIS caller requested them.
    std::array<float, NUM_OUTPUTS> probs_final{};
    for (int k = 0; k < NUM_OUTPUTS; k++)
        probsAccum[k] /= 36.0f;
    probs_final = invert_probs(probsAccum);
    if (arProbsOut) *arProbsOut = probs_final;

    // Un-invert cube states back to current player's perspective.
    for (int i = 0; i < expanded_cci; i++) {
        if (aci[i].cube_value > 0) {
            aci[i] = flip_cube_perspective(aci[i]);
        }
    }

    get_ecf3_local(arCubeful, cci, arCf, aci);
    if (capture_player_rolls) {
        const auto& cube = aciCubePos[0];
        for (int r = 0; r < 21; ++r) {
            const int weight = ALL_ROLLS_21[r].weight;
            const float nd = roll_cf[r * expanded_cci] / weight;
            const float dt = roll_cf[r * expanded_cci + 2] / weight;
            details->nd_player_rolls[r].cubeful_equity = is_money ? -nd
                : mwc2eq(1.0f - nd, cube.match.away1, cube.match.away2,
                         cube.cube_value, cube.match.is_crawford);
            details->dt_player_rolls[r].cubeful_equity = is_money ? -2.0f * dt
                : mwc2eq(1.0f - dt, cube.match.away1, cube.match.away2,
                         aciCubePos[1].cube_value, cube.match.is_crawford);
        }
    } else if (details) {
        const int initial_cube = aciCubePos[0].cube_value;
        settle_opponent_rolls(details->nd_player_rolls[first_roll], 0,
                              initial_cube, aci, arCf, roll_cf, cci, expanded_cci);
        settle_opponent_rolls(details->dt_player_rolls[first_roll], 4,
                              initial_cube, aci, arCf, roll_cf, cci, expanded_cci);
    }
    if (all_dead) {
        // Derive dead-node equities from the node probs so the value is
        // bit-identical whether computed locally or served from the shared
        // cache (the two accumulation orders differ in the last ulp).
        for (int i = 0; i < cci; ++i) {
            arCubeful[i] = (aciCubePos[i].cube_value <= 0)
                ? 0.0f : cubeless_value(probs_final, aciCubePos[i]);
        }
    }
    if (can_cache) {
        g_cubeful_eval_cache.put(key, fp, board, plies, cci, fTop, arCubeful, probs_final);
        if (ctx.checker && plies == 2 && cci == 4)
            ctx.checker->put(key, fp, board, arCubeful, probs_final);
    }
    if (shared_reservation) {
        shared_cache->publish(shared_reservation, probs_final);
    }
}

// 1-ply pre-roll cubeful evaluation: one NN evaluation shared across all
// cube states. Only an explicitly fixed root skips the roller's cube decision.
void eval_pre_roll_1ply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    float* out, bool fixed_root,     // normalized pre-roll equity per cube
    std::array<float, NUM_OUTPUTS>* probs_out,
    int pinned = -1)
{
    Board flipped = flip(board);
    bool race = is_race(board);

    GameResult result = check_game_over(flipped);
    std::array<float, NUM_OUTPUTS> pre_roll_probs, raw_probs;
    bool terminal = (result != GameResult::NOT_OVER);
    if (terminal) {
        pre_roll_probs = invert_probs(terminal_probs(result));
    } else {
        auto post_probs = pinned_post_probs(strategy, flipped, race, pinned);
        raw_probs = pre_roll_probs = invert_probs(post_probs);
        clamp_probs_to_board(pre_roll_probs, board);
    }
    auto reported_probs = pre_roll_probs;

    for (int i = 0; i < n_cubes; ++i) {
        const CubeInfo& cube = cubes[i];
        if (terminal) {
            out[i] = -post_move_cubeful_equity_1ply(terminal_probs(result),
                flip_cube_perspective(cube), 0.0f, result);
            continue;
        }
        if (fitted_cube_vig_supported(cube, strategy.cube_vig_model())) {
            if (pinned >= 0) {
                raw_probs = invert_probs(strategy.evaluate_probs(flipped, race));
                pinned = -1; // remaining fits share the canonical evaluation
            }
            reported_probs = raw_probs;
            const auto cd = evaluate_cube_vig_1ply(board, reported_probs, cube, strategy, -1.f);
            out[i] = fixed_root ? cd.equity_nd : cd.optimal_equity;
        } else {
            const float x = resolve_cube_x_local(pre_roll_probs, cube, board, race, strategy.cube_vig_model());
            out[i] = fixed_root ? cl2cf(pre_roll_probs, cube, x)
                                : cube_decision_1ply(pre_roll_probs, cube, x).optimal_equity;
        }
    }
    if (probs_out) *probs_out = reported_probs;
}

} // namespace

// ======================== Public API ========================

void clear_cubeful_eval_cache() {
    g_cubeful_eval_cache.clear();
}

uint64_t cube_state_fingerprint(const CubeInfo* cubes, int n) {
    uint64_t fp = 0xcbf29ce484222325ULL;
    for (int i = 0; i < n; ++i) fp = cube_fp_one(fp, cubes[i]);
    return fp;
}

// A shallow race has few replies to evaluate. Bound the cost of waking
// pool workers while leaving deeper searches and serial rollout trials alone.
static int root_roll_threads(const Board& board, int plies, int threads) {
#if defined(__linux__)
    constexpr int race_threads = 1;
    if (plies == 2 && threads > race_threads && is_race(board)) return race_threads;
#endif
    return threads;
}

static void cubeful_equity_nply_multi_impl(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    float* out,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter,
    bool fTop,
    std::array<float, NUM_OUTPUTS>* probs_out,
    bool deep_prefilter,
    const Board* root_board, CheckerSubtrees* checker = nullptr)
{
    (void)filter;  // candidate selection inside the tree is single-pick
    if (n_cubes <= 0) return;
    if (n_cubes > EVAL_MAX_CCI) n_cubes = EVAL_MAX_CCI;
    const int pinned = root_board ? strategy.root_pin_for(*root_board) : -1;

    if (n_plies <= 1) {
        eval_pre_roll_1ply_multi(board, cubes, n_cubes, strategy, out, fTop, probs_out, pinned);
        return;
    }

    CubeInfo aciCubePos[EVAL_MAX_CCI];
    for (int i = 0; i < n_cubes; ++i) aciCubePos[i] = cubes[i];

    n_threads = root_roll_threads(board, n_plies, n_threads);
    EvalCtx ctx{&strategy, move_filter, n_plies, n_threads, deep_prefilter};
    ctx.pinned_nn = pinned;
    ctx.checker = checker;
    const bool allow_parallel = n_threads > 1 && n_plies >= 2;
    float arCubeful[EVAL_MAX_CCI];
    cubeful_eval_recursive(board, aciCubePos, n_cubes, ctx, n_plies, fTop,
                   arCubeful, probs_out, allow_parallel);

    for (int i = 0; i < n_cubes; ++i) {
        if (cubes[i].is_money()) {
            out[i] = arCubeful[i];
        } else {
            out[i] = mwc2eq(arCubeful[i], cubes[i].match.away1, cubes[i].match.away2,
                            cubes[i].cube_value, cubes[i].match.is_crawford);
        }
    }
}

void cubeful_equity_nply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    float* out,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter,
    bool fTop,
    std::array<float, NUM_OUTPUTS>* probs_out,
    bool deep_prefilter,
    const Board* root_board)
{
    cubeful_equity_nply_multi_impl(
        board, cubes, n_cubes, strategy, n_plies, out, filter, n_threads,
        move_filter, fTop, probs_out, deep_prefilter, root_board);
}

std::vector<CubefulProbsAndEquity> cubeful_checker_endpoints_nply(
    const Board& before, const std::vector<Board>& endpoints, const CubeInfo& cube,
    const Strategy& strategy, int plies, int threads)
{
    const int count = static_cast<int>(endpoints.size());
    const bool split_rolls = plies == 4 && count >= 2 && threads >= 8 && threads <= 21;
    // Long 4P endpoints can finish their 21 rolls sooner with at least two
    // lanes each. All concurrent endpoint groups share the same thread budget.
    const int workers = split_rolls ? std::min(count, threads / 2)
                                    : std::clamp(threads, 1, std::max(count, 1));
    const int roll_threads = split_rolls ? threads / workers
                                         : (count == 1 ? std::min(threads, 21) : 1);
    std::vector<CubefulProbsAndEquity> results(count);
    std::vector<std::exception_ptr> errors(count);
    std::unique_ptr<CheckerSubtrees> cache;
    if (workers > 1 && plies == 4) cache = std::make_unique<CheckerSubtrees>();
    std::atomic<int> next{0};
    multipy_parallel_run(workers, [&] {
        for (int i = next.fetch_add(1, std::memory_order_relaxed); i < count;
             i = next.fetch_add(1, std::memory_order_relaxed)) {
            try {
                auto& result = results[i];
                cubeful_equity_nply_multi_impl(
                    flip(endpoints[i]), &cube, 1, strategy, plies, &result.equity,
                    MoveFilters::TINY, roll_threads, nullptr, false, &result.probs,
                    false, &before, cache.get());
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    });
    for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }
    return results;
}

static void cube_decision_nply_multi_impl(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    CubeDecision* out,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter,
    bool deep_prefilter, std::array<float, NUM_OUTPUTS>* probs_out,
    TwoPlyDetails* details = nullptr)
{
    (void)filter;  // candidate selection inside the tree is single-pick
    if (n_cubes <= 0) return;
    if (n_cubes > EVAL_MAX_CCI / 2) n_cubes = EVAL_MAX_CCI / 2;
    if (n_plies <= 1) {
        // A fitted cube action always prices both branches with the canonical
        // endpoint network. The ordinary root pin applies to other evaluators.
        if (n_cubes == 1 && fitted_cube_vig_supported(cubes[0], strategy.cube_vig_model())) {
            auto probs = invert_probs(strategy.evaluate_probs(flip(board), is_race(board)));
            out[0] = evaluate_cube_vig_1ply(board, probs, cubes[0], strategy, -1.f);
            if (probs_out) *probs_out = probs;
            return;
        }
        // 1-ply path: pre-roll probs ONCE (shared), then Janowski per cube.
        int pinned = strategy.root_pin_for(board);
        Board flipped = flip(board);
        bool race = is_race(board);
        auto post_probs = pinned_post_probs(strategy, flipped, race, pinned);
        auto raw_probs = invert_probs(post_probs);
        auto pre_roll_probs = raw_probs;
        clamp_probs_to_board(pre_roll_probs, board);
        auto reported_probs = pre_roll_probs;
        for (int i = 0; i < n_cubes; ++i) {
            if (fitted_cube_vig_supported(cubes[i], strategy.cube_vig_model())) {
                if (pinned >= 0) {
                    raw_probs = invert_probs(strategy.evaluate_probs(flipped, race));
                    pinned = -1;
                }
                reported_probs = raw_probs;
                out[i] = evaluate_cube_vig_1ply(board, reported_probs, cubes[i], strategy, -1.f);
            } else {
                const float x = resolve_cube_x_local(pre_roll_probs, cubes[i], board, race, strategy.cube_vig_model());
                out[i] = cube_decision_1ply(pre_roll_probs, cubes[i], x);
            }
        }
        if (probs_out) *probs_out = reported_probs;
        return;
    }

    int n_states = 2 * n_cubes;
    CubeInfo aciCubePos[3 * EVAL_MAX_CCI / 2];
    for (int i = 0; i < n_cubes; ++i) {
        aciCubePos[2 * i]     = cubes[i];
        aciCubePos[2 * i + 1] = cubes[i];
        if (cubes[i].max_cube_value > 1 && cube_is_dead(cubes[i])) continue;
        CubeInfo& take = aciCubePos[2 * i + 1];
        take.cube_value *= 2;
        take.owner = CubeOwner::OPPONENT;
        if (cubes[i].max_cube_value > 0 && can_beaver(cubes[i])) {
            aciCubePos[n_states] = take;
            aciCubePos[n_states++].cube_value *= 2;
        }
    }

    n_threads = root_roll_threads(board, n_plies, n_threads);
    EvalCtx ctx{&strategy, move_filter, n_plies, n_threads, deep_prefilter};
    ctx.pinned_nn = strategy.root_pin_for(board);
    const bool allow_parallel = n_threads > 1 && n_plies >= 2;
    float arCubeful[3 * EVAL_MAX_CCI / 2];
    cubeful_eval_recursive(board, aciCubePos, n_states, ctx, n_plies, /*fTop=*/true,
                   arCubeful, probs_out, allow_parallel, details);
    // A frozen branch is a fixed-stake wager on the six outcomes. An exact
    // bearoff lookup supplies those probabilities whenever it is available.
    const bool has_frozen_branch = std::any_of(aciCubePos, aciCubePos + n_states,
        [](const CubeInfo& ci) { return ci.max_cube_value > 1 && cube_is_dead(ci); });
    std::array<float, NUM_OUTPUTS> fixed_probs;
    auto& reported = probs_out ? *probs_out : fixed_probs;
    if ((probs_out || has_frozen_branch) && exact_bearoff_pre_roll(strategy, board, reported)
            && has_frozen_branch) {
        for (int i = 0; i < n_states; ++i) {
            const auto& ci = aciCubePos[i];
            if (ci.max_cube_value > 1 && cube_is_dead(ci))
                arCubeful[i] = cubeless_value(reported, ci);
        }
    }

    // Unpack per-branch decisions — identical to cube_decision_nply_multi.
    int next_beaver = 2 * n_cubes;
    for (int i = 0; i < n_cubes; ++i) {
        const CubeInfo& cube = cubes[i];
        float nd_raw = arCubeful[2 * i];
        float dt_raw = arCubeful[2 * i + 1];
        bool is_money = cube.is_money();

        CubeDecision result = {};

        if (is_money) {
            result.equity_nd = nd_raw;
            float actual_dt = 2.0f * dt_raw;
            result.equity_dp = 1.0f;

            result.equity_dt = actual_dt;
            if (can_beaver(cube)) {
                const float beaver = cube.max_cube_value > 0
                    ? 4.0f * arCubeful[next_beaver++] : 2.0f * actual_dt;
                if (beaver < actual_dt) {
                    result.equity_dt = beaver;
                    result.is_beaver = beaver <= result.equity_dp;
                }
            }
        } else {
            int away1 = cube.match.away1;
            int away2 = cube.match.away2;
            int cv = cube.cube_value;
            bool craw = cube.match.is_crawford;
            float dp_m = dp_mwc(away1, away2, cv, craw);
            result.equity_nd = mwc2eq(nd_raw, away1, away2, cv, craw);
            result.equity_dt = mwc2eq(dt_raw, away1, away2, cv, craw);
            result.equity_dp = mwc2eq(dp_m,   away1, away2, cv, craw);
        }

        bool player_can_double = can_double(cube);
        bool auto_double = (!is_money && !cube.match.is_crawford &&
                            player_can_double &&
                            cube.match.away1 > 1 && cube.match.away2 == 1);

        if (!player_can_double) {
            result.should_double = false;
            result.should_take = true;
            result.optimal_equity = result.equity_nd;
            if (cube.max_cube_value > 1 && cube_is_dead(cube)) {
                result.equity_dt = result.equity_nd;
                if (details) details->dt_player_rolls = details->nd_player_rolls;
            }
        } else if (is_money) {
            float best_double = std::min(result.equity_dt, result.equity_dp);
            result.should_double = (best_double > result.equity_nd);
            result.should_take = (result.equity_dt <= result.equity_dp);
            result.optimal_equity = result.should_double
                ? std::min(result.equity_dt, result.equity_dp)
                : result.equity_nd;
        } else if (auto_double) {
            float dt_m = dt_raw;
            float dp_m_val = dp_mwc(cube.match.away1, cube.match.away2,
                                    cube.cube_value, cube.match.is_crawford);
            result.should_double = true;
            result.should_take = (dt_m <= dp_m_val);
            result.optimal_equity = std::min(result.equity_dt, result.equity_dp);
        } else {
            float nd_m = nd_raw;
            float dt_m = dt_raw;
            float dp_m_val = dp_mwc(cube.match.away1, cube.match.away2,
                                    cube.cube_value, cube.match.is_crawford);
            float best_double = std::min(dt_m, dp_m_val);
            result.should_double = (best_double > nd_m);
            result.should_take = (dt_m <= dp_m_val);
            result.optimal_equity = result.should_double
                ? std::min(result.equity_dt, result.equity_dp)
                : result.equity_nd;
        }

        out[i] = result;
    }
}

void cube_decision_nply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    CubeDecision* out,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter,
    bool deep_prefilter)
{
    cube_decision_nply_multi_impl(
        board, cubes, n_cubes, strategy, n_plies, out, filter, n_threads,
        move_filter, deep_prefilter, nullptr);
}

// Cubeless N-ply evaluation through the cubeful evaluation engine
// (cube_eval.cpp): a single dead cube (cube_value=1, max_cube_value=1)
// makes cl2cf bypass Janowski everywhere and interior picks reduce to
// cubeless 1-ply equity, so the tree is exactly a cubeless N-ply
// evaluation of flip(board); its accumulated probs, inverted, are the
// post-move probs of `board`'s mover. Mirrors the dead-cube paths the
// rollout trial loop uses for cubeless move selection and truncation.
static std::array<float, NUM_OUTPUTS> cubeless_post_probs(
    const Board& board, const Board& pre_move_board, int plies, int n_threads,
    bool deep_prefilter, const Strategy& base, const BearoffDB* db,
    const Strategy* move_prefilter)
{
    // Exact-DB short-circuit and 1-ply base case mirror the recursion's.
    if (db && db->is_bearoff(board)) {
        auto probs = db->lookup_probs(board, /*post_move=*/true);
        clamp_probs_to_board(probs, board);
        return probs;
    }
    if (plies <= 1) {
        auto probs = base.evaluate_probs(board, pre_move_board);
        clamp_probs_to_board(probs, board);
        return probs;
    }
    GameResult result = check_game_over(board);
    if (result != GameResult::NOT_OVER) {
        return terminal_probs(result);
    }

    static const CubeInfo dead = [] {
        CubeInfo c;
        c.cube_value = 1;
        c.max_cube_value = 1;
        return c;
    }();
    float cf_unused;
    std::array<float, NUM_OUTPUTS> tree_probs{};
    cubeful_equity_nply_multi_impl(
        flip(board), &dead, 1, base, plies, &cf_unused,
        MoveFilters::TINY, n_threads,
        move_prefilter,
        /*fTop=*/false, &tree_probs, deep_prefilter, &pre_move_board);
    auto probs = invert_probs(tree_probs);
    clamp_probs_to_board(probs, board);
    return probs;
}

std::array<float, NUM_OUTPUTS> MultiPlyStrategy::cubeless_tree_probs(
    const Board& board, const Board& pre_move_board,
    int plies, int n_threads, bool deep_prefilter) const
{
    return cubeless_post_probs(board, pre_move_board, plies, n_threads, deep_prefilter,
                                      *base_, bearoff_db_, move_prefilter_.get());
}

CubeDecision cube_decision_nply(
    const Board& board, const CubeInfo& cube, const Strategy& strategy,
    int n_plies, const MoveFilter& filter, int n_threads,
    const Strategy* move_filter, std::array<float, NUM_OUTPUTS>* probs_out)
{
    CubeDecision result{};
    cube_decision_nply_multi_impl(board, &cube, 1, strategy, n_plies, &result,
        filter, n_threads, move_filter, false, probs_out);
    return result;
}

CubeDecision cube_decision_nply_with_details(
    const Board& board, const CubeInfo& cube, const Strategy& strategy,
    int n_plies, const MoveFilter& filter, int n_threads, TwoPlyDetails& details,
    const Strategy* move_filter, std::array<float, NUM_OUTPUTS>* probs_out)
{
    details.nd_player_rolls.clear();
    details.dt_player_rolls.clear();
    CubeDecision result{};
    cube_decision_nply_multi_impl(board, &cube, 1, strategy, n_plies, &result,
        filter, n_threads, move_filter, false, probs_out, &details);
    return result;
}

void set_nply_bifurcation_policy(int policy, float margin) {
    const int clamped = std::clamp(policy, 0, 3);
    g_nply_bifurcation_policy.store(clamped, std::memory_order_relaxed);
    g_nply_bifurcation_margin.store(std::max(0.0f, margin), std::memory_order_relaxed);
    g_nply_bifurcation_epoch.fetch_add(1, std::memory_order_relaxed);
}

int get_nply_bifurcation_policy() {
    return g_nply_bifurcation_policy.load(std::memory_order_relaxed);
}

float get_nply_bifurcation_margin() {
    return g_nply_bifurcation_margin.load(std::memory_order_relaxed);
}

} // namespace bgbot
