// SPDX-License-Identifier: MPL-2.0
#pragma once

#include "bearoff.h"
#include "cube.h"
#include "cube_vig_ridge.h"
#include "hybrid_nnue.h"
#include "neural_net.h"
#include <algorithm>
#include <typeinfo>

namespace bgbot {

inline uint32_t rollout_board_hash(const Board& board) {
    uint32_t hash = 2166136261u;
    for (int point : board) hash = (hash ^ static_cast<uint32_t>(point)) * 16777619u;
    return hash ^ (hash >> 16);
}

// S11 ranks siblings using a delta from the first nonterminal candidate of
// that roll. Only the canonical endpoint's dense NN result and cube fit
// may be reused across rolls. The control variate needs dense winner probs.
inline void fitted_rollout_vr_rolls(
    const BackgameAwarePairStrategy& model, const Board& board,
    const std::array<std::vector<Board>, 21>& candidates, const CubeInfo& cube,
    std::array<int, 21>& picks, std::array<std::array<float, NUM_OUTPUTS>, 21>& probs)
{
    using Probs = std::array<float, NUM_OUTPUTS>;
    struct Endpoint {
        const Board* board = nullptr;
        int net;
        Probs dense;
        FittedCubeVig fit;
    };
    std::array<Endpoint, 256> cache;
    const auto next = flip_cube_perspective(cube);
    const bool can_offer = can_double(next);
    const int parent_net = model.nn_index_for(board);
    thread_local std::vector<double> equities;
    thread_local std::vector<Probs> mover;
    thread_local std::vector<float> values;
    auto slot = [&](const Board& b) -> Endpoint& {
        return cache[rollout_board_hash(b) & (cache.size() - 1)];
    };
    for (size_t roll = 0; roll < candidates.size(); ++roll) {
        const auto& moves = candidates[roll];
        int best = moves.empty() ? -1 : 0;
        if (moves.size() > 1) {
            equities.resize(moves.size());
            mover.resize(moves.size());
            values.resize(moves.size());
            model.batch_evaluate_candidates_equity_probs(moves, board, equities.data(), mover.data());
            for (size_t i = 0; i < moves.size(); ++i) {
                const auto& end = moves[i];
                auto& e = slot(end);
                if (!e.board || *e.board != end) {
                    e.board = &end;
                    e.net = model.nn_index_for(end);
                    const auto result = check_game_over(end);
                    e.dense = result == GameResult::NOT_OVER
                        ? model.probs_with_nn(end, e.net) : terminal_probs(result);
                    e.fit = fitted_cube_vig(flip(end), invert_probs(e.dense), next, model, can_offer);
                    if (!can_offer) e.fit.decision.optimal_equity = e.fit.decision.equity_nd;
                }
                auto& p = mover[i];
                clamp_probs_to_board(p, end);
                if (e.fit.exact_outcome) p = terminal_probs(static_cast<GameResult>(-e.fit.exact_outcome));
                values[i] = fitted_checker_equity(end, cube, cube_vig_cubeless(p, cube), e.fit);
            }
            best = pick_best_with_tiebreak(values.data(), mover.data(), static_cast<int>(moves.size()));
        }
        picks[roll] = best;
        const auto& chosen = best < 0 ? board : moves[best];
        const auto& entry = slot(chosen);
        probs[roll] = entry.board && *entry.board == chosen && entry.net == parent_net
            ? entry.dense : model.evaluate_probs(chosen, board);
        clamp_probs_to_board(probs[roll], chosen);
    }
}

inline void fitted_rollout_vr_rolls_hybrid(
    const HybridFunnelStrategy& model, const Board& board,
    const std::array<std::vector<Board>, 21>& candidates, const CubeInfo& cube,
    std::array<int, 21>& picks, std::array<std::array<float, NUM_OUTPUTS>, 21>& probs)
{
    using Probs = std::array<float, NUM_OUTPUTS>;
    const auto next = flip_cube_perspective(cube);
    const bool can_offer = can_double(next);
    const bool pre_race = is_race(board);
    const int parent_head = pre_race ? -1 : model.head_for_contact(board);

    bool has_race_base = false, has_cont_base = false, has_bg_base = false, has_pass = false;
    alignas(32) float race_stem[1024], race_inp[160];
    alignas(32) float cont_stem[1024], cont_inp[160];
    alignas(32) float bg_stem[1024], bg_inp[160];
    Probs pass_probs{};

    // Deduplicate all unique post-move endpoints across the 21-roll fan (typically ~150-230 unique boards)
    std::array<int, 1024> ht;
    ht.fill(-1);
    thread_local std::vector<const Board*> uniq_b;
    thread_local std::vector<Probs> uniq_mover;
    thread_local std::vector<float> uniq_val;
    thread_local std::vector<int> fan_uids;
    uniq_b.clear();
    fan_uids.clear();

    for (size_t roll = 0; roll < candidates.size(); ++roll) {
        const auto& moves = candidates[roll];
        for (size_t i = 0; i < moves.size(); ++i) {
            const Board& end = moves[i];
            uint32_t slot = rollout_board_hash(end) & 1023u;
            int uid = -1;
            while (ht[slot] >= 0) {
                const int cand_uid = ht[slot];
                if (*uniq_b[cand_uid] == end) { uid = cand_uid; break; }
                slot = (slot + 1u) & 1023u;
            }
            if (uid < 0) {
                uid = static_cast<int>(uniq_b.size());
                uniq_b.push_back(&end);
                if (uid < 900) ht[slot] = uid;
            }
            fan_uids.push_back(uid);
        }
    }

    const int U = static_cast<int>(uniq_b.size());
    uniq_mover.resize(U);
    uniq_val.resize(U);

    const bool bg_ok = (!model.has_backgame_net() ||
                        (!model.backgame_net().is_quantized() && model.backgame_net().stem_pairs() <= 256));
    if (U > 0 && bg_ok &&
        !model.race_net().is_quantized() && !model.contact_net().is_quantized() &&
        model.race_net().stem_pairs() <= 256 && model.contact_net().stem_pairs() <= 256)
    {
        alignas(32) float h0_tile[32][256];
        Probs canon_tile[32];
        int race_slots[32], race_uids[32];
        int cont_slots[32], cont_uids[32], cont_canon_h[32];

        const bool parent_bg = (parent_head >= 0 && model.is_backgame_head(parent_head));
        const HybridNNUENet& parent_cnet = parent_bg ? model.backgame_net() : model.contact_net();
        const int parent_local_h = (parent_head >= 0) ? model.local_head_for(parent_head) : 0;
        const auto ensure_sub_base = [&](bool want_bg) -> std::pair<float*, float*> {
            if (want_bg) {
                if (!has_bg_base) {
                    model.backgame_net().save_stem_base(board, bg_stem, bg_inp, false);
                    has_bg_base = true;
                }
                return {bg_stem, bg_inp};
            }
            if (!has_cont_base) {
                model.contact_net().save_stem_base(board, cont_stem, cont_inp, false);
                has_cont_base = true;
            }
            return {cont_stem, cont_inp};
        };

        for (int ts = 0; ts < U; ts += 32) {
            const int te = (ts + 32 < U) ? (ts + 32) : U;
            int n_race = 0, n_cont = 0;

            for (int u = ts; u < te; ++u) {
                const int sk = u - ts;
                const Board& end = *uniq_b[u];
                const auto result = check_game_over(end);
                if (result != GameResult::NOT_OVER) {
                    const Probs tp = terminal_probs(result);
                    uniq_mover[u] = tp;
                    auto fit = fitted_cube_vig(flip(end), invert_probs(tp), next, model, can_offer);
                    if (!can_offer) fit.decision.optimal_equity = fit.decision.equity_nd;
                    if (fit.exact_outcome) uniq_mover[u] = terminal_probs(static_cast<GameResult>(-fit.exact_outcome));
                    uniq_val[u] = fitted_checker_equity(end, cube, cube_vig_cubeless(uniq_mover[u], cube), fit, can_offer);
                } else if (is_race(end)) {
                    if (!has_race_base) {
                        model.race_net().save_stem_base(board, race_stem, race_inp, false);
                        has_race_base = true;
                    }
                    model.race_net().forward_board_delta(
                        end, board, race_stem, race_inp, 0, false, nullptr, nullptr, h0_tile[sk]);
                    race_slots[n_race] = sk;
                    race_uids[n_race++] = u;
                } else if (!model.has_backgame_net()) {
                    auto [st_p, in_p] = ensure_sub_base(false);
                    int ch = 0;
                    model.contact_net().forward_board_delta(
                        end, board, st_p, in_p, parent_head, true, &ch, nullptr, h0_tile[sk]);
                    cont_slots[n_cont] = sk;
                    cont_uids[n_cont] = u;
                    cont_canon_h[n_cont++] = ch;
                } else {
                    const int ch = model.head_for_contact(end);
                    auto [st_p, in_p] = ensure_sub_base(parent_bg);
                    const int eff_local = (parent_head >= 0) ? parent_local_h : model.local_head_for(ch);
                    parent_cnet.forward_board_delta(
                        end, board, st_p, in_p, eff_local, true, nullptr, nullptr, h0_tile[sk]);
                    cont_slots[n_cont] = sk;
                    cont_uids[n_cont] = u;
                    cont_canon_h[n_cont++] = ch;
                }
            }

            int r = 0;
            for (; r + 3 < n_race; r += 4) {
                model.race_net().eval_from_h0_batch4(
                    h0_tile[race_slots[r]], h0_tile[race_slots[r + 1]],
                    h0_tile[race_slots[r + 2]], h0_tile[race_slots[r + 3]],
                    0,
                    uniq_mover[race_uids[r]], uniq_mover[race_uids[r + 1]],
                    uniq_mover[race_uids[r + 2]], uniq_mover[race_uids[r + 3]]);
            }
            for (; r < n_race; ++r) {
                uniq_mover[race_uids[r]] = model.race_net().eval_from_h0_raw(h0_tile[race_slots[r]], 0);
            }
            for (int k = 0; k < n_race; ++k) {
                const int u = race_uids[k];
                const Board& end = *uniq_b[u];
                clamp_probs_to_board(uniq_mover[u], end);
                const Probs canon = uniq_mover[u];
                auto fit = fitted_cube_vig(flip(end), invert_probs(canon), next, model, can_offer);
                if (!can_offer) fit.decision.optimal_equity = fit.decision.equity_nd;
                if (fit.exact_outcome) uniq_mover[u] = terminal_probs(static_cast<GameResult>(-fit.exact_outcome));
                uniq_val[u] = fitted_checker_equity(end, cube, cube_vig_cubeless(uniq_mover[u], cube), fit, can_offer);
            }

            if (n_cont > 0) {
                if (parent_head >= 0) {
                    int k = 0;
                    for (; k + 3 < n_cont; k += 4) {
                        parent_cnet.eval_from_h0_batch4(
                            h0_tile[cont_slots[k]], h0_tile[cont_slots[k + 1]],
                            h0_tile[cont_slots[k + 2]], h0_tile[cont_slots[k + 3]],
                            parent_local_h,
                            uniq_mover[cont_uids[k]], uniq_mover[cont_uids[k + 1]],
                            uniq_mover[cont_uids[k + 2]], uniq_mover[cont_uids[k + 3]]);
                    }
                    for (; k < n_cont; ++k) {
                        uniq_mover[cont_uids[k]] = parent_cnet.eval_from_h0_raw(h0_tile[cont_slots[k]], parent_local_h);
                    }
                    for (int m = 0; m < n_cont; ++m) {
                        const int sk = cont_slots[m];
                        const int u = cont_uids[m];
                        const int ch = cont_canon_h[m];
                        if (ch == parent_head) {
                            canon_tile[sk] = uniq_mover[u];
                        } else if (model.is_backgame_head(ch) == parent_bg) {
                            canon_tile[sk] = parent_cnet.eval_from_h0_raw(h0_tile[sk], model.local_head_for(ch));
                        } else {
                            const bool c_bg = model.is_backgame_head(ch);
                            const HybridNNUENet& cnet = c_bg ? model.backgame_net() : model.contact_net();
                            auto [cst, cinp] = ensure_sub_base(c_bg);
                            canon_tile[sk] = cnet.forward_board_delta(
                                *uniq_b[u], board, cst, cinp, model.local_head_for(ch), false);
                        }
                    }
                } else {
                    for (int m = 0; m < n_cont; ++m) {
                        const int sk = cont_slots[m];
                        const int u = cont_uids[m];
                        const int ch = cont_canon_h[m];
                        const bool c_bg = model.is_backgame_head(ch);
                        if (!c_bg) {
                            uniq_mover[u] = canon_tile[sk] = model.contact_net().eval_from_h0_raw(
                                h0_tile[sk], model.local_head_for(ch));
                        } else {
                            auto [cst, cinp] = ensure_sub_base(true);
                            uniq_mover[u] = canon_tile[sk] = model.backgame_net().forward_board_delta(
                                *uniq_b[u], board, cst, cinp, model.local_head_for(ch), false);
                        }
                    }
                }
                for (int m = 0; m < n_cont; ++m) {
                    const int sk = cont_slots[m];
                    const int u = cont_uids[m];
                    const Board& end = *uniq_b[u];
                    clamp_probs_to_board(uniq_mover[u], end);
                    clamp_probs_to_board(canon_tile[sk], end);
                    auto fit = fitted_cube_vig(flip(end), invert_probs(canon_tile[sk]), next, model, can_offer);
                    if (!can_offer) fit.decision.optimal_equity = fit.decision.equity_nd;
                    if (fit.exact_outcome) uniq_mover[u] = terminal_probs(static_cast<GameResult>(-fit.exact_outcome));
                    uniq_val[u] = fitted_checker_equity(end, cube, cube_vig_cubeless(uniq_mover[u], cube), fit, can_offer);
                }
            }
        }
    } else {
        for (int u = 0; u < U; ++u) {
            const Board& end = *uniq_b[u];
            const auto result = check_game_over(end);
            Probs canon{};
            if (result != GameResult::NOT_OVER) {
                uniq_mover[u] = canon = terminal_probs(result);
            } else if (is_race(end)) {
                if (!has_race_base) {
                    model.race_net().save_stem_base(board, race_stem, race_inp, false);
                    has_race_base = true;
                }
                uniq_mover[u] = model.race_net().forward_board_delta(end, board, race_stem, race_inp, 0, false);
                clamp_probs_to_board(uniq_mover[u], end);
                canon = uniq_mover[u];
            } else if (!model.has_backgame_net()) {
                if (!has_cont_base) {
                    model.contact_net().save_stem_base(board, cont_stem, cont_inp, false);
                    has_cont_base = true;
                }
                uniq_mover[u] = model.contact_net().forward_board_delta(
                    end, board, cont_stem, cont_inp, parent_head, true, nullptr, &canon);
                clamp_probs_to_board(uniq_mover[u], end);
                clamp_probs_to_board(canon, end);
            } else {
                const int ch = model.head_for_contact(end);
                const int mh = (parent_head >= 0) ? parent_head : ch;
                uniq_mover[u] = model.probs_with_contact_head(end, mh);
                canon = (ch == mh) ? uniq_mover[u] : model.probs_with_contact_head(end, ch);
            }
            auto fit = fitted_cube_vig(flip(end), invert_probs(canon), next, model, can_offer);
            if (!can_offer) fit.decision.optimal_equity = fit.decision.equity_nd;
            if (fit.exact_outcome) uniq_mover[u] = terminal_probs(static_cast<GameResult>(-fit.exact_outcome));
            uniq_val[u] = fitted_checker_equity(end, cube, cube_vig_cubeless(uniq_mover[u], cube), fit, can_offer);
        }
    }

    thread_local std::vector<Probs> mover_vec;
    thread_local std::vector<float> values;
    size_t fan_off = 0;
    for (size_t roll = 0; roll < candidates.size(); ++roll) {
        const auto& moves = candidates[roll];
        if (moves.empty()) {
            picks[roll] = -1;
            if (!has_pass) {
                pass_probs = model.evaluate_probs(board, board);
                clamp_probs_to_board(pass_probs, board);
                has_pass = true;
            }
            probs[roll] = pass_probs;
            continue;
        }
        const size_t nm = moves.size();
        mover_vec.resize(nm);
        values.resize(nm);
        for (size_t i = 0; i < nm; ++i) {
            const int uid = fan_uids[fan_off + i];
            mover_vec[i] = uniq_mover[uid];
            values[i] = uniq_val[uid];
        }
        fan_off += nm;
        const int best = nm == 1 ? 0 :
            pick_best_with_tiebreak(values.data(), mover_vec.data(), static_cast<int>(nm));
        picks[roll] = best;
        probs[roll] = mover_vec[best];
    }
}

// All 21 rolls have the same pre-move routing board. Static cube-aware play
// follows the first live cube, and VR needs that winner's probabilities.
inline bool try_rollout_vr_rolls(
    const Strategy& base, const BearoffDB* db, const Board& board,
    const std::array<std::vector<Board>, 21>& candidates,
    const CubeInfo* cubes, int n_cubes, float cube_x, std::array<int, 21>& picks,
    std::array<std::array<float, NUM_OUTPUTS>, 21>& probs)
{
    if (!cubes || n_cubes == 0) return false;
    const bool is_s11 = (typeid(base) == typeid(BackgameAwarePairStrategy));
    const bool is_s12 = (!is_s11 && typeid(base) == typeid(HybridFunnelStrategy));
    if (!is_s11 && !is_s12) return false;
    if (check_game_over(board) != GameResult::NOT_OVER) return false;
    // The opponent cannot move home on our roll. If already home, delegate
    // the entire fan, including mixed NN/database boundary rolls.
    if (db && board[0] == 0 &&
        std::none_of(board.begin() + 1, board.begin() + 19, [](int n) { return n < 0; }))
        return false;

    if (is_s12) {
        const auto& model = static_cast<const HybridFunnelStrategy&>(base);
        if (fitted_cube_vig_supported(cubes[0], base.cube_vig_model())) {
            fitted_rollout_vr_rolls_hybrid(model, board, candidates, cubes[0], picks, probs);
            return true;
        }
        for (int c = 1; c < n_cubes; ++c)
            if (fitted_cube_vig_supported(cubes[c], base.cube_vig_model())) return false;

        const bool pre_race = is_race(board);
        const int parent_head = pre_race ? -1 : model.head_for_contact(board);
        bool has_race_base = false, has_cont_base = false, has_pass = false;
        alignas(32) float race_stem[1024], race_inp[160];
        alignas(32) float cont_stem[1024], cont_inp[160];
        std::array<float, NUM_OUTPUTS> pass{};

        std::array<int, 1024> ht;
        ht.fill(-1);
        thread_local std::vector<const Board*> uniq_b;
        thread_local std::vector<std::array<float, NUM_OUTPUTS>> uniq_p;
        thread_local std::vector<float> uniq_v;
        thread_local std::vector<int> fan_uids;
        uniq_b.clear();
        fan_uids.clear();

        for (size_t roll = 0; roll < candidates.size(); ++roll) {
            const auto& moves = candidates[roll];
            for (size_t i = 0; i < moves.size(); ++i) {
                const Board& end = moves[i];
                uint32_t slot = rollout_board_hash(end) & 1023u;
                int uid = -1;
                while (ht[slot] >= 0) {
                    const int cand_uid = ht[slot];
                    if (*uniq_b[cand_uid] == end) { uid = cand_uid; break; }
                    slot = (slot + 1u) & 1023u;
                }
                if (uid < 0) {
                    uid = static_cast<int>(uniq_b.size());
                    uniq_b.push_back(&end);
                    if (uid < 900) ht[slot] = uid;
                }
                fan_uids.push_back(uid);
            }
        }

        const int U = static_cast<int>(uniq_b.size());
        uniq_p.resize(U);
        uniq_v.resize(U);

        if (U > 0 && !model.race_net().is_quantized() && !model.contact_net().is_quantized() &&
            model.race_net().stem_pairs() <= 256 && model.contact_net().stem_pairs() <= 256)
        {
            alignas(32) float h0_tile[32][256];
            int race_slots[32], race_uids[32];
            int cont_slots[32], cont_uids[32], cont_heads[32];

            for (int ts = 0; ts < U; ts += 32) {
                const int te = (ts + 32 < U) ? (ts + 32) : U;
                int n_race = 0, n_cont = 0;
                for (int u = ts; u < te; ++u) {
                    const int sk = u - ts;
                    const Board& end = *uniq_b[u];
                    const auto result = check_game_over(end);
                    if (result != GameResult::NOT_OVER) {
                        uniq_p[u] = terminal_probs(result);
                        clamp_probs_to_board(uniq_p[u], end);
                        uniq_v[u] = post_move_cubeful_equity_1ply(uniq_p[u], cubes[0], cube_x, result);
                    } else if (is_race(end)) {
                        if (!has_race_base) {
                            model.race_net().save_stem_base(board, race_stem, race_inp, false);
                            has_race_base = true;
                        }
                        model.race_net().forward_board_delta(
                            end, board, race_stem, race_inp, 0, false, nullptr, nullptr, h0_tile[sk]);
                        race_slots[n_race] = sk;
                        race_uids[n_race++] = u;
                    } else {
                        if (!has_cont_base) {
                            model.contact_net().save_stem_base(board, cont_stem, cont_inp, false);
                            has_cont_base = true;
                        }
                        int ch = parent_head;
                        model.contact_net().forward_board_delta(
                            end, board, cont_stem, cont_inp, parent_head, false,
                            (parent_head < 0) ? &ch : nullptr, nullptr, h0_tile[sk]);
                        cont_slots[n_cont] = sk;
                        cont_uids[n_cont] = u;
                        cont_heads[n_cont++] = ch;
                    }
                }

                int r = 0;
                for (; r + 3 < n_race; r += 4) {
                    model.race_net().eval_from_h0_batch4(
                        h0_tile[race_slots[r]], h0_tile[race_slots[r + 1]],
                        h0_tile[race_slots[r + 2]], h0_tile[race_slots[r + 3]],
                        0,
                        uniq_p[race_uids[r]], uniq_p[race_uids[r + 1]],
                        uniq_p[race_uids[r + 2]], uniq_p[race_uids[r + 3]]);
                }
                for (; r < n_race; ++r) {
                    uniq_p[race_uids[r]] = model.race_net().eval_from_h0_raw(h0_tile[race_slots[r]], 0);
                }
                for (int k = 0; k < n_race; ++k) {
                    const int u = race_uids[k];
                    const Board& end = *uniq_b[u];
                    clamp_probs_to_board(uniq_p[u], end);
                    uniq_v[u] = post_move_cubeful_equity_1ply(uniq_p[u], cubes[0], cube_x, GameResult::NOT_OVER);
                }

                if (n_cont > 0) {
                    if (parent_head >= 0) {
                        int k = 0;
                        for (; k + 3 < n_cont; k += 4) {
                            model.contact_net().eval_from_h0_batch4(
                                h0_tile[cont_slots[k]], h0_tile[cont_slots[k + 1]],
                                h0_tile[cont_slots[k + 2]], h0_tile[cont_slots[k + 3]],
                                parent_head,
                                uniq_p[cont_uids[k]], uniq_p[cont_uids[k + 1]],
                                uniq_p[cont_uids[k + 2]], uniq_p[cont_uids[k + 3]]);
                        }
                        for (; k < n_cont; ++k) {
                            uniq_p[cont_uids[k]] = model.contact_net().eval_from_h0_raw(h0_tile[cont_slots[k]], parent_head);
                        }
                    } else {
                        for (int m = 0; m < n_cont; ++m) {
                            uniq_p[cont_uids[m]] = model.contact_net().eval_from_h0_raw(h0_tile[cont_slots[m]], cont_heads[m]);
                        }
                    }
                    for (int m = 0; m < n_cont; ++m) {
                        const int u = cont_uids[m];
                        const Board& end = *uniq_b[u];
                        clamp_probs_to_board(uniq_p[u], end);
                        uniq_v[u] = post_move_cubeful_equity_1ply(uniq_p[u], cubes[0], cube_x, GameResult::NOT_OVER);
                    }
                }
            }
        } else {
            for (int u = 0; u < U; ++u) {
                const Board& end = *uniq_b[u];
                const auto result = check_game_over(end);
                auto& p = uniq_p[u];
                if (result != GameResult::NOT_OVER) {
                    p = terminal_probs(result);
                } else if (is_race(end)) {
                    if (!has_race_base) {
                        model.race_net().save_stem_base(board, race_stem, race_inp, false);
                        has_race_base = true;
                    }
                    p = model.race_net().forward_board_delta(end, board, race_stem, race_inp, 0, false);
                } else {
                    if (!has_cont_base) {
                        model.contact_net().save_stem_base(board, cont_stem, cont_inp, false);
                        has_cont_base = true;
                    }
                    p = model.contact_net().forward_board_delta(end, board, cont_stem, cont_inp, parent_head, false);
                }
                clamp_probs_to_board(p, end);
                uniq_v[u] = post_move_cubeful_equity_1ply(p, cubes[0], cube_x, result);
            }
        }

        thread_local std::vector<float> values;
        thread_local std::vector<std::array<float, NUM_OUTPUTS>> outputs;
        size_t fan_off = 0;
        for (size_t roll = 0; roll < candidates.size(); ++roll) {
            const auto& moves = candidates[roll];
            if (moves.empty()) {
                picks[roll] = -1;
                if (!has_pass) {
                    pass = model.evaluate_probs(board, board);
                    clamp_probs_to_board(pass, board);
                    has_pass = true;
                }
                probs[roll] = pass;
                continue;
            }
            const size_t nm = moves.size();
            values.resize(nm);
            outputs.resize(nm);
            for (size_t i = 0; i < nm; ++i) {
                const int uid = fan_uids[fan_off + i];
                outputs[i] = uniq_p[uid];
                values[i] = uniq_v[uid];
            }
            fan_off += nm;
            const int best = nm == 1 ? 0 :
                pick_best_with_tiebreak(values.data(), outputs.data(), static_cast<int>(nm));
            picks[roll] = best;
            probs[roll] = outputs[best];
        }
        return true;
    }

    const auto& model = static_cast<const BackgameAwarePairStrategy&>(base);
    if (fitted_cube_vig_supported(cubes[0], base.cube_vig_model())) {
        fitted_rollout_vr_rolls(model, board, candidates, cubes[0], picks, probs);
        return true;
    }
    for (int c = 1; c < n_cubes; ++c)
        if (fitted_cube_vig_supported(cubes[c], base.cube_vig_model())) return false;
    const int net = model.nn_index_for(board);
    if (net >= BLENDED_SENTINEL_BASE) return false;
    const auto& nn = *model.nn(net);

    thread_local std::vector<float> hidden, inputs, values;
    thread_local std::vector<std::array<float, NUM_OUTPUTS>> outputs;
    hidden.resize(nn.n_hidden());
    inputs.resize(nn.n_inputs());
    const auto save = [&](const auto& encoded) {
        return nn.forward_save_base(encoded.data(), hidden.data(), inputs.data());
    };
    auto pass = net == 0 ? save(compute_tesauro_inputs(board))
                         : save(compute_extended_contact_inputs(board));
    clamp_probs_to_board(pass, board);
    // Different dice can reach the same endpoint. The generating vectors
    // stay immutable for this entire fan, so entries can refer to their boards.
    struct EvaluatedMove {
        const Board* board = nullptr;
        std::array<float, NUM_OUTPUTS> probabilities;
        float value;
    };
    std::array<EvaluatedMove, 256> evaluated;
    for (size_t roll = 0; roll < candidates.size(); ++roll) {
        const auto& moves = candidates[roll];
        if (moves.empty()) {
            picks[roll] = -1;
            probs[roll] = pass;
            continue;
        }
        values.resize(moves.size());
        outputs.resize(moves.size());
        for (size_t i = 0; i < moves.size(); ++i) {
            auto& entry = evaluated[rollout_board_hash(moves[i]) & (evaluated.size() - 1)];
            if (entry.board && *entry.board == moves[i]) {
                outputs[i] = entry.probabilities;
                values[i] = entry.value;
                continue;
            }
            const auto result = check_game_over(moves[i]);
            auto& p = outputs[i];
            p = result == GameResult::NOT_OVER
                ? nn.forward_board_from_base(moves[i], board, hidden.data(), inputs.data())
                : terminal_probs(result);
            clamp_probs_to_board(p, moves[i]);
            values[i] = post_move_cubeful_equity_1ply(p, cubes[0], cube_x, result);
            entry = {&moves[i], p, values[i]};
        }
        const int best = moves.size() == 1 ? 0 :
            pick_best_with_tiebreak(values.data(), outputs.data(), static_cast<int>(moves.size()));
        picks[roll] = best;
        probs[roll] = outputs[best];
    }
    return true;
}

} // namespace bgbot
