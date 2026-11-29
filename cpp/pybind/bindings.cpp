// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "move_arrays.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <mutex>
#include <random>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <thread>
#include <tuple>

#include "bgbot/types.h"
#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/strategy.h"
#include "bgbot/pubeval.h"
#include "bgbot/benchmark.h"
#include "bgbot/game.h"
#include "bgbot/encoding.h"
#include "bgbot/neural_net.h"
#include "bgbot/training.h"
#include "bgbot/multipy.h"
#include "bgbot/rollout.h"
#include "bgbot/cube.h"
#include "bgbot/bearoff.h"

#include "bgbot/cuda_nn.h"

namespace py = pybind11;
using namespace bgbot;

static std::shared_ptr<Strategy> with_bearoff_db(std::shared_ptr<Strategy> strategy,
                                                 const BearoffDB* db) {
    if (!db || !db->is_loaded()) return strategy;
    const auto* wrapped = dynamic_cast<const BearoffStrategy*>(strategy.get());
    if (wrapped && &wrapped->db() == db) return strategy;
    return std::make_shared<BearoffStrategy>(std::move(strategy), db);
}

static BenchmarkResult run_score_benchmarks(const Strategy& strategy,
                                             const std::vector<BenchmarkScenario>& scenarios,
                                             int n_threads) {
    return score_benchmarks(strategy, scenarios, n_threads);
}

// Bridges rollout progress reports to a Python callable.
//
// Progress is reported from the rollout's WORKER threads: the binding releases
// the GIL for the rollout and each reporting thread re-acquires it to call into
// Python. If that call raises, pybind11 turns it into a C++ py::error_already_set
// — and letting that unwind out of the worker lambda reaches the thread runner,
// which calls std::terminate (0xC0000409 on Windows). When the faulted worker
// still holds the GIL it wedges instead: every other reporting thread blocks in
// gil_scoped_acquire forever. Either way the process is lost, and a caller that
// simply mistyped its callback signature gets no diagnosis at all.
//
// So the first exception is captured here rather than escaping, the rollout is
// asked to stop, and no later report calls into Python. The binding rethrows on
// the main thread once the GIL is back, so the error still reaches user code as
// an ordinary Python exception.
class ProgressBridge {
public:
    // `cancel` is invoked once, from the failing worker thread, to stop the
    // rollout early; it may be null when the caller has nothing to cancel.
    ProgressBridge(py::object cb, std::function<void()> cancel)
        : cb_(std::move(cb)), cancel_(std::move(cancel)) {}

    // The returned callback captures `this`, so the bridge must outlive the
    // rollout call and must not be copied or moved.
    ProgressBridge(const ProgressBridge&) = delete;
    ProgressBridge& operator=(const ProgressBridge&) = delete;

    RolloutProgressCallback callback() {
        if (cb_.is_none()) return nullptr;
        return [this](int completed, int total) {
            // Once one report has raised, stop calling into Python entirely:
            // the caller is going to get that first error regardless, and a
            // callback that raises once generally raises every time.
            if (failed_.load(std::memory_order_acquire)) return;
            py::gil_scoped_acquire acquire;
            try {
                cb_(completed, total);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mu_);
                if (!err_) err_ = std::current_exception();
                failed_.store(true, std::memory_order_release);
                if (cancel_) cancel_();
            }
        };
    }

    bool failed() const { return failed_.load(std::memory_order_acquire); }

    // Call on the main thread with the GIL held, after the rollout returns.
    // Rethrowing here destroys the captured py::error_already_set under the
    // GIL, which is why it cannot be done from the worker thread.
    void rethrow_if_failed() const {
        if (err_) std::rethrow_exception(err_);
    }

private:
    py::object cb_;
    std::function<void()> cancel_;
    std::atomic<bool> failed_{false};
    std::mutex mu_;
    std::exception_ptr err_;
};

// Convert a Python list of 26 ints to a Board
static Board list_to_board(const std::vector<int>& v) {
    if (v.size() != 26) {
        throw std::runtime_error("Board must have exactly 26 elements");
    }
    Board b;
    std::copy(v.begin(), v.end(), b.begin());
    return b;
}

// Convert a Board to a Python-friendly vector
static std::vector<int> board_to_list(const Board& b) {
    return std::vector<int>(b.begin(), b.end());
}

// Scale a standard error in MWC space to equity space by the local slope of
// mwc2eq around `mean_mwc`. Used wherever rollout aggregates produce per-trial
// values in MWC for match play (cubeful_evaluate_board, cube_decision rollout
// bindings) so the reported SE is in the same units as the converted mean.
// mwc2eq is piecewise linear, so a small numerical derivative is exact within
// the active segment.
static float mwc_se_to_eq_se(float mwc_se, float mean_mwc,
                             int away1, int away2, int cube_value,
                             bool is_crawford) {
    float eps = std::max(1e-3f, mwc_se);
    float eq_plus = mwc2eq(mean_mwc + eps, away1, away2, cube_value, is_crawford);
    float eq_minus = mwc2eq(mean_mwc - eps, away1, away2, cube_value, is_crawford);
    float slope = (eq_plus - eq_minus) / (2.0f * eps);
    return std::abs(slope) * mwc_se;
}

// Convert a vector of PlayerRollDetail to a Python list of dicts
static py::list player_rolls_to_list(const std::vector<PlayerRollDetail>& rolls) {
    py::list result;
    for (const auto& pr : rolls) {
        py::dict d;
        d["die1"] = pr.die1;
        d["die2"] = pr.die2;
        d["checkers"] = board_to_list(pr.post_move_board);
        d["cubeful_equity"] = pr.cubeful_equity;
        d["probs"] = pr.probs;
        if (pr.is_terminal) {
            // Terminal: no opponent_rolls field
        } else if (pr.opponent_dp) {
            // Opponent D/P: no opponent_rolls field
            d["opponent_dp"] = true;
        } else if (pr.opponent_rolls.empty()) {
            // 2-ply analysis: opponent-roll level not captured — omit the field
        } else {
            py::list opp_list;
            for (const auto& opp : pr.opponent_rolls) {
                py::dict od;
                od["die1"] = opp.die1;
                od["die2"] = opp.die2;
                od["checkers"] = board_to_list(opp.post_move_board);
                od["cubeful_equity"] = opp.cubeful_equity;
                od["probs"] = opp.probs;
                opp_list.append(od);
            }
            d["opponent_rolls"] = opp_list;
        }
        result.append(d);
    }
    return result;
}

// Convert TwoPlyDetails to a Python dict with "nd" and "dt" sections
static py::dict two_ply_details_to_dict(const TwoPlyDetails& details) {
    py::dict result;
    result["nd"] = player_rolls_to_list(details.nd_player_rolls);
    result["dt"] = player_rolls_to_list(details.dt_player_rolls);
    return result;
}

// C++ container for benchmark scenarios — avoids pybind11 vector copy issues
// with large datasets. Scenarios are built and stored entirely in C++.
struct ScenarioSet {
    std::vector<BenchmarkScenario> scenarios;

    void reserve(int n) { scenarios.reserve(n); }
    int size() const { return static_cast<int>(scenarios.size()); }

    void add(const std::vector<int>& start_board,
             int die1, int die2,
             const std::vector<std::vector<int>>& ranked_boards,
             const std::vector<double>& ranked_errors) {
        BenchmarkScenario s;
        s.start_board = list_to_board(start_board);
        s.die1 = die1;
        s.die2 = die2;
        s.ranked_boards.reserve(ranked_boards.size());
        for (const auto& rb : ranked_boards) {
            s.ranked_boards.push_back(list_to_board(rb));
        }
        s.ranked_errors = ranked_errors;
        scenarios.push_back(std::move(s));
    }
};

// Flatten RolloutStrategy::record_paths output into columnar numpy arrays.
// Field meanings, shapes, perspectives and units: BgBotAnalyzer.record_paths
// (python/bgsage/analyzer.py) and ROLLOUT.md "Recorded rollouts".
static py::dict recorded_paths_to_dict(const RolloutStrategy::RecordedPaths& rp) {
    using Rec = RolloutStrategy;
    const py::ssize_t n = static_cast<py::ssize_t>(rp.trials.size());
    py::ssize_t s_total = 0, c_total = 0;
    for (const auto& tr : rp.trials) {
        s_total += static_cast<py::ssize_t>(tr.steps.size());
        c_total += static_cast<py::ssize_t>(tr.cands.size());
    }
    constexpr py::ssize_t B = 26, P = NUM_OUTPUTS;

    // Trial arrays [N]
    py::array_t<int32_t> n_steps(n);
    py::array_t<int64_t> step_offset(n);
    py::array_t<uint8_t> end_kind(n);
    py::array_t<int8_t> winner(n);
    py::array_t<uint8_t> multiplier(n);
    py::array_t<bool> jacoby_single(n);
    py::array_t<int32_t> final_cube(n);
    py::array_t<int8_t> final_owner(n);
    py::array_t<int32_t> offered_cube(n);
    py::array_t<double> raw(n);
    py::array_t<double> cl_raw({n, P});
    py::array_t<double> cl_cont_luck({n, P});

    // Step arrays [S]
    py::array_t<int8_t> board_after({s_total, B});
    py::array_t<uint8_t> dice({s_total, py::ssize_t(2)});
    py::array_t<uint8_t> cube_action(s_total);
    py::array_t<int32_t> cube_value_before(s_total);
    py::array_t<int8_t> cube_owner_before(s_total);
    py::array_t<int32_t> cube_value_after(s_total);
    py::array_t<int8_t> cube_owner_after(s_total);
    py::array_t<bool> can_double_a(s_total);
    py::array_t<float> cd_values({s_total, py::ssize_t(3)});
    py::array_t<float> cd_probs({s_total, P});
    py::array_t<uint8_t> cd_ply(s_total);
    py::array_t<float> probs_after({s_total, P});
    py::array_t<float> value_after(s_total);
    py::array_t<double> luck(s_total);
    py::array_t<double> luck_cl({s_total, P});
    py::array_t<bool> luck_valid(s_total);
    py::array_t<int64_t> cand_offset(s_total);
    py::array_t<uint8_t> cand_count(s_total);
    py::array_t<uint16_t> n_legal(s_total);

    // Candidate arrays [C]
    py::array_t<int8_t> cand_board({c_total, B});
    py::array_t<float> cand_equity(c_total);
    py::array_t<float> cand_probs({c_total, P});
    py::array_t<uint8_t> cand_ply(c_total);

    auto* n_steps_p = n_steps.mutable_data();
    auto* step_offset_p = step_offset.mutable_data();
    auto* end_kind_p = end_kind.mutable_data();
    auto* winner_p = winner.mutable_data();
    auto* multiplier_p = multiplier.mutable_data();
    auto* jacoby_single_p = jacoby_single.mutable_data();
    auto* final_cube_p = final_cube.mutable_data();
    auto* final_owner_p = final_owner.mutable_data();
    auto* offered_cube_p = offered_cube.mutable_data();
    auto* raw_p = raw.mutable_data();
    auto* cl_raw_p = cl_raw.mutable_data();
    auto* cl_cont_luck_p = cl_cont_luck.mutable_data();
    auto* board_after_p = board_after.mutable_data();
    auto* dice_p = dice.mutable_data();
    auto* cube_action_p = cube_action.mutable_data();
    auto* cube_value_before_p = cube_value_before.mutable_data();
    auto* cube_owner_before_p = cube_owner_before.mutable_data();
    auto* cube_value_after_p = cube_value_after.mutable_data();
    auto* cube_owner_after_p = cube_owner_after.mutable_data();
    auto* can_double_a_p = can_double_a.mutable_data();
    auto* cd_values_p = cd_values.mutable_data();
    auto* cd_probs_p = cd_probs.mutable_data();
    auto* probs_after_p = probs_after.mutable_data();
    auto* luck_cl_p = luck_cl.mutable_data();
    auto* cd_ply_p = cd_ply.mutable_data();
    auto* value_after_p = value_after.mutable_data();
    auto* luck_p = luck.mutable_data();
    auto* luck_valid_p = luck_valid.mutable_data();
    auto* cand_offset_p = cand_offset.mutable_data();
    auto* cand_count_p = cand_count.mutable_data();
    auto* n_legal_p = n_legal.mutable_data();
    auto* cand_board_p = cand_board.mutable_data();
    auto* cand_equity_p = cand_equity.mutable_data();
    auto* cand_probs_p = cand_probs.mutable_data();
    auto* cand_ply_p = cand_ply.mutable_data();
    int64_t s = 0, c = 0;
    for (py::ssize_t t = 0; t < n; ++t) {
        const Rec::RecordedTrial& tr = rp.trials[t];
        n_steps_p[t] = static_cast<int32_t>(tr.steps.size());
        step_offset_p[t] = s;
        end_kind_p[t] = tr.end_kind;
        winner_p[t] = tr.winner;
        multiplier_p[t] = tr.multiplier;
        jacoby_single_p[t] = tr.jacoby_single;
        final_cube_p[t] = tr.final_cube;
        final_owner_p[t] = tr.final_owner;
        offered_cube_p[t] = tr.offered_cube;
        raw_p[t] = tr.raw;
        for (int k = 0; k < P; ++k) {
            cl_raw_p[t * P + k] = tr.cl_raw[k];
            cl_cont_luck_p[t * P + k] = tr.cl_cont_luck[k];
        }
        size_t ci = 0;
        for (const auto& st : tr.steps) {
            for (int i = 0; i < B; ++i)
                board_after_p[s * B + i] = static_cast<int8_t>(st.board_after[i]);
            dice_p[s * 2] = st.die1;
            dice_p[s * 2 + 1] = st.die2;
            cube_action_p[s] = st.cube_action;
            cube_value_before_p[s] = st.cube_value_before;
            cube_owner_before_p[s] = st.cube_owner_before;
            cube_value_after_p[s] = st.cube_value_after;
            cube_owner_after_p[s] = st.cube_owner_after;
            can_double_a_p[s] = st.can_double;
            for (int k = 0; k < 3; ++k) cd_values_p[s * 3 + k] = st.cd_values[k];
            for (int k = 0; k < P; ++k) {
                cd_probs_p[s * P + k] = st.cd_probs[k];
                probs_after_p[s * P + k] = st.probs_after[k];
                luck_cl_p[s * P + k] = st.luck_cl[k];
            }
            cd_ply_p[s] = st.cd_ply;
            value_after_p[s] = st.value_after;
            luck_p[s] = st.luck;
            luck_valid_p[s] = st.luck_valid;
            cand_offset_p[s] = c;
            cand_count_p[s] = st.cand_count;
            n_legal_p[s] = st.n_legal;
            for (int j = 0; j < st.cand_count; ++j, ++ci, ++c) {
                const Rec::RecordedCandidate& rc = tr.cands[ci];
                for (int i = 0; i < B; ++i)
                    cand_board_p[c * B + i] = static_cast<int8_t>(rc.board[i]);
                cand_equity_p[c] = rc.equity;
                for (int k = 0; k < P; ++k) cand_probs_p[c * P + k] = rc.probs[k];
                cand_ply_p[c] = rc.ply;
            }
            ++s;
        }
    }

    py::dict d;
    d["n_trials"] = rp.n_trials;
    d["seed"] = rp.seed;
    d["basis_cube"] = rp.basis_cube;
    d["n_steps"] = n_steps;
    d["step_offset"] = step_offset;
    d["end_kind"] = end_kind;
    d["winner"] = winner;
    d["multiplier"] = multiplier;
    d["jacoby_single"] = jacoby_single;
    d["final_cube"] = final_cube;
    d["final_owner"] = final_owner;
    d["offered_cube"] = offered_cube;
    d["raw"] = raw;
    d["cl_raw"] = cl_raw;
    d["cl_cont_luck"] = cl_cont_luck;
    d["board_after"] = board_after;
    d["dice"] = dice;
    d["cube_action"] = cube_action;
    d["cube_value_before"] = cube_value_before;
    d["cube_owner_before"] = cube_owner_before;
    d["cube_value_after"] = cube_value_after;
    d["cube_owner_after"] = cube_owner_after;
    d["can_double"] = can_double_a;
    d["cd_values"] = cd_values;
    d["cd_probs"] = cd_probs;
    d["cd_ply"] = cd_ply;
    d["probs_after"] = probs_after;
    d["value_after"] = value_after;
    d["luck"] = luck;
    d["luck_cl"] = luck_cl;
    d["luck_valid"] = luck_valid;
    d["cand_offset"] = cand_offset;
    d["cand_count"] = cand_count;
    d["n_legal"] = n_legal;
    d["cand_board"] = cand_board;
    d["cand_equity"] = cand_equity;
    d["cand_probs"] = cand_probs;
    d["cand_ply"] = cand_ply;
    return d;
}

// Helper: create a base Strategy from type string + weight paths/sizes.
// Defined outside PYBIND11_MODULE so lambdas can capture by value.
static std::shared_ptr<Strategy> make_strategy_from_type(
    const std::string& strategy_type,
    const std::vector<std::string>& weight_paths,
    const std::vector<int>& hidden_sizes)
{
    if (strategy_type == "5nn")
        return std::make_shared<GamePlanStrategy>(weight_paths, hidden_sizes);
    if (strategy_type == "pair")
        return std::make_shared<GamePlanPairStrategy>(weight_paths, hidden_sizes);
    if (strategy_type == "backgame_pair")
        return std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes);
    if (strategy_type == "backgame_pair_phased")
        return std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes, true);
    throw std::invalid_argument("Unknown strategy type: " + strategy_type +
        ". Valid types: 5nn, pair, backgame_pair, backgame_pair_phased");
}

PYBIND11_MODULE(bgbot_cpp, m) {
    m.doc() = "Backgammon bot C++ engine";

    // Register C++ RolloutCancelled as a Python exception
    py::register_exception<RolloutCancelled>(m, "RolloutCancelled");

    // --- ScenarioSet (preferred for large benchmark sets) ---
    py::class_<ScenarioSet, std::shared_ptr<ScenarioSet>>(m, "ScenarioSet")
        .def(py::init<>())
        .def("reserve", &ScenarioSet::reserve)
        .def("size", &ScenarioSet::size)
        .def("add", &ScenarioSet::add,
             py::arg("start_board"), py::arg("die1"), py::arg("die2"),
             py::arg("ranked_boards"), py::arg("ranked_errors"))
        .def("__len__", &ScenarioSet::size);

    // --- BenchmarkScenario (kept for backward compat) ---
    py::class_<BenchmarkScenario>(m, "BenchmarkScenario")
        .def(py::init<>())
        .def_readwrite("die1", &BenchmarkScenario::die1)
        .def_readwrite("die2", &BenchmarkScenario::die2);

    // Factory function to build a BenchmarkScenario from Python data
    m.def("make_scenario", [](const std::vector<int>& start_board,
                               int die1, int die2,
                               const std::vector<std::vector<int>>& ranked_boards,
                               const std::vector<double>& ranked_errors) {
        BenchmarkScenario s;
        s.start_board = list_to_board(start_board);
        s.die1 = die1;
        s.die2 = die2;
        s.ranked_boards.reserve(ranked_boards.size());
        for (const auto& rb : ranked_boards) {
            s.ranked_boards.push_back(list_to_board(rb));
        }
        s.ranked_errors = ranked_errors;
        return s;
    }, "Create a BenchmarkScenario from Python data");

    // --- BenchmarkResult ---
    py::class_<BenchmarkResult>(m, "BenchmarkResult")
        .def(py::init<>())
        .def_readonly("total_error", &BenchmarkResult::total_error)
        .def_readonly("count", &BenchmarkResult::count)
        .def("score", &BenchmarkResult::score);

    // --- PubEval ---
    py::enum_<PubEval::WeightSource>(m, "PubEvalWeights")
        .value("TESAURO", PubEval::WeightSource::TESAURO)
        .value("LISTNET", PubEval::WeightSource::LISTNET);

    py::class_<PubEval>(m, "PubEval")
        .def(py::init<PubEval::WeightSource>(),
             py::arg("weights") = PubEval::WeightSource::TESAURO);

    // --- Benchmark scoring ---
    m.def("score_benchmarks_pubeval", [](const ScenarioSet& ss,
                                          PubEval::WeightSource weights,
                                          int n_threads) {
        PubEval strat(weights);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmark scenarios using PubEval strategy",
       py::arg("scenarios"),
       py::arg("weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    m.def("score_benchmarks_pubeval", [](const std::vector<BenchmarkScenario>& scenarios,
                                          PubEval::WeightSource weights,
                                          int n_threads) {
        PubEval strat(weights);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, scenarios, n_threads);
    }, "Score benchmark scenarios using PubEval strategy (list)",
       py::arg("scenarios"),
       py::arg("weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // --- Game simulation ---
    py::class_<GameStats>(m, "GameStats")
        .def_readonly("n_games", &GameStats::n_games)
        .def_readonly("p1_wins", &GameStats::p1_wins)
        .def_readonly("p1_gammons", &GameStats::p1_gammons)
        .def_readonly("p1_backgammons", &GameStats::p1_backgammons)
        .def_readonly("p2_wins", &GameStats::p2_wins)
        .def_readonly("p2_gammons", &GameStats::p2_gammons)
        .def_readonly("p2_backgammons", &GameStats::p2_backgammons)
        .def("avg_ppg", &GameStats::avg_ppg);

    m.def("play_games_pubeval", [](int n_games, uint32_t seed,
                                    PubEval::WeightSource w1,
                                    PubEval::WeightSource w2,
                                    int n_threads) {
        PubEval strat1(w1);
        PubEval strat2(w2);
        py::gil_scoped_release release;
        return play_games_parallel(strat1, strat2, n_games, seed, n_threads);
    }, "Play games between two PubEval strategies",
       py::arg("n_games"), py::arg("seed") = 42,
       py::arg("weights1") = PubEval::WeightSource::TESAURO,
       py::arg("weights2") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // --- NeuralNetwork ---
    py::class_<NeuralNetwork, std::shared_ptr<NeuralNetwork>>(m, "NeuralNetwork")
        .def(py::init<int, int, float, uint32_t>(),
             py::arg("n_hidden") = 120,
             py::arg("n_inputs") = NN_INPUTS,
             py::arg("eps") = 0.1f,
             py::arg("seed") = 42)
        .def("save_weights", &NeuralNetwork::save_weights)
        .def("load_weights", &NeuralNetwork::load_weights)
        .def("n_hidden", &NeuralNetwork::n_hidden)
        .def("n_inputs", &NeuralNetwork::n_inputs)
        .def_static("compute_equity", &NeuralNetwork::compute_equity);

    // --- NNStrategy ---
    py::class_<NNStrategy>(m, "NNStrategy")
        .def(py::init<std::shared_ptr<NeuralNetwork>>())
        .def(py::init<const std::string&, int, int>(),
             py::arg("weights_path"),
             py::arg("n_hidden") = 120,
             py::arg("n_inputs") = NN_INPUTS)
        .def("evaluate_board", [](NNStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            auto b = list_to_board(board);
            auto pmb = list_to_board(pre_move_board);
            auto probs = self.evaluate_probs(b, is_race(pmb));
            double eq = NeuralNetwork::compute_equity(probs);
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board, returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- MultiNNStrategy ---
    py::class_<MultiNNStrategy>(m, "MultiNNStrategy")
        .def(py::init<const std::string&, const std::string&, int>(),
             py::arg("contact_weights"),
             py::arg("race_weights"),
             py::arg("n_hidden") = 120)
        .def(py::init<const std::string&, const std::string&, const std::string&, int>(),
             py::arg("contact_weights"),
             py::arg("crashed_weights"),
             py::arg("race_weights"),
             py::arg("n_hidden") = 120)
        .def(py::init<const std::string&, const std::string&, const std::string&, int, int, int>(),
             py::arg("contact_weights"),
             py::arg("crashed_weights"),
             py::arg("race_weights"),
             py::arg("n_hidden_contact"),
             py::arg("n_hidden_crashed"),
             py::arg("n_hidden_race"))
        .def("evaluate_board", [](MultiNNStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            auto b = list_to_board(board);
            auto pmb = list_to_board(pre_move_board);
            auto probs = self.evaluate_probs(b, is_race(pmb));
            double eq = NeuralNetwork::compute_equity(probs);
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board, returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- Benchmark scoring with NNStrategy ---
    m.def("score_benchmarks_nn", [](const ScenarioSet& ss,
                                     const std::string& weights_path,
                                     int n_hidden,
                                     int n_inputs,
                                     int n_threads) {
        NNStrategy strat(weights_path, n_hidden, n_inputs);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmark scenarios using NN strategy",
       py::arg("scenarios"),
       py::arg("weights_path"),
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = 196,
       py::arg("n_threads") = 0);

    m.def("score_benchmarks_nn", [](const std::vector<BenchmarkScenario>& scenarios,
                                     const std::string& weights_path,
                                     int n_hidden,
                                     int n_inputs,
                                     int n_threads) {
        NNStrategy strat(weights_path, n_hidden, n_inputs);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, scenarios, n_threads);
    }, "Score benchmark scenarios using NN strategy (list)",
       py::arg("scenarios"),
       py::arg("weights_path"),
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = 196,
       py::arg("n_threads") = 0);

    // --- Benchmark scoring with MultiNNStrategy (2-NN: contact+race) ---
    m.def("score_benchmarks_multi_nn", [](const ScenarioSet& ss,
                                           const std::string& contact_weights,
                                           const std::string& race_weights,
                                           int n_hidden,
                                           int n_threads) {
        MultiNNStrategy strat(contact_weights, race_weights, n_hidden);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmarks using MultiNNStrategy (contact+race)",
       py::arg("scenarios"),
       py::arg("contact_weights"),
       py::arg("race_weights"),
       py::arg("n_hidden") = 120,
       py::arg("n_threads") = 0);

    // --- Benchmark scoring with MultiNNStrategy (3-NN: contact+crashed+race, separate hidden sizes) ---
    m.def("score_benchmarks_3nn", [](const ScenarioSet& ss,
                                      const std::string& contact_weights,
                                      const std::string& crashed_weights,
                                      const std::string& race_weights,
                                      int n_hidden_contact,
                                      int n_hidden_crashed,
                                      int n_hidden_race,
                                      int n_threads) {
        MultiNNStrategy strat(contact_weights, crashed_weights, race_weights,
                              n_hidden_contact, n_hidden_crashed, n_hidden_race);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmarks using 3-NN MultiNNStrategy (separate hidden sizes)",
       py::arg("scenarios"),
       py::arg("contact_weights"),
       py::arg("crashed_weights"),
       py::arg("race_weights"),
       py::arg("n_hidden_contact") = 120,
       py::arg("n_hidden_crashed") = 120,
       py::arg("n_hidden_race") = 80,
       py::arg("n_threads") = 0);

    // --- TD Training ---
    py::class_<TrainingHistoryEntry>(m, "TrainingHistoryEntry")
        .def_readonly("game_number", &TrainingHistoryEntry::game_number)
        .def_readonly("contact_score", &TrainingHistoryEntry::contact_score)
        .def_readonly("elapsed_seconds", &TrainingHistoryEntry::elapsed_seconds);

    py::class_<TDTrainResult>(m, "TDTrainResult")
        .def_readonly("games_played", &TDTrainResult::games_played)
        .def_readonly("total_seconds", &TDTrainResult::total_seconds)
        .def_readonly("history", &TDTrainResult::history);

    m.def("td_train", [](int n_games, float alpha, int n_hidden, float eps,
                          uint32_t seed, int benchmark_interval,
                          const std::string& model_name,
                          const std::string& models_dir,
                          const std::string& resume_from,
                          std::shared_ptr<ScenarioSet> ss) {
        TDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        config.n_hidden = n_hidden;
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;
        config.resume_from = resume_from;
        if (ss && !ss->scenarios.empty()) {
            config.benchmark_scenarios = &ss->scenarios;
        }
        return td_train(config);
    }, "Run TD(0) self-play training",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("n_hidden") = 120,
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 1000,
       py::arg("model_name") = "td_test",
       py::arg("models_dir") = "models",
       py::arg("resume_from") = "",
       py::arg("scenarios") = std::shared_ptr<ScenarioSet>(nullptr));

    // --- Paskogammon single-NN TD Training (244-input extended contact) ---
    m.def("td_train_pasko", [](int n_games, float alpha, int n_hidden, float eps,
                                uint32_t seed, int benchmark_interval,
                                const std::string& model_name,
                                const std::string& models_dir,
                                const std::string& resume_from,
                                const std::vector<int>& start_board,
                                const std::vector<std::vector<int>>& bench_boards,
                                const std::vector<float>& bench_targets) {
        PaskoTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        config.n_hidden = n_hidden;
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;
        config.resume_from = resume_from;
        config.start_board = list_to_board(start_board);

        if (bench_boards.size() != bench_targets.size()) {
            throw std::runtime_error(
                "td_train_pasko: bench_boards and bench_targets size mismatch");
        }
        std::vector<EquityBenchmarkEntry> bench;
        bench.reserve(bench_boards.size());
        for (size_t i = 0; i < bench_boards.size(); ++i) {
            bench.push_back({list_to_board(bench_boards[i]), bench_targets[i]});
        }
        if (!bench.empty()) config.benchmark = &bench;

        py::gil_scoped_release release;
        return td_train_pasko(config);
    }, "Run single-NN (244-input) TD self-play from a fixed start position "
       "(Paskogammon: positive player always on roll, opening doubles allowed)",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("n_hidden") = 400,
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 10000,
       py::arg("model_name") = "td_pasko",
       py::arg("models_dir") = "models",
       py::arg("resume_from") = "",
       py::arg("start_board"),
       py::arg("bench_boards") = std::vector<std::vector<int>>(),
       py::arg("bench_targets") = std::vector<float>());

    // --- Stage 11 truncated backgame TD training ---
    m.def("td_train_backgame_truncated", [](
            int n_games, float alpha, int n_hidden, float eps,
            uint32_t seed, int benchmark_interval,
            const std::string& model_name,
            const std::string& models_dir,
            const std::string& resume_from,
            const std::vector<std::vector<int>>& start_boards,
            bool randomize_first_mover,
            int max_half_moves,
            bool anchor_boundary,
            int ref_move_games,
            int boundary_extra_plies,
            const std::vector<std::string>& ref_weight_paths,
            const std::vector<int>& ref_hidden_sizes,
            int ref_plies,
            int ref_threads,
            const std::vector<std::vector<int>>& bench_boards,
            const std::vector<float>& bench_targets) {
        BackgameTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        config.n_hidden = n_hidden;
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;
        config.resume_from = resume_from;
        config.randomize_first_mover = randomize_first_mover;
        config.max_half_moves = max_half_moves;
        config.anchor_boundary = anchor_boundary;
        config.ref_move_games = ref_move_games;
        config.boundary_extra_plies = boundary_extra_plies;
        config.ref_weight_paths = ref_weight_paths;
        config.ref_hidden_sizes = ref_hidden_sizes;
        config.ref_plies = ref_plies;
        config.ref_threads = ref_threads;

        if (start_boards.empty())
            throw std::runtime_error(
                "td_train_backgame_truncated: start_boards is empty");
        config.start_boards.reserve(start_boards.size());
        for (const auto& b : start_boards)
            config.start_boards.push_back(list_to_board(b));

        if (bench_boards.size() != bench_targets.size()) {
            throw std::runtime_error(
                "td_train_backgame_truncated: bench_boards and bench_targets "
                "size mismatch");
        }
        std::vector<EquityBenchmarkEntry> bench;
        bench.reserve(bench_boards.size());
        for (size_t i = 0; i < bench_boards.size(); ++i) {
            bench.push_back({list_to_board(bench_boards[i]), bench_targets[i]});
        }
        if (!bench.empty()) config.benchmark = &bench;

        py::gil_scoped_release release;
        return td_train_backgame_truncated(config);
    }, "Truncated TD self-play for one Stage 11 backgame category NN: games "
       "start from the given backgame positions and end (with a reference-"
       "model N-ply cubeless eval as the terminal target) when the position "
       "leaves every backgame category",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("n_hidden") = 400,
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 10000,
       py::arg("model_name") = "td_s11_bg",
       py::arg("models_dir") = "models",
       py::arg("resume_from") = "",
       py::arg("start_boards"),
       py::arg("randomize_first_mover") = true,
       py::arg("max_half_moves") = 2000,
       py::arg("anchor_boundary") = false,
       py::arg("ref_move_games") = 0,
       py::arg("boundary_extra_plies") = 0,
       py::arg("ref_weight_paths"),
       py::arg("ref_hidden_sizes"),
       py::arg("ref_plies") = 3,
       py::arg("ref_threads") = 0,
       py::arg("bench_boards") = std::vector<std::vector<int>>(),
       py::arg("bench_targets") = std::vector<float>());

    // --- Multi-Network TD Training ---
    m.def("td_train_multi", [](int n_games, float alpha,
                                int n_hidden_contact, int n_hidden_crashed, int n_hidden_race,
                                float eps,
                                uint32_t seed, int benchmark_interval,
                                const std::string& model_name,
                                const std::string& models_dir,
                                const std::string& resume_contact,
                                const std::string& resume_crashed,
                                const std::string& resume_race,
                                std::shared_ptr<ScenarioSet> contact_ss) {
        MultiTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        config.n_hidden_contact = n_hidden_contact;
        config.n_hidden_crashed = n_hidden_crashed;
        config.n_hidden_race = n_hidden_race;
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;
        config.resume_contact = resume_contact;
        config.resume_crashed = resume_crashed;
        config.resume_race = resume_race;
        if (contact_ss && !contact_ss->scenarios.empty()) {
            config.contact_benchmark = &contact_ss->scenarios;
        }
        py::gil_scoped_release release;
        return td_train_multi(config);
    }, "Run multi-network TD(0) self-play training (contact+crashed 214-input, race 196-input)",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("n_hidden_contact") = 120,
       py::arg("n_hidden_crashed") = 120,
       py::arg("n_hidden_race") = 80,
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 1000,
       py::arg("model_name") = "td_multi",
       py::arg("models_dir") = "models",
       py::arg("resume_contact") = "",
       py::arg("resume_crashed") = "",
       py::arg("resume_race") = "",
       py::arg("contact_benchmark") = std::shared_ptr<ScenarioSet>(nullptr));

    // --- Supervised Learning ---
    m.def("supervised_train", [](py::array_t<int32_t> boards_np,
                                  py::array_t<float> targets_np,
                                  const std::string& weights_path,
                                  int n_hidden,
                                  int n_inputs,
                                  float alpha,
                                  int epochs,
                                  int batch_size,
                                  uint32_t seed,
                                  int print_interval,
                                  const std::string& save_path,
                                  std::shared_ptr<ScenarioSet> benchmark_ss) {
        // Validate input shapes
        auto boards_info = boards_np.request();
        auto targets_info = targets_np.request();
        if (boards_info.ndim != 2 || boards_info.shape[1] != 26) {
            throw std::runtime_error("boards must be shape [N, 26]");
        }
        if (targets_info.ndim != 2 || targets_info.shape[1] != 5) {
            throw std::runtime_error("targets must be shape [N, 5]");
        }
        int n_positions = static_cast<int>(boards_info.shape[0]);
        if (targets_info.shape[0] != n_positions) {
            throw std::runtime_error("boards and targets must have same number of rows");
        }

        const int32_t* boards_ptr = static_cast<const int32_t*>(boards_info.ptr);
        const float* targets_ptr = static_cast<const float*>(targets_info.ptr);

        // Create or load neural network
        auto nn = std::make_shared<NeuralNetwork>(n_hidden, n_inputs, 0.1f, seed);
        if (!weights_path.empty()) {
            if (!nn->load_weights(weights_path)) {
                throw std::runtime_error("Failed to load weights: " + weights_path);
            }
        }

        // Pre-encode all positions
        std::vector<float> all_inputs(n_positions * n_inputs);
        for (int i = 0; i < n_positions; ++i) {
            Board b;
            for (int j = 0; j < 26; ++j) {
                b[j] = boards_ptr[i * 26 + j];
            }
            if (n_inputs == EXTENDED_CONTACT_INPUTS) {
                auto inp = compute_extended_contact_inputs(b);
                std::copy(inp.begin(), inp.end(), &all_inputs[i * n_inputs]);
            } else {
                auto inp = compute_tesauro_inputs(b);
                std::copy(inp.begin(), inp.end(), &all_inputs[i * n_inputs]);
            }
        }

        // Create strategy for benchmarking
        // For 214-input networks, use MultiNNStrategy so it encodes correctly
        std::shared_ptr<Strategy> strat_ptr;
        if (n_inputs == EXTENDED_CONTACT_INPUTS) {
            // Contact network: wrap in MultiNNStrategy with a dummy race NN
            auto dummy_race = std::make_shared<NeuralNetwork>(n_hidden, TESAURO_INPUTS, 0.1f, seed);
            strat_ptr = std::make_shared<MultiNNStrategy>(nn, nullptr, dummy_race);
        } else {
            strat_ptr = std::make_shared<NNStrategy>(nn);
        }
        const Strategy& strat = *strat_ptr;
        const std::vector<BenchmarkScenario>* bm_scenarios = nullptr;
        if (benchmark_ss && !benchmark_ss->scenarios.empty()) {
            bm_scenarios = &benchmark_ss->scenarios;
        }

        // Shuffle indices
        std::vector<int> indices(n_positions);
        for (int i = 0; i < n_positions; ++i) indices[i] = i;
        std::mt19937 rng(seed);

        py::gil_scoped_release release;

        auto t_start = std::chrono::steady_clock::now();
        double best_score = 1e9;
        std::string best_weights_path = save_path.empty() ? "" : save_path + ".best";

        for (int epoch = 0; epoch < epochs; ++epoch) {
            // Shuffle
            std::shuffle(indices.begin(), indices.end(), rng);

            // Mini-batch SGD
            double epoch_loss = 0.0;
            for (int start = 0; start < n_positions; start += batch_size) {
                int end = std::min(start + batch_size, n_positions);
                for (int b = start; b < end; ++b) {
                    int idx = indices[b];
                    const float* inp = &all_inputs[idx * n_inputs];
                    std::array<float, NN_OUTPUTS> target;
                    for (int k = 0; k < 5; ++k) {
                        target[k] = targets_ptr[idx * 5 + k];
                    }
                    auto pred = nn->forward_with_gradients(inp);
                    nn->td_update(target, alpha);

                    // Accumulate loss for monitoring
                    for (int k = 0; k < 5; ++k) {
                        float d = pred[k] - target[k];
                        epoch_loss += d * d;
                    }
                }
            }
            epoch_loss /= n_positions;

            auto t_now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(t_now - t_start).count();

            // Benchmark
            double bm_score = -1.0;
            if (bm_scenarios && !bm_scenarios->empty()) {
                BenchmarkResult bm = score_benchmarks(strat, *bm_scenarios, 0);
                bm_score = bm.score();
            }

            if (epoch % print_interval == 0 || epoch == epochs - 1) {
                std::cout << "Epoch " << std::setw(4) << epoch
                          << "  loss=" << std::fixed << std::setprecision(6) << epoch_loss
                          << "  score=" << std::setprecision(2) << bm_score
                          << "  time=" << std::setprecision(1) << elapsed << "s"
                          << std::endl;
            }

            // Save best
            if (bm_score >= 0 && bm_score < best_score) {
                best_score = bm_score;
                if (!best_weights_path.empty()) {
                    nn->save_weights(best_weights_path);
                }
            }

            // Save periodic
            if (!save_path.empty() && (epoch % print_interval == 0 || epoch == epochs - 1)) {
                nn->save_weights(save_path);
            }
        }

        // Return results as dict
        py::gil_scoped_acquire acquire;
        py::dict result;
        result["best_score"] = best_score;
        result["epochs"] = epochs;
        auto t_end = std::chrono::steady_clock::now();
        result["total_seconds"] = std::chrono::duration<double>(t_end - t_start).count();
        if (!save_path.empty()) {
            result["weights_path"] = save_path;
            result["best_weights_path"] = best_weights_path;
        }
        return result;
    }, "Run supervised learning training",
       py::arg("boards"),
       py::arg("targets"),
       py::arg("weights_path") = "",
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = NN_INPUTS,
       py::arg("alpha") = 0.01f,
       py::arg("epochs") = 100,
       py::arg("batch_size") = 512,
       py::arg("seed") = 42,
       py::arg("print_interval") = 1,
       py::arg("save_path") = "",
       py::arg("benchmark_scenarios") = std::shared_ptr<ScenarioSet>(nullptr));

    // --- NN vs PubEval game simulation (parallelized) ---
    m.def("play_games_nn_vs_pubeval", [](const std::string& weights_path,
                                          int n_hidden,
                                          int n_games,
                                          uint32_t seed,
                                          PubEval::WeightSource pe_weights,
                                          int n_threads) {
        auto nn_ptr = std::make_shared<NeuralNetwork>(n_hidden);
        nn_ptr->load_weights(weights_path);
        NNStrategy nn_strat(nn_ptr);
        PubEval pe_strat(pe_weights);
        py::gil_scoped_release release;
        return play_games_parallel(nn_strat, pe_strat, n_games, seed, n_threads);
    }, "Play games: NN (p1) vs PubEval (p2)",
       py::arg("weights_path"),
       py::arg("n_hidden") = 120,
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("pe_weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // --- MultiNN vs PubEval (2-NN) ---
    m.def("play_games_multi_nn_vs_pubeval", [](const std::string& contact_weights,
                                                const std::string& race_weights,
                                                int n_hidden,
                                                int n_games,
                                                uint32_t seed,
                                                PubEval::WeightSource pe_weights,
                                                int n_threads) {
        MultiNNStrategy nn_strat(contact_weights, race_weights, n_hidden);
        PubEval pe_strat(pe_weights);
        py::gil_scoped_release release;
        return play_games_parallel(nn_strat, pe_strat, n_games, seed, n_threads);
    }, "Play games: MultiNN (p1) vs PubEval (p2)",
       py::arg("contact_weights"),
       py::arg("race_weights"),
       py::arg("n_hidden") = 120,
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("pe_weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // --- 3-NN vs PubEval (separate hidden sizes) ---
    m.def("play_games_3nn_vs_pubeval", [](const std::string& contact_weights,
                                           const std::string& crashed_weights,
                                           const std::string& race_weights,
                                           int n_hidden_contact,
                                           int n_hidden_crashed,
                                           int n_hidden_race,
                                           int n_games,
                                           uint32_t seed,
                                           PubEval::WeightSource pe_weights,
                                           int n_threads) {
        MultiNNStrategy nn_strat(contact_weights, crashed_weights, race_weights,
                                 n_hidden_contact, n_hidden_crashed, n_hidden_race);
        PubEval pe_strat(pe_weights);
        py::gil_scoped_release release;
        return play_games_parallel(nn_strat, pe_strat, n_games, seed, n_threads);
    }, "Play games: 3-NN (p1) vs PubEval (p2), separate hidden sizes",
       py::arg("contact_weights"),
       py::arg("crashed_weights"),
       py::arg("race_weights"),
       py::arg("n_hidden_contact") = 120,
       py::arg("n_hidden_crashed") = 120,
       py::arg("n_hidden_race") = 80,
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("pe_weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // --- Utility: weight transfer from 196-input to 214-input network ---
    m.def("create_extended_from_tesauro", [](const std::string& src_weights,
                                              const std::string& dst_weights,
                                              int n_hidden,
                                              uint32_t seed) {
        // Load 196-input network
        auto src_nn = std::make_shared<NeuralNetwork>(n_hidden, TESAURO_INPUTS);
        if (!src_nn->load_weights(src_weights)) {
            throw std::runtime_error("Failed to load source weights: " + src_weights);
        }

        // Create 214-input network with small random weights
        auto dst_nn = std::make_shared<NeuralNetwork>(n_hidden, EXTENDED_CONTACT_INPUTS, 0.01f, seed);

        // Copy output weights (identical: n_hidden -> 5)
        dst_nn->output_weights() = src_nn->output_weights();

        // Copy hidden weights: map Tesauro indices to extended indices
        // Tesauro layout:  [0-95] player points, [96] bar, [97] borne-off, [98-193] opp points, [194] bar, [195] borne-off
        // Extended layout:  [0-95] player points, [96] bar, [97-99] 3 borne-off buckets, [100-106] features,
        //                   [107-202] opp points, [203] bar, [204-206] 3 borne-off buckets, [207-213] features
        const int src_stride = TESAURO_INPUTS + 1;  // 197
        const int dst_stride = EXTENDED_CONTACT_INPUTS + 1;  // 215

        for (int h = 0; h < n_hidden; ++h) {
            // Player point weights: src[0-95] -> dst[0-95]
            for (int i = 0; i < 96; ++i) {
                dst_nn->hidden_weights()[h * dst_stride + i] = src_nn->hidden_weights()[h * src_stride + i];
            }
            // Player bar: src[96] -> dst[96]
            dst_nn->hidden_weights()[h * dst_stride + 96] = src_nn->hidden_weights()[h * src_stride + 96];
            // Player borne-off: src[97] -> dst[97] (first bucket), others stay random small
            dst_nn->hidden_weights()[h * dst_stride + 97] = src_nn->hidden_weights()[h * src_stride + 97];
            // New features [98-106] stay random (small init)

            // Opponent point weights: src[98-193] -> dst[107-202]
            for (int i = 0; i < 96; ++i) {
                dst_nn->hidden_weights()[h * dst_stride + 107 + i] = src_nn->hidden_weights()[h * src_stride + 98 + i];
            }
            // Opponent bar: src[194] -> dst[203]
            dst_nn->hidden_weights()[h * dst_stride + 203] = src_nn->hidden_weights()[h * src_stride + 194];
            // Opponent borne-off: src[195] -> dst[204] (first bucket)
            dst_nn->hidden_weights()[h * dst_stride + 204] = src_nn->hidden_weights()[h * src_stride + 195];
            // New features [205-213] stay random (small init)

            // Bias: src[196] -> dst[214]
            dst_nn->hidden_weights()[h * dst_stride + EXTENDED_CONTACT_INPUTS] =
                src_nn->hidden_weights()[h * src_stride + TESAURO_INPUTS];
        }

        // Save
        if (!dst_nn->save_weights(dst_weights)) {
            throw std::runtime_error("Failed to save extended weights: " + dst_weights);
        }
        return true;
    }, "Create 214-input network weights from 196-input Tesauro weights",
       py::arg("src_weights"),
       py::arg("dst_weights"),
       py::arg("n_hidden") = 120,
       py::arg("seed") = 42);

    // --- Strategy base class (for polymorphic dispatch in unified bindings) ---
    py::class_<Strategy, std::shared_ptr<Strategy>>(m, "Strategy")
        .def("evaluate_board", [](Strategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            auto b = list_to_board(board);
            auto pmb = list_to_board(pre_move_board);
            auto probs = self.evaluate_probs(b, pmb);
            double eq = NeuralNetwork::compute_equity(probs);
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate post-move board, returns probs and equity (polymorphic).",
           py::arg("board"), py::arg("pre_move_board"));

    // --- GamePlanStrategy ---
    py::class_<GamePlanStrategy, Strategy, std::shared_ptr<GamePlanStrategy>>(m, "GamePlanStrategy")
        .def(py::init<const std::string&, const std::string&,
                      const std::string&, const std::string&,
                      const std::string&,
                      int, int, int, int, int>(),
             py::arg("purerace_weights"),
             py::arg("racing_weights"),
             py::arg("attacking_weights"),
             py::arg("priming_weights"),
             py::arg("anchoring_weights"),
             py::arg("n_hidden_purerace") = 80,
             py::arg("n_hidden_racing") = 120,
             py::arg("n_hidden_attacking") = 120,
             py::arg("n_hidden_priming") = 120,
             py::arg("n_hidden_anchoring") = 120)
        .def("evaluate_board", [](GamePlanStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            auto b = list_to_board(board);
            auto pmb = list_to_board(pre_move_board);
            auto probs = self.evaluate_probs(b, pmb);
            double eq = NeuralNetwork::compute_equity(probs);
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board at 1-ply (raw NN), returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- Benchmark scoring with GamePlanStrategy (5-NN) ---
    m.def("score_benchmarks_5nn", [](const ScenarioSet& ss,
                                      const std::string& purerace_w,
                                      const std::string& racing_w,
                                      const std::string& attacking_w,
                                      const std::string& priming_w,
                                      const std::string& anchoring_w,
                                      int n_h_purerace,
                                      int n_h_racing,
                                      int n_h_attacking,
                                      int n_h_priming,
                                      int n_h_anchoring,
                                      int n_threads) {
        GamePlanStrategy strat(purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
                               n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmarks using 5-NN GamePlanStrategy",
       py::arg("scenarios"),
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 80,
       py::arg("n_hidden_racing") = 120,
       py::arg("n_hidden_attacking") = 120,
       py::arg("n_hidden_priming") = 120,
       py::arg("n_hidden_anchoring") = 120,
       py::arg("n_threads") = 0);

    // --- 5-NN vs PubEval ---
    m.def("play_games_5nn_vs_pubeval", [](const std::string& purerace_w,
                                           const std::string& racing_w,
                                           const std::string& attacking_w,
                                           const std::string& priming_w,
                                           const std::string& anchoring_w,
                                           int n_h_purerace,
                                           int n_h_racing,
                                           int n_h_attacking,
                                           int n_h_priming,
                                           int n_h_anchoring,
                                           int n_games,
                                           uint32_t seed,
                                           PubEval::WeightSource pe_weights,
                                           int n_threads) {
        GamePlanStrategy nn_strat(purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
                                  n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        PubEval pe_strat(pe_weights);
        py::gil_scoped_release release;
        return play_games_parallel(nn_strat, pe_strat, n_games, seed, n_threads);
    }, "Play games: 5-NN GamePlan (p1) vs PubEval (p2)",
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 80,
       py::arg("n_hidden_racing") = 120,
       py::arg("n_hidden_attacking") = 120,
       py::arg("n_hidden_priming") = 120,
       py::arg("n_hidden_anchoring") = 120,
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("pe_weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // 5-NN self-play (same strategy vs itself)
    m.def("play_games_5nn_vs_self", [](const std::string& purerace_w,
                                       const std::string& racing_w,
                                       const std::string& attacking_w,
                                       const std::string& priming_w,
                                       const std::string& anchoring_w,
                                       int n_h_purerace,
                                       int n_h_racing,
                                       int n_h_attacking,
                                       int n_h_priming,
                                       int n_h_anchoring,
                                       int n_games,
                                       uint32_t seed,
                                       int n_threads) {
        GamePlanStrategy strat(purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
                               n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        py::gil_scoped_release release;
        return play_games_parallel(strat, strat, n_games, seed, n_threads);
    }, "Play games: 5-NN GamePlan vs itself (self-play outcome distribution)",
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 80,
       py::arg("n_hidden_racing") = 120,
       py::arg("n_hidden_attacking") = 120,
       py::arg("n_hidden_priming") = 120,
       py::arg("n_hidden_anchoring") = 120,
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("n_threads") = 0);

    // --- Game Plan TD Training ---
    m.def("td_train_gameplan", [](int n_games, float alpha,
                                   int n_hidden_purerace,
                                   int n_hidden_racing, int n_hidden_attacking,
                                   int n_hidden_priming, int n_hidden_anchoring,
                                   float eps, uint32_t seed, int benchmark_interval,
                                   const std::string& model_name,
                                   const std::string& models_dir,
                                   const std::string& resume_purerace,
                                   const std::string& resume_racing,
                                   const std::string& resume_attacking,
                                   const std::string& resume_priming,
                                   const std::string& resume_anchoring,
                                   std::shared_ptr<ScenarioSet> purerace_ss,
                                   std::shared_ptr<ScenarioSet> attacking_ss,
                                   std::shared_ptr<ScenarioSet> priming_ss,
                                   std::shared_ptr<ScenarioSet> anchoring_ss,
                                   std::shared_ptr<ScenarioSet> race_ss) {
        GamePlanTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        config.n_hidden_purerace = n_hidden_purerace;
        config.n_hidden_racing = n_hidden_racing;
        config.n_hidden_attacking = n_hidden_attacking;
        config.n_hidden_priming = n_hidden_priming;
        config.n_hidden_anchoring = n_hidden_anchoring;
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;
        config.resume_purerace = resume_purerace;
        config.resume_racing = resume_racing;
        config.resume_attacking = resume_attacking;
        config.resume_priming = resume_priming;
        config.resume_anchoring = resume_anchoring;
        if (purerace_ss && !purerace_ss->scenarios.empty())
            config.purerace_benchmark = &purerace_ss->scenarios;
        if (attacking_ss && !attacking_ss->scenarios.empty())
            config.attacking_benchmark = &attacking_ss->scenarios;
        if (priming_ss && !priming_ss->scenarios.empty())
            config.priming_benchmark = &priming_ss->scenarios;
        if (anchoring_ss && !anchoring_ss->scenarios.empty())
            config.anchoring_benchmark = &anchoring_ss->scenarios;
        if (race_ss && !race_ss->scenarios.empty())
            config.race_benchmark = &race_ss->scenarios;
        py::gil_scoped_release release;
        return td_train_gameplan(config);
    }, "Run 5-network game plan TD(0) self-play training",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("n_hidden_purerace") = 80,
       py::arg("n_hidden_racing") = 120,
       py::arg("n_hidden_attacking") = 120,
       py::arg("n_hidden_priming") = 120,
       py::arg("n_hidden_anchoring") = 120,
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 1000,
       py::arg("model_name") = "td_gameplan",
       py::arg("models_dir") = "models",
       py::arg("resume_purerace") = "",
       py::arg("resume_racing") = "",
       py::arg("resume_attacking") = "",
       py::arg("resume_priming") = "",
       py::arg("resume_anchoring") = "",
       py::arg("purerace_benchmark") = std::shared_ptr<ScenarioSet>(nullptr),
       py::arg("attacking_benchmark") = std::shared_ptr<ScenarioSet>(nullptr),
       py::arg("priming_benchmark") = std::shared_ptr<ScenarioSet>(nullptr),
       py::arg("anchoring_benchmark") = std::shared_ptr<ScenarioSet>(nullptr),
       py::arg("race_benchmark") = std::shared_ptr<ScenarioSet>(nullptr));

    // --- Encoding utilities for testing/validation ---
    m.def("is_race", [](const std::vector<int>& board) {
        return is_race(list_to_board(board));
    });
    m.def("is_crashed", [](const std::vector<int>& board) {
        return is_crashed(list_to_board(board));
    });
    m.def("classify_position", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        PosType pt = classify_position(b);
        switch (pt) {
            case PosType::CONTACT: return std::string("contact");
            case PosType::CRASHED: return std::string("crashed");
            case PosType::RACE: return std::string("race");
            default: return std::string("unknown");
        }
    });
    m.def("classify_game_plan", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        GamePlan gp = classify_game_plan(b);
        return std::string(game_plan_name(gp));
    });
    m.def("backgame_category", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        switch (backgame_category(b)) {
            case BackgameCategory::DEEP: return std::string("deep");
            case BackgameCategory::MIDDLE: return std::string("middle");
            case BackgameCategory::DOUBLE_ANCHOR: return std::string("double");
            default: return std::string("none");
        }
    }, "Stage 11 backgame category of the position (either side): 'deep' "
       "(21/31/32), 'middle' (41/42/51/52), 'double' (43/53/54), or 'none'. "
       "Applies Stage 9's backgame detection first.",
       py::arg("board"));
    m.def("containment_category", [](const std::vector<int>& board) {
        return containment_category(list_to_board(board));
    }, "True when the position is a containment game (either side the "
       "escaper): the escaper has >= 3 checkers off and 1-3 stragglers that a "
       "container checker can still hit. See scripts/containment_rule.py.",
       py::arg("board"));
    m.def("snake_category", [](const std::vector<int>& board) {
        return snake_category(list_to_board(board));
    }, "True when the position is a snake (either side the holder): a run of "
       ">= 4 consecutive made points on the opponent's half of the board "
       "trapping >= 1 straggler while the opponent has >= 10 checkers home. "
       "See scripts/snake_rule.py.",
       py::arg("board"));
    m.def("massive_category", [](const std::vector<int>& board) {
        return massive_category(list_to_board(board));
    }, "True when the position is a massive back game (either side the "
       "holder): >= 3 anchors in the opponent's home board, or >= 2 anchors "
       "and >= 7 checkers back, behind on pips; never a containment game or a "
       "snake. The benchmark's 'massive backgame' family filter.",
       py::arg("board"));
    m.def("backgame_phase", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        switch (backgame_phase(b)) {
            case BackgamePhase::WAITING: return std::string("waiting");
            case BackgamePhase::BEAR_IN: return std::string("bear_in");
            case BackgamePhase::EARLY_CONTAINMENT: return std::string("early_containment");
            case BackgamePhase::LATE_CONTAINMENT: return std::string("late_containment");
            default: return std::string("none");
        }
    }, "Stage 11 back-game phase of the position (either side), independent of "
       "the plan-pair gate: 'waiting', 'bear_in', 'early_containment', "
       "'late_containment', or 'none' when no side qualifies as the holder.",
       py::arg("board"));
    m.def("classify_game_plans_batch", [](py::array_t<int32_t> boards_np) {
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26) {
            throw std::runtime_error("boards must be shape [N, 26]");
        }
        int n = static_cast<int>(info.shape[0]);
        const int32_t* ptr = static_cast<const int32_t*>(info.ptr);
        py::array_t<int32_t> result(n);
        auto result_ptr = static_cast<int32_t*>(result.request().ptr);
        for (int i = 0; i < n; ++i) {
            Board b;
            for (int j = 0; j < 26; ++j) b[j] = ptr[i * 26 + j];
            result_ptr[i] = static_cast<int32_t>(classify_game_plan(b));
        }
        return result;
    }, "Classify game plan for a batch of boards. Returns int array: 0=purerace, 1=racing, 2=attacking, 3=priming, 4=anchoring",
       py::arg("boards"));
    m.def("compute_extended_contact_inputs", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        auto inp = compute_extended_contact_inputs(b);
        py::array_t<float> result(EXTENDED_CONTACT_INPUTS);
        std::copy(inp.begin(), inp.end(), result.mutable_data());
        return result;
    });
    // Batch encoding: boards [N, 26] int32 -> inputs [N, n_inputs] float32
    m.def("encode_boards_batch", [](py::array_t<int32_t> boards_np, int n_inputs) {
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26)
            throw std::runtime_error("boards must be shape [N, 26]");
        int n = static_cast<int>(info.shape[0]);
        const int32_t* data = static_cast<const int32_t*>(info.ptr);

        py::array_t<float> result({n, n_inputs});
        float* out = static_cast<float*>(result.request().ptr);

        {
            py::gil_scoped_release release;
            for (int i = 0; i < n; ++i) {
                Board board;
                for (int j = 0; j < 26; ++j) board[j] = data[i * 26 + j];
                if (n_inputs == TESAURO_INPUTS) {
                    auto inp = compute_tesauro_inputs(board);
                    std::copy(inp.begin(), inp.end(), out + i * n_inputs);
                } else {
                    auto inp = compute_extended_contact_inputs(board);
                    std::copy(inp.data(), inp.data() + n_inputs, out + i * n_inputs);
                }
            }
        }
        return result;
    }, "Batch-encode boards [N,26] int32 -> [N,n_inputs] float32",
       py::arg("boards"), py::arg("n_inputs") = EXTENDED_CONTACT_INPUTS);
    m.def("compute_tesauro_inputs", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        auto inp = compute_tesauro_inputs(b);
        py::array_t<float> result(196);
        std::copy(inp.begin(), inp.end(), result.mutable_data());
        return result;
    });

    // Expose helper functions for validation
    m.def("hitting_shots", [](const std::vector<int>& board) {
        return hitting_shots(list_to_board(board));
    });
    m.def("double_hitting_shots", [](const std::vector<int>& board) {
        return double_hitting_shots(list_to_board(board));
    });
    m.def("back_escapes", [](const std::vector<int>& board) {
        return back_escapes(list_to_board(board));
    });
    m.def("max_point", [](const std::vector<int>& board) {
        return max_point(list_to_board(board));
    });
    m.def("max_anchor_point", [](const std::vector<int>& board) {
        return max_anchor_point(list_to_board(board));
    });
    m.def("prob_no_enter_from_bar", [](const std::vector<int>& board) {
        auto r = prob_no_enter_from_bar(list_to_board(board));
        return py::make_tuple(r.player, r.opponent);
    });
    m.def("forward_anchor_points", [](const std::vector<int>& board) {
        auto r = forward_anchor_points(list_to_board(board));
        return py::make_tuple(r.player, r.opponent);
    });

    // New GNUbg feature helpers for testing/validation
    m.def("break_contact", [](const std::vector<int>& board) {
        return break_contact(list_to_board(board));
    });
    m.def("free_pip", [](const std::vector<int>& board) {
        return free_pip(list_to_board(board));
    });
    m.def("compute_piploss", [](const std::vector<int>& board) {
        return compute_piploss(list_to_board(board));
    });
    m.def("timing_feature", [](const std::vector<int>& board) {
        return timing(list_to_board(board));
    });
    m.def("backbone_feature", [](const std::vector<int>& board) {
        return backbone(list_to_board(board));
    });
    m.def("backg_feature", [](const std::vector<int>& board) {
        return backg(list_to_board(board));
    });
    m.def("backg1_feature", [](const std::vector<int>& board) {
        return backg1(list_to_board(board));
    });
    m.def("enter_loss", [](const std::vector<int>& board) {
        return enter_loss(list_to_board(board));
    });
    m.def("containment_feature", [](const std::vector<int>& board) {
        return containment(list_to_board(board));
    });
    m.def("acontainment_feature", [](const std::vector<int>& board) {
        return acontainment(list_to_board(board));
    });
    m.def("mobility_feature", [](const std::vector<int>& board) {
        return mobility(list_to_board(board));
    });
    m.def("moment2_feature", [](const std::vector<int>& board) {
        return moment2(list_to_board(board));
    });
    m.def("back_rescue_escapes", [](const std::vector<int>& board) {
        return back_rescue_escapes(list_to_board(board));
    });
    m.def("init_escape_tables", &init_escape_tables,
          "Initialize the escape lookup tables (called automatically on first use)");

    // --- CUDA GPU Supervised Learning ---
    m.def("cuda_available", &cuda_available,
          "Check if CUDA GPU is available");

    m.def("cuda_supervised_train", [](py::array_t<int32_t> boards_np,
                                       py::array_t<float> targets_np,
                                       const std::string& weights_path,
                                       int n_hidden,
                                       int n_inputs,
                                       float alpha,
                                       int epochs,
                                       int batch_size,
                                       uint32_t seed,
                                       int print_interval,
                                       const std::string& save_path,
                                       std::shared_ptr<ScenarioSet> benchmark_ss,
                                       py::object sample_weights_obj,
                                       const std::string& label) {
        // Validate input shapes
        auto boards_info = boards_np.request();
        auto targets_info = targets_np.request();
        if (boards_info.ndim != 2 || boards_info.shape[1] != 26) {
            throw std::runtime_error("boards must be shape [N, 26]");
        }
        if (targets_info.ndim != 2 || targets_info.shape[1] != 5) {
            throw std::runtime_error("targets must be shape [N, 5]");
        }
        int n_positions = static_cast<int>(boards_info.shape[0]);
        if (targets_info.shape[0] != n_positions) {
            throw std::runtime_error("boards and targets must have same number of rows");
        }

        // Handle optional sample_weights
        const float* sample_weights_ptr = nullptr;
        py::array_t<float> sample_weights_np;
        if (!sample_weights_obj.is_none()) {
            sample_weights_np = sample_weights_obj.cast<py::array_t<float>>();
            auto sw_info = sample_weights_np.request();
            if (sw_info.ndim != 1 || sw_info.shape[0] != n_positions) {
                throw std::runtime_error("sample_weights must be shape [N]");
            }
            sample_weights_ptr = static_cast<const float*>(sw_info.ptr);
        }

        const int32_t* boards_ptr = static_cast<const int32_t*>(boards_info.ptr);
        const float* targets_ptr = static_cast<const float*>(targets_info.ptr);

        // Pre-encode all positions on CPU
        std::vector<float> all_inputs(n_positions * n_inputs);
        for (int i = 0; i < n_positions; ++i) {
            Board b;
            for (int j = 0; j < 26; ++j) {
                b[j] = boards_ptr[i * 26 + j];
            }
            if (n_inputs == EXTENDED_CONTACT_INPUTS) {
                auto inp = compute_extended_contact_inputs(b);
                std::copy(inp.begin(), inp.end(), &all_inputs[i * n_inputs]);
            } else {
                auto inp = compute_tesauro_inputs(b);
                std::copy(inp.begin(), inp.end(), &all_inputs[i * n_inputs]);
            }
        }

        std::cout << "Pre-encoded " << n_positions << " positions (" << n_inputs << " inputs each)"
                  << "  hidden=" << n_hidden << "  alpha=" << alpha << "  batch=" << batch_size << "  seed=" << seed;
        if (!label.empty()) {
            std::cout << "  [" << label << "]";
        }
        if (sample_weights_ptr) {
            std::cout << "  (sample weights enabled)";
        }
        std::cout << std::endl;

        // Build config
        SupervisedTrainConfig config;
        config.n_hidden = n_hidden;
        config.n_inputs = n_inputs;
        config.alpha = alpha;
        config.epochs = epochs;
        config.batch_size = batch_size;
        config.seed = seed;
        config.starting_weights = weights_path;
        config.save_path = save_path;
        config.print_interval = print_interval;
        config.inputs = all_inputs.data();
        config.targets = targets_ptr;
        config.sample_weights = sample_weights_ptr;
        config.n_positions = n_positions;
        if (benchmark_ss && !benchmark_ss->scenarios.empty()) {
            config.benchmark_scenarios = &benchmark_ss->scenarios;
        }

        py::gil_scoped_release release;
        SupervisedTrainResult train_result = cuda_supervised_train(config);
        py::gil_scoped_acquire acquire;

        // Return results as dict
        py::dict result;
        result["best_score"] = train_result.best_score;
        result["best_epoch"] = train_result.best_epoch;
        result["epochs_completed"] = train_result.epochs_completed;
        result["total_seconds"] = train_result.total_seconds;
        result["weights_path"] = train_result.weights_path;
        result["best_weights_path"] = train_result.best_weights_path;
        return result;
    }, "Run GPU-accelerated supervised learning training",
       py::arg("boards"),
       py::arg("targets"),
       py::arg("weights_path") = "",
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = NN_INPUTS,
       py::arg("alpha") = 1.0f,
       py::arg("epochs") = 100,
       py::arg("batch_size") = 4096,
       py::arg("seed") = 42,
       py::arg("print_interval") = 1,
       py::arg("save_path") = "",
       py::arg("benchmark_scenarios") = std::shared_ptr<ScenarioSet>(nullptr),
       py::arg("sample_weights") = py::none(),
       py::arg("label") = "");

    // --- Pre-encoded GPU SL training (skips CPU encoding) ---
    m.def("cuda_supervised_train_preencoded", [](py::array_t<float> inputs_np,
                                                  py::array_t<float> targets_np,
                                                  const std::string& weights_path,
                                                  int n_hidden,
                                                  int n_inputs,
                                                  float alpha,
                                                  int epochs,
                                                  int batch_size,
                                                  uint32_t seed,
                                                  int print_interval,
                                                  const std::string& save_path,
                                                  std::shared_ptr<ScenarioSet> benchmark_ss,
                                                  py::object sample_weights_obj,
                                                  const std::string& label) {
        auto inputs_info = inputs_np.request();
        auto targets_info = targets_np.request();
        if (inputs_info.ndim != 2)
            throw std::runtime_error("inputs must be 2D array [N, n_inputs]");
        if (targets_info.ndim != 2 || targets_info.shape[1] != 5)
            throw std::runtime_error("targets must be shape [N, 5]");
        int n_positions = static_cast<int>(inputs_info.shape[0]);
        if (inputs_info.shape[1] != n_inputs)
            throw std::runtime_error("inputs dim 1 must match n_inputs");
        if (targets_info.shape[0] != n_positions)
            throw std::runtime_error("inputs and targets must have same N");

        const float* sample_weights_ptr = nullptr;
        py::array_t<float> sample_weights_np;
        if (!sample_weights_obj.is_none()) {
            sample_weights_np = sample_weights_obj.cast<py::array_t<float>>();
            auto sw_info = sample_weights_np.request();
            if (sw_info.ndim != 1 || sw_info.shape[0] != n_positions)
                throw std::runtime_error("sample_weights must be shape [N]");
            sample_weights_ptr = static_cast<const float*>(sw_info.ptr);
        }

        const float* inputs_ptr = static_cast<const float*>(inputs_info.ptr);
        const float* targets_ptr = static_cast<const float*>(targets_info.ptr);

        SupervisedTrainConfig config;
        config.n_hidden = n_hidden;
        config.n_inputs = n_inputs;
        config.alpha = alpha;
        config.epochs = epochs;
        config.batch_size = batch_size;
        config.seed = seed;
        config.starting_weights = weights_path;
        config.save_path = save_path;
        config.print_interval = print_interval;
        config.inputs = inputs_ptr;
        config.targets = targets_ptr;
        config.sample_weights = sample_weights_ptr;
        config.n_positions = n_positions;
        if (benchmark_ss && !benchmark_ss->scenarios.empty()) {
            config.benchmark_scenarios = &benchmark_ss->scenarios;
        }

        py::gil_scoped_release release;
        SupervisedTrainResult train_result = cuda_supervised_train(config);
        py::gil_scoped_acquire acquire;

        py::dict result;
        result["best_score"] = train_result.best_score;
        result["best_epoch"] = train_result.best_epoch;
        result["epochs_completed"] = train_result.epochs_completed;
        result["total_seconds"] = train_result.total_seconds;
        result["weights_path"] = train_result.weights_path;
        result["best_weights_path"] = train_result.best_weights_path;
        return result;
    }, "GPU SL training with pre-encoded float inputs (skips CPU encoding)",
       py::arg("inputs"),
       py::arg("targets"),
       py::arg("weights_path") = "",
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = NN_INPUTS,
       py::arg("alpha") = 1.0f,
       py::arg("epochs") = 100,
       py::arg("batch_size") = 4096,
       py::arg("seed") = 42,
       py::arg("print_interval") = 1,
       py::arg("save_path") = "",
       py::arg("benchmark_scenarios") = std::shared_ptr<ScenarioSet>(nullptr),
       py::arg("sample_weights") = py::none(),
       py::arg("label") = "");

    // --- Utility functions for debugging ---
    m.def("flip_board", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        auto f = flip(b);
        std::vector<int> result(f.begin(), f.end());
        return result;
    }, "Flip board perspective");

    m.def("possible_moves", [](const std::vector<int>& board, int d1, int d2) {
        auto b = list_to_board(board);
        std::vector<Board> results;
        possible_boards(b, d1, d2, results);
        std::vector<std::vector<int>> out;
        for (const auto& r : results) {
            out.emplace_back(r.begin(), r.end());
        }
        return out;
    }, "Generate all legal post-move boards");

    bgsage_python::bind_move_arrays(m);

    m.def("possible_single_die_moves", [](const std::vector<int>& board, int die) {
        auto b = list_to_board(board);
        std::vector<Board> results;
        possible_boards_one_die(b, die, results);

        // Build list of {from, to, board} dicts by comparing each result to input
        py::list out;
        for (const auto& nb : results) {
            int from_pt = -1, to_pt = -1;

            // Find which point lost a checker (from)
            if (b[25] > 0 && nb[25] < b[25]) {
                from_pt = 25; // entered from bar
            } else {
                for (int i = 1; i <= 24; ++i) {
                    if (nb[i] < b[i] && b[i] > 0) {
                        from_pt = i;
                        break;
                    }
                }
            }

            // Find which point gained a checker (to), or 0 for bear-off
            for (int i = 1; i <= 24; ++i) {
                // Check if player 1 gained a checker here
                int p1_before = b[i] > 0 ? b[i] : 0;
                int p1_after = nb[i] > 0 ? nb[i] : 0;
                // Also handle hitting: b[i] == -1, nb[i] == 1
                if (b[i] < 0 && nb[i] > 0) p1_after = nb[i];
                if (p1_after > p1_before) {
                    to_pt = i;
                    break;
                }
            }
            if (to_pt == -1) {
                // Must be bearing off
                to_pt = 0;
            }

            py::dict d;
            d["from"] = from_pt;
            d["to"] = to_pt;
            d["board"] = std::vector<int>(nb.begin(), nb.end());
            out.append(d);
        }
        return out;
    }, "Generate all legal single-die moves with from/to info",
       py::arg("board"), py::arg("die"));

    m.def("check_game_over", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        return static_cast<int>(check_game_over(b));
    }, "Check if game is over. Returns 0=not over, 1/2/3=win single/gammon/bg, -1/-2/-3=loss",
       py::arg("board"));

    m.def("invert_probs_py", [](const std::array<float, NUM_OUTPUTS>& p) {
        return invert_probs(p);
    }, "Invert probabilities from one perspective to the other");

    // --- Multi-Ply Strategy ---
    py::class_<MultiPlyStrategy, Strategy, std::shared_ptr<MultiPlyStrategy>>(m, "MultiPlyStrategy")
        .def("n_plies", &MultiPlyStrategy::n_plies)
        .def("clear_cache", &MultiPlyStrategy::clear_cache)
        .def("cache_size", &MultiPlyStrategy::cache_size)
        .def("cache_hits", &MultiPlyStrategy::cache_hits)
        .def("cache_misses", &MultiPlyStrategy::cache_misses)
        .def("set_prefilter_params", &MultiPlyStrategy::set_prefilter_params,
             py::arg("threshold"), py::arg("keep"),
             "PubEval pre-filter of the opponent's replies inside N-ply: when a reply "
             "list is longer than `threshold`, PubEval keeps the best `keep` before the "
             "NN sees them. A huge threshold disables the pre-filter.")
        .def("set_cache_enabled", &MultiPlyStrategy::set_cache_enabled,
             py::arg("enabled") = true)
        .def("cache_enabled", &MultiPlyStrategy::cache_enabled)
        .def("best_move_index", [](MultiPlyStrategy& self,
                                    const py::list& candidates_list,
                                    const std::vector<int>& pre_move_board) {
            std::vector<Board> candidates;
            candidates.reserve(candidates_list.size());
            for (const auto& item : candidates_list) {
                candidates.push_back(list_to_board(item.cast<std::vector<int>>()));
            }
            auto pmb = list_to_board(pre_move_board);
            int idx;
            {
                py::gil_scoped_release release;
                idx = self.best_move_index(candidates, pmb);
            }
            return idx;
        }, "Find best move index using iterative deepening filter chain",
           py::arg("candidates"), py::arg("pre_move_board"))
        .def("filter_chain", [](const MultiPlyStrategy& self) {
            py::list result;
            for (const auto& step : self.filter_chain()) {
                py::dict d;
                d["ply"] = step.ply;
                d["max_moves"] = step.max_moves;
                d["threshold"] = step.threshold;
                result.append(d);
            }
            return result;
        }, "Return the iterative deepening filter chain")
        .def("evaluate_board", [](MultiPlyStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            std::array<float, NUM_OUTPUTS> probs;
            double eq;
            {
                py::gil_scoped_release release;
                auto b = list_to_board(board);
                auto pmb = list_to_board(pre_move_board);
                probs = self.evaluate_probs(b, pmb);
                eq = NeuralNetwork::compute_equity(probs);
            }
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board at N-ply depth, returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    py::class_<MoveFilter>(m, "MoveFilter")
        .def(py::init<>())
        .def(py::init<int, float>(),
             py::arg("max_moves"), py::arg("threshold"))
        .def_readwrite("max_moves", &MoveFilter::max_moves)
        .def_readwrite("threshold", &MoveFilter::threshold);

    m.attr("MOVE_FILTER_TINY")   = MoveFilters::TINY;
    m.attr("MOVE_FILTER_NARROW") = MoveFilters::NARROW;
    m.attr("MOVE_FILTER_NORMAL") = MoveFilters::NORMAL;
    m.attr("MOVE_FILTER_LARGE")  = MoveFilters::LARGE;
    m.attr("MOVE_FILTER_HUGE")   = MoveFilters::HUGE_;

    // Create N-ply strategy wrapping a 5-NN GamePlanStrategy
    m.def("create_multipy_5nn", [](const std::string& purerace_w,
                                    const std::string& racing_w,
                                    const std::string& attacking_w,
                                    const std::string& priming_w,
                                    const std::string& anchoring_w,
                                    int n_h_purerace,
                                    int n_h_racing,
                                    int n_h_attacking,
                                    int n_h_priming,
                                    int n_h_anchoring,
                                    int n_plies,
                                    int filter_max_moves,
                                    float filter_threshold,
                                    bool full_depth_opponent,
                                    bool parallel_evaluate,
                                    int parallel_threads) {
        auto base = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        MoveFilter filter{filter_max_moves, filter_threshold};
        auto strat = std::make_shared<MultiPlyStrategy>(
            base, n_plies, filter, full_depth_opponent,
            parallel_evaluate, parallel_threads);
        static auto pubeval = std::make_shared<PubEval>();
        strat->set_move_prefilter(pubeval);
        return strat;
    }, "Create N-ply strategy wrapping 5-NN GamePlanStrategy",
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 120,
       py::arg("n_hidden_racing") = 250,
       py::arg("n_hidden_attacking") = 250,
       py::arg("n_hidden_priming") = 250,
       py::arg("n_hidden_anchoring") = 250,
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("full_depth_opponent") = false,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);

    // Create hybrid N-ply strategy with separate filter and leaf 5-NN strategies.
    // The filter strategy (small/fast) is used for 1-ply filtering and opponent
    // move selection. The leaf strategy (large/accurate) is used for leaf evaluations.
    m.def("create_multipy_hybrid_5nn", [](
            // Leaf (accurate) strategy weights
            const std::string& purerace_w,
            const std::string& racing_w,
            const std::string& attacking_w,
            const std::string& priming_w,
            const std::string& anchoring_w,
            int n_h_purerace, int n_h_racing, int n_h_attacking,
            int n_h_priming, int n_h_anchoring,
            // Filter (fast) strategy weights
            const std::string& filter_purerace_w,
            const std::string& filter_racing_w,
            const std::string& filter_attacking_w,
            const std::string& filter_priming_w,
            const std::string& filter_anchoring_w,
            int filter_n_h_purerace, int filter_n_h_racing, int filter_n_h_attacking,
            int filter_n_h_priming, int filter_n_h_anchoring,
            // Multi-ply config
            int n_plies, int filter_max_moves, float filter_threshold,
            bool full_depth_opponent, bool parallel_evaluate, int parallel_threads) {
        auto leaf = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        auto filter = std::make_shared<GamePlanStrategy>(
            filter_purerace_w, filter_racing_w, filter_attacking_w,
            filter_priming_w, filter_anchoring_w,
            filter_n_h_purerace, filter_n_h_racing, filter_n_h_attacking,
            filter_n_h_priming, filter_n_h_anchoring);
        MoveFilter mf{filter_max_moves, filter_threshold};
        auto strat = std::make_shared<MultiPlyStrategy>(
            leaf, filter, n_plies, mf, full_depth_opponent,
            parallel_evaluate, parallel_threads);
        static auto pubeval = std::make_shared<PubEval>();
        strat->set_move_prefilter(pubeval);
        return strat;
    }, "Create hybrid N-ply strategy with separate filter and leaf 5-NN strategies",
       py::arg("purerace_weights"), py::arg("racing_weights"),
       py::arg("attacking_weights"), py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 200, py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400, py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("filter_purerace_weights"), py::arg("filter_racing_weights"),
       py::arg("filter_attacking_weights"), py::arg("filter_priming_weights"),
       py::arg("filter_anchoring_weights"),
       py::arg("filter_n_hidden_purerace") = 100, py::arg("filter_n_hidden_racing") = 200,
       py::arg("filter_n_hidden_attacking") = 200, py::arg("filter_n_hidden_priming") = 200,
       py::arg("filter_n_hidden_anchoring") = 200,
       py::arg("n_plies") = 2, py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f, py::arg("full_depth_opponent") = false,
       py::arg("parallel_evaluate") = false, py::arg("parallel_threads") = 0);

    // Create N-ply strategy wrapping a single NNStrategy
    m.def("create_multipy_nn", [](const std::string& weights_path,
                                   int n_hidden,
                                   int n_inputs,
                                   int n_plies,
                                   int filter_max_moves,
                                   float filter_threshold,
                                   bool full_depth_opponent,
                                   bool parallel_evaluate,
                                   int parallel_threads) {
        auto base = std::make_shared<NNStrategy>(weights_path, n_hidden, n_inputs);
        MoveFilter filter{filter_max_moves, filter_threshold};
        return std::make_shared<MultiPlyStrategy>(
            base, n_plies, filter, full_depth_opponent,
            parallel_evaluate, parallel_threads);
    }, "Create N-ply strategy wrapping a single NNStrategy",
       py::arg("weights_path"),
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = 196,
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("full_depth_opponent") = false,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);

    // Benchmark scoring with MultiPlyStrategy
    m.def("score_benchmarks_multipy", [](const ScenarioSet& ss,
                                          std::shared_ptr<MultiPlyStrategy> strat,
                                          int n_threads) {
        strat->clear_cache();
        py::gil_scoped_release release;
        return run_score_benchmarks(*strat, ss.scenarios, n_threads);
    }, "Score benchmarks using multi-ply strategy",
       py::arg("scenarios"),
       py::arg("strategy"),
       py::arg("n_threads") = 0);

    // Multi-ply vs PubEval game simulation
    m.def("play_games_multipy_vs_pubeval", [](std::shared_ptr<MultiPlyStrategy> strat,
                                               int n_games,
                                               uint32_t seed,
                                               PubEval::WeightSource pe_weights,
                                               int n_threads) {
        strat->clear_cache();
        PubEval pe_strat(pe_weights);
        py::gil_scoped_release release;
        return play_games_parallel(*strat, pe_strat, n_games, seed, n_threads);
    }, "Play games: multi-ply strategy (p1) vs PubEval (p2)",
       py::arg("strategy"),
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("pe_weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // ======================== Per-scenario benchmark scoring ========================

    m.def("score_benchmarks_per_scenario_5nn", [](const ScenarioSet& ss,
                                                   const std::string& purerace_w,
                                                   const std::string& racing_w,
                                                   const std::string& attacking_w,
                                                   const std::string& priming_w,
                                                   const std::string& anchoring_w,
                                                   int n_h_purerace,
                                                   int n_h_racing,
                                                   int n_h_attacking,
                                                   int n_h_priming,
                                                   int n_h_anchoring,
                                                   int n_threads) {
        GamePlanStrategy strat(purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
                               n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        const int n = static_cast<int>(ss.scenarios.size());
        std::vector<double> errors(n);
        {
            py::gil_scoped_release release;
            score_benchmarks_per_scenario(strat, ss.scenarios, errors.data(), n_threads);
        }
        return errors;
    }, "Score benchmarks per-scenario using 5-NN, returns list of errors",
       py::arg("scenarios"),
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 120,
       py::arg("n_hidden_racing") = 250,
       py::arg("n_hidden_attacking") = 250,
       py::arg("n_hidden_priming") = 250,
       py::arg("n_hidden_anchoring") = 250,
       py::arg("n_threads") = 0);

    // ======================== Benchmark PR scoring ========================

    // Score a 1-ply strategy against benchmark PR data.
    // decisions: list of dicts with 'board', 'dice', 'candidates', 'rollout_equities'
    // Returns a dict with overall PR, per-plan PR, per-plan counts, etc.
    m.def("score_benchmark_pr_1ply", [](py::list decisions_py,
                                         const std::string& purerace_w,
                                         const std::string& racing_w,
                                         const std::string& attacking_w,
                                         const std::string& priming_w,
                                         const std::string& anchoring_w,
                                         int n_h_purerace,
                                         int n_h_racing,
                                         int n_h_attacking,
                                         int n_h_priming,
                                         int n_h_anchoring,
                                         int n_threads) {
        // Parse decisions from Python
        std::vector<PRDecision> decisions;
        decisions.reserve(decisions_py.size());
        for (auto item : decisions_py) {
            PRDecision dec;
            auto d = item.cast<py::dict>();
            dec.board = list_to_board(d["board"].cast<std::vector<int>>());
            auto dice = d["dice"].cast<std::vector<int>>();
            dec.die1 = dice[0];
            dec.die2 = dice[1];
            auto cands = d["candidates"].cast<std::vector<std::vector<int>>>();
            for (auto& c : cands) {
                dec.candidates.push_back(list_to_board(c));
            }
            dec.rollout_equities = d["rollout_equities"].cast<std::vector<double>>();
            decisions.push_back(std::move(dec));
        }

        GamePlanStrategy strat(purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
                               n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        MoveFilter filter{5, 0.08f};  // TINY (unused for 1-ply but needed by signature)
        PRResult result;
        {
            py::gil_scoped_release release;
            result = score_benchmark_pr(strat, nullptr, decisions, filter, n_threads);
        }

        py::dict out;
        out["overall_pr"] = result.overall_pr();
        out["total_decisions"] = result.total_decisions();
        out["total_error"] = result.total_error();
        out["n_outside"] = result.n_outside;
        out["n_skipped"] = result.n_skipped;
        py::dict gp_pr, gp_n, gp_n_err;
        const char* gp_names[] = {"purerace", "racing", "attacking", "priming", "anchoring"};
        for (int i = 0; i < 5; ++i) {
            gp_pr[gp_names[i]] = result.gp_pr(i);
            gp_n[gp_names[i]] = result.gp_n_decisions[i];
            gp_n_err[gp_names[i]] = result.gp_n_with_error[i];
        }
        out["per_plan_pr"] = gp_pr;
        out["per_plan_n"] = gp_n;
        out["per_plan_n_with_error"] = gp_n_err;
        return out;
    }, "Score 1-ply strategy against benchmark PR data (parallel)",
       py::arg("decisions"),
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 200,
       py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400,
       py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("n_threads") = 0);

    // Score an N-ply strategy against benchmark PR data.
    // Uses 1-ply pre-filter + full-depth scoring on survivors.
    m.def("score_benchmark_pr_nply", [](py::list decisions_py,
                                         const std::string& purerace_w,
                                         const std::string& racing_w,
                                         const std::string& attacking_w,
                                         const std::string& priming_w,
                                         const std::string& anchoring_w,
                                         int n_h_purerace,
                                         int n_h_racing,
                                         int n_h_attacking,
                                         int n_h_priming,
                                         int n_h_anchoring,
                                         int n_plies,
                                         int filter_max_moves,
                                         float filter_threshold,
                                         int n_threads) {
        // Parse decisions from Python
        std::vector<PRDecision> decisions;
        decisions.reserve(decisions_py.size());
        for (auto item : decisions_py) {
            PRDecision dec;
            auto d = item.cast<py::dict>();
            dec.board = list_to_board(d["board"].cast<std::vector<int>>());
            auto dice = d["dice"].cast<std::vector<int>>();
            dec.die1 = dice[0];
            dec.die2 = dice[1];
            auto cands = d["candidates"].cast<std::vector<std::vector<int>>>();
            for (auto& c : cands) {
                dec.candidates.push_back(list_to_board(c));
            }
            dec.rollout_equities = d["rollout_equities"].cast<std::vector<double>>();
            decisions.push_back(std::move(dec));
        }

        auto base = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        MoveFilter filter{filter_max_moves, filter_threshold};
        MultiPlyStrategy strat(base, n_plies, filter);
        strat.clear_cache();

        PRResult result;
        {
            py::gil_scoped_release release;
            result = score_benchmark_pr(strat, base.get(), decisions, filter, n_threads);
        }

        py::dict out;
        out["overall_pr"] = result.overall_pr();
        out["total_decisions"] = result.total_decisions();
        out["total_error"] = result.total_error();
        out["n_outside"] = result.n_outside;
        out["n_skipped"] = result.n_skipped;
        py::dict gp_pr, gp_n, gp_n_err;
        const char* gp_names[] = {"purerace", "racing", "attacking", "priming", "anchoring"};
        for (int i = 0; i < 5; ++i) {
            gp_pr[gp_names[i]] = result.gp_pr(i);
            gp_n[gp_names[i]] = result.gp_n_decisions[i];
            gp_n_err[gp_names[i]] = result.gp_n_with_error[i];
        }
        out["per_plan_pr"] = gp_pr;
        out["per_plan_n"] = gp_n;
        out["per_plan_n_with_error"] = gp_n_err;
        return out;
    }, "Score N-ply strategy against benchmark PR data (parallel)",
       py::arg("decisions"),
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 200,
       py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400,
       py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0);

    // ======================== Rollout Strategy ========================

    py::class_<RolloutConfig>(m, "RolloutConfig")
        .def(py::init<>())
        .def_readwrite("n_trials", &RolloutConfig::n_trials)
        .def_readwrite("truncation_depth", &RolloutConfig::truncation_depth)
        .def_readwrite("decision_ply", &RolloutConfig::decision_ply)
        .def_readwrite("truncation_ply", &RolloutConfig::truncation_ply)
        .def_readwrite("enable_vr", &RolloutConfig::enable_vr)
        .def_readwrite("filter", &RolloutConfig::filter)
        .def_readwrite("n_threads", &RolloutConfig::n_threads)
        .def_readwrite("seed", &RolloutConfig::seed)
        .def_readwrite("ultra_late_threshold", &RolloutConfig::ultra_late_threshold)
        .def_readwrite("cubeful_trial_moves", &RolloutConfig::cubeful_trial_moves)
        .def_readwrite("cubeful_late_threshold", &RolloutConfig::cubeful_late_threshold)
        .def_readwrite("target_se", &RolloutConfig::target_se)
        .def_readwrite("max_batches", &RolloutConfig::max_batches);

    // TrialEvalConfig: per-purpose evaluation config for rollout trials
    py::class_<TrialEvalConfig>(m, "TrialEvalConfig")
        .def(py::init<>())
        .def(py::init([](int ply, int rollout_trials, int rollout_depth, int rollout_ply) {
            TrialEvalConfig c;
            c.ply = ply;
            c.rollout_trials = rollout_trials;
            c.rollout_depth = rollout_depth;
            c.rollout_ply = rollout_ply;
            return c;
        }), "Create TrialEvalConfig (set ply for N-ply, or rollout_trials>0 for truncated rollout)",
           py::arg("ply") = 0,
           py::arg("rollout_trials") = 0,
           py::arg("rollout_depth") = 5,
           py::arg("rollout_ply") = 1)
        .def_readwrite("ply", &TrialEvalConfig::ply)
        .def_readwrite("rollout_trials", &TrialEvalConfig::rollout_trials)
        .def_readwrite("rollout_depth", &TrialEvalConfig::rollout_depth)
        .def_readwrite("rollout_ply", &TrialEvalConfig::rollout_ply)
        .def("is_set", &TrialEvalConfig::is_set)
        .def("is_rollout", &TrialEvalConfig::is_rollout);

    py::class_<RolloutResult>(m, "RolloutResult")
        .def_readonly("equity", &RolloutResult::equity)
        .def_readonly("std_error", &RolloutResult::std_error)
        .def_readonly("mean_probs", &RolloutResult::mean_probs)
        .def_readonly("prob_std_errors", &RolloutResult::prob_std_errors)
        .def_readonly("scalar_vr_equity", &RolloutResult::scalar_vr_equity)
        .def_readonly("scalar_vr_se", &RolloutResult::scalar_vr_se);

    py::class_<RolloutStrategy, Strategy, std::shared_ptr<RolloutStrategy>>(m, "RolloutStrategy")
        .def("config", &RolloutStrategy::config, py::return_value_policy::reference_internal)
        .def("clear_internal_caches", &RolloutStrategy::clear_internal_caches,
             "Clear thread-local N-ply caches to prevent state accumulation")
        .def("cancel", &RolloutStrategy::cancel,
             "Request cancellation of in-progress rollout. Thread-safe.")
        .def("reset_cancel", &RolloutStrategy::reset_cancel,
             "Clear cancellation flag. Call before reusing for a new rollout.")
        .def("is_cancelled", &RolloutStrategy::is_cancelled,
             "Check if cancellation was requested.")
        .def("set_move_filter", [](RolloutStrategy& self,
                                     PubEval& filter) {
            self.set_move_filter(std::make_shared<PubEval>(filter));
        }, "Set PubEval or other cheap strategy as pre-filter for N-ply opponent moves",
           py::arg("filter"))
        .def("rollout_position", [](const RolloutStrategy& self,
                                     const std::vector<int>& board_vec) {
            Board board = list_to_board(board_vec);
            py::gil_scoped_release release;
            return self.rollout_position(board);
        }, "Rollout a single post-move position",
           py::arg("board"))
        .def("evaluate_board", [](RolloutStrategy& self,
                                   const std::vector<int>& board_vec,
                                   const std::vector<int>& pre_move_board,
                                   py::object progress_callback) {
            auto b = list_to_board(board_vec);
            ProgressBridge bridge(progress_callback, [&self]() { self.cancel(); });
            RolloutProgressCallback cpp_progress = bridge.callback();
            RolloutResult r;
            {
                py::gil_scoped_release release;
                try {
                    r = self.rollout_position(b, cpp_progress);
                } catch (const RolloutCancelled&) {
                    // Our own cancel, if the callback raised; rethrown below as
                    // the user's exception. A genuine external cancel re-throws.
                    if (!bridge.failed()) throw;
                }
            }
            if (bridge.failed()) {
                self.reset_cancel();
                bridge.rethrow_if_failed();
            }
            py::dict result;
            result["probs"] = r.mean_probs;
            result["equity"] = r.equity;
            result["std_error"] = r.std_error;
            result["prob_std_errors"] = r.prob_std_errors;
            result["scalar_vr_equity"] = r.scalar_vr_equity;
            result["scalar_vr_se"] = r.scalar_vr_se;
            return result;
        }, "Evaluate board via rollout, returns probs, equity, std_error, prob_std_errors, scalar_vr_equity/se",
           py::arg("board"), py::arg("pre_move_board"),
           py::arg("progress") = py::none())
        .def("cubeful_evaluate_board", [](RolloutStrategy& self,
                                           const std::vector<int>& board_vec,
                                           const std::vector<int>& /*pre_move_board*/,
                                           int cube_value,
                                           CubeOwner owner,
                                           int away1,
                                           int away2,
                                           bool is_crawford,
                                           float cube_x_override,
                                           bool jacoby,
                                           bool beaver,
                                           int max_cube_value,
                                           py::object progress_callback) {
            auto b = list_to_board(board_vec);
            CubeInfo ci{cube_value, owner, {away1, away2, is_crawford},
                        cube_x_override, jacoby, beaver, max_cube_value};

            ProgressBridge bridge(progress_callback, [&self]() { self.cancel(); });
            RolloutProgressCallback cpp_progress = bridge.callback();

            RolloutStrategy::CubefulPositionResult cpr;
            {
                py::gil_scoped_release release;
                try {
                    cpr = self.cubeful_rollout_position(b, ci, cpp_progress);
                } catch (const RolloutCancelled&) {
                    if (!bridge.failed()) throw;
                }
            }
            if (bridge.failed()) {
                self.reset_cancel();
                bridge.rethrow_if_failed();
            }

            const auto& cl = cpr.cubeless;
            py::dict result;
            // Cubeless from the same rollout (post-move probs/equity in
            // SP's perspective — cubeful_rollout_position has already
            // inverted from opp's pre-roll perspective).
            result["probs"] = cl.mean_probs;
            result["equity"] = cl.equity;
            result["std_error"] = cl.std_error;
            result["prob_std_errors"] = cl.prob_std_errors;
            result["scalar_vr_equity"] = cl.scalar_vr_equity;
            result["scalar_vr_se"] = cl.scalar_vr_se;
            // Cubeful equity in basis-cube equity units (already converted
            // from MWC for match play inside cubeful_rollout_position).
            result["cubeful_equity"] = static_cast<float>(cpr.cubeful_equity);
            result["cubeful_se"] = static_cast<float>(cpr.cubeful_se);
            return result;
        }, "Rollout-level cubeful equity of a post-move position, including "
           "the opponent's optimal cube action at the start of their turn. "
           "Mirrors the multi-ply cubeful_equity_nply(opp_perspective) pattern "
           "so checker_play and cube_action stay consistent at the same "
           "eval level. Returns cubeless probs/equity from the same trials.",
           py::arg("board"), py::arg("pre_move_board"),
           py::arg("cube_value") = 1,
           py::arg("owner"),
           py::arg("away1") = 0,
           py::arg("away2") = 0,
           py::arg("is_crawford") = false,
           py::arg("cube_x_override") = -1.0f,
           py::arg("jacoby") = true,
           py::arg("beaver") = true,
           py::arg("max_cube_value") = 0,
           py::arg("progress") = py::none())
        .def("set_seed", &RolloutStrategy::set_seed, py::arg("seed"))
        .def("cube_decision", [](RolloutStrategy& self,
                                  const std::vector<int>& checkers,
                                  int cube_value,
                                  CubeOwner owner,
                                  int away1,
                                  int away2,
                                  bool is_crawford,
                                  float cube_x_override,
                                  bool jacoby,
                                  bool beaver,
                                  int max_cube_value,
                                  py::object progress_callback) {
            Board board = list_to_board(checkers);
            bool race = is_race(board);
            CubeInfo ci{cube_value, owner, {away1, away2, is_crawford},
                        cube_x_override, jacoby, beaver, max_cube_value};

            ProgressBridge bridge(progress_callback, [&self]() { self.cancel(); });
            RolloutProgressCallback cpp_progress = bridge.callback();

            RolloutStrategy::CubefulRolloutResult cfr;
            {
                py::gil_scoped_release release;
                try {
                    if (self.config().target_se > 0.0)
                        cfr = self.cubeful_cube_decision_batched(board, ci, cpp_progress);
                    else
                        cfr = self.cubeful_cube_decision(board, ci, cpp_progress);
                } catch (const RolloutCancelled&) {
                    if (!bridge.failed()) throw;
                }
            }
            if (bridge.failed()) {
                self.reset_cancel();
                bridge.rethrow_if_failed();
            }

            const auto& cl = cfr.cubeless;
            auto pre_roll_probs = cl.mean_probs;
            float cl_eq = cl.equity;
            double cl_se = cl.std_error;

            float equity_nd, equity_dt, equity_dp;
            float equity_nd_se, equity_dt_se;
            bool should_double, should_take;
            float optimal_equity;

            // The DT branch of `cubeful_cube_decision` always simulates "SP
            // doubles, opp takes", but that's an illegal move when SP doesn't
            // own (or share) the cube — equity_dt then represents an
            // impossible scenario and must not drive the optimal decision.
            // Mirrors the can_double guard in cube_decision_nply.
            const bool sp_can_double = can_double(ci);

            if (!ci.is_money()) {
                int a1 = ci.match.away1, a2 = ci.match.away2;
                int cv = ci.cube_value;
                bool craw = ci.match.is_crawford;

                float nd_m = static_cast<float>(cfr.nd_equity);
                float dt_m = static_cast<float>(cfr.dt_equity);
                float dp_m = dp_mwc(a1, a2, cv, craw);

                if (!sp_can_double) {
                    should_double = false;
                    should_take = true;
                } else {
                    bool auto_double = (!craw && a1 > 1 && a2 == 1);
                    if (auto_double) {
                        should_double = true;
                        should_take = (dt_m <= dp_m);
                    } else {
                        float best_mwc = std::min(dt_m, dp_m);
                        should_double = (best_mwc > nd_m);
                        should_take = (dt_m <= dp_m);
                    }
                }

                equity_nd = mwc2eq(nd_m, a1, a2, cv, craw);
                equity_dt = mwc2eq(dt_m, a1, a2, cv, craw);
                equity_dp = mwc2eq(dp_m, a1, a2, cv, craw);
                optimal_equity = should_double ? std::min(equity_dt, equity_dp)
                                               : equity_nd;

                // cfr.nd_se / dt_se are in MWC space because the per-trial
                // cubeful values from run_trial_unified are MWC for match
                // play. Scale to equity space by the local mwc2eq slope so
                // the SE matches the units of the converted means.
                equity_nd_se = mwc_se_to_eq_se(
                    static_cast<float>(cfr.nd_se), nd_m, a1, a2, cv, craw);
                equity_dt_se = mwc_se_to_eq_se(
                    static_cast<float>(cfr.dt_se), dt_m, a1, a2, cv, craw);
            } else {
                equity_dp = 1.0f;
                float actual_dt = static_cast<float>(cfr.dt_equity);
                equity_nd = static_cast<float>(cfr.nd_equity);

                if (ci.beaver && actual_dt < 0.0f) {
                    equity_dt = 2.0f * actual_dt;
                } else {
                    equity_dt = actual_dt;
                }

                if (!sp_can_double) {
                    should_double = false;
                    should_take = true;
                    optimal_equity = equity_nd;
                } else {
                    float best_double = std::min(equity_dt, equity_dp);
                    should_double = (best_double > equity_nd);
                    should_take = (equity_dt <= equity_dp);
                    optimal_equity = should_double ? best_double : equity_nd;
                }

                // Money-game SE is already in equity-per-basis-cube units.
                equity_nd_se = static_cast<float>(cfr.nd_se);
                equity_dt_se = static_cast<float>(cfr.dt_se);
            }

            bool is_beaver_result = false;
            if (ci.is_money() && ci.beaver && sp_can_double) {
                float actual_dt_check = static_cast<float>(cfr.dt_equity);
                is_beaver_result = (actual_dt_check < 0.0f);
            }

            py::dict result;
            result["probs"] = pre_roll_probs;
            result["prob_std_errors"] = cl.prob_std_errors;
            result["cubeless_equity"] = cl_eq;
            result["cubeless_se"] = cl_se;
            result["equity_nd"] = equity_nd;
            result["equity_nd_se"] = equity_nd_se;
            result["equity_dt"] = equity_dt;
            result["equity_dt_se"] = equity_dt_se;
            result["equity_dp"] = equity_dp;
            result["should_double"] = should_double;
            result["should_take"] = should_take;
            result["optimal_equity"] = optimal_equity;
            result["is_beaver"] = is_beaver_result;
            result["is_race"] = race;
            return result;
        }, "Cubeful cube-action rollout using an existing rollout strategy",
           py::arg("checkers"),
           py::arg("cube_value") = 1,
           py::arg("owner"),
           py::arg("away1") = 0,
           py::arg("away2") = 0,
           py::arg("is_crawford") = false,
           py::arg("cube_x_override") = -1.0f,
           py::arg("jacoby") = true,
           py::arg("beaver") = true,
           py::arg("max_cube_value") = 0,
           py::arg("progress") = py::none())
        .def("record_paths", [](RolloutStrategy& self,
                                 const std::vector<int>& checkers,
                                 int cube_value,
                                 CubeOwner owner,
                                 int away1,
                                 int away2,
                                 bool is_crawford,
                                 float cube_x_override,
                                 bool jacoby,
                                 bool beaver,
                                 int max_cube_value,
                                 int basis_cube,
                                 py::object progress_callback) {
            Board board = list_to_board(checkers);
            CubeInfo ci{cube_value, owner, {away1, away2, is_crawford},
                        cube_x_override, jacoby, beaver, max_cube_value};
            if (basis_cube <= 0) basis_cube = cube_value;

            ProgressBridge bridge(progress_callback, [&self]() { self.cancel(); });
            RolloutProgressCallback cpp_progress = bridge.callback();

            RolloutStrategy::RecordedPaths rp;
            {
                py::gil_scoped_release release;
                try {
                    rp = self.record_paths(board, ci, basis_cube, cpp_progress);
                } catch (const RolloutCancelled&) {
                    if (!bridge.failed()) throw;
                }
            }
            if (bridge.failed()) {
                self.reset_cancel();
                bridge.rethrow_if_failed();
            }
            return recorded_paths_to_dict(rp);
        }, "Recorded rollout: play n_trials games of one cubeful branch from a "
           "pre-roll position and return every game as flat numpy arrays. "
           "`cube_value`/`owner` are the cube AFTER the root cube decision; "
           "`basis_cube` (default: cube_value) is the cube before it. See "
           "BgBotAnalyzer.record_paths for every field.",
           py::arg("checkers"),
           py::arg("cube_value") = 1,
           py::arg("owner"),
           py::arg("away1") = 0,
           py::arg("away2") = 0,
           py::arg("is_crawford") = false,
           py::arg("cube_x_override") = -1.0f,
           py::arg("jacoby") = true,
           py::arg("beaver") = true,
           py::arg("max_cube_value") = 0,
           py::arg("basis_cube") = 0,
           py::arg("progress") = py::none());

    // Create rollout strategy wrapping a 5-NN GamePlanStrategy
    m.def("create_rollout_5nn", [](const std::string& purerace_w,
                                    const std::string& racing_w,
                                    const std::string& attacking_w,
                                    const std::string& priming_w,
                                    const std::string& anchoring_w,
                                    int n_h_purerace,
                                    int n_h_racing,
                                    int n_h_attacking,
                                    int n_h_priming,
                                    int n_h_anchoring,
                                    int n_trials,
                                    int truncation_depth,
                                    int decision_ply,
                                    int filter_max_moves,
                                    float filter_threshold,
                                    int n_threads,
                                    uint32_t seed,
                                    int late_ply,
                                    int late_threshold,
                                    bool enable_vr,
                                    bool parallelize_trials,
                                    const TrialEvalConfig& checker,
                                    const TrialEvalConfig& checker_late,
                                    const TrialEvalConfig& cube,
                                    const TrialEvalConfig& cube_late,
                                    int ultra_late_threshold) {
        auto base = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        RolloutConfig config;
        config.n_trials = n_trials;
        config.truncation_depth = truncation_depth;
        config.decision_ply = decision_ply;
        config.enable_vr = enable_vr;
        config.parallelize_trials = parallelize_trials;
        config.filter = {filter_max_moves, filter_threshold};
        config.n_threads = n_threads;
        config.seed = seed;
        config.late_ply = late_ply;
        config.late_threshold = late_threshold;
        config.checker = checker;
        config.checker_late = checker_late;
        config.cube = cube;
        config.cube_late = cube_late;
        config.ultra_late_threshold = ultra_late_threshold;
        return std::make_shared<RolloutStrategy>(base, config);
    }, "Create rollout strategy wrapping 5-NN GamePlanStrategy",
       py::arg("purerace_weights"),
       py::arg("racing_weights"),
       py::arg("attacking_weights"),
       py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 120,
       py::arg("n_hidden_racing") = 250,
       py::arg("n_hidden_attacking") = 250,
       py::arg("n_hidden_priming") = 250,
       py::arg("n_hidden_anchoring") = 250,
       py::arg("n_trials") = 36,
       py::arg("truncation_depth") = 7,
       py::arg("decision_ply") = 1,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0,
       py::arg("seed") = 42,
       py::arg("late_ply") = -1,
       py::arg("late_threshold") = 20,
       py::arg("enable_vr") = true,
       py::arg("parallelize_trials") = false,
       py::arg("checker") = TrialEvalConfig{},
       py::arg("checker_late") = TrialEvalConfig{},
       py::arg("cube") = TrialEvalConfig{},
       py::arg("cube_late") = TrialEvalConfig{},
       py::arg("ultra_late_threshold") = 2);

    // Create hybrid rollout strategy with separate filter and leaf 5-NN strategies.
    m.def("create_rollout_hybrid_5nn", [](
            // Leaf (accurate) strategy weights
            const std::string& purerace_w, const std::string& racing_w,
            const std::string& attacking_w, const std::string& priming_w,
            const std::string& anchoring_w,
            int n_h_purerace, int n_h_racing, int n_h_attacking,
            int n_h_priming, int n_h_anchoring,
            // Filter (fast) strategy weights
            const std::string& filter_purerace_w, const std::string& filter_racing_w,
            const std::string& filter_attacking_w, const std::string& filter_priming_w,
            const std::string& filter_anchoring_w,
            int filter_n_h_purerace, int filter_n_h_racing, int filter_n_h_attacking,
            int filter_n_h_priming, int filter_n_h_anchoring,
            // Rollout config
            int n_trials, int truncation_depth, int decision_ply,
            int filter_max_moves, float filter_threshold,
            int n_threads, uint32_t seed, int late_ply, int late_threshold,
            bool enable_vr, bool parallelize_trials,
            const TrialEvalConfig& checker, const TrialEvalConfig& checker_late,
            const TrialEvalConfig& cube, const TrialEvalConfig& cube_late,
            int ultra_late_threshold) {
        auto leaf = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        auto filter = std::make_shared<GamePlanStrategy>(
            filter_purerace_w, filter_racing_w, filter_attacking_w,
            filter_priming_w, filter_anchoring_w,
            filter_n_h_purerace, filter_n_h_racing, filter_n_h_attacking,
            filter_n_h_priming, filter_n_h_anchoring);
        RolloutConfig config;
        config.n_trials = n_trials;
        config.truncation_depth = truncation_depth;
        config.decision_ply = decision_ply;
        config.enable_vr = enable_vr;
        config.parallelize_trials = parallelize_trials;
        config.filter = {filter_max_moves, filter_threshold};
        config.n_threads = n_threads;
        config.seed = seed;
        config.late_ply = late_ply;
        config.late_threshold = late_threshold;
        config.checker = checker;
        config.checker_late = checker_late;
        config.cube = cube;
        config.cube_late = cube_late;
        config.ultra_late_threshold = ultra_late_threshold;
        return std::make_shared<RolloutStrategy>(leaf, filter, config);
    }, "Create hybrid rollout strategy with separate filter and leaf 5-NN strategies",
       py::arg("purerace_weights"), py::arg("racing_weights"),
       py::arg("attacking_weights"), py::arg("priming_weights"),
       py::arg("anchoring_weights"),
       py::arg("n_hidden_purerace") = 200, py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400, py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("filter_purerace_weights"), py::arg("filter_racing_weights"),
       py::arg("filter_attacking_weights"), py::arg("filter_priming_weights"),
       py::arg("filter_anchoring_weights"),
       py::arg("filter_n_hidden_purerace") = 100, py::arg("filter_n_hidden_racing") = 200,
       py::arg("filter_n_hidden_attacking") = 200, py::arg("filter_n_hidden_priming") = 200,
       py::arg("filter_n_hidden_anchoring") = 200,
       py::arg("n_trials") = 36, py::arg("truncation_depth") = 7,
       py::arg("decision_ply") = 1, py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f, py::arg("n_threads") = 0,
       py::arg("seed") = 42, py::arg("late_ply") = -1,
       py::arg("late_threshold") = 20, py::arg("enable_vr") = true,
       py::arg("parallelize_trials") = false,
       py::arg("checker") = TrialEvalConfig{},
       py::arg("checker_late") = TrialEvalConfig{},
       py::arg("cube") = TrialEvalConfig{},
       py::arg("cube_late") = TrialEvalConfig{},
       py::arg("ultra_late_threshold") = 2);

    // Score benchmarks using rollout strategy
    // n_threads=1 for outer loop because parallelism is within each scenario
    m.def("score_benchmarks_rollout", [](const ScenarioSet& ss,
                                          std::shared_ptr<RolloutStrategy> strat,
                                          int n_threads) {
        py::gil_scoped_release release;
        return run_score_benchmarks(*strat, ss.scenarios, n_threads);
    }, "Score benchmarks using rollout strategy",
       py::arg("scenarios"),
       py::arg("strategy"),
       py::arg("n_threads") = 1);

    // ======================== Doubling Cube (Janowski) ========================

    py::enum_<CubeOwner>(m, "CubeOwner")
        .value("CENTERED", CubeOwner::CENTERED)
        .value("PLAYER", CubeOwner::PLAYER)
        .value("OPPONENT", CubeOwner::OPPONENT);

    py::class_<CubeInfo>(m, "CubeInfo")
        .def(py::init<>())
        .def(py::init([](int value, CubeOwner owner) {
            return CubeInfo{value, owner};
        }), py::arg("cube_value") = 1, py::arg("owner") = CubeOwner::CENTERED)
        .def_readwrite("cube_value", &CubeInfo::cube_value)
        .def_readwrite("owner", &CubeInfo::owner);

    py::class_<CubeDecision>(m, "CubeDecision")
        .def_readonly("equity_nd", &CubeDecision::equity_nd)
        .def_readonly("equity_dt", &CubeDecision::equity_dt)
        .def_readonly("equity_dp", &CubeDecision::equity_dp)
        .def_readonly("should_double", &CubeDecision::should_double)
        .def_readonly("should_take", &CubeDecision::should_take)
        .def_readonly("optimal_equity", &CubeDecision::optimal_equity);

    m.def("cubeless_equity", [](const std::array<float, NUM_OUTPUTS>& probs) {
        return cubeless_equity(probs);
    }, "Compute cubeless equity from 5 probabilities",
       py::arg("probs"));

    // --- Match equity utilities ---
    m.def("get_met", [](int away1, int away2, bool is_crawford) {
        return get_met(away1, away2, is_crawford);
    }, "MET lookup: MWC for player needing away1 points vs opponent needing away2.",
       py::arg("away1"), py::arg("away2"), py::arg("is_crawford") = false);

    m.def("can_double_match", [](int away1, int away2, int cube_value,
                                  CubeOwner owner, bool is_crawford) {
        return can_double_match(away1, away2, cube_value, owner, is_crawford);
    }, "Can the player on roll legally double in match play?",
       py::arg("away1"), py::arg("away2"), py::arg("cube_value"),
       py::arg("owner"), py::arg("is_crawford"));

    m.def("get_met_after", [](int away1, int away2, int n_points,
                               bool player_wins, bool is_crawford) {
        return get_met_after(away1, away2, n_points, player_wins, is_crawford);
    }, "MWC for the player needing away1 points after n_points are scored "
       "(player_wins: by the player, else by the opponent). is_crawford: the "
       "game being scored is the Crawford game; post-Crawford is derived as in "
       "the engine (Crawford game, or someone already 1-away).",
       py::arg("away1"), py::arg("away2"), py::arg("n_points"),
       py::arg("player_wins"), py::arg("is_crawford") = false);

    m.def("dp_mwc", [](int away1, int away2, int cube_value, bool is_crawford) {
        return dp_mwc(away1, away2, cube_value, is_crawford);
    }, "Double/Pass MWC: the doubler's MWC when the opponent passes at cube_value.",
       py::arg("away1"), py::arg("away2"), py::arg("cube_value") = 1,
       py::arg("is_crawford") = false);

    m.def("cubeless_mwc", [](const std::array<float, 5>& probs,
                              int away1, int away2, int cube_value, bool is_crawford) {
        return cubeless_mwc(probs, away1, away2, cube_value, is_crawford);
    }, "Cubeless MWC from NN probs and match state.",
       py::arg("probs"), py::arg("away1"), py::arg("away2"),
       py::arg("cube_value") = 1, py::arg("is_crawford") = false);

    m.def("eq2mwc", [](float equity, int away1, int away2, int cube_value, bool is_crawford) {
        return eq2mwc(equity, away1, away2, cube_value, is_crawford);
    }, "Convert cubeless equity to MWC.",
       py::arg("equity"), py::arg("away1"), py::arg("away2"),
       py::arg("cube_value") = 1, py::arg("is_crawford") = false);

    m.def("mwc2eq", [](float mwc, int away1, int away2, int cube_value, bool is_crawford) {
        return mwc2eq(mwc, away1, away2, cube_value, is_crawford);
    }, "Convert MWC to cubeless equity.",
       py::arg("mwc"), py::arg("away1"), py::arg("away2"),
       py::arg("cube_value") = 1, py::arg("is_crawford") = false);

    m.def("cl2cf_money", [](const std::array<float, NUM_OUTPUTS>& probs,
                             CubeOwner owner, float cube_x, bool jacoby_active) {
        return cl2cf_money(probs, owner, cube_x, jacoby_active);
    }, "Cubeless-to-cubeful conversion (Janowski, money game). Returns cubeful equity normalized to cube=1.",
       py::arg("probs"), py::arg("owner"), py::arg("cube_x"),
       py::arg("jacoby_active") = false);

    // Unified cl2cf: money or match play
    m.def("cl2cf", [](const std::array<float, NUM_OUTPUTS>& probs,
                       int cube_value, CubeOwner owner, float cube_x,
                       int away1, int away2, bool is_crawford, bool jacoby) {
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby};
        return cl2cf(probs, ci, cube_x);
    }, "Cubeless-to-cubeful conversion (money or match). Returns cubeful equity.",
       py::arg("probs"), py::arg("cube_value"), py::arg("owner"), py::arg("cube_x"),
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true);

    // Live-cube cash points for match play (GNUbg GetPoints recursion).
    // Returns (player_cp, opp_cp) each in the respective player's P(win) space.
    // Player's live-cube take point = 1 - opp_cp.
    m.def("match_live_cash_points", [](int away1, int away2, int cube_value,
                                        bool is_crawford,
                                        float rG0, float rBG0,
                                        float rG1, float rBG1) {
        float player_cp = 0.0f, opp_cp = 0.0f;
        get_match_points(away1, away2, cube_value, is_crawford,
                         rG0, rBG0, rG1, rBG1, player_cp, opp_cp);
        return std::make_tuple(player_cp, opp_cp);
    }, "Live-cube cash points for match play (recursive GetPoints). "
       "Returns (player_cp, opp_cp) in each player's P(win) space.",
       py::arg("away1"), py::arg("away2"), py::arg("cube_value"),
       py::arg("is_crawford") = false,
       py::arg("rG0") = 0.0f, py::arg("rBG0") = 0.0f,
       py::arg("rG1") = 0.0f, py::arg("rBG1") = 0.0f);

    m.def("cubeful_equity_nply", [](const std::vector<int>& board_vec,
                                     CubeOwner owner,
                                     GamePlanStrategy& strategy,
                                     int n_plies,
                                     int filter_max_moves,
                                     float filter_threshold,
                                     int n_threads,
                                     int cube_value,
                                     int away1, int away2, bool is_crawford,
                                     bool jacoby, bool beaver,
                                     const BearoffDB* bearoff_db) {
        Board board = list_to_board(board_vec);
        MoveFilter filter{filter_max_moves, filter_threshold};

        // Wrap in BearoffStrategy if DB available
        std::shared_ptr<Strategy> wrapped;
        if (bearoff_db && bearoff_db->is_loaded()) {
            auto gps_ptr = std::shared_ptr<GamePlanStrategy>(&strategy, [](auto*){});
            wrapped = std::make_shared<BearoffStrategy>(gps_ptr, bearoff_db);
        }
        const Strategy& eval_strat = wrapped
            ? static_cast<const Strategy&>(*wrapped)
            : static_cast<const Strategy&>(strategy);

        py::gil_scoped_release release;
        if (away1 > 0 && away2 > 0) {
            CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby, beaver};
            return cubeful_equity_nply(board, ci, eval_strat, n_plies, filter, n_threads);
        }
        CubeInfo ci{cube_value, owner, {0, 0, false}, -1.0f, jacoby, beaver};
        return cubeful_equity_nply(board, ci, eval_strat, n_plies, filter, n_threads);
    }, "Compute cubeful equity for a pre-roll position at N-ply depth.\n"
       "Uses recursive cube decision modeling (Janowski only at 1-ply leaves).\n"
       "Returns cubeful equity normalized to cube value 1.",
       py::arg("board"), py::arg("owner"),
       py::arg("strategy"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("cube_value") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true, py::arg("beaver") = true,
       py::arg("bearoff_db") = nullptr);

    // Profiling counters for cubeful recursion (debug only).
    m.def("reset_cubeful_counters", &reset_cubeful_counters,
          "Reset cubeful recursion profiling counters to zero.");
    m.def("get_cubeful_counters", []() {
        auto c = get_cubeful_counters();
        py::dict d;
        d["leaf_count"] = c.leaf_count;
        d["internal_count"] = c.internal_count;
        d["cache_hit_count"] = c.cache_hit_count;
        d["move_gen_count"] = c.move_gen_count;
        d["total_candidates"] = c.total_candidates;
        return d;
    }, "Snapshot cubeful recursion profiling counters.");

    // Cube-aware probs from the N-ply tree (parallels cubeful_equity_nply).
    m.def("cubeful_probs_nply", [](const std::vector<int>& board_vec,
                                    CubeOwner owner,
                                    GamePlanStrategy& strategy,
                                    int n_plies,
                                    int filter_max_moves,
                                    float filter_threshold,
                                    int n_threads,
                                    int cube_value,
                                    int away1, int away2, bool is_crawford,
                                    bool jacoby, bool beaver,
                                    const BearoffDB* bearoff_db) {
        Board board = list_to_board(board_vec);
        MoveFilter filter{filter_max_moves, filter_threshold};

        std::shared_ptr<Strategy> wrapped;
        if (bearoff_db && bearoff_db->is_loaded()) {
            auto gps_ptr = std::shared_ptr<GamePlanStrategy>(&strategy, [](auto*){});
            wrapped = std::make_shared<BearoffStrategy>(gps_ptr, bearoff_db);
        }
        const Strategy& eval_strat = wrapped
            ? static_cast<const Strategy&>(*wrapped)
            : static_cast<const Strategy&>(strategy);

        std::array<float, NUM_OUTPUTS> probs;
        {
            py::gil_scoped_release release;
            CubeInfo ci{cube_value, owner,
                        {(away1 > 0 ? away1 : 0), (away2 > 0 ? away2 : 0),
                         is_crawford},
                        -1.0f, jacoby, beaver};
            probs = cubeful_probs_nply(board, ci, eval_strat, n_plies, filter, n_threads);
        }
        return probs;
    }, "Compute post-roll cubeless probs from the N-ply CUBE-AWARE tree.\n"
       "Interior move picks use 1-ply cubeful equity (cl2cf) against the given\n"
       "cube state, so the returned probs reflect match-aware play throughout.\n"
       "Returns probs from the player-on-roll's perspective at the input board.",
       py::arg("board"), py::arg("owner"),
       py::arg("strategy"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("cube_value") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true, py::arg("beaver") = true,
       py::arg("bearoff_db") = nullptr);

    // Pair-strategy overload of cubeful_equity_nply
    m.def("cubeful_equity_nply", [](const std::vector<int>& board_vec,
                                     CubeOwner owner,
                                     Strategy& strategy,   // widened: backgame-aware models (19/21 NNs)
                      // derive from Strategy, not GamePlanPairStrategy
                                     int n_plies,
                                     int filter_max_moves,
                                     float filter_threshold,
                                     int n_threads,
                                     int cube_value,
                                     int away1, int away2, bool is_crawford,
                                     bool jacoby, bool beaver,
                                     const BearoffDB* bearoff_db) {
        Board board = list_to_board(board_vec);
        MoveFilter filter{filter_max_moves, filter_threshold};

        // Wrap in BearoffStrategy if DB available
        std::shared_ptr<Strategy> wrapped;
        if (bearoff_db && bearoff_db->is_loaded()) {
            auto gps_ptr = std::shared_ptr<Strategy>(&strategy, [](auto*){});
            wrapped = std::make_shared<BearoffStrategy>(gps_ptr, bearoff_db);
        }
        const Strategy& eval_strat = wrapped
            ? static_cast<const Strategy&>(*wrapped)
            : static_cast<const Strategy&>(strategy);

        py::gil_scoped_release release;
        if (away1 > 0 && away2 > 0) {
            CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby, beaver};
            return cubeful_equity_nply(board, ci, eval_strat, n_plies, filter, n_threads);
        }
        CubeInfo ci{cube_value, owner, {0, 0, false}, -1.0f, jacoby, beaver};
        return cubeful_equity_nply(board, ci, eval_strat, n_plies, filter, n_threads);
    }, "Compute cubeful equity for a pre-roll position at N-ply depth (pair strategy overload).",
       py::arg("board"), py::arg("owner"),
       py::arg("strategy"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("cube_value") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true, py::arg("beaver") = true,
       py::arg("bearoff_db") = nullptr);

    // Pair-strategy overload of evaluate_cube_decision
    m.def("evaluate_cube_decision_pair", [](const std::vector<int>& checkers,
                                             int cube_value, CubeOwner owner,
                                             const std::vector<std::string>& weight_paths,
                                             const std::vector<int>& hidden_sizes,
                                             int away1, int away2, bool is_crawford,
                                             float cube_x_override, bool jacoby,
                                             bool beaver, int max_cube_value,
                                             const BearoffDB* bearoff_db) {
        Board board = list_to_board(checkers);
        auto gps = std::make_shared<GamePlanPairStrategy>(weight_paths, hidden_sizes);
        std::shared_ptr<Strategy> strat = gps;
        if (bearoff_db && bearoff_db->is_loaded()) {
            strat = std::make_shared<BearoffStrategy>(gps, bearoff_db);
        }

        Board flipped = flip(board);
        bool race = is_race(board);
        auto post_move_probs = strat->evaluate_probs(flipped, race);
        auto pre_roll_probs = invert_probs(post_move_probs);
        float x;
        if (cube_x_override >= 0.0f) {
            x = cube_x_override;
        } else {
            auto [pp, op] = pip_counts(board);
            x = cube_efficiency(pre_roll_probs, race, pp, op);
        }
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};
        auto cd = cube_decision_1ply(pre_roll_probs, ci, x);
        float cl_eq = cubeless_equity(pre_roll_probs);

        py::dict result;
        result["probs"] = pre_roll_probs;
        result["cubeless_equity"] = cl_eq;
        result["cube_x"] = x;
        result["equity_nd"] = cd.equity_nd;
        result["equity_dt"] = cd.equity_dt;
        result["equity_dp"] = cd.equity_dp;
        result["should_double"] = cd.should_double;
        result["should_take"] = cd.should_take;
        result["optimal_equity"] = cd.optimal_equity;
        result["is_beaver"] = cd.is_beaver;
        result["is_race"] = race;
        return result;
    }, "Evaluate pre-roll probs and cube decision using 17-NN pair strategy.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("weight_paths") = std::vector<std::string>{},
       py::arg("hidden_sizes") = std::vector<int>{},
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f, py::arg("jacoby") = true,
       py::arg("beaver") = true, py::arg("max_cube_value") = 0,
       py::arg("bearoff_db") = nullptr);

    // Pair-strategy overload of cube_decision_nply
    m.def("cube_decision_nply_pair", [](const std::vector<int>& checkers,
                                         int cube_value, CubeOwner owner,
                                         int n_plies,
                                         const std::vector<std::string>& weight_paths,
                                         const std::vector<int>& hidden_sizes,
                                         int filter_max_moves,
                                         float filter_threshold,
                                         int n_threads,
                                         int away1, int away2, bool is_crawford,
                                         float cube_x_override, bool jacoby,
                                         bool beaver, int max_cube_value,
                                         const BearoffDB* bearoff_db,
                                         bool incl_2ply_details) {
        if (incl_2ply_details && n_plies < 2) {
            throw std::invalid_argument(
                "incl_2ply_details requires n_plies >= 2 (analysis depth not deep enough)");
        }

        Board board = list_to_board(checkers);
        auto gps = std::make_shared<GamePlanPairStrategy>(weight_paths, hidden_sizes);

        std::shared_ptr<Strategy> base_strat = gps;
        if (bearoff_db && bearoff_db->is_loaded()) {
            base_strat = std::make_shared<BearoffStrategy>(gps, bearoff_db);
        }

        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};
        MoveFilter filter{filter_max_moves, filter_threshold};

        CubeDecision cd;
        TwoPlyDetails details;
        std::array<float, NUM_OUTPUTS> pre_roll_probs;
        float cl_eq;
        {
            py::gil_scoped_release release;
            if (incl_2ply_details) {
                cd = cube_decision_nply_with_details(board, ci, *base_strat, n_plies, filter, n_threads, details);
            } else {
                cd = cube_decision_nply(board, ci, *base_strat, n_plies, filter, n_threads);
            }

            Board flipped = flip(board);
            MultiPlyStrategy multipy(base_strat, n_plies, filter);
            if (bearoff_db && bearoff_db->is_loaded()) {
                multipy.set_bearoff_db(bearoff_db);
            }
            auto post_probs = multipy.evaluate_probs(flipped, flipped);
            multipy.clear_cache();
            pre_roll_probs = invert_probs(post_probs);
            cl_eq = cubeless_equity(pre_roll_probs);
        }

        py::dict result;
        result["probs"] = pre_roll_probs;
        result["cubeless_equity"] = cl_eq;
        result["equity_nd"] = cd.equity_nd;
        result["equity_dt"] = cd.equity_dt;
        result["equity_dp"] = cd.equity_dp;
        result["should_double"] = cd.should_double;
        result["should_take"] = cd.should_take;
        result["optimal_equity"] = cd.optimal_equity;
        result["is_beaver"] = cd.is_beaver;
        result["n_plies"] = n_plies;
        if (incl_2ply_details) {
            result["details"] = two_ply_details_to_dict(details);
        }
        return result;
    }, "N-ply cube decision using 17-NN pair strategy.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("n_plies") = 2,
       py::arg("weight_paths") = std::vector<std::string>{},
       py::arg("hidden_sizes") = std::vector<int>{},
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f, py::arg("jacoby") = true,
       py::arg("beaver") = true, py::arg("max_cube_value") = 0,
       py::arg("bearoff_db") = nullptr,
       py::arg("incl_2ply_details") = false);

    m.def("cube_efficiency",
          [](const std::vector<float>& probs_vec, bool is_race_pos,
             int player_pips, int opponent_pips) {
              std::array<float, NUM_OUTPUTS> probs{};
              for (size_t i = 0; i < std::min(probs_vec.size(), probs.size()); ++i) {
                  probs[i] = probs_vec[i];
              }
              return cube_efficiency(probs, is_race_pos, player_pips, opponent_pips);
          },
          "Cube life index (Janowski x). Current impl: 0.68 for contact, "
          "clamp(0.55 + 0.00125*avg_pips, 0.6, 0.7) for race; probs reserved "
          "for a future ML-based formula.",
          py::arg("probs"), py::arg("is_race"),
          py::arg("player_pips"), py::arg("opponent_pips"));

    m.def("pip_counts",
          [](const std::vector<int>& board) {
              auto [pp, op] = pip_counts(list_to_board(board));
              return std::make_tuple(pp, op);
          },
          "Return (player_pips, opponent_pips) for a 26-element board.",
          py::arg("board"));

    m.def("cube_decision_1ply", [](const std::array<float, NUM_OUTPUTS>& probs,
                                    int cube_value, CubeOwner owner, float cube_x,
                                    int away1, int away2, bool is_crawford,
                                    bool jacoby) {
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby};
        return cube_decision_1ply(probs, ci, cube_x);
    }, "Compute 1-ply cube decision from cubeless pre-roll probs (Janowski).\n"
       "Returns CubeDecision with equity_nd, equity_dt, equity_dp, should_double, should_take, optimal_equity.",
       py::arg("probs"), py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED, py::arg("cube_x") = 0.68f,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true);

    // Convenience: evaluate pre-roll probs + cube decision in one call
    m.def("evaluate_cube_decision", [](const std::vector<int>& checkers,
                                        int cube_value, CubeOwner owner,
                                        const std::string& purerace_w,
                                        const std::string& racing_w,
                                        const std::string& attacking_w,
                                        const std::string& priming_w,
                                        const std::string& anchoring_w,
                                        int n_h_purerace,
                                        int n_h_racing,
                                        int n_h_attacking,
                                        int n_h_priming,
                                        int n_h_anchoring,
                                        int away1, int away2, bool is_crawford,
                                        float cube_x_override, bool jacoby,
                                        bool beaver, int max_cube_value,
                                        const BearoffDB* bearoff_db) {
        Board board = list_to_board(checkers);
        auto gps = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        std::shared_ptr<Strategy> strat = gps;
        if (bearoff_db && bearoff_db->is_loaded()) {
            strat = std::make_shared<BearoffStrategy>(gps, bearoff_db);
        }

        // Pre-roll probs: flip → evaluate → invert
        Board flipped = flip(board);
        bool race = is_race(board);
        auto post_move_probs = strat->evaluate_probs(flipped, race);
        auto pre_roll_probs = invert_probs(post_move_probs);

        // Cube efficiency (use override if provided)
        float x;
        if (cube_x_override >= 0.0f) {
            x = cube_x_override;
        } else {
            auto [pp, op] = pip_counts(board);
            x = cube_efficiency(pre_roll_probs, race, pp, op);
        }

        // Cube decision
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};
        auto cd = cube_decision_1ply(pre_roll_probs, ci, x);

        // Cubeless equity
        float cl_eq = cubeless_equity(pre_roll_probs);

        py::dict result;
        result["probs"] = pre_roll_probs;
        result["cubeless_equity"] = cl_eq;
        result["cube_x"] = x;
        result["equity_nd"] = cd.equity_nd;
        result["equity_dt"] = cd.equity_dt;
        result["equity_dp"] = cd.equity_dp;
        result["should_double"] = cd.should_double;
        result["should_take"] = cd.should_take;
        result["optimal_equity"] = cd.optimal_equity;
        result["is_beaver"] = cd.is_beaver;
        result["is_race"] = race;
        return result;
    }, "Evaluate pre-roll probs and cube decision for a position.\n"
       "Returns dict with probs, cubeless_equity, cube_x, equity_nd/dt/dp, should_double, should_take, optimal_equity, is_beaver.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("purerace_weights") = "",
       py::arg("racing_weights") = "",
       py::arg("attacking_weights") = "",
       py::arg("priming_weights") = "",
       py::arg("anchoring_weights") = "",
       py::arg("n_hidden_purerace") = 200,
       py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400,
       py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f, py::arg("jacoby") = true,
       py::arg("beaver") = true, py::arg("max_cube_value") = 0,
       py::arg("bearoff_db") = nullptr);

    // N-ply cube decision (standalone — creates its own strategy, serial by default)
    m.def("cube_decision_nply", [](const std::vector<int>& checkers,
                                    int cube_value, CubeOwner owner,
                                    int n_plies,
                                    const std::string& purerace_w,
                                    const std::string& racing_w,
                                    const std::string& attacking_w,
                                    const std::string& priming_w,
                                    const std::string& anchoring_w,
                                    int n_h_purerace,
                                    int n_h_racing,
                                    int n_h_attacking,
                                    int n_h_priming,
                                    int n_h_anchoring,
                                    int filter_max_moves,
                                    float filter_threshold,
                                    int n_threads,
                                    int away1, int away2, bool is_crawford,
                                    float cube_x_override, bool jacoby,
                                    bool beaver, int max_cube_value,
                                    const BearoffDB* bearoff_db,
                                    bool incl_2ply_details) {
        if (incl_2ply_details && n_plies < 2) {
            throw std::invalid_argument(
                "incl_2ply_details requires n_plies >= 2 (analysis depth not deep enough)");
        }

        Board board = list_to_board(checkers);
        auto gps = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);

        // Wrap in BearoffStrategy if DB is available
        std::shared_ptr<Strategy> base_strat = gps;
        if (bearoff_db && bearoff_db->is_loaded()) {
            base_strat = std::make_shared<BearoffStrategy>(gps, bearoff_db);
        }

        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};
        MoveFilter filter{filter_max_moves, filter_threshold};

        CubeDecision cd;
        TwoPlyDetails details;
        std::array<float, NUM_OUTPUTS> pre_roll_probs;
        float cl_eq;
        {
            py::gil_scoped_release release;
            if (incl_2ply_details) {
                cd = cube_decision_nply_with_details(board, ci, *base_strat, n_plies, filter, n_threads, details);
            } else {
                cd = cube_decision_nply(board, ci, *base_strat, n_plies, filter, n_threads);
            }

            // Get N-ply cubeless pre-roll probs: flip board, evaluate at N-ply, invert.
            Board flipped = flip(board);
            MultiPlyStrategy multipy(base_strat, n_plies, filter);
            if (bearoff_db && bearoff_db->is_loaded()) {
                multipy.set_bearoff_db(bearoff_db);
            }
            auto post_probs = multipy.evaluate_probs(flipped, flipped);
            multipy.clear_cache();
            pre_roll_probs = invert_probs(post_probs);
            cl_eq = cubeless_equity(pre_roll_probs);
        }

        py::dict result;
        result["probs"] = pre_roll_probs;
        result["cubeless_equity"] = cl_eq;
        result["equity_nd"] = cd.equity_nd;
        result["equity_dt"] = cd.equity_dt;
        result["equity_dp"] = cd.equity_dp;
        result["should_double"] = cd.should_double;
        result["should_take"] = cd.should_take;
        result["optimal_equity"] = cd.optimal_equity;
        result["is_beaver"] = cd.is_beaver;
        result["n_plies"] = n_plies;
        if (incl_2ply_details) {
            result["details"] = two_ply_details_to_dict(details);
        }
        return result;
    }, "N-ply cube decision for a pre-roll position.\n"
       "Returns dict with probs, cubeless_equity, equity_nd/dt/dp, should_double, should_take, optimal_equity, is_beaver.\n"
       "When incl_2ply_details=True, also returns player_rolls with per-roll details.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("n_plies") = 2,
       py::arg("purerace_weights") = "",
       py::arg("racing_weights") = "",
       py::arg("attacking_weights") = "",
       py::arg("priming_weights") = "",
       py::arg("anchoring_weights") = "",
       py::arg("n_hidden_purerace") = 200,
       py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400,
       py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f, py::arg("jacoby") = true,
       py::arg("beaver") = true, py::arg("max_cube_value") = 0,
       py::arg("bearoff_db") = nullptr,
       py::arg("incl_2ply_details") = false);

    // Cubeful rollout: simulates cube decisions during trial games.
    // Two branches (ND and DT) share the same board evolution and dice sequences.
    // Cube decisions (double/take/pass) evaluated at 1-ply Janowski at each half-move.
    m.def("cube_decision_rollout", [](const std::vector<int>& checkers,
                                       int cube_value, CubeOwner owner,
                                       const std::string& purerace_w,
                                       const std::string& racing_w,
                                       const std::string& attacking_w,
                                       const std::string& priming_w,
                                       const std::string& anchoring_w,
                                       int n_h_purerace,
                                       int n_h_racing,
                                       int n_h_attacking,
                                       int n_h_priming,
                                       int n_h_anchoring,
                                       int n_trials,
                                       int truncation_depth,
                                       int decision_ply,
                                       int filter_max_moves,
                                       float filter_threshold,
                                       int n_threads,
                                       uint32_t seed,
                                       int late_ply,
                                       int late_threshold,
                                       int away1, int away2, bool is_crawford,
                                       float cube_x_override,
                                       bool enable_vr, bool jacoby,
                                       bool beaver, int max_cube_value,
                                       const TrialEvalConfig& checker,
                                       const TrialEvalConfig& checker_late,
                                       const TrialEvalConfig& cube_cfg,
                                       const TrialEvalConfig& cube_late,
                                       int ultra_late_threshold,
                                       py::object progress_callback) {
        Board board = list_to_board(checkers);
        bool race = is_race(board);

        auto base = std::make_shared<GamePlanStrategy>(
            purerace_w, racing_w, attacking_w, priming_w, anchoring_w,
            n_h_purerace, n_h_racing, n_h_attacking, n_h_priming, n_h_anchoring);
        RolloutConfig config;
        config.n_trials = n_trials;
        config.truncation_depth = truncation_depth;
        config.decision_ply = decision_ply;
        config.enable_vr = enable_vr;
        config.filter = {filter_max_moves, filter_threshold};
        config.n_threads = n_threads;
        config.seed = seed;
        config.late_ply = late_ply;
        config.late_threshold = late_threshold;
        config.checker = checker;
        config.checker_late = checker_late;
        config.cube = cube_cfg;
        config.cube_late = cube_late;
        config.ultra_late_threshold = ultra_late_threshold;
        auto rollout = std::make_shared<RolloutStrategy>(base, config);

        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};

        // Build C++ progress callback that acquires GIL to call Python
        ProgressBridge bridge(progress_callback, [&rollout]() { rollout->cancel(); });
        RolloutProgressCallback cpp_progress = bridge.callback();

        RolloutStrategy::CubefulRolloutResult cfr;
        {
            py::gil_scoped_release release;
            try {
                cfr = rollout->cubeful_cube_decision(board, ci, cpp_progress);
            } catch (const RolloutCancelled&) {
                if (!bridge.failed()) throw;
            }
        }
        if (bridge.failed()) {
            bridge.rethrow_if_failed();
        }

        // Cubeless probs come from the cubeful rollout's integrated cubeless rollout
        const auto& cl = cfr.cubeless;
        auto pre_roll_probs = cl.mean_probs;
        float cl_eq = cl.equity;
        double cl_se = cl.std_error;

        // Decision logic: match play works in MWC space, money in equity
        float equity_nd, equity_dt, equity_dp;
        float equity_nd_se, equity_dt_se;
        bool should_double, should_take;
        float optimal_equity;

        // The DT branch of `cubeful_cube_decision` always simulates "SP
        // doubles, opp takes", but that's an illegal move when SP can't
        // legally double — equity_dt then represents an impossible scenario
        // and must not drive the optimal decision. Mirrors the can_double
        // guard in cube_decision_nply.
        const bool sp_can_double = can_double(ci);

        if (!ci.is_money()) {
            // Match play: cfr.nd_equity / dt_equity are MWC from SP perspective
            int a1 = ci.match.away1, a2 = ci.match.away2;
            int cv = ci.cube_value;
            bool craw = ci.match.is_crawford;

            float nd_m = static_cast<float>(cfr.nd_equity);
            float dt_m = static_cast<float>(cfr.dt_equity);
            float dp_m = dp_mwc(a1, a2, cv, craw);

            if (!sp_can_double) {
                should_double = false;
                should_take = true;
            } else {
                // Post-Crawford automatic double: trailing player always doubles
                bool auto_double = (!craw && a1 > 1 && a2 == 1);
                // Decision in MWC space
                if (auto_double) {
                    should_double = true;
                    should_take = (dt_m <= dp_m);
                } else {
                    float best_mwc = std::min(dt_m, dp_m);
                    should_double = (best_mwc > nd_m);
                    should_take = (dt_m <= dp_m);
                }
            }

            // Convert to equity at original cv for display
            equity_nd = mwc2eq(nd_m, a1, a2, cv, craw);
            equity_dt = mwc2eq(dt_m, a1, a2, cv, craw);
            equity_dp = mwc2eq(dp_m, a1, a2, cv, craw);
            optimal_equity = should_double ? std::min(equity_dt, equity_dp)
                                           : equity_nd;

            // cfr.nd_se / dt_se are in MWC space; scale to equity by the
            // local mwc2eq slope so SE matches the units of the means.
            equity_nd_se = mwc_se_to_eq_se(
                static_cast<float>(cfr.nd_se), nd_m, a1, a2, cv, craw);
            equity_dt_se = mwc_se_to_eq_se(
                static_cast<float>(cfr.dt_se), dt_m, a1, a2, cv, craw);
        } else {
            // Money game: existing logic
            equity_dp = 1.0f;
            float actual_dt = static_cast<float>(cfr.dt_equity);
            equity_nd = static_cast<float>(cfr.nd_equity);

            // Beaver: if enabled and DT < 0, opponent beavers (DB = 2*DT)
            bool is_beaver_flag = false;
            if (ci.beaver && actual_dt < 0.0f) {
                equity_dt = 2.0f * actual_dt;  // DB equity
                is_beaver_flag = true;
            } else {
                equity_dt = actual_dt;
            }

            if (!sp_can_double) {
                should_double = false;
                should_take = true;
                optimal_equity = equity_nd;
            } else {
                float best_double = std::min(equity_dt, equity_dp);
                should_double = (best_double > equity_nd);
                should_take = (equity_dt <= equity_dp);
                optimal_equity = should_double ? best_double : equity_nd;
            }

            // Money-game SE is already in equity-per-basis-cube units.
            equity_nd_se = static_cast<float>(cfr.nd_se);
            equity_dt_se = static_cast<float>(cfr.dt_se);
        }

        // Determine is_beaver for non-money path (always false for match play)
        bool is_beaver_result = false;
        if (ci.is_money() && ci.beaver && sp_can_double) {
            float actual_dt_check = static_cast<float>(cfr.dt_equity);
            is_beaver_result = (actual_dt_check < 0.0f);
        }

        py::dict result;
        result["probs"] = pre_roll_probs;
        result["prob_std_errors"] = cl.prob_std_errors;
        result["cubeless_equity"] = cl_eq;
        result["cubeless_se"] = cl_se;
        result["equity_nd"] = equity_nd;
        result["equity_nd_se"] = equity_nd_se;
        result["equity_dt"] = equity_dt;
        result["equity_dt_se"] = equity_dt_se;
        result["equity_dp"] = equity_dp;
        result["should_double"] = should_double;
        result["should_take"] = should_take;
        result["optimal_equity"] = optimal_equity;
        result["is_beaver"] = is_beaver_result;
        result["is_race"] = race;
        return result;
    }, "Cubeful rollout with separate checker/cube strategies during trial games.\n"
       "Two branches (ND and DT) share same board/dice. Cube decisions use configured cube strategy.\n"
       "Pass checker/cube TrialEvalConfig for separate checker/cube evaluation strengths.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("purerace_weights") = "",
       py::arg("racing_weights") = "",
       py::arg("attacking_weights") = "",
       py::arg("priming_weights") = "",
       py::arg("anchoring_weights") = "",
       py::arg("n_hidden_purerace") = 200,
       py::arg("n_hidden_racing") = 400,
       py::arg("n_hidden_attacking") = 400,
       py::arg("n_hidden_priming") = 400,
       py::arg("n_hidden_anchoring") = 400,
       py::arg("n_trials") = 1296,
       py::arg("truncation_depth") = 0,
       py::arg("decision_ply") = 1,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0,
       py::arg("seed") = 42,
       py::arg("late_ply") = -1,
       py::arg("late_threshold") = 20,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f,
       py::arg("enable_vr") = true,
       py::arg("jacoby") = true,
       py::arg("beaver") = true,
       py::arg("max_cube_value") = 0,
       py::arg("checker") = TrialEvalConfig{},
       py::arg("checker_late") = TrialEvalConfig{},
       py::arg("cube") = TrialEvalConfig{},
       py::arg("cube_late") = TrialEvalConfig{},
       py::arg("ultra_late_threshold") = 2,
       py::arg("progress") = py::none());

    // ======================== Batch position evaluation ========================

    // Evaluate a batch of pre-roll positions in parallel.
    // Each position is a (board, cube_value, cube_owner) tuple.
    // Uses a MultiPlyStrategy (or GamePlanStrategy for 1-ply) shared across
    // threads. Individual N-ply evaluations are serial; parallelism is across
    // positions. Each thread gets its own thread-local position cache.
    //
    // Returns a list of dicts, one per position:
    //   probs: [5 floats] cubeless pre-roll probabilities
    //   cubeless_equity: float
    //   cubeful_equity: float (Janowski conversion with auto cube efficiency)
    //   equity_nd: float (No Double cubeful equity)
    //   equity_dt: float (Double/Take cubeful equity)
    //   equity_dp: float (Double/Pass = +1.0 for money)
    //   should_double: bool
    //   should_take: bool
    //   optimal_action: str ("No Double", "Double/Take", "Double/Pass")
    m.def("batch_evaluate_positions", [](
            py::list positions,
            std::shared_ptr<MultiPlyStrategy> strategy,
            int n_threads,
            bool jacoby,
            bool beaver) {
        // Parse positions into C++ structs
        struct PosInput {
            Board board;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(positions));
        std::vector<PosInput> inputs(n);
        for (int i = 0; i < n; ++i) {
            py::tuple pos = positions[i].cast<py::tuple>();
            auto checkers = pos[0].cast<std::vector<int>>();
            inputs[i].board = list_to_board(checkers);
            inputs[i].cube_value = pos[1].cast<int>();
            inputs[i].owner = pos[2].cast<CubeOwner>();
            if (py::len(pos) >= 6) {
                inputs[i].match.away1 = pos[3].cast<int>();
                inputs[i].match.away2 = pos[4].cast<int>();
                inputs[i].match.is_crawford = pos[5].cast<bool>();
            }
        }

        // Result storage
        struct PosResult {
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
            CubeDecision cube_decision;
        };
        std::vector<PosResult> results(n);

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto evaluate_position = [&](int i) {
                const auto& inp = inputs[i];
                auto& out = results[i];

                // Pre-roll probs: flip → evaluate → invert
                Board flipped = flip(inp.board);
                bool race = is_race(inp.board);
                auto post_probs = strategy->evaluate_probs(flipped, race);
                out.probs = invert_probs(post_probs);
                out.cubeless_equity = cubeless_equity(out.probs);

                // Cubeful equity via Janowski (unified money/match)
                auto [_pp, _op] = pip_counts(inp.board);
                float x = cube_efficiency(out.probs, race, _pp, _op);
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby, beaver};
                out.cubeful_equity = cl2cf(out.probs, ci, x);

                // Cube decision
                out.cube_decision = cube_decision_1ply(out.probs, ci, x);
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) {
                    evaluate_position(i);
                }
            } else {
                // Parallel across positions using std::thread
                // (don't use multipy_parallel_for — those threads may be
                //  needed by parallel_evaluate inside the strategy)
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};

                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            evaluate_position(i);
                        }
                    });
                }
                for (auto& th : threads) {
                    th.join();
                }
            }

            strategy->clear_cache();
        }

        // Convert results to Python
        py::list out;
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            const auto& cd = r.cube_decision;
            py::dict d;
            d["probs"] = r.probs;
            d["cubeless_equity"] = r.cubeless_equity;
            d["cubeful_equity"] = r.cubeful_equity;
            d["equity_nd"] = cd.equity_nd;
            d["equity_dt"] = cd.equity_dt;
            d["equity_dp"] = cd.equity_dp;
            d["should_double"] = cd.should_double;
            d["should_take"] = cd.should_take;
            d["is_beaver"] = cd.is_beaver;
            const char* action;
            if (!cd.should_double) {
                action = "No Double";
            } else if (cd.is_beaver) {
                action = "Double/Beaver";
            } else if (cd.should_take) {
                action = "Double/Take";
            } else {
                action = "Double/Pass";
            }
            d["optimal_action"] = action;
            out.append(d);
        }
        return out;
    }, "Evaluate a batch of pre-roll positions in parallel.\n"
       "positions: list of (board, cube_value, CubeOwner) tuples.\n"
       "strategy: MultiPlyStrategy (1-ply uses n_plies=1 wrapper).\n"
       "Returns list of dicts with probs, cubeless_equity, cubeful_equity, cube decision fields.",
       py::arg("positions"),
       py::arg("strategy"),
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // Overload that takes a GamePlanStrategy (1-ply) directly
    m.def("batch_evaluate_positions", [](
            py::list positions,
            GamePlanStrategy& strategy,
            int n_threads,
            bool jacoby,
            bool beaver) {
        struct PosInput {
            Board board;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(positions));
        std::vector<PosInput> inputs(n);
        for (int i = 0; i < n; ++i) {
            py::tuple pos = positions[i].cast<py::tuple>();
            auto checkers = pos[0].cast<std::vector<int>>();
            inputs[i].board = list_to_board(checkers);
            inputs[i].cube_value = pos[1].cast<int>();
            inputs[i].owner = pos[2].cast<CubeOwner>();
            if (py::len(pos) >= 6) {
                inputs[i].match.away1 = pos[3].cast<int>();
                inputs[i].match.away2 = pos[4].cast<int>();
                inputs[i].match.is_crawford = pos[5].cast<bool>();
            }
        }

        struct PosResult {
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
            CubeDecision cube_decision;
        };
        std::vector<PosResult> results(n);

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto evaluate_position = [&](int i) {
                const auto& inp = inputs[i];
                auto& out = results[i];

                Board flipped = flip(inp.board);
                bool race = is_race(inp.board);
                auto post_probs = strategy.evaluate_probs(flipped, race);
                out.probs = invert_probs(post_probs);
                out.cubeless_equity = cubeless_equity(out.probs);

                auto [_pp, _op] = pip_counts(inp.board);
                float x = cube_efficiency(out.probs, race, _pp, _op);
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby, beaver};
                out.cubeful_equity = cl2cf(out.probs, ci, x);

                out.cube_decision = cube_decision_1ply(out.probs, ci, x);
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) {
                    evaluate_position(i);
                }
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};

                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            evaluate_position(i);
                        }
                    });
                }
                for (auto& th : threads) {
                    th.join();
                }
            }
        }

        py::list out;
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            const auto& cd = r.cube_decision;
            py::dict d;
            d["probs"] = r.probs;
            d["cubeless_equity"] = r.cubeless_equity;
            d["cubeful_equity"] = r.cubeful_equity;
            d["equity_nd"] = cd.equity_nd;
            d["equity_dt"] = cd.equity_dt;
            d["equity_dp"] = cd.equity_dp;
            d["should_double"] = cd.should_double;
            d["should_take"] = cd.should_take;
            d["is_beaver"] = cd.is_beaver;
            const char* action;
            if (!cd.should_double) {
                action = "No Double";
            } else if (cd.is_beaver) {
                action = "Double/Beaver";
            } else if (cd.should_take) {
                action = "Double/Take";
            } else {
                action = "Double/Pass";
            }
            d["optimal_action"] = action;
            out.append(d);
        }
        return out;
    }, "Evaluate a batch of pre-roll positions at 1-ply in parallel.\n"
       "positions: list of (board, cube_value, CubeOwner) tuples.\n"
       "strategy: GamePlanStrategy (1-ply).\n"
       "Returns list of dicts with probs, cubeless_equity, cubeful_equity, cube decision fields.",
       py::arg("positions"),
       py::arg("strategy"),
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // Overload that takes a GamePlanPairStrategy (1-ply) directly
    m.def("batch_evaluate_positions", [](
            py::list positions,
            Strategy& strategy,   // widened: backgame-aware models (19/21 NNs)
                      // derive from Strategy, not GamePlanPairStrategy
            int n_threads,
            bool jacoby,
            bool beaver) {
        struct PosInput {
            Board board;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(positions));
        std::vector<PosInput> inputs(n);
        for (int i = 0; i < n; ++i) {
            py::tuple pos = positions[i].cast<py::tuple>();
            auto checkers = pos[0].cast<std::vector<int>>();
            inputs[i].board = list_to_board(checkers);
            inputs[i].cube_value = pos[1].cast<int>();
            inputs[i].owner = pos[2].cast<CubeOwner>();
            if (py::len(pos) >= 6) {
                inputs[i].match.away1 = pos[3].cast<int>();
                inputs[i].match.away2 = pos[4].cast<int>();
                inputs[i].match.is_crawford = pos[5].cast<bool>();
            }
        }

        struct PosResult {
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
            CubeDecision cube_decision;
        };
        std::vector<PosResult> results(n);

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto evaluate_position = [&](int i) {
                const auto& inp = inputs[i];
                auto& out = results[i];

                Board flipped = flip(inp.board);
                bool race = is_race(inp.board);
                auto post_probs = strategy.evaluate_probs(flipped, race);
                out.probs = invert_probs(post_probs);
                out.cubeless_equity = cubeless_equity(out.probs);

                auto [_pp, _op] = pip_counts(inp.board);
                float x = cube_efficiency(out.probs, race, _pp, _op);
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby, beaver};
                out.cubeful_equity = cl2cf(out.probs, ci, x);

                out.cube_decision = cube_decision_1ply(out.probs, ci, x);
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) {
                    evaluate_position(i);
                }
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};

                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            evaluate_position(i);
                        }
                    });
                }
                for (auto& th : threads) {
                    th.join();
                }
            }
        }

        py::list out;
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            const auto& cd = r.cube_decision;
            py::dict d;
            d["probs"] = r.probs;
            d["cubeless_equity"] = r.cubeless_equity;
            d["cubeful_equity"] = r.cubeful_equity;
            d["equity_nd"] = cd.equity_nd;
            d["equity_dt"] = cd.equity_dt;
            d["equity_dp"] = cd.equity_dp;
            d["should_double"] = cd.should_double;
            d["should_take"] = cd.should_take;
            d["is_beaver"] = cd.is_beaver;
            const char* action;
            if (!cd.should_double) {
                action = "No Double";
            } else if (cd.is_beaver) {
                action = "Double/Beaver";
            } else if (cd.should_take) {
                action = "Double/Take";
            } else {
                action = "Double/Pass";
            }
            d["optimal_action"] = action;
            out.append(d);
        }
        return out;
    }, "Evaluate a batch of pre-roll positions at 1-ply using pair strategy.\n"
       "positions: list of (board, cube_value, CubeOwner) tuples.\n"
       "strategy: GamePlanPairStrategy (1-ply).\n"
       "Returns list of dicts with probs, cubeless_equity, cubeful_equity, cube decision fields.",
       py::arg("positions"),
       py::arg("strategy"),
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // ======================== Batch post-move position evaluation ========================

    // Evaluate a batch of post-move positions in parallel.
    // Each position is a (board, cube_owner) tuple.
    // "Post-move" means the board is from the perspective of the player who just moved,
    // right before the opponent rolls. The NN is evaluated directly (no flip/invert).
    // Returns a list of dicts: probs, cubeless_equity, cubeful_equity.
    m.def("batch_evaluate_post_move", [](
            py::list positions,
            GamePlanStrategy& strategy,
            int n_threads,
            bool jacoby) {
        struct PosInput {
            Board board;
            CubeOwner owner;
            int cube_value;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(positions));
        std::vector<PosInput> inputs(n);
        for (int i = 0; i < n; ++i) {
            py::tuple pos = positions[i].cast<py::tuple>();
            auto checkers = pos[0].cast<std::vector<int>>();
            inputs[i].board = list_to_board(checkers);
            inputs[i].owner = pos[1].cast<CubeOwner>();
            inputs[i].cube_value = 1;
            if (py::len(pos) >= 5) {
                inputs[i].cube_value = pos[2].cast<int>();
                inputs[i].match.away1 = pos[3].cast<int>();
                inputs[i].match.away2 = pos[4].cast<int>();
                if (py::len(pos) >= 6)
                    inputs[i].match.is_crawford = pos[5].cast<bool>();
            }
        }

        struct PosResult {
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
        };
        std::vector<PosResult> results(n);

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto evaluate_position = [&](int i) {
                const auto& inp = inputs[i];
                auto& out = results[i];

                // Post-move: evaluate directly (NN returns mover's perspective probs)
                bool race = is_race(inp.board);
                out.probs = strategy.evaluate_probs(inp.board, race);
                out.cubeless_equity = NeuralNetwork::compute_equity(out.probs);

                // Cubeful equity via Janowski (unified money/match)
                auto [_pp, _op] = pip_counts(inp.board);
                float x = cube_efficiency(out.probs, race, _pp, _op);
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby};
                out.cubeful_equity = cl2cf(out.probs, ci, x);
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) {
                    evaluate_position(i);
                }
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};

                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            evaluate_position(i);
                        }
                    });
                }
                for (auto& th : threads) {
                    th.join();
                }
            }
        }

        // Convert results to Python
        py::list out;
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            py::dict d;
            d["probs"] = r.probs;
            d["cubeless_equity"] = r.cubeless_equity;
            d["cubeful_equity"] = r.cubeful_equity;
            out.append(d);
        }
        return out;
    }, "Evaluate a batch of post-move positions at 1-ply in parallel.\n"
       "positions: list of (board, CubeOwner) tuples.\n"
       "strategy: GamePlanStrategy (1-ply).\n"
       "Returns list of dicts with probs, cubeless_equity, cubeful_equity.",
       py::arg("positions"),
       py::arg("strategy"),
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true);

    // Overload that takes a GamePlanPairStrategy (1-ply) directly
    m.def("batch_evaluate_post_move", [](
            py::list positions,
            Strategy& strategy,   // widened: backgame-aware models (19/21 NNs)
                      // derive from Strategy, not GamePlanPairStrategy
            int n_threads,
            bool jacoby) {
        struct PosInput {
            Board board;
            CubeOwner owner;
            int cube_value;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(positions));
        std::vector<PosInput> inputs(n);
        for (int i = 0; i < n; ++i) {
            py::tuple pos = positions[i].cast<py::tuple>();
            auto checkers = pos[0].cast<std::vector<int>>();
            inputs[i].board = list_to_board(checkers);
            inputs[i].owner = pos[1].cast<CubeOwner>();
            inputs[i].cube_value = 1;
            if (py::len(pos) >= 5) {
                inputs[i].cube_value = pos[2].cast<int>();
                inputs[i].match.away1 = pos[3].cast<int>();
                inputs[i].match.away2 = pos[4].cast<int>();
                if (py::len(pos) >= 6)
                    inputs[i].match.is_crawford = pos[5].cast<bool>();
            }
        }

        struct PosResult {
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
        };
        std::vector<PosResult> results(n);

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto evaluate_position = [&](int i) {
                const auto& inp = inputs[i];
                auto& out = results[i];

                bool race = is_race(inp.board);
                out.probs = strategy.evaluate_probs(inp.board, race);
                out.cubeless_equity = NeuralNetwork::compute_equity(out.probs);

                auto [_pp, _op] = pip_counts(inp.board);
                float x = cube_efficiency(out.probs, race, _pp, _op);
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby};
                out.cubeful_equity = cl2cf(out.probs, ci, x);
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) {
                    evaluate_position(i);
                }
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};

                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            evaluate_position(i);
                        }
                    });
                }
                for (auto& th : threads) {
                    th.join();
                }
            }
        }

        py::list out;
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            py::dict d;
            d["probs"] = r.probs;
            d["cubeless_equity"] = r.cubeless_equity;
            d["cubeful_equity"] = r.cubeful_equity;
            out.append(d);
        }
        return out;
    }, "Evaluate a batch of post-move positions at 1-ply using pair strategy.\n"
       "positions: list of (board, CubeOwner) tuples.\n"
       "strategy: GamePlanPairStrategy (1-ply).\n"
       "Returns list of dicts with probs, cubeless_equity, cubeful_equity.",
       py::arg("positions"),
       py::arg("strategy"),
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true);

    // Overload for MultiPlyStrategy
    m.def("batch_evaluate_post_move", [](
            py::list positions,
            std::shared_ptr<MultiPlyStrategy> strategy,
            int n_threads,
            bool jacoby) {
        struct PosInput {
            Board board;
            CubeOwner owner;
            int cube_value;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(positions));
        std::vector<PosInput> inputs(n);
        for (int i = 0; i < n; ++i) {
            py::tuple pos = positions[i].cast<py::tuple>();
            auto checkers = pos[0].cast<std::vector<int>>();
            inputs[i].board = list_to_board(checkers);
            inputs[i].owner = pos[1].cast<CubeOwner>();
            inputs[i].cube_value = 1;
            if (py::len(pos) >= 5) {
                inputs[i].cube_value = pos[2].cast<int>();
                inputs[i].match.away1 = pos[3].cast<int>();
                inputs[i].match.away2 = pos[4].cast<int>();
                if (py::len(pos) >= 6)
                    inputs[i].match.is_crawford = pos[5].cast<bool>();
            }
        }

        struct PosResult {
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
        };
        std::vector<PosResult> results(n);

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto evaluate_position = [&](int i) {
                const auto& inp = inputs[i];
                auto& out = results[i];

                bool race = is_race(inp.board);
                out.probs = strategy->evaluate_probs(inp.board, race);
                out.cubeless_equity = NeuralNetwork::compute_equity(out.probs);

                auto [_pp, _op] = pip_counts(inp.board);
                float x = cube_efficiency(out.probs, race, _pp, _op);
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby};
                out.cubeful_equity = cl2cf(out.probs, ci, x);
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) {
                    evaluate_position(i);
                }
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};

                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            evaluate_position(i);
                        }
                    });
                }
                for (auto& th : threads) {
                    th.join();
                }
            }

            strategy->clear_cache();
        }

        py::list out;
        for (int i = 0; i < n; ++i) {
            const auto& r = results[i];
            py::dict d;
            d["probs"] = r.probs;
            d["cubeless_equity"] = r.cubeless_equity;
            d["cubeful_equity"] = r.cubeful_equity;
            out.append(d);
        }
        return out;
    }, "Evaluate a batch of post-move positions at N-ply in parallel.\n"
       "positions: list of (board, CubeOwner) tuples.\n"
       "strategy: MultiPlyStrategy.\n"
       "Returns list of dicts with probs, cubeless_equity, cubeful_equity.",
       py::arg("positions"),
       py::arg("strategy"),
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true);

    // ======================== Batch checker play ========================

    // Batch checker play: for each (board, die1, die2, cube_value, cube_owner),
    // generate legal moves, score at 1-ply, filter, compute cubeful equity,
    // return sorted moves.  Parallelized across positions.
    //
    // Each input is a dict: {board, die1, die2, cube_value, cube_owner}.
    // Returns a list of dicts, one per input position:
    //   {moves: [{board, equity, cubeless_equity, probs, equity_diff, eval_level}, ...]}
    // Moves sorted by equity descending (best first).

    // 1-ply overload: GamePlanStrategy only
    // NOTE: candidate evaluation passes the pre-move BOARD, so the NN is chosen
    // once from the pre-move position for all candidates. This MATCHES
    // BgBotAnalyzer.checker_play, which reaches Strategy::evaluate_board and
    // hence evaluate_probs(board, pre_move_board). Passing is_race(pre_move)
    // instead would select per-candidate and diverge from the serial path by up
    // to ~0.02 equity. (Whether per-candidate selection is *better* is a real
    // question -- cube_eval.cpp uses it -- but it must be changed in BOTH paths
    // together, not silently here.)
    // Sorts are STABLE so ties keep candidate order, matching
    // BgBotAnalyzer.checker_play (Python's sort is stable). Cubeful equity
    // saturates at the pass value in lost positions, so whole candidate
    // lists tie exactly; with std::sort the winner was arbitrary and the
    // batch path disagreed with the serial one on ~11% of positions.
    m.def("batch_checker_play", [](
            py::list inputs,
            GamePlanStrategy& strategy_1ply,
            int filter_max_moves,
            float filter_threshold,
            int n_threads,
            bool jacoby,
            bool beaver) {

        struct CPInput {
            Board board;
            int die1, die2;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(inputs));
        std::vector<CPInput> parsed(n);
        for (int i = 0; i < n; ++i) {
            py::dict inp = inputs[i].cast<py::dict>();
            auto checkers = inp["board"].cast<std::vector<int>>();
            parsed[i].board = list_to_board(checkers);
            parsed[i].die1 = inp["die1"].cast<int>();
            parsed[i].die2 = inp["die2"].cast<int>();
            validate_die(parsed[i].die1);
            validate_die(parsed[i].die2);
            parsed[i].cube_value = inp["cube_value"].cast<int>();
            parsed[i].owner = inp["cube_owner"].cast<CubeOwner>();
            if (inp.contains("away1")) {
                parsed[i].match.away1 = inp["away1"].cast<int>();
                parsed[i].match.away2 = inp["away2"].cast<int>();
                if (inp.contains("is_crawford"))
                    parsed[i].match.is_crawford = inp["is_crawford"].cast<bool>();
            }
        }

        struct MoveResult {
            Board board;
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
        };
        struct CPResult {
            std::vector<MoveResult> moves;
        };
        std::vector<CPResult> results(n);

        MoveFilter filter{filter_max_moves, filter_threshold};

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto process_position = [&](int i) {
                const auto& inp = parsed[i];
                auto& out = results[i];

                auto candidates = possible_boards(inp.board, inp.die1, inp.die2);
                if (candidates.empty()) return;

                struct Scored {
                    Board board;
                    std::array<float, NUM_OUTPUTS> probs;
                    float cubeless_equity;
                    float cubeful_equity;
                };
                std::vector<Scored> scored(candidates.size());
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby, beaver};
                for (size_t j = 0; j < candidates.size(); ++j) {
                    auto post_probs = strategy_1ply.evaluate_probs(
                        candidates[j], inp.board);
                    float cl_eq = NeuralNetwork::compute_equity(post_probs);
                    bool race = is_race(candidates[j]);
                    auto [_pp, _op] = pip_counts(candidates[j]);
                    float x = cube_efficiency(post_probs, race, _pp, _op);
                    float cf_eq = cl2cf(post_probs, ci, x);
                    scored[j] = {candidates[j], post_probs, cl_eq, cf_eq};
                }

                // Sort by cubeful equity desc
                std::stable_sort(scored.begin(), scored.end(),
                    [](const Scored& a, const Scored& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                    });

                // Filter
                float best_eq = scored[0].cubeful_equity;
                int keep = 0;
                for (size_t j = 0; j < scored.size() && keep < filter.max_moves; ++j) {
                    if ((best_eq - scored[j].cubeful_equity) < filter.threshold) {
                        ++keep;
                    } else {
                        break;
                    }
                }
                if (keep == 0) keep = 1;

                // All moves at 1-ply
                out.moves.resize(scored.size());
                for (size_t j = 0; j < scored.size(); ++j) {
                    out.moves[j] = {
                        scored[j].board, scored[j].probs,
                        scored[j].cubeless_equity, scored[j].cubeful_equity,
                    };
                }
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) process_position(i);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};
                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            process_position(i);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }

        // Convert to Python
        py::list out;
        for (int i = 0; i < n; ++i) {
            auto& res = results[i];
            float best_eq = res.moves.empty() ? 0.0f : res.moves[0].cubeful_equity;
            py::list moves_list;
            for (auto& m : res.moves) {
                py::dict d;
                d["board"] = board_to_list(m.board);
                d["equity"] = m.cubeful_equity;
                d["cubeless_equity"] = m.cubeless_equity;
                d["probs"] = m.probs;
                d["equity_diff"] = m.cubeful_equity - best_eq;
                d["eval_level"] = "1-ply";
                moves_list.append(d);
            }
            py::dict pos_result;
            pos_result["moves"] = moves_list;
            out.append(pos_result);
        }
        return out;
    }, "Batch checker play at 1-ply.\n"
       "inputs: list of dicts {board, die1, die2, cube_value, cube_owner[, away1, away2, is_crawford]}.\n"
       "Returns list of dicts, each with 'moves' list sorted by equity desc.",
       py::arg("inputs"),
       py::arg("strategy_1ply"),
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // 1-ply overload: GamePlanPairStrategy
    m.def("batch_checker_play", [](
            py::list inputs,
            // Widened from GamePlanPairStrategy& to Strategy&: the body only
            // calls the virtual evaluate_probs, and BackgameAwarePairStrategy
            // (Stage 9's 19 NNs / Stage 10's 21) derives from Strategy, NOT from
            // GamePlanPairStrategy, so it could not bind to the narrower type.
            // The GamePlanStrategy overloads are registered first and still win
            // for 5-NN models.
            Strategy& strategy_1ply,
            int filter_max_moves,
            float filter_threshold,
            int n_threads,
            bool jacoby,
            bool beaver) {

        struct CPInput {
            Board board;
            int die1, die2;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(inputs));
        std::vector<CPInput> parsed(n);
        for (int i = 0; i < n; ++i) {
            py::dict inp = inputs[i].cast<py::dict>();
            auto checkers = inp["board"].cast<std::vector<int>>();
            parsed[i].board = list_to_board(checkers);
            parsed[i].die1 = inp["die1"].cast<int>();
            parsed[i].die2 = inp["die2"].cast<int>();
            validate_die(parsed[i].die1);
            validate_die(parsed[i].die2);
            parsed[i].cube_value = inp["cube_value"].cast<int>();
            parsed[i].owner = inp["cube_owner"].cast<CubeOwner>();
            if (inp.contains("away1")) {
                parsed[i].match.away1 = inp["away1"].cast<int>();
                parsed[i].match.away2 = inp["away2"].cast<int>();
                if (inp.contains("is_crawford"))
                    parsed[i].match.is_crawford = inp["is_crawford"].cast<bool>();
            }
        }

        struct MoveResult {
            Board board;
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
        };
        struct CPResult {
            std::vector<MoveResult> moves;
        };
        std::vector<CPResult> results(n);

        MoveFilter filter{filter_max_moves, filter_threshold};

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto process_position = [&](int i) {
                const auto& inp = parsed[i];
                auto& out = results[i];

                auto candidates = possible_boards(inp.board, inp.die1, inp.die2);
                if (candidates.empty()) return;

                struct Scored {
                    Board board;
                    std::array<float, NUM_OUTPUTS> probs;
                    float cubeless_equity;
                    float cubeful_equity;
                };
                std::vector<Scored> scored(candidates.size());
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby, beaver};
                for (size_t j = 0; j < candidates.size(); ++j) {
                    auto post_probs = strategy_1ply.evaluate_probs(
                        candidates[j], inp.board);
                    float cl_eq = NeuralNetwork::compute_equity(post_probs);
                    bool race = is_race(candidates[j]);
                    auto [_pp, _op] = pip_counts(candidates[j]);
                    float x = cube_efficiency(post_probs, race, _pp, _op);
                    float cf_eq = cl2cf(post_probs, ci, x);
                    scored[j] = {candidates[j], post_probs, cl_eq, cf_eq};
                }

                std::stable_sort(scored.begin(), scored.end(),
                    [](const Scored& a, const Scored& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                    });

                float best_eq = scored[0].cubeful_equity;
                int keep = 0;
                for (size_t j = 0; j < scored.size() && keep < filter.max_moves; ++j) {
                    if ((best_eq - scored[j].cubeful_equity) < filter.threshold) {
                        ++keep;
                    } else {
                        break;
                    }
                }
                if (keep == 0) keep = 1;

                out.moves.resize(scored.size());
                for (size_t j = 0; j < scored.size(); ++j) {
                    out.moves[j] = {
                        scored[j].board, scored[j].probs,
                        scored[j].cubeless_equity, scored[j].cubeful_equity,
                    };
                }
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) process_position(i);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};
                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            process_position(i);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }
        }

        py::list out;
        for (int i = 0; i < n; ++i) {
            auto& res = results[i];
            float best_eq = res.moves.empty() ? 0.0f : res.moves[0].cubeful_equity;
            py::list moves_list;
            for (auto& m : res.moves) {
                py::dict d;
                d["board"] = board_to_list(m.board);
                d["equity"] = m.cubeful_equity;
                d["cubeless_equity"] = m.cubeless_equity;
                d["probs"] = m.probs;
                d["equity_diff"] = m.cubeful_equity - best_eq;
                d["eval_level"] = "1-ply";
                moves_list.append(d);
            }
            py::dict pos_result;
            pos_result["moves"] = moves_list;
            out.append(pos_result);
        }
        return out;
    }, "Batch checker play at 1-ply using pair strategy.\n"
       "inputs: list of dicts {board, die1, die2, cube_value, cube_owner[, away1, away2, is_crawford]}.\n"
       "Returns list of dicts, each with 'moves' list sorted by equity desc.",
       py::arg("inputs"),
       py::arg("strategy_1ply"),
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // N-ply overload: 1-ply filter + N-ply rescore of survivors
    m.def("batch_checker_play", [](
            py::list inputs,
            GamePlanStrategy& strategy_1ply,
            std::shared_ptr<MultiPlyStrategy> strategy_nply,
            int filter_max_moves,
            float filter_threshold,
            int n_threads,
            bool jacoby,
            bool beaver) {

        struct CPInput {
            Board board;
            int die1, die2;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(inputs));
        std::vector<CPInput> parsed(n);
        for (int i = 0; i < n; ++i) {
            py::dict inp = inputs[i].cast<py::dict>();
            auto checkers = inp["board"].cast<std::vector<int>>();
            parsed[i].board = list_to_board(checkers);
            parsed[i].die1 = inp["die1"].cast<int>();
            parsed[i].die2 = inp["die2"].cast<int>();
            validate_die(parsed[i].die1);
            validate_die(parsed[i].die2);
            parsed[i].cube_value = inp["cube_value"].cast<int>();
            parsed[i].owner = inp["cube_owner"].cast<CubeOwner>();
            if (inp.contains("away1")) {
                parsed[i].match.away1 = inp["away1"].cast<int>();
                parsed[i].match.away2 = inp["away2"].cast<int>();
                if (inp.contains("is_crawford"))
                    parsed[i].match.is_crawford = inp["is_crawford"].cast<bool>();
            }
        }

        int n_plies = strategy_nply->n_plies();

        struct MoveResult {
            Board board;
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
            bool is_survivor;
        };
        struct CPResult {
            std::vector<MoveResult> moves;
        };
        std::vector<CPResult> results(n);

        MoveFilter filter{filter_max_moves, filter_threshold};

        // Helper: compute cubeful equity for a post-move board.
        // Matches Python _CubefulAnalyzer._cubeful_equity exactly:
        // flip board to opponent's pre-roll, evaluate cubeful at N-ply
        // using the 1-ply strategy, negate.
        auto compute_cubeful = [&](const Board& post_move_board,
                                   CubeOwner owner,
                                   const MatchInfo& match) -> float {
            Board opp_pre_roll = flip(post_move_board);
            CubeOwner opp_owner;
            switch (owner) {
                case CubeOwner::PLAYER:   opp_owner = CubeOwner::OPPONENT; break;
                case CubeOwner::OPPONENT: opp_owner = CubeOwner::PLAYER;   break;
                default:                  opp_owner = CubeOwner::CENTERED;  break;
            }
            if (match.is_money()) {
                CubeInfo opp_ci{1, opp_owner, MatchInfo{}, -1.0f, jacoby, beaver};
                float opp_eq = cubeful_equity_nply(
                    opp_pre_roll, opp_ci, strategy_1ply,
                    n_plies, filter, /*n_threads=*/1);
                return -opp_eq;
            } else {
                // Match play: work in MWC space via CubeInfo overload
                CubeInfo opp_ci{1, opp_owner, match.flip(), -1.0f, jacoby, beaver};
                float opp_eq = cubeful_equity_nply(
                    opp_pre_roll, opp_ci, strategy_1ply,
                    n_plies, filter, /*n_threads=*/1);
                return -opp_eq;
            }
        };

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto process_position = [&](int i) {
                const auto& inp = parsed[i];
                auto& out = results[i];

                auto candidates = possible_boards(inp.board, inp.die1, inp.die2);
                if (candidates.empty()) return;

                // Score all at 1-ply for filtering
                struct Scored0 {
                    Board board;
                    std::array<float, NUM_OUTPUTS> probs;
                    float cubeless_equity;
                    float cubeful_equity;
                };
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby};
                std::vector<Scored0> scored(candidates.size());
                for (size_t j = 0; j < candidates.size(); ++j) {
                    auto post_probs = strategy_1ply.evaluate_probs(
                        candidates[j], inp.board);
                    float cl_eq = NeuralNetwork::compute_equity(post_probs);
                    bool race = is_race(candidates[j]);
                    auto [_pp, _op] = pip_counts(candidates[j]);
                    float x = cube_efficiency(post_probs, race, _pp, _op);
                    float cf_eq = cl2cf(post_probs, ci, x);
                    scored[j] = {candidates[j], post_probs, cl_eq, cf_eq};
                }

                // Sort by cubeful equity desc
                std::stable_sort(scored.begin(), scored.end(),
                    [](const Scored0& a, const Scored0& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                    });

                // Filter
                float best_eq = scored[0].cubeful_equity;
                int keep = 0;
                for (size_t j = 0; j < scored.size() && keep < filter.max_moves; ++j) {
                    if ((best_eq - scored[j].cubeful_equity) < filter.threshold) {
                        ++keep;
                    } else {
                        break;
                    }
                }
                if (keep == 0) keep = 1;

                // Re-score survivors at N-ply, compute cubeful for all
                out.moves.resize(scored.size());
                for (size_t j = 0; j < scored.size(); ++j) {
                    bool survivor = (int)j < keep;
                    if (survivor) {
                        auto nply_probs = strategy_nply->evaluate_probs(
                            scored[j].board, inp.board);
                        float cl_eq = NeuralNetwork::compute_equity(nply_probs);
                        float cf_eq = compute_cubeful(scored[j].board, inp.owner, inp.match);
                        out.moves[j] = {scored[j].board, nply_probs, cl_eq, cf_eq, true};
                    } else {
                        float cf_eq = compute_cubeful(scored[j].board, inp.owner, inp.match);
                        out.moves[j] = {
                            scored[j].board, scored[j].probs,
                            scored[j].cubeless_equity, cf_eq, false
                        };
                    }
                }

                // Sort by cubeful equity desc
                std::stable_sort(out.moves.begin(), out.moves.end(),
                    [](const MoveResult& a, const MoveResult& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                    });

                // No 1-ply value may sit in the top two. A pruned candidate
                // keeps its 1-ply equity while the survivors are re-scored at
                // N-ply, and the two scales are not comparable: when the
                // deeper search lowers every survivor, the pruned move would
                // otherwise win on a number the search never checked (snake
                // benchmark, 2026-09-04: 312 of 795 cubeless 2-ply picks).
                // Promote whichever of #1/#2 is stale, re-sort, repeat.
                auto stale_top = [&]() -> MoveResult* {
                    for (size_t k = 0; k < out.moves.size() && k < 2; ++k)
                        if (!out.moves[k].is_survivor) return &out.moves[k];
                    return nullptr;
                };
                while (MoveResult* stale = stale_top()) {
                    auto& m = *stale;
                    auto nply_probs = strategy_nply->evaluate_probs(
                        m.board, inp.board);
                    m.probs = nply_probs;
                    m.cubeless_equity = NeuralNetwork::compute_equity(nply_probs);
                    m.cubeful_equity = compute_cubeful(m.board, inp.owner, inp.match);
                    m.is_survivor = true;
                    std::stable_sort(out.moves.begin(), out.moves.end(),
                        [](const MoveResult& a, const MoveResult& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                        });
                }
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) process_position(i);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};
                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            process_position(i);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }

            strategy_nply->clear_cache();
        }

        // Convert to Python
        std::string nply_label = std::to_string(n_plies) + "-ply";
        py::list out;
        for (int i = 0; i < n; ++i) {
            auto& res = results[i];
            float best_eq = res.moves.empty() ? 0.0f : res.moves[0].cubeful_equity;
            py::list moves_list;
            for (auto& m : res.moves) {
                py::dict d;
                d["board"] = board_to_list(m.board);
                d["equity"] = m.cubeful_equity;
                d["cubeless_equity"] = m.cubeless_equity;
                d["probs"] = m.probs;
                d["equity_diff"] = m.cubeful_equity - best_eq;
                d["eval_level"] = m.is_survivor ? nply_label : std::string("1-ply");
                moves_list.append(d);
            }
            py::dict pos_result;
            pos_result["moves"] = moves_list;
            out.append(pos_result);
        }
        return out;
    }, "Batch checker play at N-ply: 1-ply filter + N-ply rescore.\n"
       "inputs: list of dicts {board, die1, die2, cube_value, cube_owner}.\n"
       "strategy_1ply: GamePlanStrategy for filtering.\n"
       "strategy_nply: MultiPlyStrategy for N-ply rescore of survivors.\n"
       "Returns list of dicts, each with 'moves' list sorted by equity desc.",
       py::arg("inputs"),
       py::arg("strategy_1ply"),
       py::arg("strategy_nply"),
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // N-ply overload: GamePlanPairStrategy for 1-ply filter + N-ply rescore
    m.def("batch_checker_play", [](
            py::list inputs,
            // Widened from GamePlanPairStrategy& to Strategy&: the body only
            // calls the virtual evaluate_probs, and BackgameAwarePairStrategy
            // (Stage 9's 19 NNs / Stage 10's 21) derives from Strategy, NOT from
            // GamePlanPairStrategy, so it could not bind to the narrower type.
            // The GamePlanStrategy overloads are registered first and still win
            // for 5-NN models.
            Strategy& strategy_1ply,
            std::shared_ptr<MultiPlyStrategy> strategy_nply,
            int filter_max_moves,
            float filter_threshold,
            int n_threads,
            bool jacoby,
            bool beaver) {

        struct CPInput {
            Board board;
            int die1, die2;
            int cube_value;
            CubeOwner owner;
            MatchInfo match;
        };
        const int n = static_cast<int>(py::len(inputs));
        std::vector<CPInput> parsed(n);
        for (int i = 0; i < n; ++i) {
            py::dict inp = inputs[i].cast<py::dict>();
            auto checkers = inp["board"].cast<std::vector<int>>();
            parsed[i].board = list_to_board(checkers);
            parsed[i].die1 = inp["die1"].cast<int>();
            parsed[i].die2 = inp["die2"].cast<int>();
            validate_die(parsed[i].die1);
            validate_die(parsed[i].die2);
            parsed[i].cube_value = inp["cube_value"].cast<int>();
            parsed[i].owner = inp["cube_owner"].cast<CubeOwner>();
            if (inp.contains("away1")) {
                parsed[i].match.away1 = inp["away1"].cast<int>();
                parsed[i].match.away2 = inp["away2"].cast<int>();
                if (inp.contains("is_crawford"))
                    parsed[i].match.is_crawford = inp["is_crawford"].cast<bool>();
            }
        }

        int n_plies = strategy_nply->n_plies();

        struct MoveResult {
            Board board;
            std::array<float, NUM_OUTPUTS> probs;
            float cubeless_equity;
            float cubeful_equity;
            bool is_survivor;
        };
        struct CPResult {
            std::vector<MoveResult> moves;
        };
        std::vector<CPResult> results(n);

        MoveFilter filter{filter_max_moves, filter_threshold};

        auto compute_cubeful = [&](const Board& post_move_board,
                                   CubeOwner owner,
                                   const MatchInfo& match) -> float {
            Board opp_pre_roll = flip(post_move_board);
            CubeOwner opp_owner;
            switch (owner) {
                case CubeOwner::PLAYER:   opp_owner = CubeOwner::OPPONENT; break;
                case CubeOwner::OPPONENT: opp_owner = CubeOwner::PLAYER;   break;
                default:                  opp_owner = CubeOwner::CENTERED;  break;
            }
            if (match.is_money()) {
                CubeInfo opp_ci{1, opp_owner, MatchInfo{}, -1.0f, jacoby, beaver};
                float opp_eq = cubeful_equity_nply(
                    opp_pre_roll, opp_ci, strategy_1ply,
                    n_plies, filter, /*n_threads=*/1);
                return -opp_eq;
            } else {
                CubeInfo opp_ci{1, opp_owner, match.flip(), -1.0f, jacoby, beaver};
                float opp_eq = cubeful_equity_nply(
                    opp_pre_roll, opp_ci, strategy_1ply,
                    n_plies, filter, /*n_threads=*/1);
                return -opp_eq;
            }
        };

        {
            py::gil_scoped_release release;

            if (n_threads <= 0) {
                n_threads = static_cast<int>(std::thread::hardware_concurrency());
                if (n_threads <= 0) n_threads = 1;
            }
            n_threads = std::min(n_threads, n);

            auto process_position = [&](int i) {
                const auto& inp = parsed[i];
                auto& out = results[i];

                auto candidates = possible_boards(inp.board, inp.die1, inp.die2);
                if (candidates.empty()) return;

                struct Scored0 {
                    Board board;
                    std::array<float, NUM_OUTPUTS> probs;
                    float cubeless_equity;
                    float cubeful_equity;
                };
                CubeInfo ci{inp.cube_value, inp.owner, inp.match, -1.0f, jacoby};
                std::vector<Scored0> scored(candidates.size());
                for (size_t j = 0; j < candidates.size(); ++j) {
                    auto post_probs = strategy_1ply.evaluate_probs(
                        candidates[j], inp.board);
                    float cl_eq = NeuralNetwork::compute_equity(post_probs);
                    bool race = is_race(candidates[j]);
                    auto [_pp, _op] = pip_counts(candidates[j]);
                    float x = cube_efficiency(post_probs, race, _pp, _op);
                    float cf_eq = cl2cf(post_probs, ci, x);
                    scored[j] = {candidates[j], post_probs, cl_eq, cf_eq};
                }

                std::stable_sort(scored.begin(), scored.end(),
                    [](const Scored0& a, const Scored0& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                    });

                float best_eq = scored[0].cubeful_equity;
                int keep = 0;
                for (size_t j = 0; j < scored.size() && keep < filter.max_moves; ++j) {
                    if ((best_eq - scored[j].cubeful_equity) < filter.threshold) {
                        ++keep;
                    } else {
                        break;
                    }
                }
                if (keep == 0) keep = 1;

                out.moves.resize(scored.size());
                for (size_t j = 0; j < scored.size(); ++j) {
                    bool survivor = (int)j < keep;
                    if (survivor) {
                        auto nply_probs = strategy_nply->evaluate_probs(
                            scored[j].board, inp.board);
                        float cl_eq = NeuralNetwork::compute_equity(nply_probs);
                        float cf_eq = compute_cubeful(scored[j].board, inp.owner, inp.match);
                        out.moves[j] = {scored[j].board, nply_probs, cl_eq, cf_eq, true};
                    } else {
                        float cf_eq = compute_cubeful(scored[j].board, inp.owner, inp.match);
                        out.moves[j] = {
                            scored[j].board, scored[j].probs,
                            scored[j].cubeless_equity, cf_eq, false
                        };
                    }
                }

                std::stable_sort(out.moves.begin(), out.moves.end(),
                    [](const MoveResult& a, const MoveResult& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                    });

                // No 1-ply value may sit in the top two. A pruned candidate
                // keeps its 1-ply equity while the survivors are re-scored at
                // N-ply, and the two scales are not comparable: when the
                // deeper search lowers every survivor, the pruned move would
                // otherwise win on a number the search never checked (snake
                // benchmark, 2026-09-04: 312 of 795 cubeless 2-ply picks).
                // Promote whichever of #1/#2 is stale, re-sort, repeat.
                auto stale_top = [&]() -> MoveResult* {
                    for (size_t k = 0; k < out.moves.size() && k < 2; ++k)
                        if (!out.moves[k].is_survivor) return &out.moves[k];
                    return nullptr;
                };
                while (MoveResult* stale = stale_top()) {
                    auto& m = *stale;
                    auto nply_probs = strategy_nply->evaluate_probs(
                        m.board, inp.board);
                    m.probs = nply_probs;
                    m.cubeless_equity = NeuralNetwork::compute_equity(nply_probs);
                    m.cubeful_equity = compute_cubeful(m.board, inp.owner, inp.match);
                    m.is_survivor = true;
                    std::stable_sort(out.moves.begin(), out.moves.end(),
                        [](const MoveResult& a, const MoveResult& b) {
                        if (a.cubeful_equity != b.cubeful_equity)
                            return a.cubeful_equity > b.cubeful_equity;
                        if (a.cubeless_equity != b.cubeless_equity)
                            return a.cubeless_equity > b.cubeless_equity;
                        return a.board < b.board;   // total order: never arbitrary
                        });
                }
            };

            if (n_threads <= 1) {
                for (int i = 0; i < n; ++i) process_position(i);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                std::atomic<int> next_pos{0};
                for (int t = 0; t < n_threads; ++t) {
                    threads.emplace_back([&]() {
                        while (true) {
                            int i = next_pos.fetch_add(1);
                            if (i >= n) break;
                            process_position(i);
                        }
                    });
                }
                for (auto& th : threads) th.join();
            }

            strategy_nply->clear_cache();
        }

        std::string nply_label = std::to_string(n_plies) + "-ply";
        py::list out;
        for (int i = 0; i < n; ++i) {
            auto& res = results[i];
            float best_eq = res.moves.empty() ? 0.0f : res.moves[0].cubeful_equity;
            py::list moves_list;
            for (auto& m : res.moves) {
                py::dict d;
                d["board"] = board_to_list(m.board);
                d["equity"] = m.cubeful_equity;
                d["cubeless_equity"] = m.cubeless_equity;
                d["probs"] = m.probs;
                d["equity_diff"] = m.cubeful_equity - best_eq;
                d["eval_level"] = m.is_survivor ? nply_label : std::string("1-ply");
                moves_list.append(d);
            }
            py::dict pos_result;
            pos_result["moves"] = moves_list;
            out.append(pos_result);
        }
        return out;
    }, "Batch checker play at N-ply using pair strategy for 1-ply filter.\n"
       "inputs: list of dicts {board, die1, die2, cube_value, cube_owner}.\n"
       "strategy_1ply: GamePlanPairStrategy for filtering.\n"
       "strategy_nply: MultiPlyStrategy for N-ply rescore of survivors.\n"
       "Returns list of dicts, each with 'moves' list sorted by equity desc.",
       py::arg("inputs"),
       py::arg("strategy_1ply"),
       py::arg("strategy_nply"),
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0,
       py::arg("jacoby") = true,
       py::arg("beaver") = true);

    // ======================== Bearoff Database ========================

    py::class_<BearoffDB, std::shared_ptr<BearoffDB>>(m, "BearoffDB")
        .def(py::init<>())
        .def("load", &BearoffDB::load, "Load bearoff database from file",
             py::arg("path"))
        .def("save", &BearoffDB::save, "Save bearoff database to file",
             py::arg("path"))
        .def("generate", [](BearoffDB& self) {
            py::gil_scoped_release release;
            self.generate();
        }, "Generate the database via backward induction")
        .def("is_loaded", &BearoffDB::is_loaded)
        .def("is_bearoff", [](const BearoffDB& self, const std::vector<int>& board_vec) {
            return self.is_bearoff(list_to_board(board_vec));
        }, "Check if a board position is covered by the bearoff DB",
           py::arg("board"))
        .def("lookup_probs", [](const BearoffDB& self, const std::vector<int>& board_vec,
                                bool post_move) {
            auto probs = self.lookup_probs(list_to_board(board_vec), post_move);
            return std::vector<float>(probs.begin(), probs.end());
        }, "Compute exact cubeless probabilities for a bearoff position.\n"
           "post_move=False: player on points 1-6 rolls first (on-roll/pre-roll).\n"
           "post_move=True: opponent rolls first (post-move, matches NN semantics).",
           py::arg("board"), py::arg("post_move") = false)
        .def("lookup_epc", [](const BearoffDB& self, const std::vector<int>& board_vec,
                               int player) {
            return self.lookup_epc(list_to_board(board_vec), player);
        }, "Get EPC (Effective Pip Count) for one side",
           py::arg("board"), py::arg("player") = 0)
        .def("get_mean_rolls", [](const BearoffDB& self, const std::vector<int>& board_vec,
                                   int player) {
            Board board = list_to_board(board_vec);
            unsigned int idx = (player == 0)
                ? BearoffDB::board_to_player_index(board)
                : BearoffDB::board_to_opponent_index(board);
            return self.get_mean_rolls(idx);
        }, "Get expected rolls to bear off for one side",
           py::arg("board"), py::arg("player") = 0)
        .def_static("position_index", [](const std::vector<int>& checkers) {
            if (checkers.size() != 6)
                throw std::runtime_error("checkers must have exactly 6 elements");
            return BearoffDB::position_index(checkers.data());
        }, "Map a 6-element checker array to a position index",
           py::arg("checkers"))
        .def_static("index_to_position", [](unsigned int index) {
            int checkers[6];
            BearoffDB::index_to_position(index, checkers);
            return std::vector<int>(checkers, checkers + 6);
        }, "Map a position index back to a 6-element checker array",
           py::arg("index"));

    py::class_<BearoffStrategy, Strategy, std::shared_ptr<BearoffStrategy>>(m, "BearoffStrategy")
        .def(py::init<std::shared_ptr<Strategy>, const BearoffDB*>(),
             py::arg("base"), py::arg("db"),
             py::keep_alive<1, 2>(),  // nested wrappers retain their DB through Python
             py::keep_alive<1, 3>())  // BearoffStrategy keeps db alive
        // Root-routing controls, forwarded to the wrapped pair strategy (the
        // analyzer hands out its 1-ply strategy wrapped in this class).
        .def("set_root_pinned", [](BearoffStrategy& self, std::vector<int> nn_indices) {
            auto* bg = dynamic_cast<BackgameAwarePairStrategy*>(
                const_cast<Strategy*>(&self.base()));
            if (!bg) throw std::runtime_error("wrapped strategy has no root routing");
            bg->set_root_pinned(std::move(nn_indices));
        }, py::arg("nn_indices"))
        .def("root_pinned", [](const BearoffStrategy& self) {
            auto* bg = dynamic_cast<const BackgameAwarePairStrategy*>(&self.base());
            return bg ? bg->root_pinned() : std::vector<int>{};
        })
        .def("root_pin_for", [](const BearoffStrategy& self, const std::vector<int>& root) {
            return self.root_pin_for(list_to_board(root));
        }, py::arg("root"));

    // Setter for MultiPlyStrategy bearoff DB
    m.def("multipy_set_bearoff_db", [](MultiPlyStrategy& strat, const BearoffDB* db) {
        strat.set_bearoff_db(db);
    }, "Set bearoff DB on a MultiPlyStrategy for exact bearoff evaluation",
       py::arg("strategy"), py::arg("db"));

    // Setter for RolloutStrategy bearoff DB
    m.def("rollout_set_bearoff_db", [](RolloutStrategy& strat, const BearoffDB* db) {
        strat.set_bearoff_db(db);
    }, "Set bearoff DB on a RolloutStrategy for exact bearoff evaluation",
       py::arg("strategy"), py::arg("db"));

    // =====================================================================
    // 17-NN Game Plan Pair Strategy bindings
    // =====================================================================

    py::class_<GamePlanPairStrategy, Strategy, std::shared_ptr<GamePlanPairStrategy>>(m, "GamePlanPairStrategy")
        .def(py::init<const std::vector<std::string>&, const std::vector<int>&>(),
             py::arg("weight_paths"), py::arg("hidden_sizes"),
             "Create 17-NN strategy: weight_paths[0]=purerace, [1-16]=contact pairs; "
             "hidden_sizes[0-16] corresponding hidden layer sizes")
        .def("evaluate_board", [](GamePlanPairStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            auto b = list_to_board(board);
            auto pmb = list_to_board(pre_move_board);
            auto probs = self.evaluate_probs(b, pmb);
            double eq = NeuralNetwork::compute_equity(probs);
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board at 1-ply (raw NN), returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- Pair strategy scoring ---
    m.def("score_benchmarks_pair", [](const ScenarioSet& ss,
                                      const std::vector<std::string>& weight_paths,
                                      const std::vector<int>& hidden_sizes,
                                      int n_threads) {
        GamePlanPairStrategy strat(weight_paths, hidden_sizes);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmarks using 17-NN GamePlanPairStrategy",
       py::arg("scenarios"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_threads") = 0);

    m.def("score_benchmarks_per_scenario_pair", [](const ScenarioSet& ss,
                                                   const std::vector<std::string>& weight_paths,
                                                   const std::vector<int>& hidden_sizes,
                                                   int n_threads) {
        GamePlanPairStrategy strat(weight_paths, hidden_sizes);
        const int n = static_cast<int>(ss.scenarios.size());
        std::vector<double> errors(n);
        {
            py::gil_scoped_release release;
            score_benchmarks_per_scenario(strat, ss.scenarios, errors.data(), n_threads);
        }
        return errors;
    }, "Score benchmarks per-scenario using 17-NN Pair strategy, returns list of errors",
       py::arg("scenarios"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_threads") = 0);

    // --- Pair strategy vs PubEval ---
    m.def("play_games_pair_vs_pubeval", [](const std::vector<std::string>& weight_paths,
                                            const std::vector<int>& hidden_sizes,
                                            int n_games, uint32_t seed,
                                            PubEval::WeightSource pe_weights,
                                            int n_threads) {
        GamePlanPairStrategy nn_strat(weight_paths, hidden_sizes);
        PubEval pe_strat(pe_weights);
        py::gil_scoped_release release;
        return play_games_parallel(nn_strat, pe_strat, n_games, seed, n_threads);
    }, "Play games: 17-NN Pair (p1) vs PubEval (p2)",
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("pe_weights") = PubEval::WeightSource::TESAURO,
       py::arg("n_threads") = 0);

    // --- Pair strategy self-play ---
    m.def("play_games_pair_vs_self", [](const std::vector<std::string>& weight_paths,
                                         const std::vector<int>& hidden_sizes,
                                         int n_games, uint32_t seed,
                                         int n_threads) {
        GamePlanPairStrategy strat(weight_paths, hidden_sizes);
        py::gil_scoped_release release;
        return play_games_parallel(strat, strat, n_games, seed, n_threads);
    }, "Play games: 17-NN Pair vs itself (self-play outcome distribution)",
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_games") = 1000,
       py::arg("seed") = 42,
       py::arg("n_threads") = 0);

    // --- Pair TD training ---
    m.def("td_train_gameplan_pair", [](int n_games, float alpha,
                                        std::vector<int> hidden_sizes,
                                        float eps, uint32_t seed,
                                        int benchmark_interval,
                                        const std::string& model_name,
                                        const std::string& models_dir,
                                        std::vector<std::string> resume_paths,
                                        py::list benchmarks_py,
                                        std::vector<int> canonical_map) {
        if (static_cast<int>(hidden_sizes.size()) != NUM_PAIR_NNS)
            throw std::runtime_error("hidden_sizes must have " + std::to_string(NUM_PAIR_NNS) + " elements");

        GamePlanPairTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        for (int i = 0; i < NUM_PAIR_NNS; ++i)
            config.hidden_sizes[i] = hidden_sizes[i];
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;

        // Pad resume_paths to 17 if shorter
        resume_paths.resize(NUM_PAIR_NNS, "");
        for (int i = 0; i < NUM_PAIR_NNS; ++i)
            config.resume_paths[i] = resume_paths[i];

        // Canonical map for NN sharing
        if (!canonical_map.empty()) {
            if (static_cast<int>(canonical_map.size()) != NUM_PAIR_NNS)
                throw std::runtime_error("canonical_map must have " + std::to_string(NUM_PAIR_NNS) + " elements");
            for (int i = 0; i < NUM_PAIR_NNS; ++i)
                config.canonical_map[i] = canonical_map[i];
        }

        // Convert benchmarks list (ScenarioSet or None for each)
        std::vector<std::shared_ptr<ScenarioSet>> bm_holders;
        for (int i = 0; i < NUM_PAIR_NNS && i < static_cast<int>(py::len(benchmarks_py)); ++i) {
            auto item = benchmarks_py[i];
            if (!item.is_none()) {
                auto ss = item.cast<std::shared_ptr<ScenarioSet>>();
                bm_holders.push_back(ss);
                if (!ss->scenarios.empty())
                    config.benchmarks[i] = &ss->scenarios;
            }
        }

        py::gil_scoped_release release;
        return td_train_gameplan_pair(config);
    }, "Run 17-network game plan pair TD(0) self-play training",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("hidden_sizes"),
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 1000,
       py::arg("model_name") = "td_s7",
       py::arg("models_dir") = "models",
       py::arg("resume_paths") = std::vector<std::string>(),
       py::arg("benchmarks") = py::list(),
       py::arg("canonical_map") = std::vector<int>());

    // --- Pair strategy multipy creation ---
    m.def("create_multipy_pair", [](const std::vector<std::string>& weight_paths,
                                     const std::vector<int>& hidden_sizes,
                                     int n_plies,
                                     int filter_max_moves, float filter_threshold,
                                     bool full_depth_opponent,
                                     bool parallel_evaluate, int parallel_threads) {
        auto base = std::make_shared<GamePlanPairStrategy>(weight_paths, hidden_sizes);
        MoveFilter filter{filter_max_moves, filter_threshold};
        auto strat = std::make_shared<MultiPlyStrategy>(
            base, n_plies, filter, full_depth_opponent,
            parallel_evaluate, parallel_threads);
        static auto pubeval = std::make_shared<PubEval>();
        strat->set_move_prefilter(pubeval);
        return strat;
    }, "Create MultiPlyStrategy from 17-NN Pair base strategy",
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("full_depth_opponent") = false,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);

    // --- Pair strategy rollout creation ---
    m.def("create_rollout_pair", [](const std::vector<std::string>& weight_paths,
                                     const std::vector<int>& hidden_sizes,
                                     int n_trials, int truncation_depth, int decision_ply,
                                     int filter_max_moves, float filter_threshold,
                                     int n_threads, uint32_t seed,
                                     int late_ply, int late_threshold,
                                     bool enable_vr, bool parallelize_trials,
                                     const TrialEvalConfig& checker,
                                     const TrialEvalConfig& checker_late,
                                     const TrialEvalConfig& cube,
                                     const TrialEvalConfig& cube_late,
                                     int ultra_late_threshold) {
        auto base = std::make_shared<GamePlanPairStrategy>(weight_paths, hidden_sizes);
        RolloutConfig rc;
        rc.n_trials = n_trials;
        rc.truncation_depth = truncation_depth;
        rc.decision_ply = decision_ply;
        rc.filter = {filter_max_moves, filter_threshold};
        rc.n_threads = n_threads;
        rc.seed = seed;
        rc.late_ply = late_ply;
        rc.late_threshold = late_threshold;
        rc.enable_vr = enable_vr;
        rc.parallelize_trials = parallelize_trials;
        rc.checker = checker;
        rc.checker_late = checker_late;
        rc.cube = cube;
        rc.cube_late = cube_late;
        rc.ultra_late_threshold = ultra_late_threshold;
        return std::make_shared<RolloutStrategy>(base, rc);
    }, "Create RolloutStrategy from 17-NN Pair base strategy",
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_trials") = 1296,
       py::arg("truncation_depth") = 0,
       py::arg("decision_ply") = 1,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("seed") = 42,
       py::arg("late_ply") = -1,
       py::arg("late_threshold") = 20,
       py::arg("enable_vr") = true,
       py::arg("parallelize_trials") = true,
       py::arg("checker") = TrialEvalConfig{},
       py::arg("checker_late") = TrialEvalConfig{},
       py::arg("cube") = TrialEvalConfig{},
       py::arg("cube_late") = TrialEvalConfig{},
       py::arg("ultra_late_threshold") = 2);

    // --- Pair classification batch ---
    m.def("classify_game_plan_pairs_batch", [](py::array_t<int32_t> boards_np) {
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26)
            throw std::runtime_error("boards must be shape [N, 26]");
        int n = static_cast<int>(info.shape[0]);
        const int32_t* data = static_cast<const int32_t*>(info.ptr);

        py::array_t<int32_t> player_out(n);
        py::array_t<int32_t> opponent_out(n);
        auto p_ptr = static_cast<int32_t*>(player_out.request().ptr);
        auto o_ptr = static_cast<int32_t*>(opponent_out.request().ptr);

        for (int i = 0; i < n; ++i) {
            Board board;
            for (int j = 0; j < 26; ++j) board[j] = data[i * 26 + j];
            p_ptr[i] = static_cast<int32_t>(classify_game_plan(board));
            o_ptr[i] = static_cast<int32_t>(classify_game_plan(flip(board)));
        }
        return py::make_tuple(player_out, opponent_out);
    }, "Classify (player, opponent) game plans for a batch of boards. "
       "Returns (player_plans, opponent_plans) as int32 arrays (0-4).",
       py::arg("boards"));

    // --- Pair name utilities ---
    m.def("game_plan_pair_names", []() {
        const auto& names = game_plan_pair_names();
        py::list result;
        for (int i = 0; i < NUM_PAIR_NNS; ++i)
            result.append(std::string(names[i]));
        return result;
    }, "Return list of 17 pair names (purerace, race_race, race_att, ...)");

    // =====================================================================
    // 19-NN Backgame-Aware Pair Strategy bindings (Stage 9)
    // =====================================================================

    py::class_<BackgameAwarePairStrategy, Strategy, std::shared_ptr<BackgameAwarePairStrategy>>(m, "BackgameAwarePairStrategy")
        .def(py::init<const std::vector<std::string>&, const std::vector<int>&, bool>(),
             py::arg("weight_paths"), py::arg("hidden_sizes"),
             py::arg("phase_containment") = false,
             "Create 19-NN strategy: [0]=purerace, [1-16]=contact pairs, "
             "[17]=player backgame, [18]=opponent backgame. 20 NNs = the Stage 11 "
             "category trio; 21 NNs = the Stage 10 hybrid, or with "
             "phase_containment=True the Stage 11 phased layout (trio + early-"
             "containment NN at 20 + containment NN at 21; 23 NNs add the snake "
             "NN at 22)")
        .def("evaluate_board", [](BackgameAwarePairStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            auto b = list_to_board(board);
            auto pmb = list_to_board(pre_move_board);
            auto probs = self.evaluate_probs(b, pmb);
            double eq = NeuralNetwork::compute_equity(probs);
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board at 1-ply (raw NN), returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"))
        .def("set_root_pinned", &BackgameAwarePairStrategy::set_root_pinned, py::arg("nn_indices"),
             "Root routing: NN indices that pin a whole search tree rooted in their region "
             "(default [22], the snake net, on the 23-NN layout); [] disables it")
        .def("root_pinned", [](const BackgameAwarePairStrategy& self) { return self.root_pinned(); })
        .def("root_pin_for", [](const BackgameAwarePairStrategy& self, const std::vector<int>& root) {
            return self.root_pin_for(list_to_board(root));
        }, py::arg("root"), "The NN index a search tree rooted at `root` is pinned to, or -1")
        .def("select_nn_idx", [](BackgameAwarePairStrategy& self,
                                  const std::vector<int>& board) {
            // Delegate to the real routing (public accessor) so this never
            // drifts from evaluate_*. Returns 0-16 contact, 17/18 backgame; on
            // 21-NN hybrids, the blend sentinels 21 (player BG) / 22 (opp BG).
            return self.nn_index_for(list_to_board(board));
        }, "Return the NN index the strategy uses for a board position "
           "(17/18 = backgame; 21/22 = blended backgame on hybrid models).",
           py::arg("board"));

    // --- Stage 9 scoring ---
    m.def("score_benchmarks_stage9", [](const ScenarioSet& ss,
                                        const std::vector<std::string>& weight_paths,
                                        const std::vector<int>& hidden_sizes,
                                        int n_threads) {
        BackgameAwarePairStrategy strat(weight_paths, hidden_sizes);
        py::gil_scoped_release release;
        return run_score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmarks using 19-NN BackgameAwarePairStrategy",
       py::arg("scenarios"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_threads") = 0);

    // --- Stage 9 multipy creation ---
    m.def("create_multipy_stage9", [](const std::vector<std::string>& weight_paths,
                                       const std::vector<int>& hidden_sizes,
                                       int n_plies,
                                       int filter_max_moves, float filter_threshold,
                                       bool full_depth_opponent,
                                       bool parallel_evaluate, int parallel_threads) {
        auto base = std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes);
        MoveFilter filter{filter_max_moves, filter_threshold};
        auto strat = std::make_shared<MultiPlyStrategy>(
            base, n_plies, filter, full_depth_opponent,
            parallel_evaluate, parallel_threads);
        static auto pubeval = std::make_shared<PubEval>();
        strat->set_move_prefilter(pubeval);
        return strat;
    }, "Create MultiPlyStrategy from 19-NN Backgame-Aware Pair base strategy",
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("full_depth_opponent") = false,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);

    // --- Stage 9 rollout creation ---
    m.def("create_rollout_stage9", [](const std::vector<std::string>& weight_paths,
                                       const std::vector<int>& hidden_sizes,
                                       int n_trials, int truncation_depth, int decision_ply,
                                       int filter_max_moves, float filter_threshold,
                                       int n_threads, uint32_t seed,
                                       int late_ply, int late_threshold,
                                       bool enable_vr, bool parallelize_trials,
                                       const TrialEvalConfig& checker,
                                       const TrialEvalConfig& checker_late,
                                       const TrialEvalConfig& cube,
                                       const TrialEvalConfig& cube_late,
                                       int ultra_late_threshold) {
        auto base = std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes);
        RolloutConfig rc;
        rc.n_trials = n_trials;
        rc.truncation_depth = truncation_depth;
        rc.decision_ply = decision_ply;
        rc.filter = {filter_max_moves, filter_threshold};
        rc.n_threads = n_threads;
        rc.seed = seed;
        rc.late_ply = late_ply;
        rc.late_threshold = late_threshold;
        rc.enable_vr = enable_vr;
        rc.parallelize_trials = parallelize_trials;
        rc.checker = checker;
        rc.checker_late = checker_late;
        rc.cube = cube;
        rc.cube_late = cube_late;
        rc.ultra_late_threshold = ultra_late_threshold;
        return std::make_shared<RolloutStrategy>(base, rc);
    }, "Create RolloutStrategy from 19-NN Backgame-Aware Pair base strategy",
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_trials") = 1296,
       py::arg("truncation_depth") = 0,
       py::arg("decision_ply") = 1,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("seed") = 42,
       py::arg("late_ply") = -1,
       py::arg("late_threshold") = 20,
       py::arg("enable_vr") = true,
       py::arg("parallelize_trials") = true,
       py::arg("checker") = TrialEvalConfig{},
       py::arg("checker_late") = TrialEvalConfig{},
       py::arg("cube") = TrialEvalConfig{},
       py::arg("cube_late") = TrialEvalConfig{},
       py::arg("ultra_late_threshold") = 2);

    // ======================================================================
    // Unified factory functions (strategy-type agnostic)
    // ======================================================================

    m.def("create_strategy", [](const std::string& strategy_type,
                                               const std::vector<std::string>& weight_paths,
                                               const std::vector<int>& hidden_sizes) {
        return make_strategy_from_type(strategy_type, weight_paths, hidden_sizes);
    }, "Create a base Strategy by type (5nn, pair, backgame_pair)",
       py::arg("strategy_type"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"));

    m.def("create_multipy", [](const std::string& strategy_type,
                                              const std::vector<std::string>& weight_paths,
                                              const std::vector<int>& hidden_sizes,
                                              int n_plies,
                                              int filter_max_moves, float filter_threshold,
                                              bool full_depth_opponent,
                                              bool parallel_evaluate, int parallel_threads) {
        auto base = make_strategy_from_type(strategy_type, weight_paths, hidden_sizes);
        MoveFilter filter{filter_max_moves, filter_threshold};
        auto strat = std::make_shared<MultiPlyStrategy>(
            base, n_plies, filter, full_depth_opponent,
            parallel_evaluate, parallel_threads);
        // PubEval prefilter for opponent candidate pruning in N-ply evaluation.
        // Narrows opponent moves before full 1-ply scoring when > 20 candidates.
        static auto pubeval = std::make_shared<PubEval>();
        strat->set_move_prefilter(pubeval);
        return strat;
    }, "Create MultiPlyStrategy from any base strategy type",
       py::arg("strategy_type"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("full_depth_opponent") = false,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);

    m.def("create_rollout", [](const std::string& strategy_type,
                                              const std::vector<std::string>& weight_paths,
                                              const std::vector<int>& hidden_sizes,
                                              int n_trials, int truncation_depth, int decision_ply,
                                              int filter_max_moves, float filter_threshold,
                                              int n_threads, uint32_t seed,
                                              int late_ply, int late_threshold,
                                              bool enable_vr, bool parallelize_trials,
                                              const TrialEvalConfig& checker,
                                              const TrialEvalConfig& checker_late,
                                              const TrialEvalConfig& cube,
                                              const TrialEvalConfig& cube_late,
                                              int ultra_late_threshold,
                                              bool cubeful_trial_moves,
                                              int cubeful_late_threshold,
                                              double target_se,
                                              int max_batches, int truncation_ply) {
        auto base = make_strategy_from_type(strategy_type, weight_paths, hidden_sizes);
        RolloutConfig rc;
        rc.n_trials = n_trials;
        rc.truncation_depth = truncation_depth;
        rc.decision_ply = decision_ply;
        rc.filter = {filter_max_moves, filter_threshold};
        rc.n_threads = n_threads;
        rc.seed = seed;
        rc.late_ply = late_ply;
        rc.late_threshold = late_threshold;
        rc.enable_vr = enable_vr;
        rc.parallelize_trials = parallelize_trials;
        rc.checker = checker;
        rc.checker_late = checker_late;
        rc.cube = cube;
        rc.cube_late = cube_late;
        rc.ultra_late_threshold = ultra_late_threshold;
        rc.cubeful_trial_moves = cubeful_trial_moves;
        rc.cubeful_late_threshold = cubeful_late_threshold;
        rc.target_se = target_se;
        rc.max_batches = max_batches;
        rc.truncation_ply = truncation_ply;
        return std::make_shared<RolloutStrategy>(base, rc);
    }, "Create RolloutStrategy from any base strategy type",
       py::arg("strategy_type"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_trials") = 1296,
       py::arg("truncation_depth") = 0,
       py::arg("decision_ply") = 1,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("seed") = 42,
       py::arg("late_ply") = -1,
       py::arg("late_threshold") = 20,
       py::arg("enable_vr") = true,
       py::arg("parallelize_trials") = true,
       py::arg("checker") = TrialEvalConfig{},
       py::arg("checker_late") = TrialEvalConfig{},
       py::arg("cube") = TrialEvalConfig{},
       py::arg("cube_late") = TrialEvalConfig{},
       py::arg("ultra_late_threshold") = 2,
       py::arg("cubeful_trial_moves") = true,
       py::arg("cubeful_late_threshold") = 0,
       py::arg("target_se") = 0.0,
       py::arg("max_batches") = 50,
       py::arg("truncation_ply") = -1);

    // --- Unified cubeful_equity_nply (accepts any Strategy via shared_ptr) ---
    m.def("cubeful_equity_nply", [](const std::vector<int>& board_vec,
                                     CubeOwner owner,
                                     std::shared_ptr<Strategy> strategy,
                                     int n_plies,
                                     int filter_max_moves,
                                     float filter_threshold,
                                     int n_threads,
                                     int cube_value,
                                     int away1, int away2, bool is_crawford,
                                     bool jacoby, bool beaver,
                                     const BearoffDB* bearoff_db, int max_cube_value) {
        Board board = list_to_board(board_vec);
        MoveFilter filter{filter_max_moves, filter_threshold};

        auto eval_strat = with_bearoff_db(std::move(strategy), bearoff_db);

        py::gil_scoped_release release;
        if (away1 > 0 && away2 > 0) {
            CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby, beaver, max_cube_value};
            return cubeful_equity_nply(board, ci, *eval_strat, n_plies, filter, n_threads);
        }
        CubeInfo ci{cube_value, owner, {0, 0, false}, -1.0f, jacoby, beaver, max_cube_value};
        return cubeful_equity_nply(board, ci, *eval_strat, n_plies, filter, n_threads);
    }, "Compute cubeful equity for a pre-roll position at N-ply depth (unified, any Strategy).",
       py::arg("board"), py::arg("owner"),
       py::arg("strategy"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("cube_value") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true, py::arg("beaver") = true,
       py::arg("bearoff_db") = nullptr, py::arg("max_cube_value") = 0);

    // --- Unified cubeful_probs_nply (accepts any Strategy via shared_ptr) ---
    m.def("cubeful_probs_nply", [](const std::vector<int>& board_vec,
                                    CubeOwner owner,
                                    std::shared_ptr<Strategy> strategy,
                                    int n_plies,
                                    int filter_max_moves,
                                    float filter_threshold,
                                    int n_threads,
                                    int cube_value,
                                    int away1, int away2, bool is_crawford,
                                    bool jacoby, bool beaver,
                                    const BearoffDB* bearoff_db, int max_cube_value) {
        Board board = list_to_board(board_vec);
        MoveFilter filter{filter_max_moves, filter_threshold};

        auto eval_strat = with_bearoff_db(std::move(strategy), bearoff_db);

        std::array<float, NUM_OUTPUTS> probs;
        {
            py::gil_scoped_release release;
            CubeInfo ci{cube_value, owner,
                        {(away1 > 0 ? away1 : 0), (away2 > 0 ? away2 : 0),
                         is_crawford},
                        -1.0f, jacoby, beaver, max_cube_value};
            probs = cubeful_probs_nply(board, ci, *eval_strat, n_plies, filter, n_threads);
        }
        return probs;
    }, "Post-roll cubeless probs from the N-ply CUBE-AWARE tree (unified, any Strategy).",
       py::arg("board"), py::arg("owner"),
       py::arg("strategy"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("cube_value") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true, py::arg("beaver") = true,
       py::arg("bearoff_db") = nullptr, py::arg("max_cube_value") = 0);

    // --- Unified cubeful_probs_and_equity_nply ---
    // Returns BOTH cube-aware probs and cubeful equity from a single tree
    // traversal — saves a redundant cubeful_recursive_multi call when callers
    // (e.g. per-candidate checker play analytics) want both values.
    m.def("cubeful_probs_and_equity_nply",
          [](const std::vector<int>& board_vec,
             CubeOwner owner,
             std::shared_ptr<Strategy> strategy,
             int n_plies,
             int filter_max_moves,
             float filter_threshold,
             int n_threads,
             int cube_value,
             int away1, int away2, bool is_crawford,
             bool jacoby, bool beaver,
             const BearoffDB* bearoff_db,
             const std::vector<int>& root_board, int max_cube_value) {
        Board board = list_to_board(board_vec);
        MoveFilter filter{filter_max_moves, filter_threshold};
        Board root{};
        const Board* root_ptr = nullptr;
        if (!root_board.empty()) {
            root = list_to_board(root_board);
            root_ptr = &root;
        }

        auto eval_strat = with_bearoff_db(std::move(strategy), bearoff_db);

        CubefulProbsAndEquity result;
        {
            py::gil_scoped_release release;
            CubeInfo ci{cube_value, owner,
                        {(away1 > 0 ? away1 : 0), (away2 > 0 ? away2 : 0),
                         is_crawford},
                        -1.0f, jacoby, beaver, max_cube_value};
            result = cubeful_probs_and_equity_nply(
                board, ci, *eval_strat, n_plies, filter, n_threads, nullptr, root_ptr);
        }
        py::dict d;
        d["probs"] = result.probs;
        d["equity"] = result.equity;
        return d;
    }, "Post-roll probs AND cubeful equity from the N-ply CUBE-AWARE tree (single traversal).",
       py::arg("board"), py::arg("owner"),
       py::arg("strategy"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("cube_value") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("jacoby") = true, py::arg("beaver") = true,
       py::arg("bearoff_db") = nullptr,
       py::arg("root_board") = std::vector<int>{}, py::arg("max_cube_value") = 0);

    m.def("cubeful_checker_moves_nply",
          [](const std::vector<int>& board_vec, int die1, int die2,
             CubeOwner opponent_owner, std::shared_ptr<Strategy> strategy,
             int n_plies, int n_threads, int cube_value, int opponent_away,
             int player_away, bool is_crawford, bool jacoby, bool beaver,
             const BearoffDB* bearoff_db, int max_cube_value) {
        const Board board = list_to_board(board_vec);
        auto eval = with_bearoff_db(std::move(strategy), bearoff_db);
        const CubeInfo ci{cube_value, opponent_owner,
                          {std::max(opponent_away, 0), std::max(player_away, 0), is_crawford},
                          -1.0f, jacoby, beaver, max_cube_value};
        using Move = std::tuple<Board, std::array<float, 5>, float>;
        std::vector<Move> moves;
        {
            py::gil_scoped_release release;
            std::vector<Board> endpoints;
            possible_boards(board, die1, die2, endpoints);
            moves.resize(endpoints.size());
            const auto results = cubeful_checker_endpoints_nply(
                board, endpoints, ci, *eval, n_plies, n_threads);
            for (size_t i = 0; i < endpoints.size(); ++i) {
                moves[i] = {endpoints[i], results[i].probs, results[i].equity};
            }
        }
        return moves;
    }, "Evaluate all checker endpoints in legal move order, from the opponent's perspective.",
       py::arg("board"), py::arg("die1"), py::arg("die2"), py::arg("opponent_owner"),
       py::arg("strategy").none(false), py::arg("n_plies"), py::arg("n_threads"), py::arg("cube_value"),
       py::arg("opponent_away"), py::arg("player_away"), py::arg("is_crawford"),
       py::arg("jacoby"), py::arg("beaver"), py::arg("bearoff_db"), py::arg("max_cube_value"));

    // --- Unified 1-ply cube decision ---
    m.def("evaluate_cube_decision_unified", [](const std::vector<int>& checkers,
                                                int cube_value, CubeOwner owner,
                                                const std::string& strategy_type,
                                                const std::vector<std::string>& weight_paths,
                                                const std::vector<int>& hidden_sizes,
                                                int away1, int away2, bool is_crawford,
                                                float cube_x_override, bool jacoby,
                                                bool beaver, int max_cube_value,
                                                const BearoffDB* bearoff_db,
                                                std::shared_ptr<Strategy> loaded_strategy) {
        Board board = list_to_board(checkers);
        if (!loaded_strategy)
            loaded_strategy = make_strategy_from_type(strategy_type, weight_paths, hidden_sizes);
        auto strat = with_bearoff_db(std::move(loaded_strategy), bearoff_db);
        Board flipped = flip(board);
        bool race = is_race(board);
        auto post_move_probs = strat->evaluate_probs(flipped, race);
        auto pre_roll_probs = invert_probs(post_move_probs);
        float x;
        if (cube_x_override >= 0.0f) {
            x = cube_x_override;
        } else {
            auto [pp, op] = pip_counts(board);
            x = cube_efficiency(pre_roll_probs, race, pp, op);
        }
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};
        auto cd = cube_decision_1ply(pre_roll_probs, ci, x);
        float cl_eq = cubeless_equity(pre_roll_probs);
        py::dict result;
        result["probs"] = pre_roll_probs;
        result["cubeless_equity"] = cl_eq;
        result["cube_x"] = x;
        result["equity_nd"] = cd.equity_nd;
        result["equity_dt"] = cd.equity_dt;
        result["equity_dp"] = cd.equity_dp;
        result["should_double"] = cd.should_double;
        result["should_take"] = cd.should_take;
        result["optimal_equity"] = cd.optimal_equity;
        result["is_beaver"] = cd.is_beaver;
        result["is_race"] = race;
        return result;
    }, "Unified 1-ply cube decision for any strategy type.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("strategy_type"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f, py::arg("jacoby") = true,
       py::arg("beaver") = true, py::arg("max_cube_value") = 0,
       py::arg("bearoff_db") = nullptr, py::arg("loaded_strategy") = nullptr);

    // --- Unified N-ply cube decision ---
    m.def("cube_decision_nply_unified", [](const std::vector<int>& checkers,
                                            int cube_value, CubeOwner owner,
                                            int n_plies,
                                            const std::string& strategy_type,
                                            const std::vector<std::string>& weight_paths,
                                            const std::vector<int>& hidden_sizes,
                                            int filter_max_moves,
                                            float filter_threshold,
                                            int n_threads,
                                            int away1, int away2, bool is_crawford,
                                            float cube_x_override, bool jacoby,
                                            bool beaver, int max_cube_value,
                                            const BearoffDB* bearoff_db,
                                            bool incl_2ply_details,
                                            std::shared_ptr<Strategy> loaded_strategy) {
        if (incl_2ply_details && n_plies < 2) {
            throw std::invalid_argument(
                "incl_2ply_details requires n_plies >= 2");
        }
        Board board = list_to_board(checkers);
        // The analyzer already owns a strategy wrapped with its bearoff DB.
        // Standalone binding callers can still supply the model description.
        auto base_strat = std::move(loaded_strategy);
        if (!base_strat)
            base_strat = make_strategy_from_type(strategy_type, weight_paths, hidden_sizes);
        base_strat = with_bearoff_db(std::move(base_strat), bearoff_db);
        // A caller may supply the ready-to-use wrapper without a separate DB.
        // The cubeless evaluator also needs that DB for its root shortcut.
        const Strategy* layer = base_strat.get();
        while (const auto* wrapped = dynamic_cast<const BearoffStrategy*>(layer)) {
            if (wrapped->db().is_loaded()) {
                bearoff_db = &wrapped->db();
                break;
            }
            layer = &wrapped->base();
        }
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, cube_x_override, jacoby, beaver, max_cube_value};
        MoveFilter filter{filter_max_moves, filter_threshold};
        CubeDecision cd;
        TwoPlyDetails details;
        std::array<float, NUM_OUTPUTS> pre_roll_probs;
        float cl_eq;
        // PubEval prefilter for move selection in the cubeful recursion:
        // narrows candidate moves before full 1-ply scoring at each node.
        static PubEval pubeval_filter;
        {
            py::gil_scoped_release release;
            MultiPlyStrategy multipy(base_strat, n_plies, filter,
                                     /*full_depth_opponent=*/false,
                                     /*parallel_evaluate=*/n_threads > 1,
                                     /*parallel_threads=*/n_threads);
            if (bearoff_db && bearoff_db->is_loaded()) {
                multipy.set_bearoff_db(bearoff_db);
            }
            if (incl_2ply_details) {
                cd = cube_decision_nply_with_details(board, ci, *base_strat, n_plies,
                    filter, n_threads, details, &pubeval_filter);
                const Board flipped = flip(board);
                pre_roll_probs = invert_probs(multipy.evaluate_probs(flipped, flipped));
            } else {
                cd = multipy.cube_decision_with_cubeless_probs(
                    board, ci, &pubeval_filter, pre_roll_probs);
            }
            multipy.clear_cache();
            cl_eq = cubeless_equity(pre_roll_probs);
        }
        py::dict result;
        result["probs"] = pre_roll_probs;
        result["cubeless_equity"] = cl_eq;
        result["equity_nd"] = cd.equity_nd;
        result["equity_dt"] = cd.equity_dt;
        result["equity_dp"] = cd.equity_dp;
        result["should_double"] = cd.should_double;
        result["should_take"] = cd.should_take;
        result["optimal_equity"] = cd.optimal_equity;
        result["is_beaver"] = cd.is_beaver;
        result["n_plies"] = n_plies;
        if (incl_2ply_details) {
            result["details"] = two_ply_details_to_dict(details);
        }
        return result;
    }, "Unified N-ply cube decision for any strategy type.",
       py::arg("checkers"),
       py::arg("cube_value") = 1,
       py::arg("owner") = CubeOwner::CENTERED,
       py::arg("n_plies") = 2,
       py::arg("strategy_type"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 1,
       py::arg("away1") = 0, py::arg("away2") = 0, py::arg("is_crawford") = false,
       py::arg("cube_x_override") = -1.0f, py::arg("jacoby") = true,
       py::arg("beaver") = true, py::arg("max_cube_value") = 0,
       py::arg("bearoff_db") = nullptr,
       py::arg("incl_2ply_details") = false,
       py::arg("loaded_strategy") = nullptr);
    m.attr("supports_loaded_cube_strategy") = true;
}
