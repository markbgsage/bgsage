// SPDX-License-Identifier: MPL-2.0
// Janowski branch continuations before and after a full one-roll backup.
// Link the engine's bgbot_lib and CPU stub. Input/output are tabular files.
#include "bgbot/bearoff.h"
#include "bgbot/board.h"
#include "bgbot/cube.h"
#include "bgbot/cube_vig_ridge.h"
#include "bgbot/moves.h"
#include "bgbot/neural_net.h"
#include <array>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace bgbot;
namespace {
using Probs = std::array<float, NUM_OUTPUTS>;
constexpr int branch_count = 10;  // ND and ordinary take for each rule
struct Position { Board board; int stake; int owner; };
struct Result {
    Probs probs{};
    std::array<float, branch_count> now{};
    std::array<double, branch_count> later{};
};

std::array<CubeInfo, branch_count> cubes_for(const Position& row) {
    constexpr int away[][2] = {{0,0},{0,0},{2,4},{5,3},{3,7}};
    std::array<CubeInfo, branch_count> cubes;
    for (int r = 0; r < 5; ++r) {
        CubeInfo cube;
        cube.cube_value = row.stake;
        cube.owner = static_cast<CubeOwner>(row.owner);
        cube.jacoby = cube.beaver = r == 0;
        cube.match = {away[r][0], away[r][1], false};
        cubes[2*r] = cube;
        cube.cube_value *= 2;
        cube.owner = CubeOwner::OPPONENT;
        cubes[2*r+1] = cube;
    }
    return cubes;
}

Result evaluate(const Position& row, const Strategy& strategy) {
    const auto cubes = cubes_for(row);
    Result out;
    out.probs = invert_probs(strategy.evaluate_probs(flip(row.board), is_race(row.board)));
    clamp_probs_to_board(out.probs, row.board);
    const auto [pp, op] = pip_counts(row.board);
    const float root_life = ridge_detail::reference_cube_life(is_race(row.board), pp, op);
    for (int b = 0; b < branch_count; ++b)
        out.now[b] = cube_decision_1ply(out.probs, cubes[b], root_life).equity_nd;

    std::vector<Board> moves;
    for (int d1 = 1; d1 <= 6; ++d1) {
        for (int d2 = 1; d2 <= d1; ++d2) {
            possible_boards(row.board, d1, d2, moves);
            if (moves.empty()) moves.push_back(row.board);
            std::vector<Probs> parent(moves.size()), canonical(moves.size());
            std::vector<bool> cached(moves.size(), false);
            std::vector<float> life(moves.size()), values(moves.size());
            std::vector<GameResult> outcomes(moves.size());
            for (size_t m = 0; m < moves.size(); ++m) {
                const auto& child = moves[m];
                outcomes[m] = check_game_over(child);
                parent[m] = strategy.evaluate_probs(child, row.board);
                const auto [a, b] = pip_counts(child);
                life[m] = ridge_detail::reference_cube_life(is_race(child), b, a);
            }
            for (int b = 0; b < branch_count; ++b) {
                for (size_t m = 0; m < moves.size(); ++m)
                    values[m] = post_move_cubeful_equity_1ply(parent[m], cubes[b], life[m], outcomes[m]);
                const int best = pick_best_with_tiebreak(values.data(), parent.data(), static_cast<int>(moves.size()));
                if (!cached[best]) {
                    canonical[best] = strategy.evaluate_probs(moves[best], is_race(moves[best]));
                    cached[best] = true;
                }
                // This public-post-move convention negates the next roller's
                // optimal cube decision and settles a finished game directly.
                const float price = post_move_cubeful_equity_1ply(canonical[best], cubes[b], life[best], outcomes[best]);
                out.later[b] += (d1 == d2 ? 1 : 2) * static_cast<double>(price) / 36.;
            }
        }
    }
    return out;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: lookahead INPUT OUTPUT THREADS\n"; return 1; }
    std::ifstream input(argv[1]);
    std::string db_path;
    std::getline(input, db_path);
    int networks = 0;
    input >> networks;
    std::vector<int> hidden(networks);
    std::vector<std::string> weights(networks);
    for (int i = 0; i < networks; ++i) {
        input >> hidden[i] >> std::ws;
        std::getline(input, weights[i]);
    }
    auto model = std::make_shared<BackgameAwarePairStrategy>(weights, hidden, true);
    auto db = std::make_unique<BearoffDB>();
    if (!db->load(db_path)) throw std::runtime_error("Failed to load bearoff DB");
    BearoffStrategy strategy(model, db.get());
    std::vector<Position> positions;
    Position p;
    while (input >> p.stake >> p.owner) {
        for (auto& v : p.board)
            if (!(input >> v)) throw std::runtime_error("Invalid board");
        positions.push_back(p);
    }
    std::vector<Result> results(positions.size());
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < std::stoi(argv[3]); ++i)
        workers.emplace_back([&] {
            for (auto n = next.fetch_add(1); n < positions.size(); n = next.fetch_add(1))
                results[n] = evaluate(positions[n], strategy);
        });
    for (auto& worker : workers) worker.join();
    std::ofstream output(argv[2]);
    output << std::setprecision(17);
    for (const auto& result : results) {
        for (auto value : result.probs) output << value << ' ';
        for (auto value : result.now) output << value << ' ';
        for (auto value : result.later) output << value << ' ';
        output << '\n';
    }
    return output ? 0 : 1;
}
