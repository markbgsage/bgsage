// Time the production cube evaluator after checker probabilities are in hand.
// Run once per build/model/repetition in a fresh process. Every timed board
// is distinct from warmup boards and belongs to exactly one rule scenario.
#include "bgbot/cube.h"
#include "bgbot/encoding.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

using namespace bgbot;

namespace {
class FrozenChecker final : public Strategy {
public:
    explicit FrozenChecker(CubeVigModel selected) : selected_(selected) {}
    CubeVigModel cube_vig_model() const override { return selected_; }
    double evaluate(const Board&, bool) const override {
        throw std::logic_error("Unexpected checker evaluation");
    }
private:
    CubeVigModel selected_;
};
struct Input {
    Board board;
    CubeInfo cube;
    std::array<float, NUM_OUTPUTS> probabilities;
    float life;
};

// Supplemental diagnostic on Windows. Process scheduling interrupts can
// consume wall time during short measurements on an active workstation.
unsigned long long thread_cycles() {
#ifdef _WIN32
    ULONG64 count;
    if (!QueryThreadCycleTime(GetCurrentThread(), &count))
        throw std::runtime_error("QueryThreadCycleTime failed");
    return count;
#else
    return 0;
#endif
}

double evaluate(const Input* positions, std::size_t count, const Strategy& engine) {
    double checksum = 0.;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& row = positions[i];
        auto p = row.probabilities;
        const auto d = evaluate_cube_vig_1ply(row.board, p, row.cube, engine, row.life);
        checksum += d.optimal_equity;
    }
    return checksum;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    const int block_size = std::stoi(argv[3]);
    if (block_size <= 0) return 1;
    const std::string model(argv[2]);
    if (model != "branch_net" && model != "janowski") return 1;
    const FrozenChecker engine(model == "branch_net" ? CubeVigModel::BranchNet : CubeVigModel::Janowski);
    std::array<std::vector<Input>, 5> positions;
    std::vector<Input> warmup;
    constexpr int scores[][2] = {{0,0}, {0,0}, {2,4}, {5,3}, {3,7}};
    std::ifstream stream(argv[1]);
    Input row{};
    int warm, scenario, owner;
    while (stream >> warm >> scenario >> row.cube.cube_value >> owner) {
        if (scenario < 0 || scenario >= 5 || owner < 0 || owner >= 3) return 2;
        row.cube.owner = static_cast<CubeOwner>(owner);
        row.cube.match = {scores[scenario][0], scores[scenario][1], false};
        row.cube.jacoby = row.cube.beaver = scenario == 0;
        for (int& count : row.board) stream >> count;
        for (float& prob : row.probabilities) stream >> prob;
        if (!stream) return 2;
        const auto [roller, opponent] = pip_counts(row.board);
        row.life = cube_efficiency(row.probabilities, is_race(row.board), roller, opponent);
        (warm ? warmup : positions[scenario]).push_back(row);
    }
    if (warmup.size() != 200 || positions[0].empty()) return 2;
    // Allow the core to reach steady frequency before a short cold sweep.
    // Warm boards are disjoint from every measured board.
    const auto warmed = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    do {
        if (!std::isfinite(evaluate(warmup.data(), warmup.size(), engine))) return 3;
    } while (std::chrono::steady_clock::now() < warmed);
    std::cout << "READY" << std::endl;
    std::string go;
    for (int s=0; s < 5; ++s) {
        const auto& rows = positions[s];
        for (std::size_t i = 0; i < rows.size(); i += block_size) {
            if (!std::getline(std::cin, go)) return 4;
            const auto count = std::min(rows.size() - i, static_cast<std::size_t>(block_size));
            const auto start_cycles = thread_cycles();
            const auto start = std::chrono::steady_clock::now();
            const double checksum = evaluate(rows.data() + i, count, engine);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            const auto cycles = thread_cycles() - start_cycles;
            if (!std::isfinite(checksum)) return 3;
            std::cout << s << " " << count << " " << ns << " " << cycles << std::endl;
        }
    }
    std::string finish;
    if (!std::getline(std::cin, finish)) return 4;
    return 0;
}
