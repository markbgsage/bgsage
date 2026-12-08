// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
// Context for the score features of branch_net. Only probabilities and
// cube ownership change across candidates at a given score and stake.
namespace match_features {

using Weights = std::array<float, 3>;
struct Awards {
    Weights win, lose;
};

struct Score {
    int a = 0, b = 0, stake = 0;
    bool crawford = false;
    Awards current;
    struct Level {
        Awards outcomes[2];  // each potential doubler's post-take outcomes
        float cash[2];
    };
    // For scores within the 25-away MET there are at most 4 recube levels.
    std::array<Level, 5> levels;
    int depth;
    std::array<float,4> normalized_win, normalized_loss;
    bool prepared = false;

    // Near a decided match, one unit of normalized equity can span only a
    // tiny MWC interval. Use the original arithmetic if it would amplify
    // MWC rounding by more than 20x.
    bool use_prepared_values() const {
        return prepared && current.win[0] - current.lose[0] >= 0.1f;
    }

    float equity(float mwc) const {
        const float span = current.win[0] - current.lose[0];
        return span < 1e-10f ? 0.f : (2.f*mwc - (current.win[0] + current.lose[0])) / span;
    }

    void load(const CubeInfo& cube, int cap) {
        const auto& m = cube.match;
        a = m.away1; b = m.away2; stake = cube.cube_value; crawford = m.is_crawford;
        const auto outcomes = [&](int x, int y, int value) {
            Awards result;
            for (int i = 0; i < 3; ++i) {
                result.win[i] = get_met_after(x, y, value * (i+1), true, crawford);
                result.lose[i] = get_met_after(x, y, value * (i+1), false, crawford);
            }
            return result;
        };
        // Use the cached ladder within the score range covered by the MET.
        // Other scores and very large stakes use the existing feature path.
        prepared = std::max(a,b) <= MAX_MATCH_LENGTH && stake <= 128;
        if (!prepared) {
            for (int i = 0; i < 4; ++i) {
                normalized_win[i] = award_equity(i+1, cube);
                normalized_loss[i] = award_equity(-(i+1), cube);
            }
            return;
        }
        current = outcomes(a, b, stake);
        for (int i = 0; i < 3; ++i) {
            normalized_win[i] = equity(current.win[i]);
            normalized_loss[i] = equity(current.lose[i]);
        }
        normalized_win[3] = equity(get_met_after(a, b, 4*stake, true, crawford));
        normalized_loss[3] = equity(get_met_after(a, b, 4*stake, false, crawford));
        depth = 0;
        for (int s = stake; ; s *= 2, ++depth) {
            auto& level = levels[depth];
            const bool end = a <= 2*s || b <= 2*s || (cap && s >= cap/2);
            const int away[] = {a, b};
            for (int k = 0; k < 2; ++k) {
                const int x = away[k], y = away[1-k];
                const bool auto_turn = x <= 2*s && y > 2*s && (!cap || s <= cap/4);
                level.outcomes[k] = outcomes(x, y, auto_turn ? 4*s : 2*s);
                level.cash[k] = get_met_after(x, y, s, true, crawford);
            }
            if (end) break;
        }
    }

    float cubeless_mwc(const Probabilities& p) const {
        return (p[0]-p[1])*current.win[0] + (p[1]-p[2])*current.win[1] + p[2]*current.win[2]
             + ((1.f-p[0])-p[3])*current.lose[0] + (p[3]-p[4])*current.lose[1] + p[4]*current.lose[2];
    }

    static float weighted(const Weights& payouts, const Weights& ratios) {
        return ratios[0]*payouts[0] + ratios[1]*payouts[1] + ratios[2]*payouts[2];
    }

    float cubeful_mwc(const Probabilities& p, const CubeInfo& ci, float life) const {
        const float dead = cubeless_mwc(p);
        if (is_dead_cube(ci)) return dead;
        const float win = p[0], lose = 1.f-win;
        const float g0 = win > 1e-7f ? (p[1]-p[2])/win : 0.f;
        const float b0 = win > 1e-7f ? p[2]/win : 0.f;
        const float g1 = win < 1.f-1e-7f ? (p[3]-p[4])/lose : 0.f;
        const float b1 = win < 1.f-1e-7f ? p[4]/lose : 0.f;
        const Weights ratios[2] = {{1.f-g0-b0, g0, b0}, {1.f-g1-b1, g1, b1}};
        std::array<float, 2> cp{};
        for (int n = depth; n >= 0; --n) {
            const auto& level = levels[n];
            const auto above = cp;
            for (int k = 0; k < 2; ++k) {
                const auto& out = level.outcomes[k];
                const float dtw = weighted(out.win, ratios[k]);
                const float dtl = n == depth ? weighted(out.lose, ratios[1-k]) : out.lose[0];
                const float denom = dtl - dtw;
                cp[k] = std::abs(denom) < 1e-10f ? .5f : std::clamp(n == depth
                    ? (dtl - level.cash[k])/denom
                    : 1.f - above[1-k]*(level.cash[k]-dtw)/denom, 0.f, 1.f);
            }
        }
        const float tp = 1.f - cp[1];
        const float cash = cp[0];
        const float w = weighted(current.win, ratios[0]);
        const float l = weighted(current.lose, ratios[1]);
        const float ws = current.win[0], ls = current.lose[0];
        float live;
        if (ci.owner == CubeOwner::PLAYER) {
            live = win <= cash ? (cash > 1e-10f ? l + (ws-l)*win/cash : l)
                               : (1.f-cash > 1e-10f ? ws+(w-ws)*(win-cash)/(1.f-cash) : w);
        } else if (win <= tp) {
            live = tp > 1e-10f ? l+(ls-l)*win/tp : l;
        } else if (ci.owner == CubeOwner::OPPONENT) {
            live = 1.f-tp > 1e-10f ? ls+(w-ls)*(win-tp)/(1.f-tp) : w;
        } else if (win < cash) {
            live = cash-tp > 1e-10f ? ls+(ws-ls)*(win-tp)/(cash-tp) : ls;
        } else {
            live = 1.f-cash > 1e-10f ? ws+(w-ws)*(win-cash)/(1.f-cash) : ws;
        }
        return dead*(1.f-life) + live*life;
    }
};

const Score& get(const CubeInfo& ci, int cap=0) {
    struct Entry { int cap = -1; Score score; };
    static thread_local std::array<Entry, 64> cache{};
    const auto& m = ci.match;
    const unsigned hash = unsigned(m.away1)*17u + unsigned(m.away2)*7u + unsigned(ci.cube_value) + unsigned(cap)*9u;
    auto& e = cache[hash%cache.size()];
    auto& s = e.score;
    if (s.a != m.away1 || s.b != m.away2 || s.stake != ci.cube_value ||
        s.crawford != m.is_crawford || e.cap != cap) {
        s.load(ci, cap);
        e.cap = cap;
    }
    return s;
}

// Model features compare no double now with the next player's best offer.
// A pass and a take are normalized in the next player's *current* stake.
void next_decision(const Probabilities& p, const CubeInfo& cube, float life, float& best, float& dt) {
    const auto& score = get(cube);
    const CubeInfo taken = accepted_cube(cube);
    const bool precise = score.use_prepared_values();
    const float nd_mwc = precise ? score.cubeful_mwc(p, cube, life) : 0.f;
    const float win = precise ? score.current.win[0] : 0.f;
    const float lose = precise ? score.current.lose[0] : 0.f;
    const auto& next = get(taken);
    if (!precise || !next.use_prepared_values()) {
        const auto d = cube_decision_1ply(p, cube, life);
        best = d.optimal_equity;
        dt = d.equity_dt;
        return;
    }
    const float dt_mwc = next.cubeful_mwc(p, taken, life);
    const auto normalize = [win,lose](float mwc) { return (2.f*mwc - (win + lose)) / (win-lose); };
    dt = normalize(dt_mwc);
    const bool legal = can_double(cube);
    const bool auto_double = legal && !cube.match.is_crawford && cube.match.away1 > 1 && cube.match.away2 == 1;
    best = (legal && (auto_double || std::min(dt_mwc, win) > nd_mwc))
        ? std::min(dt, normalize(win)) : normalize(nd_mwc);
}
} // namespace match_features
