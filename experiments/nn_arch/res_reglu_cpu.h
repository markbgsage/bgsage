// SPDX-License-Identifier: MPL-2.0
// Native C++ AVX2 CPU Inference Engine supporting BOTH:
//   1. Uniform-Width Residual-ReGLU Networks (.rrnn, magic "RRGL")
//   2. Asymmetric Wide-Stem Gated Funnel Residual Networks (.fgnn, magic "FNGL"):
//      Incremental Wide ReGLU Stem (228 -> 2*S -> S) + Direct Linear Skip (S -> 6)
//      + L1-Resident Register-Tiled Bottleneck ResReGLU Blocks (S -> B -> [B->2B->B]*K -> 6),
//      in both Unified (1-head) and Shared-Stem 6-Expert Specialist modes!
// Implements bgbot::Strategy so it plugs directly into 1-ply, N-ply, cube_eval, and benchmarks.
#pragma once

#include "bgbot/strategy.h"
#include "bgbot/board.h"
#include "bgbot/encoding.h"
#include "bgbot/neural_net.h"
#include "fast228.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define RR_USE_AVX2 1
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn_exp {

constexpr uint32_t RR_MAGIC = 0x5252474Cu;  // "RRGL" (Uniform ResReGLU)
constexpr uint32_t FN_MAGIC = 0x464E474Cu;  // "FNGL" (Asymmetric Wide-Stem Funnel ResReGLU)
constexpr uint32_t HN_MAGIC = 0x484E464Cu;  // "HNFL" (HybridNNUE 808-Table + Globals Funnel ResReGLU)

// Reference 6-regime router (kept for 100% parity verification)
inline int classify_contact_regime6_ref(const bgbot::Board& b) {
    if (bgbot::snake_category(b) || bgbot::containment_category(b)) return 5;
    if (bgbot::massive_category(b) || bgbot::backgame_category(b) != bgbot::BackgameCategory::NONE) return 4;
    if (bgbot::backgame_phase(b) == bgbot::BackgamePhase::EARLY_CONTAINMENT) return 5;
    switch (bgbot::classify_game_plan(b)) {
        case bgbot::GamePlan::RACING:    return 0;
        case bgbot::GamePlan::ATTACKING: return 1;
        case bgbot::GamePlan::PRIMING:   return 2;
        case bgbot::GamePlan::ANCHORING: return 3;
        default:                         return 0;
    }
}

// Fast single-pass bitmask-gated 6-regime router for contact positions (!is_race(b)),
// bit-identical to classify_contact_regime6_ref (~15 ns vs ~180 ns):
//   0: Racing (contact)
//   1: Attacking
//   2: Priming
//   3: Anchoring (ordinary)
//   4: Backgame / Massive backgame
//   5: Containment / Snake / Early-containment
inline int classify_contact_regime6(const bgbot::Board& b) {
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && bgbot::snake_category(b))
        return 5;
    if (((15 - o_on) >= bgbot::CONTAINMENT_E_OFF_MIN || (15 - p_on) >= bgbot::CONTAINMENT_E_OFF_MIN) &&
        bgbot::containment_category(b))
        return 5;

    const int p_opp_anc = popcnt32(p_made >> 18);
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && p_pips > o_pips) || (o_opp_anc >= 2 && o_pips > p_pips)) {
        if (bgbot::massive_category(b) || bgbot::backgame_category(b) != bgbot::BackgameCategory::NONE)
            return 4;
        if (bgbot::backgame_phase(b) == bgbot::BackgamePhase::EARLY_CONTAINMENT)
            return 5;
    }

    switch (bgbot::classify_contact_game_plan(b, p_pips, o_pips)) {
        case bgbot::GamePlan::RACING:    return 0;
        case bgbot::GamePlan::ATTACKING: return 1;
        case bgbot::GamePlan::PRIMING:   return 2;
        case bgbot::GamePlan::ANCHORING: return 3;
        default:                         return 0;
    }
}

inline int classify_contact_regime20_ref(const bgbot::Board& b) {
    if (bgbot::snake_category(b)) return 18;
    if (bgbot::containment_category(b)) return 17;
    if (bgbot::massive_category(b)) return 19;
    const auto cat = bgbot::backgame_category(b);
    if (cat != bgbot::BackgameCategory::NONE) return 13 + static_cast<int>(cat);
    if (bgbot::backgame_phase(b) == bgbot::BackgamePhase::EARLY_CONTAINMENT) return 16;
    const auto [pp, op] = bgbot::pip_counts(b);
    const auto pgp = bgbot::classify_contact_game_plan(b, pp, op);
    const auto ogp = bgbot::classify_contact_game_plan(bgbot::flip(b), op, pp);
    const int p16 = std::clamp(bgbot::game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

// Fast single-pass bitmask-gated 20-regime canonical S11R3 contact router (!is_race(b))
inline int classify_contact_regime20(const bgbot::Board& b) {
    int p_on = b[25], o_on = b[0];
    int p_pips = p_on * 25, o_pips = o_on * 25;
    uint32_t p_made = 0, o_made = 0;
    for (int i = 0; i < 24; ++i) {
        const int v = b[i + 1];
        if (v > 0) {
            p_on += v;
            p_pips += v * (i + 1);
            if (v >= 2) p_made |= (1u << i);
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            o_pips += av * (24 - i);
            if (av >= 2) o_made |= (1u << i);
        }
    }
    const uint32_t pm12 = p_made >> 12;
    const uint32_t om12 = o_made & 0xFFFu;
    const uint32_t pm2 = pm12 & (pm12 >> 1);
    const uint32_t om2 = om12 & (om12 >> 1);
    if (((pm2 & (pm2 >> 2)) != 0 || (om2 & (om2 >> 2)) != 0) && bgbot::snake_category(b))
        return 18;
    if (((15 - o_on) >= bgbot::CONTAINMENT_E_OFF_MIN || (15 - p_on) >= bgbot::CONTAINMENT_E_OFF_MIN) &&
        bgbot::containment_category(b))
        return 17;

    const int p_opp_anc = popcnt32(p_made >> 18);
    const int o_opp_anc = popcnt32(o_made & 0x3Fu);
    if ((p_opp_anc >= 2 && p_pips > o_pips) || (o_opp_anc >= 2 && o_pips > p_pips)) {
        if (bgbot::massive_category(b)) return 19;
        const auto cat = bgbot::backgame_category(b);
        if (cat != bgbot::BackgameCategory::NONE) return 13 + static_cast<int>(cat);
        if (bgbot::backgame_phase(b) == bgbot::BackgamePhase::EARLY_CONTAINMENT) return 16;
    }

    const auto pgp = bgbot::classify_contact_game_plan(b, p_pips, o_pips);
    const auto ogp = bgbot::classify_contact_game_plan(bgbot::flip(b), o_pips, p_pips);
    const int p16 = std::clamp(bgbot::game_plan_pair_index(pgp, ogp), 0, 15);
    static constexpr int k_pair_to_head13[16] = {
        0, 1, 2, 3,
        4, 5, 6, 7,
        8, 9, 10, 10,
        11, 12, 10, 10
    };
    return k_pair_to_head13[p16];
}

struct ResBlockWeights {
    std::vector<float> w_gate_T;   // [dim, 2*dim] column-major
    std::vector<float> b_gate;     // [2*dim]
    std::vector<float> w_proj_T;   // [dim, dim] column-major
    std::vector<float> b_proj;     // [dim]

    // INT8 row-major weights [rows, dim] in [-64..+64] for AVX2 _mm256_maddubs_epi16
    std::vector<int8_t> w_gate_i8;
    std::vector<float>  s_gate;
    std::vector<int32_t> z_gate;
    std::vector<int8_t> w_proj_i8;
    std::vector<float>  s_proj;
    std::vector<int32_t> z_proj;

    static void quantize_matrix_rowmajor(
        const float* w_T, int in_dim, int out_rows,
        std::vector<int8_t>& w_i8, std::vector<float>& scales, std::vector<int32_t>& zeros)
    {
        w_i8.resize(out_rows * in_dim);
        scales.resize(out_rows);
        zeros.resize(out_rows);
        for (int r = 0; r < out_rows; ++r) {
            float wmax = 1e-6f;
            for (int c = 0; c < in_dim; ++c) {
                wmax = std::max(wmax, std::fabs(w_T[c * out_rows + r]));
            }
            const float inv_s = 64.0f / wmax;
            scales[r] = wmax / 64.0f;
            int32_t row_sum = 0;
            for (int c = 0; c < in_dim; ++c) {
                int q = static_cast<int>(std::lround(w_T[c * out_rows + r] * inv_s));
                q = std::clamp(q, -64, 64);
                w_i8[r * in_dim + c] = static_cast<int8_t>(q);
                row_sum += q;
            }
            zeros[r] = 128 * row_sum;
        }
    }

    void build_int8(int dim) {
        quantize_matrix_rowmajor(w_gate_T.data(), dim, 2 * dim, w_gate_i8, s_gate, z_gate);
        quantize_matrix_rowmajor(w_proj_T.data(), dim, dim, w_proj_i8, s_proj, z_proj);
    }
};

struct HeadWeights {
    // Optional funnel down-projection (S -> B) + direct skip (S -> 6)
    std::vector<float> w_skip;     // [6, S] row-major (funnel mode)
    std::vector<float> w_skip_T8;  // [S, 8] padded column-major for single-YMM fused accumulation
    std::vector<float> w_down_T;   // [S, B] column-major (funnel mode)
    std::vector<float> b_down;     // [B] (funnel mode)
    std::vector<int8_t> w_down_i8; // [B, S] row-major INT8 (funnel mode)
    std::vector<float>  s_down;
    std::vector<int32_t> z_down;

    std::vector<ResBlockWeights> blocks;
    std::vector<float> w_out;      // [6, dim] row-major
    std::vector<float> w_out_T8;   // [dim, 8] padded column-major
    std::vector<float> b_out;      // [6]
    std::array<float, 8> b_out8{}; // [8] padded
};

class ResReGLUNet {
public:
    bool is_funnel_ = false;
    bool is_hybrid_nnue_ = false;
    int n_inputs_ = 228;    // feature dim in RRGL/FNGL; n_globals (0, 6, or 32) in HNFL
    int stem_pairs_ = 96;   // S in funnel/hybrid mode
    int stem_width_ = 96;   // d in RRGL mode; 2*S in FNGL/HNFL mode (<= 512)
    int dim_ = 96;          // block width (d in RRGL, B in FNGL/HNFL)
    int n_blocks_ = 2;
    int n_heads_ = 1;
    bool use_int8_ = false;

    std::vector<float> e_table_; // [808, stem_width_] zero-centered lookup table (HNFL mode)
    std::vector<float> w0_T_;    // [n_inputs_, stem_width_]
    std::vector<float> b0_;      // [stem_width_]
    std::vector<HeadWeights> heads_;

    void load(const std::string& path, bool use_int8 = false) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open net file: " + path);
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);

        if (magic == RR_MAGIC) {
            is_funnel_ = false;
            int32_t ni = 0, d = 0, nb = 0, nh = 0;
            f.read(reinterpret_cast<char*>(&ni), 4);
            f.read(reinterpret_cast<char*>(&d), 4);
            f.read(reinterpret_cast<char*>(&nb), 4);
            f.read(reinterpret_cast<char*>(&nh), 4);
            if (d <= 0 || d > 256 || (d % 8) != 0) throw std::runtime_error("Invalid RRGL dim in " + path);

            n_inputs_ = ni;
            stem_pairs_ = d;
            stem_width_ = d;
            dim_ = d;
            n_blocks_ = nb;
            n_heads_ = nh;
            use_int8_ = use_int8 && ((d % 32) == 0);

            w0_T_.resize(ni * d);
            b0_.resize(d);
            f.read(reinterpret_cast<char*>(w0_T_.data()), w0_T_.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(b0_.data()), b0_.size() * sizeof(float));

            heads_.assign(nh, HeadWeights{});
            for (int h = 0; h < nh; ++h) {
                auto& hw = heads_[h];
                hw.blocks.resize(nb);
                for (int b = 0; b < nb; ++b) {
                    auto& blk = hw.blocks[b];
                    blk.w_gate_T.resize(d * 2 * d);
                    blk.b_gate.resize(2 * d);
                    blk.w_proj_T.resize(d * d);
                    blk.b_proj.resize(d);
                    f.read(reinterpret_cast<char*>(blk.w_gate_T.data()), blk.w_gate_T.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(blk.b_gate.data()), blk.b_gate.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(blk.w_proj_T.data()), blk.w_proj_T.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(blk.b_proj.data()), blk.b_proj.size() * sizeof(float));
                    if (use_int8_) blk.build_int8(d);
                }
                hw.w_out.resize(6 * d);
                hw.b_out.resize(6);
                f.read(reinterpret_cast<char*>(hw.w_out.data()), hw.w_out.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(hw.b_out.data()), hw.b_out.size() * sizeof(float));
                hw.w_out_T8.assign(d * 8, 0.0f);
                for (int k = 0; k < d; ++k)
                    for (int o = 0; o < 6; ++o) hw.w_out_T8[k * 8 + o] = hw.w_out[o * d + k];
                hw.b_out8.fill(0.0f);
                for (int o = 0; o < 6; ++o) hw.b_out8[o] = hw.b_out[o];
            }
        } else if (magic == FN_MAGIC || magic == HN_MAGIC) {
            is_funnel_ = true;
            is_hybrid_nnue_ = (magic == HN_MAGIC);
            int32_t ni = 0, sp = 0, bt = 0, nb = 0, nh = 0;
            f.read(reinterpret_cast<char*>(&ni), 4);
            f.read(reinterpret_cast<char*>(&sp), 4);
            f.read(reinterpret_cast<char*>(&bt), 4);
            f.read(reinterpret_cast<char*>(&nb), 4);
            f.read(reinterpret_cast<char*>(&nh), 4);
            if (sp <= 0 || sp > 256 || (sp % 8) != 0) throw std::runtime_error("Invalid stem_pairs");
            if (bt < 0 || bt > 256 || (bt % 8) != 0) throw std::runtime_error("Invalid bottleneck");

            n_inputs_ = ni;
            stem_pairs_ = sp;
            stem_width_ = 2 * sp;
            dim_ = bt;
            n_blocks_ = nb;
            n_heads_ = nh;
            use_int8_ = use_int8 && ((sp % 32) == 0) && (bt == 0 || (bt % 32) == 0);

            if (is_hybrid_nnue_) {
                e_table_.resize(808 * stem_width_);
                f.read(reinterpret_cast<char*>(e_table_.data()), e_table_.size() * sizeof(float));
            } else {
                e_table_.clear();
            }
            w0_T_.resize(ni * stem_width_);
            b0_.resize(stem_width_);
            if (ni > 0) {
                f.read(reinterpret_cast<char*>(w0_T_.data()), w0_T_.size() * sizeof(float));
            }
            f.read(reinterpret_cast<char*>(b0_.data()), b0_.size() * sizeof(float));

            heads_.assign(nh, HeadWeights{});
            for (int h = 0; h < nh; ++h) {
                auto& hw = heads_[h];
                hw.w_skip.resize(6 * sp);
                hw.b_out.resize(6);
                f.read(reinterpret_cast<char*>(hw.w_skip.data()), hw.w_skip.size() * sizeof(float));
                f.read(reinterpret_cast<char*>(hw.b_out.data()), hw.b_out.size() * sizeof(float));
                hw.w_skip_T8.assign(sp * 8, 0.0f);
                for (int s = 0; s < sp; ++s)
                    for (int o = 0; o < 6; ++o) hw.w_skip_T8[s * 8 + o] = hw.w_skip[o * sp + s];
                hw.b_out8.fill(0.0f);
                for (int o = 0; o < 6; ++o) hw.b_out8[o] = hw.b_out[o];
                if (bt > 0) {
                    hw.w_down_T.resize(sp * bt);
                    hw.b_down.resize(bt);
                    f.read(reinterpret_cast<char*>(hw.w_down_T.data()), hw.w_down_T.size() * sizeof(float));
                    f.read(reinterpret_cast<char*>(hw.b_down.data()), hw.b_down.size() * sizeof(float));
                    if (use_int8_) {
                        ResBlockWeights::quantize_matrix_rowmajor(
                            hw.w_down_T.data(), sp, bt, hw.w_down_i8, hw.s_down, hw.z_down);
                    }
                    hw.blocks.resize(nb);
                    for (int b = 0; b < nb; ++b) {
                        auto& blk = hw.blocks[b];
                        blk.w_gate_T.resize(bt * 2 * bt);
                        blk.b_gate.resize(2 * bt);
                        blk.w_proj_T.resize(bt * bt);
                        blk.b_proj.resize(bt);
                        f.read(reinterpret_cast<char*>(blk.w_gate_T.data()), blk.w_gate_T.size() * sizeof(float));
                        f.read(reinterpret_cast<char*>(blk.b_gate.data()), blk.b_gate.size() * sizeof(float));
                        f.read(reinterpret_cast<char*>(blk.w_proj_T.data()), blk.w_proj_T.size() * sizeof(float));
                        f.read(reinterpret_cast<char*>(blk.b_proj.data()), blk.b_proj.size() * sizeof(float));
                        if (use_int8_) blk.build_int8(bt);
                    }
                    hw.w_out.resize(6 * bt);
                    f.read(reinterpret_cast<char*>(hw.w_out.data()), hw.w_out.size() * sizeof(float));
                    hw.w_out_T8.assign(bt * 8, 0.0f);
                    for (int k = 0; k < bt; ++k)
                        for (int o = 0; o < 6; ++o) hw.w_out_T8[k * 8 + o] = hw.w_out[o * bt + k];
                }
            }
        } else {
            throw std::runtime_error("Unknown magic in " + path);
        }
        if (!f) throw std::runtime_error("Truncated weights file: " + path);
    }

    inline void encode_board(const bgbot::Board& b, float* out) const {
        if (n_inputs_ == FAST228_INPUTS) {
            compute_fast228_inputs(b, out);
        } else if (n_inputs_ == bgbot::TESAURO_INPUTS) {
            auto arr = bgbot::compute_tesauro_inputs(b);
            std::memcpy(out, arr.data(), 196 * sizeof(float));
        } else {
            auto arr = bgbot::compute_extended_contact_inputs(b);
            std::memcpy(out, arr.data(), 244 * sizeof(float));
        }
    }

    // Save pre-activation stem sums (width = stem_width_ <= 512) + inputs for base board
    inline void save_stem_base(const bgbot::Board& base, float* saved_stem, float* saved_inputs) const {
        const int sw = stem_width_;
        std::memcpy(saved_stem, b0_.data(), sw * sizeof(float));

        if (is_hybrid_nnue_) {
            int p_on = base[25], o_on = base[0];
            if (n_inputs_ == RACE6_GLOBALS) {
                compute_race6_globals(base, p_on, o_on, saved_inputs);
            } else if (n_inputs_ == CONTACT32_GLOBALS) {
                compute_contact32_globals(base, p_on, o_on, saved_inputs);
            } else if (n_inputs_ == CONTACT44_GLOBALS) {
                compute_contact44_globals(base, p_on, o_on, saved_inputs);
            } else {
                for (int p = 1; p <= 24; ++p) {
                    if (base[p] > 0) p_on += base[p];
                    else if (base[p] < 0) o_on -= base[p];
                }
            }
            // Add non-empty point rows from zero-centered 808 table (ZERO multiplications!)
            const float* et = e_table_.data();
            for (int i = 0; i < 24; ++i) {
                const int v = base[i + 1];
                if (v != 0) {
                    const int idx = i * 31 + (std::clamp(v, -15, 15) + 15);
                    add_vec_avx2(saved_stem, et + idx * sw, sw);
                }
            }
            const int p_bar = std::clamp(base[25], 0, 15);
            const int o_bar = std::clamp(base[0], 0, 15);
            const int p_off = std::clamp(15 - p_on, 0, 15);
            const int o_off = std::clamp(15 - o_on, 0, 15);
            if (p_bar != 0) add_vec_avx2(saved_stem, et + (744 + p_bar) * sw, sw);
            if (o_bar != 0) add_vec_avx2(saved_stem, et + (760 + o_bar) * sw, sw);
            if (p_off != 0) add_vec_avx2(saved_stem, et + (776 + p_off) * sw, sw);
            if (o_off != 0) add_vec_avx2(saved_stem, et + (792 + o_off) * sw, sw);
            saved_inputs[64] = static_cast<float>(p_off);
            saved_inputs[65] = static_cast<float>(o_off);

            if (n_inputs_ > 0) {
                int nz_idx[64];
                float nz_val[64];
                int n_nz = 0;
                for (int i = 0; i < n_inputs_; ++i) {
                    if (saved_inputs[i] != 0.0f) {
                        nz_idx[n_nz] = i;
                        nz_val[n_nz++] = saved_inputs[i];
                    }
                }
                accumulate_sparse_cols_avx2(w0_T_.data(), sw, nz_idx, nz_val, n_nz, saved_stem);
            }
            return;
        }

        encode_board(base, saved_inputs);
        const int ni = n_inputs_;
        int nz_idx[256];
        float nz_val[256];
        int n_nz = 0;
        for (int i = 0; i < ni; ++i) {
            if (saved_inputs[i] != 0.0f) {
                nz_idx[n_nz] = i;
                nz_val[n_nz++] = saved_inputs[i];
            }
        }
        accumulate_sparse_cols_avx2(w0_T_.data(), sw, nz_idx, nz_val, n_nz, saved_stem);
    }

    inline std::array<float, 5> forward_board(const bgbot::Board& b, int head_idx = 0) const {
        alignas(32) float inp[256];
        alignas(32) float stem[512];
        save_stem_base(b, stem, inp);
        return eval_head_from_stem(stem, b, head_idx);
    }

    inline std::array<float, 5> forward_board_delta(
        const bgbot::Board& b, const bgbot::Board& base,
        const float* saved_stem, const float* saved_inputs,
        int head_idx = 0) const
    {
        const int sw = stem_width_;
        alignas(32) float stem[512];
        std::memcpy(stem, saved_stem, sw * sizeof(float));

        if (is_hybrid_nnue_) {
            int p_on = b[25], o_on = b[0];
            float cur_glob[64];
            if (n_inputs_ == RACE6_GLOBALS) {
                compute_race6_globals(b, p_on, o_on, cur_glob);
            } else if (n_inputs_ == CONTACT32_GLOBALS) {
                compute_contact32_globals(b, p_on, o_on, cur_glob);
            } else if (n_inputs_ == CONTACT44_GLOBALS) {
                compute_contact44_globals(b, p_on, o_on, cur_glob);
            }
            // Only ~2-4 changed points: stem += E[new] - E[old] (ZERO multiplications!)
            const float* et = e_table_.data();
            int dp_on = b[25] - base[25];
            int do_on = b[0] - base[0];
#if defined(RR_USE_AVX2)
            const __m256i bn0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 1));
            const __m256i bo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 1));
            const __m256i bn1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 9));
            const __m256i bo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 9));
            const __m256i bn2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + 17));
            const __m256i bo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base.data() + 17));
            const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn0, bo0)))) ^ 0xFFu;
            const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn1, bo1)))) ^ 0xFFu;
            const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(bn2, bo2)))) ^ 0xFFu;
            uint32_t diff_mask = m0 | (m1 << 8) | (m2 << 16);
            while (diff_mask) {
                const int i = ctz32(diff_mask);
                diff_mask &= diff_mask - 1;
                const int vn = b[i + 1];
                const int vo = base[i + 1];
                const int idx_n = i * 31 + (std::clamp(vn, -15, 15) + 15);
                const int idx_o = i * 31 + (std::clamp(vo, -15, 15) + 15);
                add_diff_vec_avx2(stem, et + idx_n * sw, et + idx_o * sw, sw);
                if (n_inputs_ == 0) {
                    dp_on += (vn > 0 ? vn : 0) - (vo > 0 ? vo : 0);
                    do_on += (vn < 0 ? -vn : 0) - (vo < 0 ? -vo : 0);
                }
            }
#else
            for (int i = 0; i < 24; ++i) {
                const int vn = b[i + 1];
                const int vo = base[i + 1];
                if (vn != vo) {
                    const int idx_n = i * 31 + (std::clamp(vn, -15, 15) + 15);
                    const int idx_o = i * 31 + (std::clamp(vo, -15, 15) + 15);
                    add_diff_vec_avx2(stem, et + idx_n * sw, et + idx_o * sw, sw);
                    if (n_inputs_ == 0) {
                        dp_on += (vn > 0 ? vn : 0) - (vo > 0 ? vo : 0);
                        do_on += (vn < 0 ? -vn : 0) - (vo < 0 ? -vo : 0);
                    }
                }
            }
#endif
            const int po_o = static_cast<int>(saved_inputs[64]);
            const int oo_o = static_cast<int>(saved_inputs[65]);
            if (n_inputs_ == 0) {
                p_on = (15 - po_o) + dp_on;
                o_on = (15 - oo_o) + do_on;
            }
            const int pb_n = std::clamp(b[25], 0, 15), pb_o = std::clamp(base[25], 0, 15);
            if (pb_n != pb_o) add_diff_vec_avx2(stem, et + (744 + pb_n) * sw, et + (744 + pb_o) * sw, sw);
            const int ob_n = std::clamp(b[0], 0, 15), ob_o = std::clamp(base[0], 0, 15);
            if (ob_n != ob_o) add_diff_vec_avx2(stem, et + (760 + ob_n) * sw, et + (760 + ob_o) * sw, sw);
            const int po_n = std::clamp(15 - p_on, 0, 15);
            if (po_n != po_o) add_diff_vec_avx2(stem, et + (776 + po_n) * sw, et + (776 + po_o) * sw, sw);
            const int oo_n = std::clamp(15 - o_on, 0, 15);
            if (oo_n != oo_o) add_diff_vec_avx2(stem, et + (792 + oo_n) * sw, et + (792 + oo_o) * sw, sw);

            if (n_inputs_ > 0) {
                int d_idx[64];
                float d_val[64];
                int n_del = 0;
                for (int k = 0; k < n_inputs_; ++k) {
                    float d = cur_glob[k] - saved_inputs[k];
                    if (d != 0.0f) { d_idx[n_del] = k; d_val[n_del++] = d; }
                }
                if (n_del > 0) accumulate_sparse_cols_avx2(w0_T_.data(), sw, d_idx, d_val, n_del, stem);
            }
            return eval_head_from_stem(stem, b, head_idx);
        }

        int d_idx[256];
        float d_val[256];
        int n_del = 0;
        if (n_inputs_ == FAST228_INPUTS) {
            n_del = fast228_deltas(b, base, saved_inputs, d_idx, d_val);
        } else {
            const bool tes = (n_inputs_ == bgbot::TESAURO_INPUTS);
            n_del = bgbot::board_input_deltas(b, base, saved_inputs, tes, d_idx, d_val, false);
            if (n_del == bgbot::INPUT_DELTA_LIMIT) {
                return forward_board(b, head_idx);
            }
        }
        accumulate_sparse_cols_avx2(w0_T_.data(), sw, d_idx, d_val, n_del, stem);
        return eval_head_from_stem(stem, b, head_idx);
    }

    inline std::array<float, 5> eval_head_from_stem(
        const float* pre_stem, const bgbot::Board& board_for_clamp, int head_idx) const
    {
        const auto& hw = heads_[head_idx < n_heads_ ? head_idx : 0];
        alignas(32) float logits[8];

        if (!is_funnel_) {
            const int d = dim_;
            alignas(32) float x[256];
#if defined(RR_USE_AVX2)
            const __m256 zero = _mm256_setzero_ps();
            for (int j = 0; j < d; j += 8) {
                _mm256_store_ps(x + j, _mm256_max_ps(_mm256_loadu_ps(pre_stem + j), zero));
            }
#else
            for (int j = 0; j < d; ++j) x[j] = std::max(0.0f, pre_stem[j]);
#endif
            for (int b = 0; b < n_blocks_; ++b) {
                const auto& blk = hw.blocks[b];
                if (use_int8_) run_block_int8_avx2(blk, d, x);
                else           run_block_fp32_reg_avx2(blk, d, x);
            }
#if defined(RR_USE_AVX2)
            __m256 acc0 = _mm256_loadu_ps(hw.b_out8.data());
            __m256 acc1 = _mm256_setzero_ps();
            const float* wo = hw.w_out_T8.data();
            for (int k = 0; k < d; k += 2) {
                acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(x + k),     _mm256_loadu_ps(wo + (k + 0) * 8), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(x + k + 1), _mm256_loadu_ps(wo + (k + 1) * 8), acc1);
            }
            _mm256_store_ps(logits, _mm256_add_ps(acc0, acc1));
#else
            for (int o = 0; o < 6; ++o) {
                logits[o] = hw.b_out[o] + dot_avx2(hw.w_out.data() + o * d, x, d);
            }
#endif
        } else {
            // Wide Incremental Gated Stem: h0 = ReLU(u0) * v0  (width S = stem_pairs_)
            const int S = stem_pairs_;
            const int B = dim_;
            alignas(32) float h0[256];
#if defined(RR_USE_AVX2)
            const __m256 zero = _mm256_setzero_ps();
            for (int j = 0; j < S; j += 8) {
                __m256 u = _mm256_max_ps(_mm256_loadu_ps(pre_stem + j), zero);
                __m256 v = _mm256_loadu_ps(pre_stem + S + j);
                _mm256_store_ps(h0 + j, _mm256_mul_ps(u, v));
            }
            // Fused single-YMM Direct Skip Highway (4x unrolled, ZERO hadd!)
            __m256 acc0 = _mm256_loadu_ps(hw.b_out8.data());
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            const float* ws = hw.w_skip_T8.data();
            for (int s = 0; s < S; s += 4) {
                acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s),     _mm256_loadu_ps(ws + (s + 0) * 8), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s + 1), _mm256_loadu_ps(ws + (s + 1) * 8), acc1);
                acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s + 2), _mm256_loadu_ps(ws + (s + 2) * 8), acc2);
                acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + s + 3), _mm256_loadu_ps(ws + (s + 3) * 8), acc3);
            }
#else
            for (int j = 0; j < S; ++j) h0[j] = std::max(0.0f, pre_stem[j]) * pre_stem[S + j];
            for (int o = 0; o < 6; ++o) {
                logits[o] = hw.b_out[o] + dot_avx2(hw.w_skip.data() + o * S, h0, S);
            }
#endif

            if (B > 0) {
                alignas(32) float z[256];
                if (use_int8_) {
                    alignas(32) uint8_t h0_u8[256];
                    const float deq_h = quantize_dynamic_u8_avx2(h0, S, h0_u8);
                    gemv_int8_4x_avx2(h0_u8, deq_h, hw.w_down_i8.data(), hw.s_down.data(),
                                      hw.z_down.data(), hw.b_down.data(), B, S, z, false);
#if defined(RR_USE_AVX2)
                    for (int j = 0; j < B; j += 8) {
                        _mm256_store_ps(z + j, _mm256_max_ps(_mm256_load_ps(z + j), zero));
                    }
#else
                    for (int j = 0; j < B; ++j) z[j] = std::max(0.0f, z[j]);
#endif
                } else {
                    gemv_colmajor_reg_avx2(hw.w_down_T.data(), hw.b_down.data(), h0, S, B, z, true, false);
                }

                for (int b = 0; b < n_blocks_; ++b) {
                    const auto& blk = hw.blocks[b];
                    if (use_int8_) run_block_int8_avx2(blk, B, z);
                    else           run_block_fp32_reg_avx2(blk, B, z);
                }
#if defined(RR_USE_AVX2)
                const float* wo = hw.w_out_T8.data();
                for (int k = 0; k < B; k += 4) {
                    acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k),     _mm256_loadu_ps(wo + (k + 0) * 8), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k + 1), _mm256_loadu_ps(wo + (k + 1) * 8), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k + 2), _mm256_loadu_ps(wo + (k + 2) * 8), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k + 3), _mm256_loadu_ps(wo + (k + 3) * 8), acc3);
                }
#else
                for (int o = 0; o < 6; ++o) {
                    logits[o] += dot_avx2(hw.w_out.data() + o * B, z, B);
                }
#endif
            }
#if defined(RR_USE_AVX2)
            _mm256_store_ps(logits, _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
#endif
        }

        // Vectorized AVX2 6-way Softmax -> 5 cumulative probabilities
        float mlog = logits[0];
        for (int o = 1; o < 6; ++o) if (logits[o] > mlog) mlog = logits[o];
#if defined(RR_USE_AVX2)
        logits[6] = mlog - 88.0f;
        logits[7] = mlog - 88.0f;
        alignas(32) float p6[8];
        _mm256_store_ps(p6, exp256_ps(_mm256_sub_ps(_mm256_load_ps(logits), _mm256_set1_ps(mlog))));
        const float psum = p6[0] + p6[1] + p6[2] + p6[3] + p6[4] + p6[5];
#else
        float p6[6];
        float psum = 0.0f;
        for (int o = 0; o < 6; ++o) {
            p6[o] = std::exp(logits[o] - mlog);
            psum += p6[o];
        }
#endif
        const float inv = 1.0f / psum;
        for (int o = 0; o < 6; ++o) p6[o] *= inv;

        std::array<float, 5> probs = {
            p6[0] + p6[1] + p6[2],  // W
            p6[0] + p6[1],          // Gw
            p6[0],                  // Bw
            p6[4] + p6[5],          // Gl
            p6[5]                   // Bl
        };
        bgbot::clamp_probs_to_board(probs, board_for_clamp);
        return probs;
    }

private:
#if defined(RR_USE_AVX2)
    static inline __m256 exp256_ps(__m256 x) {
        x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f)),
                          _mm256_set1_ps(-87.3365447505531f));
        const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
        __m256 fx = _mm256_fmadd_ps(x, log2ef, _mm256_set1_ps(0.5f));
        __m256 flr = _mm256_floor_ps(fx);
        x = _mm256_fnmadd_ps(flr, _mm256_set1_ps(0.693359375f), x);
        x = _mm256_fnmadd_ps(flr, _mm256_set1_ps(-2.12194440e-4f), x);

        __m256 y = _mm256_set1_ps(1.9875691500e-4f);
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
        y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));

        __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(flr), _mm256_set1_epi32(0x7f));
        __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
        return _mm256_mul_ps(y, pow2n);
    }
#endif

    static inline void add_vec_avx2(float* __restrict dst, const float* __restrict src, int n) {
#if defined(RR_USE_AVX2)
        int j = 0;
        for (; j + 31 < n; j += 32) {
            _mm256_storeu_ps(dst + j,      _mm256_add_ps(_mm256_loadu_ps(dst + j),      _mm256_loadu_ps(src + j)));
            _mm256_storeu_ps(dst + j + 8,  _mm256_add_ps(_mm256_loadu_ps(dst + j + 8),  _mm256_loadu_ps(src + j + 8)));
            _mm256_storeu_ps(dst + j + 16, _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), _mm256_loadu_ps(src + j + 16)));
            _mm256_storeu_ps(dst + j + 24, _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), _mm256_loadu_ps(src + j + 24)));
        }
        for (; j < n; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(src + j)));
        }
#else
        for (int j = 0; j < n; ++j) dst[j] += src[j];
#endif
    }

    static inline void add_diff_vec_avx2(float* __restrict dst, const float* __restrict add_src, const float* __restrict sub_src, int n) {
#if defined(RR_USE_AVX2)
        int j = 0;
        for (; j + 31 < n; j += 32) {
            _mm256_storeu_ps(dst + j,      _mm256_add_ps(_mm256_loadu_ps(dst + j),      _mm256_sub_ps(_mm256_loadu_ps(add_src + j),      _mm256_loadu_ps(sub_src + j))));
            _mm256_storeu_ps(dst + j + 8,  _mm256_add_ps(_mm256_loadu_ps(dst + j + 8),  _mm256_sub_ps(_mm256_loadu_ps(add_src + j + 8),  _mm256_loadu_ps(sub_src + j + 8))));
            _mm256_storeu_ps(dst + j + 16, _mm256_add_ps(_mm256_loadu_ps(dst + j + 16), _mm256_sub_ps(_mm256_loadu_ps(add_src + j + 16), _mm256_loadu_ps(sub_src + j + 16))));
            _mm256_storeu_ps(dst + j + 24, _mm256_add_ps(_mm256_loadu_ps(dst + j + 24), _mm256_sub_ps(_mm256_loadu_ps(add_src + j + 24), _mm256_loadu_ps(sub_src + j + 24))));
        }
        for (; j < n; j += 8) {
            _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_sub_ps(_mm256_loadu_ps(add_src + j), _mm256_loadu_ps(sub_src + j))));
        }
#else
        for (int j = 0; j < n; ++j) dst[j] += add_src[j] - sub_src[j];
#endif
    }

    static inline float dot_avx2(const float* __restrict a, const float* __restrict b, int n) {
#if defined(RR_USE_AVX2)
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 15 < n; j += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
        }
        for (; j < n; j += 8) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
        }
        s0 = _mm256_add_ps(s0, s1);
        __m128 hi = _mm256_extractf128_ps(s0, 1);
        __m128 lo = _mm256_castps256_ps128(s0);
        __m128 sum = _mm_add_ps(lo, hi);
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        return _mm_cvtss_f32(sum);
#else
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) acc += a[j] * b[j];
        return acc;
#endif
    }

    // Register-tiled sparse column accumulator: keeps 64 floats (8 YMM registers)
    // in registers across ALL `count` sparse deltas so dst is loaded/stored ONCE!
    static inline void accumulate_sparse_cols_avx2(
        const float* __restrict W_T, int width,
        const int* __restrict cols, const float* __restrict vals, int count,
        float* __restrict dst)
    {
#if defined(RR_USE_AVX2)
        int j = 0;
        for (; j + 63 < width; j += 64) {
            __m256 a0 = _mm256_loadu_ps(dst + j);
            __m256 a1 = _mm256_loadu_ps(dst + j + 8);
            __m256 a2 = _mm256_loadu_ps(dst + j + 16);
            __m256 a3 = _mm256_loadu_ps(dst + j + 24);
            __m256 a4 = _mm256_loadu_ps(dst + j + 32);
            __m256 a5 = _mm256_loadu_ps(dst + j + 40);
            __m256 a6 = _mm256_loadu_ps(dst + j + 48);
            __m256 a7 = _mm256_loadu_ps(dst + j + 56);
            for (int c = 0; c < count; ++c) {
                const __m256 v = _mm256_broadcast_ss(vals + c);
                const float* w = W_T + cols[c] * width + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 56), a7);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
            _mm256_storeu_ps(dst + j + 32, a4);
            _mm256_storeu_ps(dst + j + 40, a5);
            _mm256_storeu_ps(dst + j + 48, a6);
            _mm256_storeu_ps(dst + j + 56, a7);
        }
        for (; j + 31 < width; j += 32) {
            __m256 a0 = _mm256_loadu_ps(dst + j);
            __m256 a1 = _mm256_loadu_ps(dst + j + 8);
            __m256 a2 = _mm256_loadu_ps(dst + j + 16);
            __m256 a3 = _mm256_loadu_ps(dst + j + 24);
            for (int c = 0; c < count; ++c) {
                const __m256 v = _mm256_broadcast_ss(vals + c);
                const float* w = W_T + cols[c] * width + j;
                a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + 24), a3);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
        }
        for (; j < width; j += 8) {
            __m256 a0 = _mm256_loadu_ps(dst + j);
            for (int c = 0; c < count; ++c) {
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(vals + c), _mm256_loadu_ps(W_T + cols[c] * width + j), a0);
            }
            _mm256_storeu_ps(dst + j, a0);
        }
#else
        for (int c = 0; c < count; ++c) {
            const float* w0 = W_T + cols[c] * width;
            const float v0 = vals[c];
            for (int j = 0; j < width; ++j) dst[j] += v0 * w0[j];
        }
#endif
    }

    // Branchless Register-Tiled Dense Column-Major AVX2 GEMV:
    // dst = (add_to_dst ? dst : 0) + bias + W_T^T * x, optionally followed by ReLU.
    // ZERO branches on x[k], ZERO stores inside the k loop!
    static inline void gemv_colmajor_reg_avx2(
        const float* __restrict W_T, const float* __restrict bias,
        const float* __restrict x, int in_dim, int out_dim,
        float* __restrict dst, bool apply_relu, bool add_to_dst)
    {
#if defined(RR_USE_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        int j = 0;
        for (; j + 63 < out_dim; j += 64) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            __m256 a1 = _mm256_loadu_ps(bias + j + 8);
            __m256 a2 = _mm256_loadu_ps(bias + j + 16);
            __m256 a3 = _mm256_loadu_ps(bias + j + 24);
            __m256 a4 = _mm256_loadu_ps(bias + j + 32);
            __m256 a5 = _mm256_loadu_ps(bias + j + 40);
            __m256 a6 = _mm256_loadu_ps(bias + j + 48);
            __m256 a7 = _mm256_loadu_ps(bias + j + 56);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + j + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + j + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(dst + j + 24));
                a4 = _mm256_add_ps(a4, _mm256_loadu_ps(dst + j + 32));
                a5 = _mm256_add_ps(a5, _mm256_loadu_ps(dst + j + 40));
                a6 = _mm256_add_ps(a6, _mm256_loadu_ps(dst + j + 48));
                a7 = _mm256_add_ps(a7, _mm256_loadu_ps(dst + j + 56));
            }
            for (int k = 0; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * out_dim + j;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 56), a7);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero); a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero); a3 = _mm256_max_ps(a3, zero);
                a4 = _mm256_max_ps(a4, zero); a5 = _mm256_max_ps(a5, zero);
                a6 = _mm256_max_ps(a6, zero); a7 = _mm256_max_ps(a7, zero);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
            _mm256_storeu_ps(dst + j + 32, a4);
            _mm256_storeu_ps(dst + j + 40, a5);
            _mm256_storeu_ps(dst + j + 48, a6);
            _mm256_storeu_ps(dst + j + 56, a7);
        }
        for (; j + 31 < out_dim; j += 32) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            __m256 a1 = _mm256_loadu_ps(bias + j + 8);
            __m256 a2 = _mm256_loadu_ps(bias + j + 16);
            __m256 a3 = _mm256_loadu_ps(bias + j + 24);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + j + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(dst + j + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(dst + j + 24));
            }
            int k = 0;
            for (; k + 1 < in_dim; k += 2) {
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const float* w0 = W_T + k * out_dim + j;
                const float* w1 = w0 + out_dim;
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),      a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 16), a2);
                a3 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 24), a3);
                a0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),      a0);
                a1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8),  a1);
                a2 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 16), a2);
                a3 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 24), a3);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * out_dim + j;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),      a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8),  a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 24), a3);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero); a1 = _mm256_max_ps(a1, zero);
                a2 = _mm256_max_ps(a2, zero); a3 = _mm256_max_ps(a3, zero);
            }
            _mm256_storeu_ps(dst + j,      a0);
            _mm256_storeu_ps(dst + j + 8,  a1);
            _mm256_storeu_ps(dst + j + 16, a2);
            _mm256_storeu_ps(dst + j + 24, a3);
        }
        for (; j + 15 < out_dim; j += 16) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            __m256 a1 = _mm256_loadu_ps(bias + j + 8);
            if (add_to_dst) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(dst + j + 8));
            }
            int k = 0;
            for (; k + 3 < in_dim; k += 4) {
                const float* w0 = W_T + k * out_dim + j;
                const float* w1 = w0 + out_dim;
                const float* w2 = w1 + out_dim;
                const float* w3 = w2 + out_dim;
                const __m256 vx0 = _mm256_broadcast_ss(x + k);
                const __m256 vx1 = _mm256_broadcast_ss(x + k + 1);
                const __m256 vx2 = _mm256_broadcast_ss(x + k + 2);
                const __m256 vx3 = _mm256_broadcast_ss(x + k + 3);
                a0 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0),     a0);
                a1 = _mm256_fmadd_ps(vx0, _mm256_loadu_ps(w0 + 8), a1);
                a0 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1),     a0);
                a1 = _mm256_fmadd_ps(vx1, _mm256_loadu_ps(w1 + 8), a1);
                a0 = _mm256_fmadd_ps(vx2, _mm256_loadu_ps(w2),     a0);
                a1 = _mm256_fmadd_ps(vx2, _mm256_loadu_ps(w2 + 8), a1);
                a0 = _mm256_fmadd_ps(vx3, _mm256_loadu_ps(w3),     a0);
                a1 = _mm256_fmadd_ps(vx3, _mm256_loadu_ps(w3 + 8), a1);
            }
            for (; k < in_dim; ++k) {
                const __m256 vx = _mm256_broadcast_ss(x + k);
                const float* w = W_T + k * out_dim + j;
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w),     a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w + 8), a1);
            }
            if (apply_relu) {
                a0 = _mm256_max_ps(a0, zero);
                a1 = _mm256_max_ps(a1, zero);
            }
            _mm256_storeu_ps(dst + j,     a0);
            _mm256_storeu_ps(dst + j + 8, a1);
        }
        for (; j < out_dim; j += 8) {
            __m256 a0 = _mm256_loadu_ps(bias + j);
            if (add_to_dst) a0 = _mm256_add_ps(a0, _mm256_loadu_ps(dst + j));
            for (int k = 0; k < in_dim; ++k) {
                a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(x + k), _mm256_loadu_ps(W_T + k * out_dim + j), a0);
            }
            if (apply_relu) a0 = _mm256_max_ps(a0, zero);
            _mm256_storeu_ps(dst + j, a0);
        }
#else
        for (int j = 0; j < out_dim; ++j) {
            float acc = bias[j] + (add_to_dst ? dst[j] : 0.0f);
            for (int k = 0; k < in_dim; ++k) acc += x[k] * W_T[k * out_dim + j];
            dst[j] = apply_relu ? std::max(0.0f, acc) : acc;
        }
#endif
    }

    static inline void run_block_fp32_reg_avx2(const ResBlockWeights& blk, int d, float* __restrict x) {
        alignas(32) float uv[512];
        gemv_colmajor_reg_avx2(blk.w_gate_T.data(), blk.b_gate.data(), x, d, 2 * d, uv, false, false);

        alignas(32) float g[256];
#if defined(RR_USE_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < d; j += 8) {
            __m256 u = _mm256_max_ps(_mm256_load_ps(uv + j), zero);
            __m256 v = _mm256_load_ps(uv + d + j);
            _mm256_store_ps(g + j, _mm256_mul_ps(u, v));
        }
#else
        for (int j = 0; j < d; ++j) g[j] = std::max(0.0f, uv[j]) * uv[d + j];
#endif
        gemv_colmajor_reg_avx2(blk.w_proj_T.data(), blk.b_proj.data(), g, d, d, x, false, true);
    }

#if defined(RR_USE_AVX2)
    static inline float quantize_dynamic_u8_avx2(const float* __restrict src, int d, uint8_t* __restrict dst) {
        __m256 vmax = _mm256_set1_ps(1e-7f);
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (int j = 0; j < d; j += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_load_ps(src + j)));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(2, 3, 0, 1)));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, _MM_SHUFFLE(1, 0, 3, 2)));
        const float xmax = _mm_cvtss_f32(m128);
        const float scale = 127.0f / xmax;
        const float deq = xmax / 127.0f;

        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256i v128 = _mm256_set1_epi16(128);
        for (int j = 0; j < d; j += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src + j), vscale));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src + j + 8), vscale));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src + j + 16), vscale));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src + j + 24), vscale));

            __m256i p01 = _mm256_adds_epi16(_mm256_packs_epi32(i0, i1), v128);
            __m256i p23 = _mm256_adds_epi16(_mm256_packs_epi32(i2, i3), v128);
            __m256i u8 = _mm256_packus_epi16(p01, p23);
            u8 = _mm256_permutevar8x32_epi32(u8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + j), u8);
        }
        return deq;
    }

    static inline void gemv_int8_4x_avx2(
        const uint8_t* __restrict x_u8, float deq_x,
        const int8_t* __restrict w_i8, const float* __restrict s_w,
        const int32_t* __restrict z_w, const float* __restrict bias,
        int rows, int cols, float* __restrict out, bool residual_add)
    {
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int r = 0; r < rows; r += 4) {
            const int8_t* w0 = w_i8 + (r + 0) * cols;
            const int8_t* w1 = w_i8 + (r + 1) * cols;
            const int8_t* w2 = w_i8 + (r + 2) * cols;
            const int8_t* w3 = w_i8 + (r + 3) * cols;
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();
            for (int c = 0; c < cols; c += 32) {
                __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(x_u8 + c));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + c))), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + c))), ones16));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + c))), ones16));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + c))), ones16));
            }
            __m256i h01 = _mm256_hadd_epi32(acc0, acc1);
            __m256i h23 = _mm256_hadd_epi32(acc2, acc3);
            __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            sum4 = _mm_sub_epi32(sum4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(z_w + r)));

            __m128 scale4 = _mm_mul_ps(_mm_set1_ps(deq_x), _mm_loadu_ps(s_w + r));
            __m128 res4 = _mm_fmadd_ps(_mm_cvtepi32_ps(sum4), scale4, _mm_loadu_ps(bias + r));
            if (residual_add) {
                res4 = _mm_add_ps(res4, _mm_load_ps(out + r));
            }
            _mm_store_ps(out + r, res4);
        }
    }
#endif

    static inline void run_block_int8_avx2(const ResBlockWeights& blk, int d, float* __restrict x) {
#if defined(RR_USE_AVX2)
        alignas(32) uint8_t x_u8[256];
        alignas(32) float uv[512];
        const float deq_x = quantize_dynamic_u8_avx2(x, d, x_u8);
        gemv_int8_4x_avx2(x_u8, deq_x, blk.w_gate_i8.data(), blk.s_gate.data(),
                          blk.z_gate.data(), blk.b_gate.data(), 2 * d, d, uv, false);

        alignas(32) float g[256];
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < d; j += 8) {
            __m256 u = _mm256_max_ps(_mm256_load_ps(uv + j), zero);
            __m256 v = _mm256_load_ps(uv + d + j);
            _mm256_store_ps(g + j, _mm256_mul_ps(u, v));
        }

        alignas(32) uint8_t g_u8[256];
        const float deq_g = quantize_dynamic_u8_avx2(g, d, g_u8);
        gemv_int8_4x_avx2(g_u8, deq_g, blk.w_proj_i8.data(), blk.s_proj.data(),
                          blk.z_proj.data(), blk.b_proj.data(), d, d, x, true);
#else
        run_block_fp32_reg_avx2(blk, d, x);
#endif
    }
};

// ============================================================================
// Full bgbot::Strategy combining PureRace Net + Contact Net (RRGL or FNGL,
// Unified 1-head OR Shared-Stem 6-Head Specialist!)
// ============================================================================
class ResReGLUStrategy : public bgbot::Strategy {
public:
    ResReGLUNet race_net_;
    ResReGLUNet contact_net_;
    bgbot::CubeVigModel vig_mode_ = bgbot::CubeVigModel::BranchNet;

    ResReGLUStrategy(const std::string& race_path, const std::string& contact_path,
                     bool use_int8 = false, int vig_code = 2)
        : vig_mode_(vig_code == 2 ? bgbot::CubeVigModel::BranchNet
                  : vig_code == 1 ? bgbot::CubeVigModel::Ridge
                                  : bgbot::CubeVigModel::Janowski)
    {
        bgbot::init_escape_tables();
        race_net_.load(race_path, use_int8);
        contact_net_.load(contact_path, use_int8);
    }

    bgbot::CubeVigModel cube_vig_model() const override {
        return vig_mode_;
    }

    inline int head_for_contact(const bgbot::Board& b) const {
        if (contact_net_.n_heads_ <= 1) return 0;
        if (contact_net_.n_heads_ <= 6) return classify_contact_regime6(b);
        return classify_contact_regime20(b);
    }

    double evaluate(const bgbot::Board& board, bool pre_move_is_race) const override {
        auto probs = evaluate_probs(board, pre_move_is_race);
        return bgbot::compute_equity(probs);
    }

    std::array<float, bgbot::NUM_OUTPUTS> evaluate_probs_routed(
        const bgbot::Board& board, bool route_race, int explicit_head_idx) const
    {
        bgbot::GameResult res = bgbot::check_game_over(board);
        if (res != bgbot::GameResult::NOT_OVER) return bgbot::terminal_probs(res);

        struct ThreadSlot {
            const ResReGLUStrategy* owner = nullptr;
            bool is_race_slot = false;
            int head_idx = 0;
            bgbot::Board base{};
            alignas(32) float stem[512];
            alignas(32) float inp[256];
        };
        static thread_local ThreadSlot tls;

        const ResReGLUNet& net = route_race ? race_net_ : contact_net_;

        if (tls.owner == this && tls.is_race_slot == route_race) {
            int diff_pts = 0;
            for (int p = 0; p < 26; ++p) diff_pts += (board[p] != tls.base[p]);
            if (diff_pts == 0) {
                const int h = (explicit_head_idx >= 0) ? explicit_head_idx : tls.head_idx;
                return net.eval_head_from_stem(tls.stem, board, h);
            }
            if (diff_pts <= 6) {
                const int h = (explicit_head_idx >= 0) ? explicit_head_idx : tls.head_idx;
                return net.forward_board_delta(board, tls.base, tls.stem, tls.inp, h);
            }
            if (diff_pts <= 10) {
                const int h = route_race ? 0 : ((explicit_head_idx >= 0) ? explicit_head_idx : head_for_contact(board));
                tls.head_idx = h;
                return net.forward_board_delta(board, tls.base, tls.stem, tls.inp, h);
            }
        }
        const int h_idx = route_race ? 0 : ((explicit_head_idx >= 0) ? explicit_head_idx : head_for_contact(board));
        tls.owner = this;
        tls.is_race_slot = route_race;
        tls.head_idx = h_idx;
        tls.base = board;
        net.save_stem_base(board, tls.stem, tls.inp);
        return net.eval_head_from_stem(tls.stem, board, h_idx);
    }

    std::array<float, bgbot::NUM_OUTPUTS> evaluate_probs(
        const bgbot::Board& board, bool /*pre_move_is_race*/) const override
    {
        const bool race = bgbot::is_race(board);
        return evaluate_probs_routed(board, race, -1);
    }

    std::array<float, bgbot::NUM_OUTPUTS> evaluate_probs(
        const bgbot::Board& board, const bgbot::Board& pre_move_board) const override
    {
        if (bgbot::is_race(board)) {
            return evaluate_probs_routed(board, true, 0);
        }
        const int h_idx = bgbot::is_race(pre_move_board)
                        ? head_for_contact(board)
                        : head_for_contact(pre_move_board);
        return evaluate_probs_routed(board, false, h_idx);
    }

    int best_move_index(const std::vector<bgbot::Board>& candidates,
                        bool /*pre_move_is_race*/) const override
    {
        const int n = static_cast<int>(candidates.size());
        if (n <= 1) return 0;
        double eqs_stack[128];
        std::vector<double> eqs_heap;
        double* eqs = (n <= 128) ? eqs_stack : (eqs_heap.resize(n), eqs_heap.data());
        return batch_evaluate_candidates_equity(candidates, candidates[0], eqs);
    }

    int best_move_index(const std::vector<bgbot::Board>& candidates,
                        const bgbot::Board& pre_move_board) const override
    {
        const int n = static_cast<int>(candidates.size());
        if (n <= 1) return 0;
        double eqs_stack[128];
        std::vector<double> eqs_heap;
        double* eqs = (n <= 128) ? eqs_stack : (eqs_heap.resize(n), eqs_heap.data());
        return batch_evaluate_candidates_equity(candidates, pre_move_board, eqs);
    }

    int evaluate_candidates_equity(
        const std::vector<bgbot::Board>& candidates,
        const bgbot::Board& pre_move_board,
        double* equities) const override
    {
        return batch_evaluate_candidates_equity(candidates, pre_move_board, equities);
    }

    int batch_evaluate_candidates_equity(
        const std::vector<bgbot::Board>& candidates,
        const bgbot::Board& pre_move_board,
        double* equities) const override
    {
        return batch_evaluate_candidates_equity_probs(candidates, pre_move_board, equities, nullptr);
    }

    int batch_evaluate_candidates_equity_probs(
        const std::vector<bgbot::Board>& candidates,
        const bgbot::Board& pre_move_board,
        double* equities,
        std::array<float, bgbot::NUM_OUTPUTS>* probs_out) const override
    {
        return eval_candidates_cached_impl(candidates, pre_move_board, equities, probs_out, nullptr);
    }

    int batch_evaluate_candidates_best_prob(
        const std::vector<bgbot::Board>& candidates,
        const bgbot::Board& pre_move_board,
        double* equities,
        std::array<float, bgbot::NUM_OUTPUTS>* best_probs_out) const override
    {
        return eval_candidates_cached_impl(candidates, pre_move_board, equities, nullptr, best_probs_out);
    }

    // Unified zero-heap-allocation batch evaluator with thread-local pre_move_board stem caching
    // (reuses `pre_move_board` stem across all 21 dice rolls in MultiPlyStrategy!)
    inline int eval_candidates_cached_impl(
        const std::vector<bgbot::Board>& candidates,
        const bgbot::Board& pre_move_board,
        double* equities,
        std::array<float, bgbot::NUM_OUTPUTS>* probs_out,
        std::array<float, bgbot::NUM_OUTPUTS>* best_probs_out) const
    {
        const int n = static_cast<int>(candidates.size());
        if (n == 0) return -1;

        struct PreMoveCache {
            const ResReGLUStrategy* owner = nullptr;
            bgbot::Board board{};
            bool valid = false;
            bool pre_race = false;
            int shared_h_idx = -1;
            bool has_race = false;
            bool has_cont = false;
            alignas(32) float race_stem[512], race_inp[256];
            alignas(32) float cont_stem[512], cont_inp[256];
        };
        static thread_local PreMoveCache pm;
        if (!pm.valid || pm.owner != this || pm.board != pre_move_board) {
            pm.owner = this;
            pm.board = pre_move_board;
            pm.valid = true;
            pm.pre_race = bgbot::is_race(pre_move_board);
            pm.shared_h_idx = pm.pre_race ? -1 : head_for_contact(pre_move_board);
            pm.has_race = false;
            pm.has_cont = false;
        }

        double best_val = -1e30;
        int best_idx = 0;
        std::array<float, 5> best_p{};

        for (int i = 0; i < n; ++i) {
            const auto& c = candidates[i];
            bgbot::GameResult gr = bgbot::check_game_over(c);
            std::array<float, 5> p;
            if (gr != bgbot::GameResult::NOT_OVER) {
                p = bgbot::terminal_probs(gr);
            } else if (bgbot::is_race(c)) {
                if (!pm.has_race) {
                    race_net_.save_stem_base(pm.board, pm.race_stem, pm.race_inp);
                    pm.has_race = true;
                }
                p = race_net_.forward_board_delta(c, pm.board, pm.race_stem, pm.race_inp, 0);
            } else {
                const int h_idx = (pm.shared_h_idx >= 0) ? pm.shared_h_idx : head_for_contact(c);
                if (!pm.has_cont) {
                    contact_net_.save_stem_base(pm.board, pm.cont_stem, pm.cont_inp);
                    pm.has_cont = true;
                }
                p = contact_net_.forward_board_delta(c, pm.board, pm.cont_stem, pm.cont_inp, h_idx);
            }
            if (probs_out) probs_out[i] = p;
            const double eq = bgbot::compute_equity(p);
            if (equities) equities[i] = eq;
            if (eq > best_val) {
                best_val = eq;
                best_idx = i;
                if (best_probs_out) best_p = p;
            }
        }
        if (best_probs_out) *best_probs_out = best_p;
        return best_idx;
    }

    // Batched N-ply candidate evaluation hook (cube_eval.cpp::eval_each_impl):
    // Saves the shared stem base on `node_board` ONCE per 21-roll search node (`node_id`)
    // per recursion `node_depth`, and evaluates every candidate across all 21 rolls via
    // `forward_board_delta(c, node_board, ...)`!
    void evaluate_indexed_candidates_probs(
        const std::vector<bgbot::Board>& cands,
        const int* idxs,
        int n,
        const bgbot::Board& node_board,
        uint64_t node_id,
        int node_depth,
        std::array<float, bgbot::NUM_OUTPUTS>* out,
        int /*pinned*/ = -1) const override
    {
        if (n <= 0) return;

        struct SearchDepthSlot {
            const ResReGLUStrategy* owner = nullptr;
            uint64_t cont_node_id = 0;
            uint64_t race_node_id = 0;
            alignas(32) float cont_stem[512];
            alignas(32) float cont_inp[256];
            alignas(32) float race_stem[512];
            alignas(32) float race_inp[256];
        };
        static thread_local std::vector<SearchDepthSlot> tls_depths;
        if (static_cast<int>(tls_depths.size()) <= node_depth) {
            tls_depths.resize(node_depth + 1);
        }
        auto& slot = tls_depths[node_depth];
        if (slot.owner != this) {
            slot.owner = this;
            slot.cont_node_id = 0;
            slot.race_node_id = 0;
        }

        for (int j = 0; j < n; ++j) {
            const int idx = idxs[j];
            const bgbot::Board& c = cands[idx];
            if (bgbot::is_race(c)) {
                if (slot.race_node_id != node_id) {
                    race_net_.save_stem_base(node_board, slot.race_stem, slot.race_inp);
                    slot.race_node_id = node_id;
                }
                out[idx] = race_net_.forward_board_delta(
                    c, node_board, slot.race_stem, slot.race_inp, 0);
            } else {
                if (slot.cont_node_id != node_id) {
                    contact_net_.save_stem_base(node_board, slot.cont_stem, slot.cont_inp);
                    slot.cont_node_id = node_id;
                }
                out[idx] = contact_net_.forward_board_delta(
                    c, node_board, slot.cont_stem, slot.cont_inp, head_for_contact(c));
            }
        }
    }
};

} // namespace nn_exp
