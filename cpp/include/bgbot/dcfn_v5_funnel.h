// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// UnifiedDcfnV5 (.dcfn v5): First-Principles Asymmetric 808-State NNUE ResReGLU Funnel
// + 16-Expert Phase x Context Bilinear Direct Cubeful Value Readout + 78-Way CubefulOutcomes
// + Optional Shared-Feature 6-Class Masked Cubeless Probability Head (zero BearoffDB at runtime).
#pragma once

#include "dcfn_v4_unified.h"

#include <cstdint>
#include <cstring>

namespace bgbot {

struct DcfnV5Header {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 5;
    uint32_t flags = 1;           // bit0: has_outcomes78, bit1: has_cubeless6
    uint32_t stem_dim = 384;      // S (stem ReGLU width; pre-gate width = 2*S)
    uint32_t trunk_dim = 192;     // B (signed residual trunk width)
    uint32_t block_mid = 256;     // M (ResReGLU inner width; pre-gate width = 2*M)
    uint32_t n_blocks = 3;        // L (1..6 ResReGLU blocks)
    uint32_t n_experts = 16;      // E (Phase x Context bilinear value experts)
    uint32_t router_hidden = 64;  // Rh (router MLP hidden width)
    uint32_t glob_dim = 101;      // [flags3, geom4, bg80, race14]
    uint32_t ctx_dim = 23;        // Two-Phase Universal Payoff Context
    uint32_t phase_dim = 16;      // First 16 floats of glob101
    uint32_t out_classes = 78;    // 78-way CubefulOutcomes
    uint32_t reserved[3]{};
};
static_assert(sizeof(DcfnV5Header) == 64, "DcfnV5Header must be 64 bytes");

namespace dcfn_v5 {

using dcfn_v4::AlignedBuf;
using dcfn_v4::PW;
using dcfn_v4::CHUNK_ROWS;
using dcfn_v4::OUT_CLASSES;
using dcfn_v4::OUT_PADDED;
using dcfn_v4::CL_CLASSES;
using dcfn_v4::CL_PADDED;

static constexpr int EMB_VOCAB     = 808;
static constexpr int GLOB_DIM      = 101;
static constexpr int CTX_DIM       = 23;
static constexpr int PHASE_DIM     = 16;
static constexpr int ROUTER_IN     = PHASE_DIM + CTX_DIM; // 39
static constexpr int MAX_STEM_S    = 1024;
static constexpr int MAX_STEM_2S   = 2048;
static constexpr int MAX_TRUNK_B   = 640;
static constexpr int MAX_BLK_M     = 832;
static constexpr int MAX_BLK_2M    = 1664;
static constexpr int MAX_BLOCKS    = 6;
static constexpr int MAX_EXPERTS   = 32;
static constexpr int MAX_ROUTER_H  = 128;
static constexpr int MAX_FEAT_DIM  = MAX_STEM_S + MAX_TRUNK_B;

// Encode 101-D O(1) board globals [flags3, geom4, bg80, race14] matching cols 196..296 of encode_board297!
inline void encode_glob101_impl(const Board& roller_b,
                                const Board& post_b,
                                const Board* mover_base,
                                const float* saved_aux80,
                                int base_front,
                                float* __restrict out101,
                                ridge_detail::OutcomeLimits* out_lim = nullptr,
                                int* out_front = nullptr)
{
    std::memset(out101, 0, GLOB_DIM * sizeof(float));
    int p_on = roller_b[25];
    int o_on = roller_b[0];
    int rp = p_on * 25;
    int op = o_on * 25;
    int max_p_pt = (p_on > 0) ? 25 : 0;
    int min_o_pt = (o_on > 0) ? 0 : 25;

    for (int pt = 1; pt <= 24; ++pt) {
        const int v = roller_b[pt];
        if (v > 0) {
            p_on += v;
            rp += v * pt;
            if (pt > max_p_pt) max_p_pt = pt;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            op += av * (25 - pt);
            if (pt < min_o_pt) min_o_pt = pt;
        }
    }

    const bool contact_free = (max_p_pt < min_o_pt);
    const auto lim = ridge_detail::outcome_limits(roller_b, contact_free);
    if (out_lim) *out_lim = lim;

    out101[0] = contact_free ? 1.0f : 0.0f;
    out101[1] = (p_on & 1) ? 1.0f : 0.0f;
    out101[2] = (o_on & 1) ? 1.0f : 0.0f;
    out101[3] = 0.5f * (lim.max_win - 1.0f);
    out101[4] = 0.5f * (lim.max_loss - 1.0f);
    out101[5] = 0.01f * static_cast<float>(op - rp);
    out101[6] = 0.005f * static_cast<float>(op + rp - 200);

    if (!contact_free) {
        if (mover_base && saved_aux80) {
            const uint32_t dmask = dcfn_v4::board_diff_mask24(post_b, *mover_base);
            const auto st = compute_contact_aux_bg80_delta(post_b, *mover_base, dmask, saved_aux80, base_front, out101 + 7, false);
            if (out_front) *out_front = st.front_in_opp_view;
        } else {
            const auto st = compute_contact_aux_bg80(post_b, out101 + 7, false);
            if (out_front) *out_front = st.front_in_opp_view;
        }
    } else {
        if (out_front) *out_front = 0;
        int pon_r = 0, oon_r = 0;
        hnfl_detail::compute_race6_globals(post_b, pon_r, oon_r, out101 + 87);
        dcfn_v4::compute_race_extra8_v4(post_b, out101 + 93);
    }
}

struct PackedLinearV5 {
    int K = 0;
    int M = 0;
    int npan = 0;
    AlignedBuf W_pan;            // compact [sum_p (pan_k1[p] - pan_k0[p])][PW] (zero off-diagonal L3 pollution!)
    AlignedBuf bias;             // [M]
    std::vector<int> pan_k0;     // [npan] first active k in panel p
    std::vector<int> pan_k1;     // [npan] one past last active k in panel p
    std::vector<size_t> pan_off; // [npan] float offset of panel p's pan_k0 row in W_pan

    void pack_from_km(int k_in, int m_out, const float* w_km, const float* b_m) {
        K = k_in;
        M = m_out;
        npan = M / PW;
        bias.allocate(static_cast<size_t>(M));
        pan_k0.assign(static_cast<size_t>(npan), 0);
        pan_k1.assign(static_cast<size_t>(npan), 0);
        pan_off.assign(static_cast<size_t>(npan), 0);
        if (b_m) {
            std::memcpy(bias.ptr, b_m, static_cast<size_t>(M) * sizeof(float));
        }
        size_t tot_rows = 0;
        for (int p = 0; p < npan; ++p) {
            const int m0 = p * PW;
            int kb = K;
            int ke = 0;
            for (int k = 0; k < K; ++k) {
                const float* src = w_km + static_cast<size_t>(k) * M + m0;
                for (int u = 0; u < PW; ++u) {
                    if (src[u] != 0.0f) {
                        if (k < kb) kb = k;
                        ke = k + 1;
                        break;
                    }
                }
            }
            pan_off[static_cast<size_t>(p)] = tot_rows * static_cast<size_t>(PW);
            if (kb < ke) {
                pan_k0[static_cast<size_t>(p)] = kb;
                pan_k1[static_cast<size_t>(p)] = ke;
                tot_rows += static_cast<size_t>(ke - kb);
            }
        }
        W_pan.allocate(std::max<size_t>(PW, tot_rows * static_cast<size_t>(PW)));
        for (int p = 0; p < npan; ++p) {
            const int kb = pan_k0[static_cast<size_t>(p)];
            const int ke = pan_k1[static_cast<size_t>(p)];
            if (kb >= ke) continue;
            float* dst = W_pan.ptr + pan_off[static_cast<size_t>(p)];
            const int m0 = p * PW;
            for (int k = kb; k < ke; ++k) {
                const float* src = w_km + static_cast<size_t>(k) * M + m0;
                std::memcpy(dst + static_cast<size_t>(k - kb) * PW, src, PW * sizeof(float));
            }
        }
    }
};

// Precompiled per-context vectors (amortizes ALL ctx23 matrix-vector products via 128-slot TLS cache!)
struct CompiledCtxV5 {
    uint64_t cache_key = 0;
    CubeInfo cached_ci{};
    bool cached_ica = false;
    bool has_out78 = false;
    alignas(32) float ctx23[CTX_DIM]{};
    alignas(32) float stem_ctx_b[MAX_STEM_2S]{};                // W_stem_ctx^T ctx23 + b_stem [2*S]
    alignas(32) float proj_ctx_b[MAX_TRUNK_B]{};                // W_proj_ctx^T ctx23 + b_proj [B]
    alignas(32) float blk_ctx[MAX_BLOCKS][MAX_BLK_2M]{};        // W_blk_ctx[l]^T ctx23 + b_blk_up[l] [2*M]
    alignas(32) float router_ctx_b[MAX_ROUTER_H]{};             // W_r1_ctx^T ctx23 + b_r1 [Rh]
    alignas(32) float out78_ctx_b[OUT_PADDED]{};                // W_out78_ctx^T ctx23 + b_out78 [80]
};

struct UnifiedDcfnV5 {
    int S = 384;
    int S2 = 768;
    int B = 192;
    int M = 256;
    int M2 = 512;
    int n_blocks = 3;
    int n_experts = 16;
    int Rh = 64;
    int feat_dim = 576; // S + B
    bool has_outcomes78 = true;
    bool has_cubeless6 = false;

    AlignedBuf E_808;       // [808][2*S]
    AlignedBuf W_stem_glob; // [101][2*S]
    PackedLinearV5 stem_glob_pan; // [101 -> 2*S] 16-wide BLIS panels for multi-move delta tiles!
    AlignedBuf W_stem_ctx;  // [23][2*S]
    AlignedBuf b_stem;      // [2*S]

    PackedLinearV5 proj_h0; // [S -> B]
    AlignedBuf W_proj_ctx;  // [23][B]
    AlignedBuf b_proj;      // [B]

    PackedLinearV5 blk_up[MAX_BLOCKS]; // [B -> 2*M]
    AlignedBuf W_blk_ctx[MAX_BLOCKS];  // [23][2*M]
    AlignedBuf b_blk_up[MAX_BLOCKS];   // [2*M]
    PackedLinearV5 blk_dn[MAX_BLOCKS]; // [M -> B]

    AlignedBuf W_r1;        // [39][Rh] (rows 0..15 = phase16, rows 16..38 = ctx23)
    AlignedBuf b_r1;        // [Rh]
    AlignedBuf W_r2;        // [Rh][E_pad]
    AlignedBuf b_r2;        // [E_pad]
    int E_pad = 16;

    AlignedBuf W_val_exp;   // [feat_dim][E_pad]
    AlignedBuf b_val_exp;   // [E_pad]
    bool val_exp_two_stream = false;
    int val_exp_split_s = 0;
    int val_exp_split_b = 0;

    AlignedBuf W_out_feat;  // [feat_dim][OUT_PADDED]
    AlignedBuf W_out_ctx;   // [23][OUT_PADDED]
    AlignedBuf b_out;       // [OUT_PADDED]

    AlignedBuf W_cl6;       // [feat_dim][CL_PADDED]
    AlignedBuf b_cl6;       // [CL_PADDED]

    void load_from_stream(std::istream& f, const DcfnV5Header& hdr) {
        if (hdr.magic != 0x4E464344u || hdr.version != 5) {
            throw std::runtime_error("Invalid DCFN v5 header");
        }
        if (hdr.glob_dim != GLOB_DIM || hdr.ctx_dim != CTX_DIM || hdr.phase_dim != PHASE_DIM || hdr.out_classes != OUT_CLASSES) {
            throw std::runtime_error("Unsupported DCFN v5 feature/output dimensions");
        }
        if (hdr.stem_dim == 0 || hdr.stem_dim > MAX_STEM_S || (hdr.stem_dim % 32) != 0 ||
            hdr.trunk_dim == 0 || hdr.trunk_dim > MAX_TRUNK_B || (hdr.trunk_dim % 32) != 0 ||
            hdr.block_mid == 0 || hdr.block_mid > MAX_BLK_M || (hdr.block_mid % 32) != 0 ||
            hdr.n_blocks == 0 || hdr.n_blocks > MAX_BLOCKS ||
            hdr.n_experts == 0 || hdr.n_experts > MAX_EXPERTS ||
            hdr.router_hidden == 0 || hdr.router_hidden > MAX_ROUTER_H || (hdr.router_hidden % 16) != 0)
        {
            throw std::runtime_error("Unsupported DCFN v5 layer sizes");
        }

        S = static_cast<int>(hdr.stem_dim);
        S2 = 2 * S;
        B = static_cast<int>(hdr.trunk_dim);
        M = static_cast<int>(hdr.block_mid);
        M2 = 2 * M;
        n_blocks = static_cast<int>(hdr.n_blocks);
        n_experts = static_cast<int>(hdr.n_experts);
        E_pad = ((n_experts + 7) / 8) * 8;
        Rh = static_cast<int>(hdr.router_hidden);
        feat_dim = S + B;
        has_outcomes78 = (hdr.flags & 1u) != 0;
        has_cubeless6 = (hdr.flags & 2u) != 0;

        auto read_raw = [&](std::vector<float>& buf, size_t cnt) {
            buf.resize(cnt);
            f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(float)));
            if (!f) throw std::runtime_error("Truncated DCFN v5 binary stream");
        };
        auto read_into_aligned = [&](AlignedBuf& ab, size_t cnt) {
            ab.allocate(cnt);
            f.read(reinterpret_cast<char*>(ab.ptr), static_cast<std::streamsize>(cnt * sizeof(float)));
            if (!f) throw std::runtime_error("Truncated DCFN v5 binary stream");
        };

        // 1. Stem
        read_into_aligned(E_808, static_cast<size_t>(EMB_VOCAB) * S2);
        read_into_aligned(W_stem_glob, static_cast<size_t>(GLOB_DIM) * S2);
        stem_glob_pan.pack_from_km(GLOB_DIM, S2, W_stem_glob.ptr, nullptr);
        read_into_aligned(W_stem_ctx, static_cast<size_t>(CTX_DIM) * S2);
        read_into_aligned(b_stem, static_cast<size_t>(S2));

        // 2. Entry projection
        std::vector<float> tmp_w, tmp_b;
        read_raw(tmp_w, static_cast<size_t>(S) * B);
        proj_h0.pack_from_km(S, B, tmp_w.data(), nullptr);
        read_into_aligned(W_proj_ctx, static_cast<size_t>(CTX_DIM) * B);
        read_into_aligned(b_proj, static_cast<size_t>(B));

        // 3. L ResReGLU blocks
        for (int l = 0; l < n_blocks; ++l) {
            read_raw(tmp_w, static_cast<size_t>(B) * M2);
            blk_up[l].pack_from_km(B, M2, tmp_w.data(), nullptr);
            read_into_aligned(W_blk_ctx[l], static_cast<size_t>(CTX_DIM) * M2);
            read_into_aligned(b_blk_up[l], static_cast<size_t>(M2));

            read_raw(tmp_w, static_cast<size_t>(M) * B);
            read_raw(tmp_b, static_cast<size_t>(B));
            blk_dn[l].pack_from_km(M, B, tmp_w.data(), tmp_b.data());
        }

        // 4. Router & Value Experts
        read_into_aligned(W_r1, static_cast<size_t>(ROUTER_IN) * Rh);
        read_into_aligned(b_r1, static_cast<size_t>(Rh));

        read_raw(tmp_w, static_cast<size_t>(Rh) * n_experts);
        read_raw(tmp_b, static_cast<size_t>(n_experts));
        W_r2.allocate(static_cast<size_t>(Rh) * E_pad);
        b_r2.allocate(static_cast<size_t>(E_pad));
        for (int k = 0; k < Rh; ++k) {
            std::memcpy(W_r2.ptr + static_cast<size_t>(k) * E_pad,
                        tmp_w.data() + static_cast<size_t>(k) * n_experts,
                        static_cast<size_t>(n_experts) * sizeof(float));
        }
        std::memcpy(b_r2.ptr, tmp_b.data(), static_cast<size_t>(n_experts) * sizeof(float));
        for (int e = n_experts; e < E_pad; ++e) b_r2.ptr[e] = -1e30f;

        read_raw(tmp_w, static_cast<size_t>(feat_dim) * n_experts);
        read_raw(tmp_b, static_cast<size_t>(n_experts));
        W_val_exp.allocate(static_cast<size_t>(feat_dim) * E_pad);
        b_val_exp.allocate(static_cast<size_t>(E_pad));
        for (int k = 0; k < feat_dim; ++k) {
            std::memcpy(W_val_exp.ptr + static_cast<size_t>(k) * E_pad,
                        tmp_w.data() + static_cast<size_t>(k) * n_experts,
                        static_cast<size_t>(n_experts) * sizeof(float));
        }
        std::memcpy(b_val_exp.ptr, tmp_b.data(), static_cast<size_t>(n_experts) * sizeof(float));
        val_exp_two_stream = false;
        val_exp_split_s = 0;
        val_exp_split_b = 0;
        if (E_pad == 32 && n_experts == 32) {
            // Auto-detect symmetric or asymmetric 2-stream block-diagonal expert readout (e=0..15 on [0..s0),[0..b0); e=16..31 on [s0..S),[b0..B))
            int s0 = 0;
            for (int j = 0; j < S; ++j) {
                const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                bool nz_a = false;
                for (int e = 0; e < 16; ++e) if (w[e] != 0.0f) { nz_a = true; break; }
                if (nz_a) s0 = j + 1;
            }
            int b0 = 0;
            for (int j = 0; j < B; ++j) {
                const float* w = W_val_exp.ptr + static_cast<size_t>(S + j) * 32;
                bool nz_a = false;
                for (int e = 0; e < 16; ++e) if (w[e] != 0.0f) { nz_a = true; break; }
                if (nz_a) b0 = j + 1;
            }
            if (s0 > 0 && s0 < S && b0 > 0 && b0 < B) {
                bool ok = true;
                for (int j = s0; j < S && ok; ++j) {
                    const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                    for (int e = 0; e < 16; ++e) if (w[e] != 0.0f) { ok = false; break; }
                }
                for (int j = 0; j < s0 && ok; ++j) {
                    const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                    for (int e = 16; e < 32; ++e) if (w[e] != 0.0f) { ok = false; break; }
                }
                for (int j = b0; j < B && ok; ++j) {
                    const float* w = W_val_exp.ptr + static_cast<size_t>(S + j) * 32;
                    for (int e = 0; e < 16; ++e) if (w[e] != 0.0f) { ok = false; break; }
                }
                for (int j = 0; j < b0 && ok; ++j) {
                    const float* w = W_val_exp.ptr + static_cast<size_t>(S + j) * 32;
                    for (int e = 16; e < 32; ++e) if (w[e] != 0.0f) { ok = false; break; }
                }
                if (ok) {
                    val_exp_two_stream = true;
                    val_exp_split_s = s0;
                    val_exp_split_b = b0;
                }
            }
        }

        // 5. 78-Way Outcomes Head [feat_dim + 23, 78]
        read_raw(tmp_w, static_cast<size_t>(feat_dim + CTX_DIM) * OUT_CLASSES);
        read_raw(tmp_b, static_cast<size_t>(OUT_CLASSES));
        W_out_feat.allocate(static_cast<size_t>(feat_dim) * OUT_PADDED);
        W_out_ctx.allocate(static_cast<size_t>(CTX_DIM) * OUT_PADDED);
        b_out.allocate(OUT_PADDED);
        std::memcpy(b_out.ptr, tmp_b.data(), OUT_CLASSES * sizeof(float));
        for (int j = 0; j < feat_dim; ++j) {
            std::memcpy(W_out_feat.ptr + static_cast<size_t>(j) * OUT_PADDED,
                        tmp_w.data() + static_cast<size_t>(j) * OUT_CLASSES,
                        OUT_CLASSES * sizeof(float));
        }
        for (int c = 0; c < CTX_DIM; ++c) {
            std::memcpy(W_out_ctx.ptr + static_cast<size_t>(c) * OUT_PADDED,
                        tmp_w.data() + static_cast<size_t>(feat_dim + c) * OUT_CLASSES,
                        OUT_CLASSES * sizeof(float));
        }

        // 6. Optional 6-Class Cubeless Head [feat_dim, 6]
        if (has_cubeless6) {
            read_raw(tmp_w, static_cast<size_t>(feat_dim) * CL_CLASSES);
            read_raw(tmp_b, static_cast<size_t>(CL_CLASSES));
            W_cl6.allocate(static_cast<size_t>(feat_dim) * CL_PADDED);
            b_cl6.allocate(CL_PADDED);
            std::memcpy(b_cl6.ptr, tmp_b.data(), CL_CLASSES * sizeof(float));
            for (int j = 0; j < feat_dim; ++j) {
                std::memcpy(W_cl6.ptr + static_cast<size_t>(j) * CL_PADDED,
                            tmp_w.data() + static_cast<size_t>(j) * CL_CLASSES,
                            CL_CLASSES * sizeof(float));
            }
        } else {
            W_cl6.reset();
            b_cl6.reset();
        }
    }

    static inline void matvec_add_rowmajor_t(const float* __restrict x, int K, int M,
                                             const float* __restrict W_km,
                                             const float* __restrict b_init,
                                             float* __restrict y)
    {
        if (b_init) std::memcpy(y, b_init, static_cast<size_t>(M) * sizeof(float));
        else std::memset(y, 0, static_cast<size_t>(M) * sizeof(float));
#if defined(BGBOT_DCFN_AVX2)
        for (int k = 0; k < K; ++k) {
            const float xv = x[k];
            if (xv == 0.0f) continue;
            const __m256 xvec = _mm256_set1_ps(xv);
            const float* w = W_km + static_cast<size_t>(k) * M;
            int m = 0;
            for (; m + 32 <= M; m += 32) {
                _mm256_storeu_ps(y + m +  0, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m +  0), _mm256_loadu_ps(y + m +  0)));
                _mm256_storeu_ps(y + m +  8, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m +  8), _mm256_loadu_ps(y + m +  8)));
                _mm256_storeu_ps(y + m + 16, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m + 16), _mm256_loadu_ps(y + m + 16)));
                _mm256_storeu_ps(y + m + 24, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m + 24), _mm256_loadu_ps(y + m + 24)));
            }
            for (; m + 8 <= M; m += 8) {
                _mm256_storeu_ps(y + m, _mm256_fmadd_ps(xvec, _mm256_loadu_ps(w + m), _mm256_loadu_ps(y + m)));
            }
            for (; m < M; ++m) y[m] += xv * w[m];
        }
#else
        for (int k = 0; k < K; ++k) {
            const float xv = x[k];
            if (xv == 0.0f) continue;
            const float* w = W_km + static_cast<size_t>(k) * M;
            for (int m = 0; m < M; ++m) y[m] += xv * w[m];
        }
#endif
    }

    static inline void vec_add_inplace(float* __restrict dst, const float* __restrict src, int M) {
#if defined(BGBOT_DCFN_AVX2)
        int m = 0;
        for (; m + 32 <= M; m += 32) {
            _mm256_storeu_ps(dst + m +  0, _mm256_add_ps(_mm256_loadu_ps(dst + m +  0), _mm256_loadu_ps(src + m +  0)));
            _mm256_storeu_ps(dst + m +  8, _mm256_add_ps(_mm256_loadu_ps(dst + m +  8), _mm256_loadu_ps(src + m +  8)));
            _mm256_storeu_ps(dst + m + 16, _mm256_add_ps(_mm256_loadu_ps(dst + m + 16), _mm256_loadu_ps(src + m + 16)));
            _mm256_storeu_ps(dst + m + 24, _mm256_add_ps(_mm256_loadu_ps(dst + m + 24), _mm256_loadu_ps(src + m + 24)));
        }
        for (; m < M; ++m) dst[m] += src[m];
#else
        for (int m = 0; m < M; ++m) dst[m] += src[m];
#endif
    }

    static inline void vec_sub_inplace(float* __restrict dst, const float* __restrict src, int M) {
#if defined(BGBOT_DCFN_AVX2)
        int m = 0;
        for (; m + 32 <= M; m += 32) {
            _mm256_storeu_ps(dst + m +  0, _mm256_sub_ps(_mm256_loadu_ps(dst + m +  0), _mm256_loadu_ps(src + m +  0)));
            _mm256_storeu_ps(dst + m +  8, _mm256_sub_ps(_mm256_loadu_ps(dst + m +  8), _mm256_loadu_ps(src + m +  8)));
            _mm256_storeu_ps(dst + m + 16, _mm256_sub_ps(_mm256_loadu_ps(dst + m + 16), _mm256_loadu_ps(src + m + 16)));
            _mm256_storeu_ps(dst + m + 24, _mm256_sub_ps(_mm256_loadu_ps(dst + m + 24), _mm256_loadu_ps(src + m + 24)));
        }
        for (; m < M; ++m) dst[m] -= src[m];
#else
        for (int m = 0; m < M; ++m) dst[m] -= src[m];
#endif
    }

    inline void compile_ctx(const float* __restrict ctx23_in, CompiledCtxV5& out, bool need_out78 = true) const {
        std::memcpy(out.ctx23, ctx23_in, CTX_DIM * sizeof(float));
        matvec_add_rowmajor_t(ctx23_in, CTX_DIM, S2, W_stem_ctx.ptr, b_stem.ptr, out.stem_ctx_b);
        matvec_add_rowmajor_t(ctx23_in, CTX_DIM, B, W_proj_ctx.ptr, b_proj.ptr, out.proj_ctx_b);
        for (int l = 0; l < n_blocks; ++l) {
            matvec_add_rowmajor_t(ctx23_in, CTX_DIM, M2, W_blk_ctx[l].ptr, b_blk_up[l].ptr, out.blk_ctx[l]);
        }
        matvec_add_rowmajor_t(ctx23_in, CTX_DIM, Rh, W_r1.ptr + static_cast<size_t>(PHASE_DIM) * Rh, b_r1.ptr, out.router_ctx_b);
        out.has_out78 = false;
        if (need_out78) {
            ensure_ctx_out78(out);
        }
    }

    inline void ensure_ctx_out78(CompiledCtxV5& out) const {
        if (!out.has_out78) {
            matvec_add_rowmajor_t(out.ctx23, CTX_DIM, OUT_PADDED, W_out_ctx.ptr, b_out.ptr, out.out78_ctx_b);
            out.has_out78 = true;
        }
    }

    // Compute board-only stem pre-activation [2*S] (sum of 808-state non-empty embeddings + W_stem_glob^T glob101).
    inline void compute_board_stem_preact(const Board& post_b,
                                          const float* __restrict glob101,
                                          float* __restrict p0_board,
                                          int out_bar_off4[4] = nullptr) const
    {
        std::memset(p0_board, 0, static_cast<size_t>(S2) * sizeof(float));
        int p_on = post_b[25], o_on = post_b[0];
        for (int pt = 0; pt < 24; ++pt) {
            const int v = post_b[pt + 1];
            if (v != 0) {
                const int id = pt * 31 + (std::clamp(v, -15, 15) + 15);
                vec_add_inplace(p0_board, E_808.ptr + static_cast<size_t>(id) * S2, S2);
                if (v > 0) p_on += v;
                else o_on -= v;
            }
        }
        const int p_bar = std::clamp(post_b[25], 0, 15);
        const int o_bar = std::clamp(post_b[0], 0, 15);
        const int p_off = std::clamp(15 - p_on, 0, 15);
        const int o_off = std::clamp(15 - o_on, 0, 15);
        if (out_bar_off4) {
            out_bar_off4[0] = p_bar;
            out_bar_off4[1] = o_bar;
            out_bar_off4[2] = p_off;
            out_bar_off4[3] = o_off;
        }
        if (p_bar != 0) vec_add_inplace(p0_board, E_808.ptr + static_cast<size_t>(744 + p_bar) * S2, S2);
        if (o_bar != 0) vec_add_inplace(p0_board, E_808.ptr + static_cast<size_t>(760 + o_bar) * S2, S2);
        if (p_off != 0) vec_add_inplace(p0_board, E_808.ptr + static_cast<size_t>(776 + p_off) * S2, S2);
        if (o_off != 0) vec_add_inplace(p0_board, E_808.ptr + static_cast<size_t>(792 + o_off) * S2, S2);

        // Accumulate nonzero glob101 entries
        int kl[GLOB_DIM];
        int nk = 0;
        for (int k = 0; k < GLOB_DIM; ++k) {
            if (glob101[k] != 0.0f) kl[nk++] = k;
        }
#if defined(BGBOT_DCFN_AVX2)
        for (int m = 0; m < S2; m += 64) {
            if (m + 64 <= S2) {
                __m256 a0 = _mm256_loadu_ps(p0_board + m +  0);
                __m256 a1 = _mm256_loadu_ps(p0_board + m +  8);
                __m256 a2 = _mm256_loadu_ps(p0_board + m + 16);
                __m256 a3 = _mm256_loadu_ps(p0_board + m + 24);
                __m256 a4 = _mm256_loadu_ps(p0_board + m + 32);
                __m256 a5 = _mm256_loadu_ps(p0_board + m + 40);
                __m256 a6 = _mm256_loadu_ps(p0_board + m + 48);
                __m256 a7 = _mm256_loadu_ps(p0_board + m + 56);
                for (int i = 0; i < nk; ++i) {
                    const int k = kl[i];
                    const __m256 xv = _mm256_broadcast_ss(glob101 + k);
                    const float* w = W_stem_glob.ptr + static_cast<size_t>(k) * S2 + m;
                    a0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w +  0), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w +  8), a1);
                    a2 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 16), a2);
                    a3 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 24), a3);
                    a4 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 32), a4);
                    a5 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 40), a5);
                    a6 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 48), a6);
                    a7 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 56), a7);
                }
                _mm256_storeu_ps(p0_board + m +  0, a0);
                _mm256_storeu_ps(p0_board + m +  8, a1);
                _mm256_storeu_ps(p0_board + m + 16, a2);
                _mm256_storeu_ps(p0_board + m + 24, a3);
                _mm256_storeu_ps(p0_board + m + 32, a4);
                _mm256_storeu_ps(p0_board + m + 40, a5);
                _mm256_storeu_ps(p0_board + m + 48, a6);
                _mm256_storeu_ps(p0_board + m + 56, a7);
            } else {
                for (int j = m; j < S2; j += 16) {
                    __m256 a0 = _mm256_loadu_ps(p0_board + j);
                    __m256 a1 = _mm256_loadu_ps(p0_board + j + 8);
                    for (int i = 0; i < nk; ++i) {
                        const int k = kl[i];
                        const __m256 xv = _mm256_broadcast_ss(glob101 + k);
                        const float* w = W_stem_glob.ptr + static_cast<size_t>(k) * S2 + j;
                        a0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),     a0);
                        a1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8), a1);
                    }
                    _mm256_storeu_ps(p0_board + j,     a0);
                    _mm256_storeu_ps(p0_board + j + 8, a1);
                }
            }
        }
#else
        for (int i = 0; i < nk; ++i) {
            const int k = kl[i];
            const float xv = glob101[k];
            const float* w = W_stem_glob.ptr + static_cast<size_t>(k) * S2;
            for (int m = 0; m < S2; ++m) p0_board[m] += xv * w[m];
        }
#endif
    }

    static inline void apply_reglu_pair(const float* __restrict z2, int half_dim, float* __restrict out_h) {
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        int j = 0;
        for (; j + 16 <= half_dim; j += 16) {
            const __m256 u0 = _mm256_max_ps(_mm256_loadu_ps(z2 + j),     zero);
            const __m256 u1 = _mm256_max_ps(_mm256_loadu_ps(z2 + j + 8), zero);
            const __m256 v0 = _mm256_loadu_ps(z2 + half_dim + j);
            const __m256 v1 = _mm256_loadu_ps(z2 + half_dim + j + 8);
            _mm256_storeu_ps(out_h + j,     _mm256_mul_ps(u0, v0));
            _mm256_storeu_ps(out_h + j + 8, _mm256_mul_ps(u1, v1));
        }
        for (; j < half_dim; ++j) out_h[j] = std::max(0.0f, z2[j]) * z2[half_dim + j];
#else
        for (int j = 0; j < half_dim; ++j) out_h[j] = std::max(0.0f, z2[j]) * z2[half_dim + j];
#endif
    }

    // Apply only the 808-state discrete point/bar/off delta to z_work[0..2*S-1].
    inline void apply_board_emb_delta_only(const Board& par_post_b,
                                           const int par_bar_off4[4],
                                           const Board& child_post_b,
                                           float* __restrict z_work) const
    {
        uint32_t pmask = dcfn_v4::board_diff_mask24(child_post_b, par_post_b);
        while (pmask) {
            const int pt = dcfn_v4::ctz32(pmask);
            pmask &= (pmask - 1u);
            const int old_v = par_post_b[pt + 1];
            const int new_v = child_post_b[pt + 1];
            if (old_v != 0) {
                const int id_old = pt * 31 + (std::clamp(old_v, -15, 15) + 15);
                vec_sub_inplace(z_work, E_808.ptr + static_cast<size_t>(id_old) * S2, S2);
            }
            if (new_v != 0) {
                const int id_new = pt * 31 + (std::clamp(new_v, -15, 15) + 15);
                vec_add_inplace(z_work, E_808.ptr + static_cast<size_t>(id_new) * S2, S2);
            }
        }

        int p_on = child_post_b[25], o_on = child_post_b[0];
        for (int pt = 1; pt <= 24; ++pt) {
            const int v = child_post_b[pt];
            if (v > 0) p_on += v;
            else if (v < 0) o_on -= v;
        }
        const int c_bo[4] = {
            std::clamp(child_post_b[25], 0, 15),
            std::clamp(child_post_b[0], 0, 15),
            std::clamp(15 - p_on, 0, 15),
            std::clamp(15 - o_on, 0, 15),
        };
        static constexpr int BO_BASE[4] = {744, 760, 776, 792};
        for (int q = 0; q < 4; ++q) {
            if (c_bo[q] != par_bar_off4[q]) {
                if (par_bar_off4[q] != 0) {
                    vec_sub_inplace(z_work, E_808.ptr + static_cast<size_t>(BO_BASE[q] + par_bar_off4[q]) * S2, S2);
                }
                if (c_bo[q] != 0) {
                    vec_add_inplace(z_work, E_808.ptr + static_cast<size_t>(BO_BASE[q] + c_bo[q]) * S2, S2);
                }
            }
        }
    }

    // Batched 4-row BLIS-tiled stem delta (reads W_stem_glob 4x fewer times across sibling moves!):
    //   z_rows[c][0..S2-1] already holds p0_base + E_808_delta(child_c);
    //   dv_rows[c][0..100] holds child_glob101[c] - par_glob101;
    //   accumulates W_stem_glob^T dv_rows[c] into z_rows[c], and if out_h0 != nullptr applies ReGLU -> out_h0[c][0..S-1]!
    inline void accum_glob_deltas_tiled(const float* __restrict dv_rows,
                                        int n_rows,
                                        float* __restrict z_rows,
                                        float* __restrict out_h0 = nullptr) const
    {
        static constexpr int MAX_T4 = (CHUNK_ROWS + 3) / 4;
        int kl_buf[MAX_T4 * GLOB_DIM];
        int tile_nk[MAX_T4];
        for (int c0 = 0; c0 < n_rows; c0 += CHUNK_ROWS) {
            const int cn = std::min(CHUNK_ROWS, n_rows - c0);
            const float* dv_c = dv_rows + static_cast<size_t>(c0) * GLOB_DIM;
            float* z_c = z_rows + static_cast<size_t>(c0) * S2;
            const int n_full4 = cn / 4;
            const int rem4 = cn - n_full4 * 4;
            for (int t = 0; t < n_full4; ++t) {
                tile_nk[t] = dcfn_v4::build_nonzero_klist(dv_c + static_cast<size_t>(t * 4) * GLOB_DIM, GLOB_DIM, 4, GLOB_DIM, kl_buf + t * GLOB_DIM);
            }
            if (rem4 > 0) {
                tile_nk[n_full4] = dcfn_v4::build_nonzero_klist(dv_c + static_cast<size_t>(n_full4 * 4) * GLOB_DIM, GLOB_DIM, rem4, GLOB_DIM, kl_buf + n_full4 * GLOB_DIM);
            }
            for (int p = 0; p < stem_glob_pan.npan; ++p) {
                for (int t = 0; t < n_full4; ++t) {
                    if (tile_nk[t] == 0) continue;
                    const int r = t * 4;
                    run_1panel_linear<4, true>(stem_glob_pan, p, dv_c + static_cast<size_t>(r) * GLOB_DIM, GLOB_DIM, kl_buf + t * GLOB_DIM, tile_nk[t], nullptr, z_c + static_cast<size_t>(r) * S2, S2);
                }
                if (rem4 > 0 && tile_nk[n_full4] > 0) {
                    const int r = n_full4 * 4;
                    const int* kp = kl_buf + n_full4 * GLOB_DIM;
                    const int nk = tile_nk[n_full4];
                    if (rem4 == 3) {
                        run_1panel_linear<3, true>(stem_glob_pan, p, dv_c + static_cast<size_t>(r) * GLOB_DIM, GLOB_DIM, kp, nk, nullptr, z_c + static_cast<size_t>(r) * S2, S2);
                    } else if (rem4 == 2) {
                        run_1panel_linear<2, true>(stem_glob_pan, p, dv_c + static_cast<size_t>(r) * GLOB_DIM, GLOB_DIM, kp, nk, nullptr, z_c + static_cast<size_t>(r) * S2, S2);
                    } else {
                        run_1panel_linear<1, true>(stem_glob_pan, p, dv_c + static_cast<size_t>(r) * GLOB_DIM, GLOB_DIM, kp, nk, nullptr, z_c + static_cast<size_t>(r) * S2, S2);
                    }
                }
            }
            if (out_h0) {
                float* h_c = out_h0 + static_cast<size_t>(c0) * S;
                for (int r = 0; r < cn; ++r) {
                    apply_reglu_pair(z_c + static_cast<size_t>(r) * S2, S, h_c + static_cast<size_t>(r) * S);
                }
            }
        }
    }

    // Compute board-only stem delta d_board[2*S] = stem_board(child) - stem_board(parent),
    // or directly fuse p0_slot[2*S] + d_board -> ReGLU -> h0[S]!
    inline void compute_board_stem_delta(const Board& par_post_b,
                                         const int par_bar_off4[4],
                                         const float* __restrict par_glob101,
                                         const Board& child_post_b,
                                         const float* __restrict child_glob101,
                                         float* __restrict z_work) const
    {
        apply_board_emb_delta_only(par_post_b, par_bar_off4, child_post_b, z_work);

        int kl[GLOB_DIM];
        float dv[GLOB_DIM];
        int nd = 0;
        for (int k = 0; k < GLOB_DIM; ++k) {
            const float d = child_glob101[k] - par_glob101[k];
            if (d != 0.0f) {
                kl[nd] = k;
                dv[nd] = d;
                ++nd;
            }
        }
        if (nd == 0) return;

#if defined(BGBOT_DCFN_AVX2)
        int m = 0;
        for (; m + 64 <= S2; m += 64) {
            __m256 a0 = _mm256_loadu_ps(z_work + m +  0);
            __m256 a1 = _mm256_loadu_ps(z_work + m +  8);
            __m256 a2 = _mm256_loadu_ps(z_work + m + 16);
            __m256 a3 = _mm256_loadu_ps(z_work + m + 24);
            __m256 a4 = _mm256_loadu_ps(z_work + m + 32);
            __m256 a5 = _mm256_loadu_ps(z_work + m + 40);
            __m256 a6 = _mm256_loadu_ps(z_work + m + 48);
            __m256 a7 = _mm256_loadu_ps(z_work + m + 56);
            for (int i = 0; i < nd; ++i) {
                const __m256 dvec = _mm256_broadcast_ss(dv + i);
                const float* w = W_stem_glob.ptr + static_cast<size_t>(kl[i]) * S2 + m;
                a0 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w +  0), a0);
                a1 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w +  8), a1);
                a2 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 16), a2);
                a3 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 24), a3);
                a4 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 32), a4);
                a5 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 40), a5);
                a6 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 48), a6);
                a7 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 56), a7);
            }
            _mm256_storeu_ps(z_work + m +  0, a0);
            _mm256_storeu_ps(z_work + m +  8, a1);
            _mm256_storeu_ps(z_work + m + 16, a2);
            _mm256_storeu_ps(z_work + m + 24, a3);
            _mm256_storeu_ps(z_work + m + 32, a4);
            _mm256_storeu_ps(z_work + m + 40, a5);
            _mm256_storeu_ps(z_work + m + 48, a6);
            _mm256_storeu_ps(z_work + m + 56, a7);
        }
        for (; m < S2; m += 16) {
            __m256 a0 = _mm256_loadu_ps(z_work + m);
            __m256 a1 = _mm256_loadu_ps(z_work + m + 8);
            for (int i = 0; i < nd; ++i) {
                const __m256 dvec = _mm256_broadcast_ss(dv + i);
                const float* w = W_stem_glob.ptr + static_cast<size_t>(kl[i]) * S2 + m;
                a0 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w),     a0);
                a1 = _mm256_fmadd_ps(dvec, _mm256_load_ps(w + 8), a1);
            }
            _mm256_storeu_ps(z_work + m,     a0);
            _mm256_storeu_ps(z_work + m + 8, a1);
        }
#else
        for (int i = 0; i < nd; ++i) {
            const float d = dv[i];
            const float* w = W_stem_glob.ptr + static_cast<size_t>(kl[i]) * S2;
            for (int m = 0; m < S2; ++m) z_work[m] += d * w[m];
        }
#endif
    }

    // Zero-spill 1-panel BLIS tile (PW = 16 outputs = 2 AVX2 YMM registers, MR in 1..6 rows):
    //   Max register footprint at MR=6: 12 accumulators + 2 weights + 1 broadcast = 15 <= 16 YMM registers!
    //   If Accum == true:  B_row[m0..m0+15] += bias[m0..m0+15] + sum_k A_row[k] * W[k, m0..m0+15]
    //   If Accum == false: B_row[m0..m0+15]  = init_row[m0..m0+15] + sum_k A_row[k] * W[k, m0..m0+15]
    template <int MR, bool Accum>
    inline void run_1panel_linear(const PackedLinearV5& L, int p,
                                  const float* __restrict A, int lda,
                                  const int* __restrict kl, int nk,
                                  const float* const* init_ptrs,
                                  float* __restrict B_out, int ldb) const
    {
        const int kb = L.pan_k0[static_cast<size_t>(p)];
        const int ke = L.pan_k1[static_cast<size_t>(p)];
        const float* pan_base = L.W_pan.ptr + L.pan_off[static_cast<size_t>(p)];
        const int m0 = p * PW;
#if defined(BGBOT_DCFN_AVX2)
        __m256 r0_lo, r0_hi;
        __m256 r1_lo, r1_hi;
        __m256 r2_lo, r2_hi;
        __m256 r3_lo, r3_hi;
        __m256 r4_lo, r4_hi;
        __m256 r5_lo, r5_hi;

        if constexpr (Accum) {
            const __m256 b_lo = _mm256_load_ps(L.bias.ptr + m0);
            const __m256 b_hi = _mm256_load_ps(L.bias.ptr + m0 + 8);
            r0_lo = _mm256_add_ps(_mm256_loadu_ps(B_out + m0),     b_lo);
            r0_hi = _mm256_add_ps(_mm256_loadu_ps(B_out + m0 + 8), b_hi);
            if constexpr (MR >= 2) {
                r1_lo = _mm256_add_ps(_mm256_loadu_ps(B_out + ldb + m0),     b_lo);
                r1_hi = _mm256_add_ps(_mm256_loadu_ps(B_out + ldb + m0 + 8), b_hi);
            }
            if constexpr (MR >= 3) {
                r2_lo = _mm256_add_ps(_mm256_loadu_ps(B_out + 2 * ldb + m0),     b_lo);
                r2_hi = _mm256_add_ps(_mm256_loadu_ps(B_out + 2 * ldb + m0 + 8), b_hi);
            }
            if constexpr (MR >= 4) {
                r3_lo = _mm256_add_ps(_mm256_loadu_ps(B_out + 3 * ldb + m0),     b_lo);
                r3_hi = _mm256_add_ps(_mm256_loadu_ps(B_out + 3 * ldb + m0 + 8), b_hi);
            }
            if constexpr (MR >= 5) {
                r4_lo = _mm256_add_ps(_mm256_loadu_ps(B_out + 4 * ldb + m0),     b_lo);
                r4_hi = _mm256_add_ps(_mm256_loadu_ps(B_out + 4 * ldb + m0 + 8), b_hi);
            }
            if constexpr (MR >= 6) {
                r5_lo = _mm256_add_ps(_mm256_loadu_ps(B_out + 5 * ldb + m0),     b_lo);
                r5_hi = _mm256_add_ps(_mm256_loadu_ps(B_out + 5 * ldb + m0 + 8), b_hi);
            }
        } else {
            r0_lo = _mm256_loadu_ps(init_ptrs[0] + m0);
            r0_hi = _mm256_loadu_ps(init_ptrs[0] + m0 + 8);
            if constexpr (MR >= 2) {
                r1_lo = _mm256_loadu_ps(init_ptrs[1] + m0);
                r1_hi = _mm256_loadu_ps(init_ptrs[1] + m0 + 8);
            }
            if constexpr (MR >= 3) {
                r2_lo = _mm256_loadu_ps(init_ptrs[2] + m0);
                r2_hi = _mm256_loadu_ps(init_ptrs[2] + m0 + 8);
            }
            if constexpr (MR >= 4) {
                r3_lo = _mm256_loadu_ps(init_ptrs[3] + m0);
                r3_hi = _mm256_loadu_ps(init_ptrs[3] + m0 + 8);
            }
            if constexpr (MR >= 5) {
                r4_lo = _mm256_loadu_ps(init_ptrs[4] + m0);
                r4_hi = _mm256_loadu_ps(init_ptrs[4] + m0 + 8);
            }
            if constexpr (MR >= 6) {
                r5_lo = _mm256_loadu_ps(init_ptrs[5] + m0);
                r5_hi = _mm256_loadu_ps(init_ptrs[5] + m0 + 8);
            }
        }

        if (kl == nullptr) {
            for (int k = kb; k < ke; ++k) {
                const float* wp = pan_base + static_cast<size_t>(k - kb) * PW;
                const __m256 wlo = _mm256_load_ps(wp);
                const __m256 whi = _mm256_load_ps(wp + 8);

                __m256 xv = _mm256_broadcast_ss(A + k);
                r0_lo = _mm256_fmadd_ps(xv, wlo, r0_lo);
                r0_hi = _mm256_fmadd_ps(xv, whi, r0_hi);
                if constexpr (MR >= 2) {
                    xv = _mm256_broadcast_ss(A + lda + k);
                    r1_lo = _mm256_fmadd_ps(xv, wlo, r1_lo);
                    r1_hi = _mm256_fmadd_ps(xv, whi, r1_hi);
                }
                if constexpr (MR >= 3) {
                    xv = _mm256_broadcast_ss(A + 2 * lda + k);
                    r2_lo = _mm256_fmadd_ps(xv, wlo, r2_lo);
                    r2_hi = _mm256_fmadd_ps(xv, whi, r2_hi);
                }
                if constexpr (MR >= 4) {
                    xv = _mm256_broadcast_ss(A + 3 * lda + k);
                    r3_lo = _mm256_fmadd_ps(xv, wlo, r3_lo);
                    r3_hi = _mm256_fmadd_ps(xv, whi, r3_hi);
                }
                if constexpr (MR >= 5) {
                    xv = _mm256_broadcast_ss(A + 4 * lda + k);
                    r4_lo = _mm256_fmadd_ps(xv, wlo, r4_lo);
                    r4_hi = _mm256_fmadd_ps(xv, whi, r4_hi);
                }
                if constexpr (MR >= 6) {
                    xv = _mm256_broadcast_ss(A + 5 * lda + k);
                    r5_lo = _mm256_fmadd_ps(xv, wlo, r5_lo);
                    r5_hi = _mm256_fmadd_ps(xv, whi, r5_hi);
                }
            }
        } else {
            int i0 = 0;
            while (i0 < nk && kl[i0] < kb) ++i0;
            for (int idx = i0; idx < nk && kl[idx] < ke; ++idx) {
                const int k = kl[idx];
                const float* wp = pan_base + static_cast<size_t>(k - kb) * PW;
                const __m256 wlo = _mm256_load_ps(wp);
                const __m256 whi = _mm256_load_ps(wp + 8);

                __m256 xv = _mm256_broadcast_ss(A + k);
                r0_lo = _mm256_fmadd_ps(xv, wlo, r0_lo);
                r0_hi = _mm256_fmadd_ps(xv, whi, r0_hi);
                if constexpr (MR >= 2) {
                    xv = _mm256_broadcast_ss(A + lda + k);
                    r1_lo = _mm256_fmadd_ps(xv, wlo, r1_lo);
                    r1_hi = _mm256_fmadd_ps(xv, whi, r1_hi);
                }
                if constexpr (MR >= 3) {
                    xv = _mm256_broadcast_ss(A + 2 * lda + k);
                    r2_lo = _mm256_fmadd_ps(xv, wlo, r2_lo);
                    r2_hi = _mm256_fmadd_ps(xv, whi, r2_hi);
                }
                if constexpr (MR >= 4) {
                    xv = _mm256_broadcast_ss(A + 3 * lda + k);
                    r3_lo = _mm256_fmadd_ps(xv, wlo, r3_lo);
                    r3_hi = _mm256_fmadd_ps(xv, whi, r3_hi);
                }
                if constexpr (MR >= 5) {
                    xv = _mm256_broadcast_ss(A + 4 * lda + k);
                    r4_lo = _mm256_fmadd_ps(xv, wlo, r4_lo);
                    r4_hi = _mm256_fmadd_ps(xv, whi, r4_hi);
                }
                if constexpr (MR >= 6) {
                    xv = _mm256_broadcast_ss(A + 5 * lda + k);
                    r5_lo = _mm256_fmadd_ps(xv, wlo, r5_lo);
                    r5_hi = _mm256_fmadd_ps(xv, whi, r5_hi);
                }
            }
        }

        _mm256_storeu_ps(B_out + m0,     r0_lo);
        _mm256_storeu_ps(B_out + m0 + 8, r0_hi);
        if constexpr (MR >= 2) {
            _mm256_storeu_ps(B_out + ldb + m0,     r1_lo);
            _mm256_storeu_ps(B_out + ldb + m0 + 8, r1_hi);
        }
        if constexpr (MR >= 3) {
            _mm256_storeu_ps(B_out + 2 * ldb + m0,     r2_lo);
            _mm256_storeu_ps(B_out + 2 * ldb + m0 + 8, r2_hi);
        }
        if constexpr (MR >= 4) {
            _mm256_storeu_ps(B_out + 3 * ldb + m0,     r3_lo);
            _mm256_storeu_ps(B_out + 3 * ldb + m0 + 8, r3_hi);
        }
        if constexpr (MR >= 5) {
            _mm256_storeu_ps(B_out + 4 * ldb + m0,     r4_lo);
            _mm256_storeu_ps(B_out + 4 * ldb + m0 + 8, r4_hi);
        }
        if constexpr (MR >= 6) {
            _mm256_storeu_ps(B_out + 5 * ldb + m0,     r5_lo);
            _mm256_storeu_ps(B_out + 5 * ldb + m0 + 8, r5_hi);
        }
#else
        for (int r = 0; r < MR; ++r) {
            float* br = B_out + r * ldb + m0;
            if constexpr (Accum) {
                for (int u = 0; u < PW; ++u) br[u] += L.bias.ptr[m0 + u];
            } else {
                std::memcpy(br, init_ptrs[r] + m0, PW * sizeof(float));
            }
            const float* ar = A + r * lda;
            if (kl == nullptr) {
                for (int k = kb; k < ke; ++k) {
                    const float xv = ar[k];
                    const float* wp = pan_base + static_cast<size_t>(k - kb) * PW;
                    for (int u = 0; u < PW; ++u) br[u] += xv * wp[u];
                }
            } else {
                int i0 = 0;
                while (i0 < nk && kl[i0] < kb) ++i0;
                for (int idx = i0; idx < nk && kl[idx] < ke; ++idx) {
                    const int k = kl[idx];
                    const float xv = ar[k];
                    const float* wp = pan_base + static_cast<size_t>(k - kb) * PW;
                    for (int u = 0; u < PW; ++u) br[u] += xv * wp[u];
                }
            }
        }
#endif
    }

    inline void compute_router_alpha(const float* __restrict phase16,
                                     const CompiledCtxV5& cctx,
                                     float* __restrict alpha) const
    {
        alignas(32) float rh[MAX_ROUTER_H];
        std::memcpy(rh, cctx.router_ctx_b, static_cast<size_t>(Rh) * sizeof(float));
#if defined(BGBOT_DCFN_AVX2)
        for (int k = 0; k < PHASE_DIM; ++k) {
            const float xv = phase16[k];
            if (xv == 0.0f) continue;
            const __m256 xvec = _mm256_set1_ps(xv);
            const float* w = W_r1.ptr + static_cast<size_t>(k) * Rh;
            for (int j = 0; j < Rh; j += 16) {
                _mm256_store_ps(rh + j,     _mm256_fmadd_ps(xvec, _mm256_load_ps(w + j),     _mm256_load_ps(rh + j)));
                _mm256_store_ps(rh + j + 8, _mm256_fmadd_ps(xvec, _mm256_load_ps(w + j + 8), _mm256_load_ps(rh + j + 8)));
            }
        }
        alignas(32) float rlog[MAX_EXPERTS];
        std::memcpy(rlog, b_r2.ptr, static_cast<size_t>(E_pad) * sizeof(float));
        for (int j = 0; j < Rh; ++j) {
            const float hj = rh[j];
            if (hj <= 0.0f) continue;
            const __m256 hvec = _mm256_set1_ps(hj);
            const float* w = W_r2.ptr + static_cast<size_t>(j) * E_pad;
            for (int e = 0; e < E_pad; e += 8) {
                _mm256_store_ps(rlog + e, _mm256_fmadd_ps(hvec, _mm256_load_ps(w + e), _mm256_load_ps(rlog + e)));
            }
        }
#else
        for (int k = 0; k < PHASE_DIM; ++k) {
            const float xv = phase16[k];
            if (xv == 0.0f) continue;
            const float* w = W_r1.ptr + static_cast<size_t>(k) * Rh;
            for (int j = 0; j < Rh; ++j) rh[j] += xv * w[j];
        }
        alignas(32) float rlog[MAX_EXPERTS];
        std::memcpy(rlog, b_r2.ptr, static_cast<size_t>(E_pad) * sizeof(float));
        for (int j = 0; j < Rh; ++j) {
            if (rh[j] <= 0.0f) continue;
            const float* w = W_r2.ptr + static_cast<size_t>(j) * E_pad;
            for (int e = 0; e < n_experts; ++e) rlog[e] += rh[j] * w[e];
        }
#endif
        float max_l = rlog[0];
        for (int e = 1; e < n_experts; ++e) {
            if (rlog[e] > max_l) max_l = rlog[e];
        }
        float sum_e = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            const float ev = std::exp(std::clamp(rlog[e] - max_l, -40.0f, 0.0f));
            alpha[e] = ev;
            sum_e += ev;
        }
        for (int e = n_experts; e < E_pad; ++e) alpha[e] = 0.0f;
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int e = 0; e < n_experts; ++e) alpha[e] *= inv_s;
    }

    // Evaluate 16-Expert Phase x Context Bilinear Value Readout for a single row!
    inline float readout_expert_val_row(const float* __restrict h0,
                                        const float* __restrict b_last,
                                        const float* __restrict phase16,
                                        const CompiledCtxV5& cctx) const
    {
        alignas(32) float alpha[MAX_EXPERTS];
        compute_router_alpha(phase16, cctx, alpha);
        alignas(32) float escore[MAX_EXPERTS];
        std::memcpy(escore, b_val_exp.ptr, static_cast<size_t>(E_pad) * sizeof(float));
#if defined(BGBOT_DCFN_AVX2)
        if (E_pad == 16) {
            __m256 e0 = _mm256_load_ps(escore);
            __m256 e1 = _mm256_load_ps(escore + 8);
            for (int j = 0; j < S; ++j) {
                const float x = h0[j];
                if (x == 0.0f) continue;
                const __m256 xv = _mm256_set1_ps(x);
                const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 16;
                e0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),     e0);
                e1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8), e1);
            }
            const float* wb_base = W_val_exp.ptr + static_cast<size_t>(S) * 16;
            for (int j = 0; j < B; ++j) {
                const __m256 xv = _mm256_set1_ps(b_last[j]);
                const float* w = wb_base + static_cast<size_t>(j) * 16;
                e0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),     e0);
                e1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8), e1);
            }
            const __m256 p0 = _mm256_mul_ps(e0, _mm256_load_ps(alpha));
            const __m256 s256 = _mm256_fmadd_ps(e1, _mm256_load_ps(alpha + 8), p0);
            __m128 lo = _mm256_castps256_ps128(s256);
            __m128 hi = _mm256_extractf128_ps(s256, 1);
            __m128 s = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(s);
            s = _mm_add_ps(s, shuf);
            shuf = _mm_movehl_ps(shuf, s);
            s = _mm_add_ss(s, shuf);
            return _mm_cvtss_f32(s);
        } else if (E_pad == 32) {
            __m256 e0 = _mm256_load_ps(escore);
            __m256 e1 = _mm256_load_ps(escore + 8);
            __m256 e2 = _mm256_load_ps(escore + 16);
            __m256 e3 = _mm256_load_ps(escore + 24);
            const float* wb_base = W_val_exp.ptr + static_cast<size_t>(S) * 32;
            if (val_exp_two_stream) {
                const int s0 = val_exp_split_s;
                const int b0 = val_exp_split_b;
                for (int j = 0; j < s0; ++j) {
                    const float x = h0[j];
                    if (x == 0.0f) continue;
                    const __m256 xv = _mm256_set1_ps(x);
                    const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                    e0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),     e0);
                    e1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8), e1);
                }
                for (int j = s0; j < S; ++j) {
                    const float x = h0[j];
                    if (x == 0.0f) continue;
                    const __m256 xv = _mm256_set1_ps(x);
                    const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                    e2 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 16), e2);
                    e3 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 24), e3);
                }
                for (int j = 0; j < b0; ++j) {
                    const __m256 xv = _mm256_set1_ps(b_last[j]);
                    const float* w = wb_base + static_cast<size_t>(j) * 32;
                    e0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),     e0);
                    e1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8), e1);
                }
                for (int j = b0; j < B; ++j) {
                    const __m256 xv = _mm256_set1_ps(b_last[j]);
                    const float* w = wb_base + static_cast<size_t>(j) * 32;
                    e2 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 16), e2);
                    e3 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 24), e3);
                }
            } else {
                for (int j = 0; j < S; ++j) {
                    const float x = h0[j];
                    if (x == 0.0f) continue;
                    const __m256 xv = _mm256_set1_ps(x);
                    const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                    e0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),      e0);
                    e1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8),  e1);
                    e2 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 16), e2);
                    e3 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 24), e3);
                }
                for (int j = 0; j < B; ++j) {
                    const __m256 xv = _mm256_set1_ps(b_last[j]);
                    const float* w = wb_base + static_cast<size_t>(j) * 32;
                    e0 = _mm256_fmadd_ps(xv, _mm256_load_ps(w),      e0);
                    e1 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 8),  e1);
                    e2 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 16), e2);
                    e3 = _mm256_fmadd_ps(xv, _mm256_load_ps(w + 24), e3);
                }
            }
            const __m256 s01 = _mm256_fmadd_ps(e1, _mm256_load_ps(alpha + 8),  _mm256_mul_ps(e0, _mm256_load_ps(alpha)));
            const __m256 s23 = _mm256_fmadd_ps(e3, _mm256_load_ps(alpha + 24), _mm256_mul_ps(e2, _mm256_load_ps(alpha + 16)));
            const __m256 s256 = _mm256_add_ps(s01, s23);
            __m128 lo = _mm256_castps256_ps128(s256);
            __m128 hi = _mm256_extractf128_ps(s256, 1);
            __m128 s = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(s);
            s = _mm_add_ps(s, shuf);
            shuf = _mm_movehl_ps(shuf, s);
            s = _mm_add_ss(s, shuf);
            return _mm_cvtss_f32(s);
        }
#endif
        for (int j = 0; j < S; ++j) {
            const float x = h0[j];
            if (x == 0.0f) continue;
            const float* w = W_val_exp.ptr + static_cast<size_t>(j) * E_pad;
            for (int e = 0; e < n_experts; ++e) escore[e] += x * w[e];
        }
        for (int j = 0; j < B; ++j) {
            const float x = b_last[j];
            const float* w = W_val_exp.ptr + static_cast<size_t>(S + j) * E_pad;
            for (int e = 0; e < n_experts; ++e) escore[e] += x * w[e];
        }
        float val = 0.0f;
        for (int e = 0; e < n_experts; ++e) val += alpha[e] * escore[e];
        return val;
    }

    // Batched BLIS-tiled ResReGLU Trunk + 16-Expert Readout from precomputed h0_rows[n_rows][S] & phase16_rows[n_rows][16]!
    // Supports either a single shared CompiledCtxV5 (ctx_per_row == nullptr) or per-row CompiledCtxV5 pointers.
    inline void forward_from_h0(const float* __restrict h0_rows,
                                const float* __restrict phase16_rows,
                                const CompiledCtxV5* shared_ctx,
                                const CompiledCtxV5* const* ctx_per_row,
                                int n_rows,
                                float* __restrict out_raw_val,
                                float* __restrict out_feat_rows = nullptr) const
    {
        static constexpr int MAX_TILES4 = (CHUNK_ROWS + 3) / 4;
        static thread_local AlignedBuf tls_b;
        static thread_local AlignedBuf tls_zb;
        static thread_local AlignedBuf tls_gb;
        static thread_local std::vector<int> tls_kl;
        if (tls_b.count < CHUNK_ROWS * MAX_TRUNK_B) {
            tls_b.allocate(CHUNK_ROWS * MAX_TRUNK_B);
            tls_zb.allocate(CHUNK_ROWS * MAX_BLK_2M);
            tls_gb.allocate(CHUNK_ROWS * MAX_BLK_M);
            tls_kl.resize(MAX_TILES4 * MAX_STEM_2S);
        }
        float* b_buf = tls_b.ptr;
        float* zb_buf = tls_zb.ptr;
        float* gb_buf = tls_gb.ptr;
        int* kl_base = tls_kl.data();

        for (int c0 = 0; c0 < n_rows; c0 += CHUNK_ROWS) {
            const int cn = std::min(CHUNK_ROWS, n_rows - c0);
            const float* h0_chunk = h0_rows + static_cast<size_t>(c0) * S;
            const int n_full4 = cn / 4;
            const int rem4 = cn - n_full4 * 4;
            const int n_full6 = cn / 6;
            const int rem6 = cn - n_full6 * 6;
            int tile_nk[MAX_TILES4];
            const int* tile_kl_ptr[MAX_TILES4];

            auto get_ctx = [&](int r_local) -> const CompiledCtxV5& {
                return ctx_per_row ? *ctx_per_row[c0 + r_local] : *shared_ctx;
            };

            // 1. Entry projection: b = proj_ctx_b + proj_h0(h0) (4-row sparse k-list tile, 11 YMM regs, zero spills!)
            {
                const int dense_thresh = (7 * S) / 8;
                for (int t = 0; t < n_full4; ++t) {
                    int* kp = kl_base + t * MAX_STEM_2S;
                    const int nk = dcfn_v4::build_nonzero_klist(h0_chunk + static_cast<size_t>(t * 4) * S, S, 4, S, kp);
                    tile_nk[t] = nk;
                    tile_kl_ptr[t] = (nk <= dense_thresh) ? kp : nullptr;
                }
                if (rem4 > 0) {
                    int* kp = kl_base + n_full4 * MAX_STEM_2S;
                    const int nk = dcfn_v4::build_nonzero_klist(h0_chunk + static_cast<size_t>(n_full4 * 4) * S, S, rem4, S, kp);
                    tile_nk[n_full4] = nk;
                    tile_kl_ptr[n_full4] = (nk <= dense_thresh) ? kp : nullptr;
                }
                for (int p = 0; p < proj_h0.npan; ++p) {
                    for (int t = 0; t < n_full4; ++t) {
                        const int r = t * 4;
                        const float* inits[4] = {
                            get_ctx(r).proj_ctx_b, get_ctx(r + 1).proj_ctx_b,
                            get_ctx(r + 2).proj_ctx_b, get_ctx(r + 3).proj_ctx_b
                        };
                        run_1panel_linear<4, false>(proj_h0, p, h0_chunk + static_cast<size_t>(r) * S, S, tile_kl_ptr[t], tile_nk[t], inits, b_buf + static_cast<size_t>(r) * B, B);
                    }
                    if (rem4 == 3) {
                        const int r = n_full4 * 4;
                        const float* inits[3] = {get_ctx(r).proj_ctx_b, get_ctx(r + 1).proj_ctx_b, get_ctx(r + 2).proj_ctx_b};
                        run_1panel_linear<3, false>(proj_h0, p, h0_chunk + static_cast<size_t>(r) * S, S, tile_kl_ptr[n_full4], tile_nk[n_full4], inits, b_buf + static_cast<size_t>(r) * B, B);
                    } else if (rem4 == 2) {
                        const int r = n_full4 * 4;
                        const float* inits[2] = {get_ctx(r).proj_ctx_b, get_ctx(r + 1).proj_ctx_b};
                        run_1panel_linear<2, false>(proj_h0, p, h0_chunk + static_cast<size_t>(r) * S, S, tile_kl_ptr[n_full4], tile_nk[n_full4], inits, b_buf + static_cast<size_t>(r) * B, B);
                    } else if (rem4 == 1) {
                        const int r = n_full4 * 4;
                        const float* inits[1] = {get_ctx(r).proj_ctx_b};
                        run_1panel_linear<1, false>(proj_h0, p, h0_chunk + static_cast<size_t>(r) * S, S, tile_kl_ptr[n_full4], tile_nk[n_full4], inits, b_buf + static_cast<size_t>(r) * B, B);
                    }
                }
            }

            // 2. L Residual ResReGLU Blocks (6-row zero-spill dense tile on blk_up, 4-row sparse k-list tile on blk_dn!)
            for (int l = 0; l < n_blocks; ++l) {
                const auto& upL = blk_up[l];
                const auto& dnL = blk_dn[l];
                for (int p = 0; p < upL.npan; ++p) {
                    for (int t = 0; t < n_full6; ++t) {
                        const int r = t * 6;
                        const float* inits[6] = {
                            get_ctx(r).blk_ctx[l], get_ctx(r + 1).blk_ctx[l], get_ctx(r + 2).blk_ctx[l],
                            get_ctx(r + 3).blk_ctx[l], get_ctx(r + 4).blk_ctx[l], get_ctx(r + 5).blk_ctx[l]
                        };
                        run_1panel_linear<6, false>(upL, p, b_buf + static_cast<size_t>(r) * B, B, nullptr, B, inits, zb_buf + static_cast<size_t>(r) * M2, M2);
                    }
                    const int r_rem = n_full6 * 6;
                    if (rem6 == 5) {
                        const float* inits[5] = {
                            get_ctx(r_rem).blk_ctx[l], get_ctx(r_rem + 1).blk_ctx[l], get_ctx(r_rem + 2).blk_ctx[l],
                            get_ctx(r_rem + 3).blk_ctx[l], get_ctx(r_rem + 4).blk_ctx[l]
                        };
                        run_1panel_linear<5, false>(upL, p, b_buf + static_cast<size_t>(r_rem) * B, B, nullptr, B, inits, zb_buf + static_cast<size_t>(r_rem) * M2, M2);
                    } else if (rem6 == 4) {
                        const float* inits[4] = {
                            get_ctx(r_rem).blk_ctx[l], get_ctx(r_rem + 1).blk_ctx[l],
                            get_ctx(r_rem + 2).blk_ctx[l], get_ctx(r_rem + 3).blk_ctx[l]
                        };
                        run_1panel_linear<4, false>(upL, p, b_buf + static_cast<size_t>(r_rem) * B, B, nullptr, B, inits, zb_buf + static_cast<size_t>(r_rem) * M2, M2);
                    } else if (rem6 == 3) {
                        const float* inits[3] = {get_ctx(r_rem).blk_ctx[l], get_ctx(r_rem + 1).blk_ctx[l], get_ctx(r_rem + 2).blk_ctx[l]};
                        run_1panel_linear<3, false>(upL, p, b_buf + static_cast<size_t>(r_rem) * B, B, nullptr, B, inits, zb_buf + static_cast<size_t>(r_rem) * M2, M2);
                    } else if (rem6 == 2) {
                        const float* inits[2] = {get_ctx(r_rem).blk_ctx[l], get_ctx(r_rem + 1).blk_ctx[l]};
                        run_1panel_linear<2, false>(upL, p, b_buf + static_cast<size_t>(r_rem) * B, B, nullptr, B, inits, zb_buf + static_cast<size_t>(r_rem) * M2, M2);
                    } else if (rem6 == 1) {
                        const float* inits[1] = {get_ctx(r_rem).blk_ctx[l]};
                        run_1panel_linear<1, false>(upL, p, b_buf + static_cast<size_t>(r_rem) * B, B, nullptr, B, inits, zb_buf + static_cast<size_t>(r_rem) * M2, M2);
                    }
                }

                for (int r = 0; r < cn; ++r) {
                    apply_reglu_pair(zb_buf + static_cast<size_t>(r) * M2, M, gb_buf + static_cast<size_t>(r) * M);
                }

                const int dense_thresh = (7 * M) / 8;
                for (int t = 0; t < n_full4; ++t) {
                    int* kp = kl_base + t * MAX_STEM_2S;
                    const int nk = dcfn_v4::build_nonzero_klist(gb_buf + static_cast<size_t>(t * 4) * M, M, 4, M, kp);
                    tile_nk[t] = nk;
                    tile_kl_ptr[t] = (nk <= dense_thresh) ? kp : nullptr;
                }
                if (rem4 > 0) {
                    int* kp = kl_base + n_full4 * MAX_STEM_2S;
                    const int nk = dcfn_v4::build_nonzero_klist(gb_buf + static_cast<size_t>(n_full4 * 4) * M, M, rem4, M, kp);
                    tile_nk[n_full4] = nk;
                    tile_kl_ptr[n_full4] = (nk <= dense_thresh) ? kp : nullptr;
                }

                for (int p = 0; p < dnL.npan; ++p) {
                    for (int t = 0; t < n_full4; ++t) {
                        const int r = t * 4;
                        run_1panel_linear<4, true>(dnL, p, gb_buf + static_cast<size_t>(r) * M, M, tile_kl_ptr[t], tile_nk[t], nullptr, b_buf + static_cast<size_t>(r) * B, B);
                    }
                    if (rem4 == 3) {
                        const int r = n_full4 * 4;
                        run_1panel_linear<3, true>(dnL, p, gb_buf + static_cast<size_t>(r) * M, M, tile_kl_ptr[n_full4], tile_nk[n_full4], nullptr, b_buf + static_cast<size_t>(r) * B, B);
                    } else if (rem4 == 2) {
                        const int r = n_full4 * 4;
                        run_1panel_linear<2, true>(dnL, p, gb_buf + static_cast<size_t>(r) * M, M, tile_kl_ptr[n_full4], tile_nk[n_full4], nullptr, b_buf + static_cast<size_t>(r) * B, B);
                    } else if (rem4 == 1) {
                        const int r = n_full4 * 4;
                        run_1panel_linear<1, true>(dnL, p, gb_buf + static_cast<size_t>(r) * M, M, tile_kl_ptr[n_full4], tile_nk[n_full4], nullptr, b_buf + static_cast<size_t>(r) * B, B);
                    }
                }
            }

            // 3. 16-Expert Bilinear Value Readout (4-row AVX2 tiled expert projection when E_pad == 16!)
#if defined(BGBOT_DCFN_AVX2)
            if (E_pad == 16) {
                auto hsum8 = [](__m256 s256) -> float {
                    __m128 lo = _mm256_castps256_ps128(s256);
                    __m128 hi = _mm256_extractf128_ps(s256, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    __m128 shuf = _mm_movehdup_ps(s);
                    s = _mm_add_ps(s, shuf);
                    shuf = _mm_movehl_ps(shuf, s);
                    s = _mm_add_ss(s, shuf);
                    return _mm_cvtss_f32(s);
                };
                const __m256 bv0 = _mm256_load_ps(b_val_exp.ptr);
                const __m256 bv1 = _mm256_load_ps(b_val_exp.ptr + 8);
                const float* wb_base = W_val_exp.ptr + static_cast<size_t>(S) * 16;

                for (int t = 0; t < n_full4; ++t) {
                    const int r = t * 4;
                    int* kp = kl_base;
                    const int nk = dcfn_v4::build_nonzero_klist(h0_chunk + static_cast<size_t>(r) * S, S, 4, S, kp);
                    __m256 e0_0 = bv0, e0_1 = bv1;
                    __m256 e1_0 = bv0, e1_1 = bv1;
                    __m256 e2_0 = bv0, e2_1 = bv1;
                    __m256 e3_0 = bv0, e3_1 = bv1;
                    const float* h_base = h0_chunk + static_cast<size_t>(r) * S;
                    for (int idx = 0; idx < nk; ++idx) {
                        const int j = kp[idx];
                        const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 16;
                        const __m256 w0 = _mm256_load_ps(w);
                        const __m256 w1 = _mm256_load_ps(w + 8);
                        __m256 xv = _mm256_broadcast_ss(h_base + j);
                        e0_0 = _mm256_fmadd_ps(xv, w0, e0_0); e0_1 = _mm256_fmadd_ps(xv, w1, e0_1);
                        xv = _mm256_broadcast_ss(h_base + S + j);
                        e1_0 = _mm256_fmadd_ps(xv, w0, e1_0); e1_1 = _mm256_fmadd_ps(xv, w1, e1_1);
                        xv = _mm256_broadcast_ss(h_base + 2 * S + j);
                        e2_0 = _mm256_fmadd_ps(xv, w0, e2_0); e2_1 = _mm256_fmadd_ps(xv, w1, e2_1);
                        xv = _mm256_broadcast_ss(h_base + 3 * S + j);
                        e3_0 = _mm256_fmadd_ps(xv, w0, e3_0); e3_1 = _mm256_fmadd_ps(xv, w1, e3_1);
                    }
                    const float* b_base = b_buf + static_cast<size_t>(r) * B;
                    for (int j = 0; j < B; ++j) {
                        const float* w = wb_base + static_cast<size_t>(j) * 16;
                        const __m256 w0 = _mm256_load_ps(w);
                        const __m256 w1 = _mm256_load_ps(w + 8);
                        __m256 xv = _mm256_broadcast_ss(b_base + j);
                        e0_0 = _mm256_fmadd_ps(xv, w0, e0_0); e0_1 = _mm256_fmadd_ps(xv, w1, e0_1);
                        xv = _mm256_broadcast_ss(b_base + B + j);
                        e1_0 = _mm256_fmadd_ps(xv, w0, e1_0); e1_1 = _mm256_fmadd_ps(xv, w1, e1_1);
                        xv = _mm256_broadcast_ss(b_base + 2 * B + j);
                        e2_0 = _mm256_fmadd_ps(xv, w0, e2_0); e2_1 = _mm256_fmadd_ps(xv, w1, e2_1);
                        xv = _mm256_broadcast_ss(b_base + 3 * B + j);
                        e3_0 = _mm256_fmadd_ps(xv, w0, e3_0); e3_1 = _mm256_fmadd_ps(xv, w1, e3_1);
                    }
                    alignas(32) float alpha[MAX_EXPERTS];
                    compute_router_alpha(phase16_rows + static_cast<size_t>(c0 + r) * PHASE_DIM, get_ctx(r), alpha);
                    out_raw_val[c0 + r] = hsum8(_mm256_fmadd_ps(e0_1, _mm256_load_ps(alpha + 8), _mm256_mul_ps(e0_0, _mm256_load_ps(alpha))));
                    compute_router_alpha(phase16_rows + static_cast<size_t>(c0 + r + 1) * PHASE_DIM, get_ctx(r + 1), alpha);
                    out_raw_val[c0 + r + 1] = hsum8(_mm256_fmadd_ps(e1_1, _mm256_load_ps(alpha + 8), _mm256_mul_ps(e1_0, _mm256_load_ps(alpha))));
                    compute_router_alpha(phase16_rows + static_cast<size_t>(c0 + r + 2) * PHASE_DIM, get_ctx(r + 2), alpha);
                    out_raw_val[c0 + r + 2] = hsum8(_mm256_fmadd_ps(e2_1, _mm256_load_ps(alpha + 8), _mm256_mul_ps(e2_0, _mm256_load_ps(alpha))));
                    compute_router_alpha(phase16_rows + static_cast<size_t>(c0 + r + 3) * PHASE_DIM, get_ctx(r + 3), alpha);
                    out_raw_val[c0 + r + 3] = hsum8(_mm256_fmadd_ps(e3_1, _mm256_load_ps(alpha + 8), _mm256_mul_ps(e3_0, _mm256_load_ps(alpha))));
                }
                for (int r = n_full4 * 4; r < cn; ++r) {
                    const float* h0_r = h0_chunk + static_cast<size_t>(r) * S;
                    const float* b_r = b_buf + static_cast<size_t>(r) * B;
                    const float* ph_r = phase16_rows + static_cast<size_t>(c0 + r) * PHASE_DIM;
                    out_raw_val[c0 + r] = readout_expert_val_row(h0_r, b_r, ph_r, get_ctx(r));
                }
                if (out_feat_rows) {
                    for (int r = 0; r < cn; ++r) {
                        float* dst_f = out_feat_rows + static_cast<size_t>(c0 + r) * feat_dim;
                        std::memcpy(dst_f, h0_chunk + static_cast<size_t>(r) * S, static_cast<size_t>(S) * sizeof(float));
                        std::memcpy(dst_f + S, b_buf + static_cast<size_t>(r) * B, static_cast<size_t>(B) * sizeof(float));
                    }
                }
                continue;
            } else if (E_pad == 32) {
                auto hsum8 = [](__m256 s256) -> float {
                    __m128 lo = _mm256_castps256_ps128(s256);
                    __m128 hi = _mm256_extractf128_ps(s256, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    __m128 shuf = _mm_movehdup_ps(s);
                    s = _mm_add_ps(s, shuf);
                    shuf = _mm_movehl_ps(shuf, s);
                    s = _mm_add_ss(s, shuf);
                    return _mm_cvtss_f32(s);
                };
                const __m256 bv0 = _mm256_load_ps(b_val_exp.ptr);
                const __m256 bv1 = _mm256_load_ps(b_val_exp.ptr + 8);
                const __m256 bv2 = _mm256_load_ps(b_val_exp.ptr + 16);
                const __m256 bv3 = _mm256_load_ps(b_val_exp.ptr + 24);
                const float* wb_base = W_val_exp.ptr + static_cast<size_t>(S) * 32;
                const int n_full2 = cn / 2;

                for (int t = 0; t < n_full2; ++t) {
                    const int r = t * 2;
                    int* kp = kl_base;
                    const int nk = dcfn_v4::build_nonzero_klist(h0_chunk + static_cast<size_t>(r) * S, S, 2, S, kp);
                    __m256 e0_0 = bv0, e0_1 = bv1, e0_2 = bv2, e0_3 = bv3;
                    __m256 e1_0 = bv0, e1_1 = bv1, e1_2 = bv2, e1_3 = bv3;
                    const float* h_base = h0_chunk + static_cast<size_t>(r) * S;
                    if (val_exp_two_stream) {
                        const int s0 = val_exp_split_s;
                        const int b0 = val_exp_split_b;
                        int idx = 0;
                        for (; idx < nk && kp[idx] < s0; ++idx) {
                            const int j = kp[idx];
                            const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                            const __m256 w0 = _mm256_load_ps(w);
                            const __m256 w1 = _mm256_load_ps(w + 8);
                            __m256 xv = _mm256_broadcast_ss(h_base + j);
                            e0_0 = _mm256_fmadd_ps(xv, w0, e0_0); e0_1 = _mm256_fmadd_ps(xv, w1, e0_1);
                            xv = _mm256_broadcast_ss(h_base + S + j);
                            e1_0 = _mm256_fmadd_ps(xv, w0, e1_0); e1_1 = _mm256_fmadd_ps(xv, w1, e1_1);
                        }
                        for (; idx < nk; ++idx) {
                            const int j = kp[idx];
                            const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                            const __m256 w2 = _mm256_load_ps(w + 16);
                            const __m256 w3 = _mm256_load_ps(w + 24);
                            __m256 xv = _mm256_broadcast_ss(h_base + j);
                            e0_2 = _mm256_fmadd_ps(xv, w2, e0_2); e0_3 = _mm256_fmadd_ps(xv, w3, e0_3);
                            xv = _mm256_broadcast_ss(h_base + S + j);
                            e1_2 = _mm256_fmadd_ps(xv, w2, e1_2); e1_3 = _mm256_fmadd_ps(xv, w3, e1_3);
                        }
                        const float* b_base = b_buf + static_cast<size_t>(r) * B;
                        for (int j = 0; j < b0; ++j) {
                            const float* w = wb_base + static_cast<size_t>(j) * 32;
                            const __m256 w0 = _mm256_load_ps(w);
                            const __m256 w1 = _mm256_load_ps(w + 8);
                            __m256 xv = _mm256_broadcast_ss(b_base + j);
                            e0_0 = _mm256_fmadd_ps(xv, w0, e0_0); e0_1 = _mm256_fmadd_ps(xv, w1, e0_1);
                            xv = _mm256_broadcast_ss(b_base + B + j);
                            e1_0 = _mm256_fmadd_ps(xv, w0, e1_0); e1_1 = _mm256_fmadd_ps(xv, w1, e1_1);
                        }
                        for (int j = b0; j < B; ++j) {
                            const float* w = wb_base + static_cast<size_t>(j) * 32;
                            const __m256 w2 = _mm256_load_ps(w + 16);
                            const __m256 w3 = _mm256_load_ps(w + 24);
                            __m256 xv = _mm256_broadcast_ss(b_base + j);
                            e0_2 = _mm256_fmadd_ps(xv, w2, e0_2); e0_3 = _mm256_fmadd_ps(xv, w3, e0_3);
                            xv = _mm256_broadcast_ss(b_base + B + j);
                            e1_2 = _mm256_fmadd_ps(xv, w2, e1_2); e1_3 = _mm256_fmadd_ps(xv, w3, e1_3);
                        }
                    } else {
                        for (int idx = 0; idx < nk; ++idx) {
                            const int j = kp[idx];
                            const float* w = W_val_exp.ptr + static_cast<size_t>(j) * 32;
                            const __m256 w0 = _mm256_load_ps(w);
                            const __m256 w1 = _mm256_load_ps(w + 8);
                            const __m256 w2 = _mm256_load_ps(w + 16);
                            const __m256 w3 = _mm256_load_ps(w + 24);
                            __m256 xv = _mm256_broadcast_ss(h_base + j);
                            e0_0 = _mm256_fmadd_ps(xv, w0, e0_0); e0_1 = _mm256_fmadd_ps(xv, w1, e0_1);
                            e0_2 = _mm256_fmadd_ps(xv, w2, e0_2); e0_3 = _mm256_fmadd_ps(xv, w3, e0_3);
                            xv = _mm256_broadcast_ss(h_base + S + j);
                            e1_0 = _mm256_fmadd_ps(xv, w0, e1_0); e1_1 = _mm256_fmadd_ps(xv, w1, e1_1);
                            e1_2 = _mm256_fmadd_ps(xv, w2, e1_2); e1_3 = _mm256_fmadd_ps(xv, w3, e1_3);
                        }
                        const float* b_base = b_buf + static_cast<size_t>(r) * B;
                        for (int j = 0; j < B; ++j) {
                            const float* w = wb_base + static_cast<size_t>(j) * 32;
                            const __m256 w0 = _mm256_load_ps(w);
                            const __m256 w1 = _mm256_load_ps(w + 8);
                            const __m256 w2 = _mm256_load_ps(w + 16);
                            const __m256 w3 = _mm256_load_ps(w + 24);
                            __m256 xv = _mm256_broadcast_ss(b_base + j);
                            e0_0 = _mm256_fmadd_ps(xv, w0, e0_0); e0_1 = _mm256_fmadd_ps(xv, w1, e0_1);
                            e0_2 = _mm256_fmadd_ps(xv, w2, e0_2); e0_3 = _mm256_fmadd_ps(xv, w3, e0_3);
                            xv = _mm256_broadcast_ss(b_base + B + j);
                            e1_0 = _mm256_fmadd_ps(xv, w0, e1_0); e1_1 = _mm256_fmadd_ps(xv, w1, e1_1);
                            e1_2 = _mm256_fmadd_ps(xv, w2, e1_2); e1_3 = _mm256_fmadd_ps(xv, w3, e1_3);
                        }
                    }
                    alignas(32) float alpha[MAX_EXPERTS];
                    compute_router_alpha(phase16_rows + static_cast<size_t>(c0 + r) * PHASE_DIM, get_ctx(r), alpha);
                    out_raw_val[c0 + r] = hsum8(_mm256_add_ps(
                        _mm256_fmadd_ps(e0_1, _mm256_load_ps(alpha + 8),  _mm256_mul_ps(e0_0, _mm256_load_ps(alpha))),
                        _mm256_fmadd_ps(e0_3, _mm256_load_ps(alpha + 24), _mm256_mul_ps(e0_2, _mm256_load_ps(alpha + 16)))));
                    compute_router_alpha(phase16_rows + static_cast<size_t>(c0 + r + 1) * PHASE_DIM, get_ctx(r + 1), alpha);
                    out_raw_val[c0 + r + 1] = hsum8(_mm256_add_ps(
                        _mm256_fmadd_ps(e1_1, _mm256_load_ps(alpha + 8),  _mm256_mul_ps(e1_0, _mm256_load_ps(alpha))),
                        _mm256_fmadd_ps(e1_3, _mm256_load_ps(alpha + 24), _mm256_mul_ps(e1_2, _mm256_load_ps(alpha + 16)))));
                }
                for (int r = n_full2 * 2; r < cn; ++r) {
                    const float* h0_r = h0_chunk + static_cast<size_t>(r) * S;
                    const float* b_r = b_buf + static_cast<size_t>(r) * B;
                    const float* ph_r = phase16_rows + static_cast<size_t>(c0 + r) * PHASE_DIM;
                    out_raw_val[c0 + r] = readout_expert_val_row(h0_r, b_r, ph_r, get_ctx(r));
                }
                if (out_feat_rows) {
                    for (int r = 0; r < cn; ++r) {
                        float* dst_f = out_feat_rows + static_cast<size_t>(c0 + r) * feat_dim;
                        std::memcpy(dst_f, h0_chunk + static_cast<size_t>(r) * S, static_cast<size_t>(S) * sizeof(float));
                        std::memcpy(dst_f + S, b_buf + static_cast<size_t>(r) * B, static_cast<size_t>(B) * sizeof(float));
                    }
                }
                continue;
            }
#endif
            for (int r = 0; r < cn; ++r) {
                const float* h0_r = h0_chunk + static_cast<size_t>(r) * S;
                const float* b_r = b_buf + static_cast<size_t>(r) * B;
                const float* ph_r = phase16_rows + static_cast<size_t>(c0 + r) * PHASE_DIM;
                out_raw_val[c0 + r] = readout_expert_val_row(h0_r, b_r, ph_r, get_ctx(r));
                if (out_feat_rows) {
                    float* dst_f = out_feat_rows + static_cast<size_t>(c0 + r) * feat_dim;
                    std::memcpy(dst_f, h0_r, static_cast<size_t>(S) * sizeof(float));
                    std::memcpy(dst_f + S, b_r, static_cast<size_t>(B) * sizeof(float));
                }
            }
        }
    }

    // Readout 5-way cubeless probabilities [W, GW, BW, GL, BL] from feat[0..S+B-1] sharing klist with outcomes78!
    inline void readout_cubeless5_from_klist(const float* __restrict feat,
                                             const int* __restrict kl,
                                             int nk,
                                             const ridge_detail::OutcomeLimits& limits,
                                             std::array<float, 5>& out_probs,
                                             float& out_cl_eq) const
    {
        if (!has_cubeless6) {
            out_probs = {0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
            out_cl_eq = 0.0f;
            return;
        }
        alignas(32) float logits[CL_PADDED];
#if defined(BGBOT_DCFN_AVX2)
        __m256 acc = _mm256_load_ps(b_cl6.ptr);
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(feat + j),
                                  _mm256_load_ps(W_cl6.ptr + static_cast<size_t>(j) * CL_PADDED),
                                  acc);
        }
        _mm256_store_ps(logits, acc);
#else
        std::memcpy(logits, b_cl6.ptr, CL_CLASSES * sizeof(float));
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const float xv = feat[j];
            const float* w = W_cl6.ptr + static_cast<size_t>(j) * CL_PADDED;
            for (int c = 0; c < CL_CLASSES; ++c) logits[c] += xv * w[c];
        }
#endif
        const bool m6[CL_CLASSES] = {
            true, limits.max_win >= 1.5f, limits.max_win >= 2.5f,
            true, limits.max_loss >= 1.5f, limits.max_loss >= 2.5f,
        };
        float max_l = -1e30f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c] && logits[c] > max_l) max_l = logits[c];
        }
        float q[CL_CLASSES]{};
        float sum_e = 0.0f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                q[c] = e;
                sum_e += e;
            }
        }
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < CL_CLASSES; ++c) q[c] *= inv;
        } else {
            q[0] = 0.5f;
            q[3] = 0.5f;
        }
        const float bw = q[2];
        const float gw = q[1] + q[2];
        const float w  = q[0] + gw;
        const float bl = q[5];
        const float gl = q[4] + q[5];
        out_probs = {w, gw, bw, gl, bl};
        out_cl_eq = 2.0f * w - 1.0f + gw + bw - gl - bl;
    }

    template <typename MaskFn, typename OwnerFn, typename OutStruct>
    inline OutStruct readout_outcomes78(const float* __restrict feat,
                                        const CompiledCtxV5& cctx,
                                        const ridge_detail::OutcomeLimits& limits,
                                        const CubeInfo& ci,
                                        MaskFn&& mask_fn,
                                        OwnerFn&& owner_fn,
                                        std::array<float, 5>* out_cl_probs = nullptr,
                                        float* out_cl_eq = nullptr) const
    {
        int kl[MAX_FEAT_DIM];
        const int nk = dcfn_v4::build_nonzero_klist(feat, feat_dim, 1, feat_dim, kl);
        if (out_cl_probs && has_cubeless6) {
            float cl_eq_tmp = 0.0f;
            readout_cubeless5_from_klist(feat, kl, nk, limits, *out_cl_probs, cl_eq_tmp);
            if (out_cl_eq) *out_cl_eq = cl_eq_tmp;
        }
        alignas(32) float logits[OUT_PADDED];
#if defined(BGBOT_DCFN_AVX2)
        __m256 o0 = _mm256_load_ps(cctx.out78_ctx_b +  0);
        __m256 o1 = _mm256_load_ps(cctx.out78_ctx_b +  8);
        __m256 o2 = _mm256_load_ps(cctx.out78_ctx_b + 16);
        __m256 o3 = _mm256_load_ps(cctx.out78_ctx_b + 24);
        __m256 o4 = _mm256_load_ps(cctx.out78_ctx_b + 32);
        __m256 o5 = _mm256_load_ps(cctx.out78_ctx_b + 40);
        __m256 o6 = _mm256_load_ps(cctx.out78_ctx_b + 48);
        __m256 o7 = _mm256_load_ps(cctx.out78_ctx_b + 56);
        __m256 o8 = _mm256_load_ps(cctx.out78_ctx_b + 64);
        __m256 o9 = _mm256_load_ps(cctx.out78_ctx_b + 72);
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const __m256 x = _mm256_broadcast_ss(feat + j);
            const float* w = W_out_feat.ptr + static_cast<size_t>(j) * OUT_PADDED;
            o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
            o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
            o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
            o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
            o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
            o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
            o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
            o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
            o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
            o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
        }
        _mm256_store_ps(logits +  0, o0);
        _mm256_store_ps(logits +  8, o1);
        _mm256_store_ps(logits + 16, o2);
        _mm256_store_ps(logits + 24, o3);
        _mm256_store_ps(logits + 32, o4);
        _mm256_store_ps(logits + 40, o5);
        _mm256_store_ps(logits + 48, o6);
        _mm256_store_ps(logits + 56, o7);
        _mm256_store_ps(logits + 64, o8);
        _mm256_store_ps(logits + 72, o9);
#else
        std::memcpy(logits, cctx.out78_ctx_b, OUT_CLASSES * sizeof(float));
        for (int idx = 0; idx < nk; ++idx) {
            const int j = kl[idx];
            const float xv = feat[j];
            const float* w = W_out_feat.ptr + static_cast<size_t>(j) * OUT_PADDED;
            for (int c = 0; c < OUT_CLASSES; ++c) logits[c] += xv * w[c];
        }
#endif
        const auto mask = mask_fn(limits, ci);
        float max_l = -1e30f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c] && logits[c] > max_l) max_l = logits[c];
        }
        OutStruct out{};
        out.start_cube = std::max(1, ci.cube_value);
        out.start_owner = owner_fn(ci.owner);
#if defined(BGBOT_DCFN_AVX2)
        const __m256 vmax = _mm256_set1_ps(max_l);
        alignas(32) float exps[OUT_PADDED];
        for (int g = 0; g < OUT_PADDED; g += 8) {
            _mm256_store_ps(exps + g, dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(logits + g), vmax)));
        }
        float sum_e = 0.0f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c]) {
                out.p[c] = exps[c];
                sum_e += exps[c];
            } else {
                out.p[c] = 0.0f;
            }
        }
#else
        float sum_e = 0.0f;
        for (int c = 0; c < OUT_CLASSES; ++c) {
            if (mask[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                out.p[c] = e;
                sum_e += e;
            } else {
                out.p[c] = 0.0f;
            }
        }
#endif
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < OUT_CLASSES; ++c) out.p[c] *= inv;
        } else {
            out.p[1] = 0.5f;
            out.p[5] = 0.5f;
        }
        return out;
    }
};

} // namespace dcfn_v5
} // namespace bgbot
