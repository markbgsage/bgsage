// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// UnifiedDcfnV6 (.dcfn v6): L2-Resident Macro-Specialist Hard-Routed Context-Factored
// AVX-VNNI INT8 + FP16-Stem + Incremental BG80 Direct Cubeful Engine.
//
// Key first-principles speed & accuracy design:
//   1. Exact BG80 + Race14 tactical representation with incremental parent-to-child deltas:
//        - Contact (`!contact_free`): [flags3, geom4, bg80, onehot_regime20, pad5] = 112 floats
//          using `compute_contact_aux_bg80_delta` across sibling moves (zero loss of 36-roll
//          indirect hitting shots, double-hitting shots, pip-loss, containment, mobility, or
//          24 snake/far-prime/massive/backgame tactical globals!).
//        - Pure Race (`contact_free`): [flags3, geom4, race6, race_extra8, pad3] = 24 floats,
//          skipping all 80 contact globals completely!
//        - Macro-Specialist routing (`n_cont_specs` in {1, 8, 20} + `n_race_specs` in {1, 2}):
//          default 8 balanced contact macro-specialists (3M-17M unique boards each, >92% within-turn
//          batch coherence) + 2 pure-race specialists (Short Race/Bearoff <=70 pips + Long Race >70 pips).
//   2. Board-Only Shared Sparse FP16 NNUE Stem + Dedicated L2-Resident AVX-VNNI INT8 Specialist Trunks:
//        - Evaluated ONCE per unique board regardless of how many cube branches (ND, DT, Beaver,
//          multi-ply recubes) are priced on that board!
//        - Trunks stored in per-channel symmetric INT8 and executed via hardware AVX-VNNI
//          `_mm256_dpbusd_epi32` (32 MACs/instruction, 4x L2 cache density vs FP32, with automatic
//          runtime CPUID detection and bit-exact standard AVX2 fallback for pre-VNNI CPUs).
//   3. Nonlinear Multiplicative Context-Factored ReGLU Head:
//        g(board, ctx) = ReLU(p_u(board) + c_u(ctx)) * (p_v(board) + c_v(ctx)) in R^G
//        e(board, ctx) = e_base(board) + W_egate * g(board, ctx) in R^E
//        v_raw         = sum_e softmax(Router(phase16, ctx))_e * e_e(board, ctx)
//      Prices each additional cube branch on an already-encoded board in ~55 nanoseconds!
#pragma once

#include "checker_halves.h"
#include "dcfn_v5_funnel.h"

#include <cstdint>
#include <cstring>

// GCC compiles `_mm256_dpbusd_avx_epi32` only where AVX-VNNI is enabled for the
// enclosing function.  The CPU build's flags (`-mavx2 -mfma -mf16c`) do NOT define
// __AVXVNNI__, so without this every GCC build -- the Linux production images and the
// manylinux wheels alike -- compiles the VNNI path out and always takes the bit-exact
// AVX2 fallback below.  Enabling the feature per-REGION around the INT8 kernels, rather
// than globally with -mavxvnni, keeps VNNI out of every other function in the
// translation unit, so no pre-VNNI CPU can reach a VNNI instruction emitted outside the
// `has_avx_vnni_runtime()` CPUID guard (e.g. one the autovectorizer chose on its own).
#if defined(BGBOT_DCFN_AVX2) && defined(__GNUC__) && !defined(__clang__) && !defined(__AVXVNNI__)
#include <cpuid.h>
#define BGBOT_DCFN_VNNI_PRAGMA 1
#endif

namespace bgbot {

struct DcfnV6Header {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 6;
    uint32_t flags = 11;          // bit0: has_outcomes78, bit1: has_cubeless6, bit2: fp16_trunks, bit3: int8_vnni_trunks
    uint32_t n_cont_specs = 12;   // Kc in {1, 8, 12, 20}
    uint32_t n_race_specs = 2;    // Kr in {1, 2}
    uint32_t cont_S = 192;        // Contact shared stem ReGLU width (pre-gate = 2*cont_S)
    uint32_t cont_B = 96;         // Contact specialist trunk width
    uint32_t cont_M = 128;        // Contact specialist block inner ReGLU width
    uint32_t cont_L = 2;          // Contact specialist block count
    uint32_t race_S = 128;        // Race shared stem ReGLU width (pre-gate = 2*race_S)
    uint32_t race_B = 64;         // Race specialist trunk width
    uint32_t race_M = 96;         // Race specialist block inner ReGLU width
    uint32_t race_L = 2;          // Race specialist block count
    uint32_t gate_dim = 32;       // Context-Factored ReGLU interaction width G (<= MAX_G)
    uint32_t n_experts = 16;      // E in {16, 32} Phase x Context bilinear value experts
    uint32_t router_hidden = 32;  // Rh (multiple of 16, <= MAX_RH)
};
static_assert(sizeof(DcfnV6Header) == 64, "DcfnV6Header must be 64 bytes");

namespace dcfn_v6 {

using dcfn_v4::AlignedBuf;
using dcfn_v4::PW;
using dcfn_v4::OUT_CLASSES;
using dcfn_v4::OUT_PADDED;
using dcfn_v4::CL_CLASSES;
using dcfn_v4::CL_PADDED;

static constexpr int EMB_VOCAB      = 808;
static constexpr int CONT_GLOB_DIM  = 112; // [flags3, geom4, bg80, onehot_regime20, pad5]
static constexpr int DEEP_EXTRA_DIM = 32;  // Deep-backgame-only O(1) timing/prime/escape/exit features
static constexpr int DEEP_GLOB_DIM  = CONT_GLOB_DIM + DEEP_EXTRA_DIM; // 144 (ONLY for v6.3 deep stems 14..19!)
static constexpr int MAX_GLOB_DIM   = DEEP_GLOB_DIM;
static constexpr int RACE_GLOB_DIM  = 24;  // [flags3, geom4, race6, race_extra8, pad3]
static constexpr int CTX_DIM        = 23;
static constexpr int PHASE_DIM      = 16;  // First 16 floats of glob112 == first 16 floats of v5 glob101!
static constexpr int ROUTER_IN      = PHASE_DIM + CTX_DIM; // 39
static constexpr int MAX_SPECS      = 48;
static constexpr int MAX_S          = 256;
static constexpr int MAX_S2         = 512; // 2,048 bytes (< 4,096B -> ZERO MSVC __chkstk page probes!)
static constexpr int MAX_B          = 192;
static constexpr int MAX_M          = 256;
static constexpr int MAX_M2         = 512;
static constexpr int MAX_L          = 4;
static constexpr int MAX_G          = 48;
static constexpr int MAX_G2         = 96;
static constexpr int MAX_E          = 32;
static constexpr int MAX_HEAD_OUT   = 144; // [p_u(G), p_v(G), e_base(E), z_cl6(6)+pad(10)] <= 144
static constexpr int MAX_RH         = 64;
static constexpr int CHUNK_V6       = 24;  // 4 full MR=6 tiles

inline bool detect_avx_vnni() {
#if defined(BGBOT_DCFN_AVX2)
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 7, 1);
    return (info[0] & (1 << 4)) != 0; // CPUID.(EAX=7,ECX=1):EAX[bit 4] = AVX-VNNI
#elif defined(BGBOT_DCFN_VNNI_PRAGMA)
    // The kernel pragmas do not define __AVXVNNI__ here. Query the guest CPU
    // at runtime, including the maximum supported subleaf of CPUID leaf 7.
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) || eax < 1) return false;
    __cpuid_count(7, 1, eax, ebx, ecx, edx);
    return (eax & (1u << 4)) != 0;  // AVX-VNNI
#elif defined(__AVXVNNI__)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

inline bool has_avx_vnni_runtime() {
    static const bool s_vnni = detect_avx_vnni();
    return s_vnni;
}

template <typename T>
struct AlignedPodBuf {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedPodBuf() = default;
    ~AlignedPodBuf() { reset(); }
    AlignedPodBuf(const AlignedPodBuf&) = delete;
    AlignedPodBuf& operator=(const AlignedPodBuf&) = delete;
    AlignedPodBuf(AlignedPodBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    AlignedPodBuf& operator=(AlignedPodBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        reset();
        if (n == 0) return;
        const size_t bytes = ((n * sizeof(T) + 63u) / 64u) * 64u;
#if defined(_MSC_VER)
        ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
        ptr = static_cast<T*>(p);
#endif
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
        count = n;
    }

    void reset() {
        if (ptr) {
#if defined(_MSC_VER)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            count = 0;
        }
    }
};

using AlignedBufU16 = AlignedPodBuf<uint16_t>;
using AlignedBufI8  = AlignedPodBuf<int8_t>;
using AlignedBufI32 = AlignedPodBuf<int32_t>;
using AlignedBufI16 = AlignedPodBuf<int16_t>;

inline float fp16_to_fp32_scalar(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 15 + 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            f = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

#if defined(BGBOT_DCFN_AVX2)
static inline __m256 load_fp16x8(const uint16_t* p) {
#if defined(_MSC_VER) || defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
#else
    alignas(32) float tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = fp16_to_fp32_scalar(p[i]);
    return _mm256_load_ps(tmp);
#endif
}

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
// Four input bytes `q + 128` for the INT8 kernels. AVX-VNNI multiplies them as they are and
// the sums start at `neg_col_sum128`, which takes the 128s back out. Plain AVX2 multiplies |q|
// by the weight with q's sign, which cannot saturate as both are within -127..127, and its sums
// start at zero. The results are the same.
template <bool UseVnni>
struct InputQuad {
    __m256i x, magnitude;

    explicit inline InputQuad(int32_t u4) : x(_mm256_set1_epi32(u4)) {
        if constexpr (!UseVnni) {
            x = _mm256_xor_si256(x, _mm256_set1_epi8(-128));
            magnitude = _mm256_abs_epi8(x);
        }
    }

    inline __m256i add(__m256i sum, __m256i w) const {
        if constexpr (UseVnni) {
#if defined(_MSC_VER) || defined(__AVXVNNI__) || defined(BGBOT_DCFN_VNNI_PRAGMA)
            return _mm256_dpbusd_avx_epi32(sum, x, w);
#endif
        }
        const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(w, x));
        return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }

    static inline __m256i start(const int32_t* neg_col_sum128) {
        if constexpr (UseVnni) return _mm256_load_si256(reinterpret_cast<const __m256i*>(neg_col_sum128));
        return _mm256_setzero_si256();
    }
};
#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC pop_options
#endif

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
// acc += a[2i]*b[2i] + a[2i+1]*b[2i+1] in 32-bit lanes (wrapping).
template <bool UseVnni>
static inline __m256i dpwssd_dispatch(__m256i acc, __m256i a, __m256i b) {
#if defined(_MSC_VER) || defined(__AVXVNNI__) || defined(BGBOT_DCFN_VNNI_PRAGMA)
    if constexpr (UseVnni) return _mm256_dpwssd_avx_epi32(acc, a, b);
#endif
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
}
#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC pop_options
#endif

// Dynamic per-row FP32 -> shifted-UINT8 (`q_i8 + 128 in [1..255]`) quantizer matching PyTorch `torch.round`
static inline float quantize_row_u8_avx2(const float* __restrict x, int K, uint8_t* __restrict u_out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    int k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k +  0));
        const __m256 a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k +  8));
        const __m256 a2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k + 16));
        const __m256 a3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k + 24));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));
    }
    for (; k < K; k += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k)));
    }
    const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    const __m128 m64  = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    const __m128 m32  = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    const float max_abs = _mm_cvtss_f32(m32);

    if (max_abs <= 1e-12f) {
        std::memset(u_out, 128, static_cast<size_t>(K));
        return 0.0f;
    }

    const float scale_x = max_abs * (1.0f / 127.0f);
    const float inv_x   = 127.0f / max_abs;
    const __m256 vinv   = _mm256_set1_ps(inv_x);
    const __m256i perm  = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    // |x| <= max_abs, so rounding lands in -127..127; flipping the sign bit adds 128.
    const __m256i flip_sign = _mm256_set1_epi8(-128);
    const auto quant = [&](int at) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + at), vinv)); };

    k = 0;
    for (; k + 32 <= K; k += 32) {
        const __m256i lo = _mm256_packs_epi32(quant(k), quant(k + 8));
        const __m256i hi = _mm256_packs_epi32(quant(k + 16), quant(k + 24));
        const __m256i q  = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(u_out + k), _mm256_xor_si256(q, flip_sign));
    }
    for (; k < K; k += 16) {
        const __m256i lo = _mm256_packs_epi32(quant(k), quant(k + 8));
        const __m256i q  = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, lo), perm);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(u_out + k), _mm256_castsi256_si128(_mm256_xor_si256(q, flip_sign)));
    }
    return scale_x;
}
#endif

static inline float quantize_row_u8_scalar(const float* __restrict x, int K, uint8_t* __restrict u_out) {
#if defined(BGBOT_DCFN_AVX2)
    return quantize_row_u8_avx2(x, K, u_out);
#else
    float max_abs = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float a = std::abs(x[k]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 1e-12f) {
        std::memset(u_out, 128, static_cast<size_t>(K));
        return 0.0f;
    }
    const float scale_x = max_abs * (1.0f / 127.0f);
    const float inv_x = 127.0f / max_abs;
    for (int k = 0; k < K; ++k) {
        const float v = std::clamp(std::nearbyint(x[k] * inv_x), -127.0f, 127.0f);
        u_out[k] = static_cast<uint8_t>(static_cast<int>(v) + 128);
    }
    return scale_x;
#endif
}

// Per-Channel Symmetric INT8 VNNI Packed Linear Layer (PW=16 outputs x 4-input k-quads = 64 bytes/step!)
struct PackedLinearInt8 {
    int K = 0;
    int M = 0;
    int K4 = 0;
    int npan = 0;
    AlignedBufI8  W_vnni;         // [npan][K/4][64] int8: lo 32B (8 outputs x 4 k) + hi 32B (8 outputs x 4 k)
    AlignedBufI32 neg_col_sum128; // [M] = -128 * sum_{k=0}^{K-1} W_i8[k, m] (folds +128 uint8 offset for free!)
    AlignedBuf    scale_w;        // [M] FP32
    AlignedBuf    bias;           // [M] FP32

    void pack_from_i8_km(int k_in, int m_out, const int8_t* w_km_i8, const float* sw_m, const float* b_m) {
        if ((k_in % 16) != 0 || (m_out % PW) != 0) {
            throw std::runtime_error("PackedLinearInt8 requires K % 16 == 0 and M % 16 == 0");
        }
        K = k_in;
        M = m_out;
        K4 = k_in / 4;
        npan = m_out / PW;
        W_vnni.allocate(static_cast<size_t>(npan) * static_cast<size_t>(K4) * 64u);
        neg_col_sum128.allocate(static_cast<size_t>(M));
        scale_w.allocate(static_cast<size_t>(M));
        bias.allocate(static_cast<size_t>(M));
        std::memcpy(scale_w.ptr, sw_m, static_cast<size_t>(M) * sizeof(float));
        if (b_m) std::memcpy(bias.ptr, b_m, static_cast<size_t>(M) * sizeof(float));

        for (int m = 0; m < M; ++m) {
            int32_t csum = 0;
            for (int k = 0; k < K; ++k) {
                const int32_t w = w_km_i8[static_cast<size_t>(k) * M + m];
                if (w == -128) throw std::runtime_error("PackedLinearInt8 requires weights within -127..127");
                csum += w;
            }
            neg_col_sum128.ptr[m] = -128 * csum;
        }

        for (int p = 0; p < npan; ++p) {
            int8_t* pan_dst = W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(K4) * 64u;
            const int m0 = p * PW;
            for (int k4 = 0; k4 < K4; ++k4) {
                int8_t* step_dst = pan_dst + static_cast<size_t>(k4) * 64u;
                for (int u = 0; u < 8; ++u) {
                    for (int j = 0; j < 4; ++j) {
                        step_dst[u * 4 + j]      = w_km_i8[static_cast<size_t>(4 * k4 + j) * M + (m0 + u)];
                        step_dst[32 + u * 4 + j] = w_km_i8[static_cast<size_t>(4 * k4 + j) * M + (m0 + 8 + u)];
                    }
                }
            }
        }
    }

    void pack_from_fp16_km(int k_in, int m_out, const uint16_t* w_km_f16, const float* b_m_f32) {
        std::vector<float> wf(static_cast<size_t>(k_in) * static_cast<size_t>(m_out));
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = fp16_to_fp32_scalar(w_km_f16[i]);
        std::vector<float> sw(static_cast<size_t>(m_out), 1.0f / 127.0f);
        std::vector<int8_t> wi8(wf.size(), 0);
        for (int m = 0; m < m_out; ++m) {
            float wmax = 1e-8f;
            for (int k = 0; k < k_in; ++k) {
                wmax = std::max(wmax, std::abs(wf[static_cast<size_t>(k) * m_out + m]));
            }
            sw[static_cast<size_t>(m)] = wmax * (1.0f / 127.0f);
            const float inv = 127.0f / wmax;
            for (int k = 0; k < k_in; ++k) {
                const float q = std::clamp(std::nearbyint(wf[static_cast<size_t>(k) * m_out + m] * inv), -127.0f, 127.0f);
                wi8[static_cast<size_t>(k) * m_out + m] = static_cast<int8_t>(static_cast<int>(q));
            }
        }
        pack_from_i8_km(k_in, m_out, wi8.data(), sw.data(), b_m_f32);
    }
};

// Map fine-grained Stage-12 contact regime `h20 in 0..19` (+ optional `race_lead = op >= rp` for 32-spec)
// to Specialist `0 .. n_cont_specs - 1`!
static constexpr int k_spec32_to_h20[32] = {
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16, 17, 18, 19
};

static constexpr int k_spec35_to_h20[35] = {
    0, 0, 1, 1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 2, 13, 14, 15, 16,
    17, 17, // 29=cont_escaper, 30=cont_container
    18, 18, // 31=snake_trapped, 32=snake_holder
    19, 19  // 33=massive_frontrunner, 34=massive_backgamer
};

// Which side of a deep backgame (`h20 in {17, 18, 19}`) is on roll:
//   0: escaper (containment) / trapped runner (snake) / front-runner (massive)
//   1: container (containment) / prime-holder (snake) / backgamer (massive)
inline int deep_bg_role(const CheckerHalf& roller, const CheckerHalf& other, int h20) {
    bool ours, theirs;
    if (h20 == 17) {
        ours = is_containment_escaper(other, roller);
        theirs = is_containment_escaper(roller, other);
    } else if (h20 == 18) {
        ours = holds_snake(roller, other);
        theirs = holds_snake(other, roller);
    } else {
        ours = roller.pips > other.pips && has_massive_structure(roller);
        theirs = other.pips > roller.pips && has_massive_structure(other);
    }
    return ours != theirs ? ours : roller.pips > other.pips;
}

// 32 tactical features of the deep-backgame stems (specs 29..34). The two sides
// alternate, the roller first.
inline void compute_deep_bg_extra32(const CheckerHalf& roller, const CheckerHalf& other, int true_h20,
                                    float* __restrict out32) {
    using halves_detail::popcount;
    float runway[2];
    int outer_spares[2], home_spares[2];
    for (int side = 0; side < 2; ++side) {
        const CheckerHalf& h = side ? other : roller;
        const CheckerHalf& enemy = side ? roller : other;
        int outer_pips = 0, outer = 0;
        for (int i = 6; i < 18; ++i) { outer += h.n[i]; outer_pips += h.n[i] * (i + 1); }
        outer_spares[side] = outer - 2 * popcount(h.made & 0x3ffc0u);
        home_spares[side] = 0;
        for (int i = 2; i < 6; ++i) home_spares[side] += std::max(h.n[i] - 2, 0);
        const int buried = h.n[0] + h.n[1];
        int longest = 0;
        for (uint32_t m = h.made; m; m &= m >> 1) ++longest;
        // The other side's prime is scanned from the roller's end of the board.
        const auto prime = far_prime(h);
        const int low = side ? prime.last_low : prime.low;
        const bool long_prime = prime.length >= 4;
        runway[side] = std::clamp(static_cast<float>(outer_pips + 6 * home_spares[side] - 4 * buried) / 120.0f, -1.0f, 2.5f);
        out32[0 + side] = std::min(2.0f, static_cast<float>(outer_pips) / 150.0f);
        out32[2 + side] = static_cast<float>(home_spares[side]) / 10.0f;
        out32[4 + side] = static_cast<float>(outer_spares[side]) / 10.0f;
        out32[6 + side] = static_cast<float>(buried) / 10.0f;
        out32[8 + side] = runway[side];
        out32[13 + side] = static_cast<float>(prime.length) / 6.0f;
        out32[15 + side] = static_cast<float>(longest) / 6.0f;
        out32[17 + side] = long_prime ? static_cast<float>(low) / 24.0f : 0.0f;
        out32[20 - side] = long_prime ? static_cast<float>(checkers_from(enemy, 25 - low)) / 6.0f : 0.0f;
        out32[21 + side] = static_cast<float>(popcount(h.made >> 18)) / 4.0f;
        out32[23 + side] = static_cast<float>(h.back) / 10.0f;
        out32[25 + side] = static_cast<float>(15 - h.on) / 15.0f;
        out32[27 + side] = static_cast<float>(popcount(h.made & 0x3fu)) / 6.0f;
    }
    out32[10] = runway[0] - runway[1];
    for (int side = 0; side < 2; ++side) out32[11 + side] = outer_spares[side] == 0 && home_spares[side] <= 2 ? 1.0f : 0.0f;
    for (int k = 0; k < 3; ++k) out32[29 + k] = true_h20 == 17 + k ? 1.0f : 0.0f;
}

inline int map_contact20_to_spec(int h20, int n_cont_specs, bool race_lead = false, bool early_stage = false, int deep_role = 0) {
    const int c20 = std::clamp(h20, 0, 19);
    if (n_cont_specs <= 1) return 0;
    if (n_cont_specs == 35) {
        if (c20 >= 17) return 29 + (c20 - 17) * 2 + (deep_role ? 1 : 0);
        static constexpr int k_h20_base35[17] = {
            0, 2, 24, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
            25, 26, 27, 28
        };
        static constexpr int k_h20_split35[17] = {
            1, 1, 0, 2, 1, 1, 2, 2, 2, 2, 1, 2, 2,
            0, 0, 0, 0
        };
        const int mode = k_h20_split35[c20];
        const int off = (mode == 1) ? (race_lead ? 1 : 0) : ((mode == 2) ? (early_stage ? 1 : 0) : 0);
        return k_h20_base35[c20] + off;
    }
    if (n_cont_specs == 32) {
        static constexpr int k_h20_base32[20] = {
            0, 2, 24, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22,
            25, 26, 27, 28, 29, 30, 31
        };
        // 1 = split by race_lead (op >= rp) for pip-balanced regimes {0,1,4,5,10}
        // 2 = split by game stage (rp + op >= 215) for pip-asymmetric regimes {3,6,7,8,9,11,12}
        // 0 = unsplit (small/rare regimes {2, 13..19})
        static constexpr int k_h20_split32[20] = {
            1, 1, 0, 2, 1, 1, 2, 2, 2, 2, 1, 2, 2,
            0, 0, 0, 0, 0, 0, 0
        };
        const int mode = k_h20_split32[c20];
        const int off = (mode == 1) ? (race_lead ? 1 : 0) : ((mode == 2) ? (early_stage ? 1 : 0) : 0);
        return k_h20_base32[c20] + off;
    }
    if (n_cont_specs >= 20) return std::clamp(c20, 0, n_cont_specs - 1);
    if (n_cont_specs == 16) {
        static constexpr int k_h20_to_macro16[20] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
            13, 13, 13, 13, // 13..16: 2-anchor backgames (5.9M)
            14,             // 17: containment (3.2M)
            15, 15          // 18..19: snake + massive (3.1M)
        };
        return k_h20_to_macro16[c20];
    }
    if (n_cont_specs == 12) {
        static constexpr int k_h20_to_macro12[20] = {
            0,          // 0: racing_vs_racing (6.0M)
            1, 2, 2,    // 1: rac_vs_att (->1), 2: rac_vs_pri (->2), 3: rac_vs_anc (->2)
            1, 3, 4, 5, // 4: att_vs_rac (->1), 5: att_vs_att (->3), 6: att_vs_pri (->4), 7: att_vs_anc (->5)
            6, 4, 7,    // 8: pri_vs_rac (->6), 9: pri_vs_att (->4), 10: pri_vs_pri/anc (->7)
            8, 8,       // 11: anc_vs_rac (->8), 12: anc_vs_att (->8)
            9, 9, 9, 9, // 13..16: 2-anchor backgames (bg_deep, bg_middle, bg_double, bg_p3: 5.9M)
            10,         // 17: containment (3.2M)
            11, 11      // 18..19: snake + massive (3.1M)
        };
        return k_h20_to_macro12[c20];
    }
    if (n_cont_specs == 8) {
        static constexpr int k_h20_to_macro8[20] = {
            0,          // 0: racing_vs_racing
            1, 2, 2,    // 1: rac_vs_att (->1), 2: rac_vs_pri (->2), 3: rac_vs_anc (->2)
            1, 1, 3, 2, // 4: att_vs_rac (->1), 5: att_vs_att (->1), 6: att_vs_pri (->3), 7: att_vs_anc (->2)
            3, 3, 4,    // 8: pri_vs_rac (->3), 9: pri_vs_att (->3), 10: pri_vs_pri/anc (->4)
            4, 4,       // 11: anc_vs_rac (->4), 12: anc_vs_att (->4)
            5, 5, 5, 5, // 13..16: 2-anchor backgames (bg_deep, bg_middle, bg_double, bg_p3)
            6,          // 17: containment
            7, 7        // 18..19: snake + massive
        };
        return k_h20_to_macro8[c20];
    }
    return std::clamp((c20 * n_cont_specs) / 20, 0, n_cont_specs - 1);
}

// Fourteen pure-race globals: compute_race6_globals() and compute_race_extra8_v4().
inline void encode_race14(const CheckerHalf& p, const CheckerHalf& o, float* __restrict out14) {
    using halves_detail::Weights;
    // Squared points, split into two bytes.
    static constexpr auto split_squares = [](int divisor, bool high) {
        Weights w{};
        for (int i = 0; i < 25; ++i) {
            const int square = (i + 1) * (i + 1);
            w[i] = static_cast<int8_t>(high ? square / divisor : square % divisor);
        }
        return w;
    };
    static constexpr Weights squares_low = split_squares(64, false), squares_high = split_squares(64, true);
    const auto moment = [](const CheckerHalf& h) {
        if (h.on <= 0) return 0.0f;
        const int squares = halves_detail::dot(h, squares_low) + 64 * halves_detail::dot(h, squares_high);
        return static_cast<float>(squares) - static_cast<float>(h.pips * h.pips) / static_cast<float>(h.on);
    };
    out14[0] = static_cast<float>(p.pips) * (1.0f / 200.0f);
    out14[1] = static_cast<float>(o.pips) * (1.0f / 200.0f);
    out14[2] = static_cast<float>(o.pips - p.pips) * (1.0f / 100.0f);
    out14[3] = static_cast<float>(o.pips - p.pips) / static_cast<float>(p.pips + o.pips + 10);
    out14[4] = moment(p) * (1.0f / 400.0f);
    out14[5] = moment(o) * (1.0f / 400.0f);
    out14[6] = static_cast<float>(15 - p.on) * (1.0f / 15.0f);
    out14[7] = static_cast<float>(15 - o.on) * (1.0f / 15.0f);
    out14[8] = static_cast<float>((o.on + 1) / 2 - (p.on + 1) / 2) * 0.25f;
    out14[9] = (p.on & 1) ? 0.5f : -0.5f;
    out14[10] = (o.on & 1) ? 0.5f : -0.5f;
    out14[11] = static_cast<float>(halves_detail::top_point(p.occupied)) * (1.0f / 12.0f);
    out14[12] = static_cast<float>(halves_detail::top_point(o.occupied)) * (1.0f / 12.0f);
    out14[13] = static_cast<float>((o.on - o.home) - (p.on - p.home)) * (1.0f / 15.0f);
}

// No checker of either side has one of the other's still to pass.
inline bool contact_free(const CheckerHalves& halves) {
    const auto rear = [](const CheckerHalf& h) { return h.bar() ? 25 : halves_detail::top_point(h.occupied); };
    return rear(halves.player) + rear(halves.opponent) < 25;
}

inline int race_spec(const CheckerHalves& halves, int n_cont_specs, int n_race_specs) {
    if (n_race_specs <= 1) return n_cont_specs;
    return std::max(halves.player.pips, halves.opponent.pips) <= 70 ? n_cont_specs : n_cont_specs + 1;
}

inline int contact_spec(const CheckerHalves& halves, int h20, int n_cont_specs) {
    const CheckerHalf& mover = halves.player;
    const CheckerHalf& roller = halves.opponent;
    const int role = (n_cont_specs == 35 && h20 >= 17) ? deep_bg_role(roller, mover, h20) : 0;
    return map_contact20_to_spec(h20, n_cont_specs, mover.pips >= roller.pips, mover.pips + roller.pips >= 215, role);
}

// With no contact left, true when a side to be backgammoned always gets its
// checkers out of the winner's home board first. Every roll does at least as
// much as 2-1, so `turns` turns supply that many ones and twos. A checker on the
// loser's point 18 + s is s steps from out. The winner bears off at most four per roll.
inline bool always_escapes_backgammon(const CheckerHalf& loser, int winner_checkers, bool winner_rolls) {
    const int turns = (winner_checkers + 3) / 4 - (winner_rolls ? 1 : 0);
    int twos = 0, ones = 0;
    for (int s = 1; s <= 6; ++s) { twos += loser.n[17 + s] * (s / 2); ones += loser.n[17 + s] * (s % 2); }
    if (ones > turns) return twos + ones - turns <= turns;  // a two covers a one
    return 2 * (twos - turns) <= turns - ones;              // two ones cover a two
}

// Routes the board left by the mover (`halves.player`; the opponent is on roll) to its
// specialist and writes the stem's globals: CONT_GLOB_DIM floats for a contact
// position, DEEP_GLOB_DIM for specs 29..34 and RACE_GLOB_DIM for a pure race.
// `pinned` fixes the regime (0..19) or, from 100, the specialist.
inline int classify_and_encode_v6(const CheckerHalves& halves,
                                  bool& out_contact_free,
                                  float* __restrict glob,
                                  ridge_detail::OutcomeLimits* out_lim = nullptr,
                                  int n_cont_specs = 8,
                                  int n_race_specs = 2,
                                  int pinned = -1,
                                  int* out_regime20 = nullptr)
{
    const CheckerHalf& mover = halves.player;
    const CheckerHalf& roller = halves.opponent;
    const bool race = out_contact_free = contact_free(halves);
    ridge_detail::OutcomeLimits lim{};
    lim.player_off = 15 - roller.on;
    lim.opponent_off = 15 - mover.on;
    lim.max_win = lim.opponent_off ? 1.f : (race && !mover.back ? 2.f : 3.f);
    lim.max_loss = lim.player_off ? 1.f : (race && !roller.back ? 2.f : 3.f);
    if (out_lim) {
        *out_lim = lim;
        // Equities keep the plain limits. Capping them here would only make
        // different plays tie.
        if (race && (lim.max_win > 2.f || lim.max_loss > 2.f)) {
            out_lim->no_backgammon_win = always_escapes_backgammon(mover, roller.on, true);
            out_lim->no_backgammon_loss = always_escapes_backgammon(roller, mover.on, false);
        }
    }

    glob[0] = race ? 1.0f : 0.0f;
    glob[1] = (roller.on & 1) ? 1.0f : 0.0f;
    glob[2] = (mover.on & 1) ? 1.0f : 0.0f;
    glob[3] = 0.5f * (lim.max_win - 1.0f);
    glob[4] = 0.5f * (lim.max_loss - 1.0f);
    glob[5] = 0.01f * static_cast<float>(mover.pips - roller.pips);
    glob[6] = 0.005f * static_cast<float>(mover.pips + roller.pips - 200);

    if (race) {
        if (out_regime20) *out_regime20 = -1;
        encode_race14(mover, roller, glob + 7);
        std::memset(glob + 21, 0, (RACE_GLOB_DIM - 21) * sizeof(float));
        return race_spec(halves, n_cont_specs, n_race_specs);
    }

    encode_contact_bg80(halves, glob + 7);
    std::memset(glob + 87, 0, (CONT_GLOB_DIM - 87) * sizeof(float));
    // A pinned deep specialist still sees the position's own regime.
    const int pinned_spec = pinned >= 100 ? std::clamp(pinned - 100, 0, n_cont_specs - 1) : -1;
    int h20;
    if (pinned_spec >= 0 && !(n_cont_specs == 35 && pinned_spec >= 29)) {
        h20 = n_cont_specs == 35 ? k_spec35_to_h20[pinned_spec]
            : n_cont_specs == 32 ? k_spec32_to_h20[pinned_spec] : std::clamp(pinned_spec, 0, 19);
    } else {
        h20 = pinned >= 0 && pinned < 20 ? pinned : contact_regime20(halves);
    }
    if (out_regime20) *out_regime20 = h20;
    glob[87 + h20] = 1.0f;
    const int spec = pinned_spec >= 0 ? pinned_spec : contact_spec(halves, h20, n_cont_specs);
    if (n_cont_specs == 35 && spec >= 29) compute_deep_bg_extra32(roller, mover, h20, glob + CONT_GLOB_DIM);
    return spec;
}

inline int classify_v6_regime(const Board& post_b, int n_cont_specs = 8, int n_race_specs = 2) {
    CheckerHalves halves;
    split_checkers(post_b, halves);
    return contact_free(halves) ? race_spec(halves, n_cont_specs, n_race_specs)
                                : contact_spec(halves, contact_regime20(halves), n_cont_specs);
}

struct SpecialistV6 {
    int S = 0, B = 0, M = 0, L = 0, F = 0, G = 0, E = 0, Rh = 0;
    int head_out = 0; // 2*G + E + 16

    PackedLinearInt8 proj_h0;          // [S -> B] INT8 VNNI
    PackedLinearInt8 blk_up[MAX_L];    // [B -> 2*M] INT8 VNNI
    PackedLinearInt8 blk_dn[MAX_L];    // [M -> B] INT8 VNNI
    PackedLinearInt8 head_board;       // [S+B -> 2*G + E + 16] INT8 VNNI

    AlignedBuf U_ctx_uv;               // [23][2*G] FP32
    AlignedBuf b_ctx_uv;               // [2*G] FP32
    AlignedBuf W_g2;                   // [G][2*G] FP32 (optional residual ctx-gated layer, flags bit 4)
    AlignedBuf U_ctx_uv2;              // [23][2*G] FP32
    AlignedBuf b_ctx_uv2;              // [2*G] FP32
    AlignedBuf W_egate;                // [G][E] FP32
    AlignedBuf W_r1;                   // [39][Rh] FP32 (rows 0..15 = phase16, rows 16..38 = ctx23)
    AlignedBuf b_r1;                   // [Rh] FP32
    AlignedBuf W_r2;                   // [Rh][E] FP32
    AlignedBuf b_r2;                   // [E] FP32

    AlignedBuf    W_out78_gec;         // [G + E + 6][OUT_PADDED] (reads [g(G), e(E), z_cl6(6)])
    AlignedBuf W_out78_ctx;            // [23][OUT_PADDED] FP32
    AlignedBuf b_out78;                // [OUT_PADDED] FP32
};

// Board-only summary produced ONCE per unique board!
struct BoardSummaryV6 {
    int16_t spec_id = 0;
    ridge_detail::OutcomeLimits limits{};
    alignas(32) float phase16[PHASE_DIM]{};
    alignas(32) float head_buf[MAX_HEAD_OUT]{}; // [p_u(G), p_v(G), e_base(E), z_cl6(6)+pad(10)]
};

// Lazy per-specialist TLS context cache!
struct CompiledSpecCtxV6 {
    alignas(32) float c_uv[MAX_G2]{};            // [c_u(G), c_v(G)]
    alignas(32) float c_uv2[MAX_G2]{};           // [c_u2(G), c_v2(G)] when has_ctx_res2
    alignas(32) float r_ctx_b[MAX_RH]{};         // W_r1_ctx^T ctx23 + b_r1
    alignas(32) float out78_ctx_b[OUT_PADDED]{}; // W_out78_ctx^T ctx23 + b_out78
};

struct CompiledCtxV6 {
    uint64_t cache_key = 0;
    CubeInfo cached_ci{};
    bool cached_ica = false;
    bool has_mask_cache = false;
    uint64_t spec_val_mask = 0;
    uint64_t spec_out_mask = 0;
    alignas(32) float ctx23[CTX_DIM]{};
    uint8_t mask78_cache[9][OUT_PADDED]{};
    CompiledSpecCtxV6 specs[MAX_SPECS]{};
};

struct SharedStem;

// What a stem reads from a board. Every checker count is a token, an index into one of
// 28 groups of embedding rows (24 points, both bars, both borne-off counts); the globals
// are in fixed point.
struct StemInputs {
    static constexpr int ONE = 4096;   // fixed-point 1.0, saturating at eight
    static constexpr int GROUPS = 28;
    alignas(32) uint8_t token[32];
    alignas(32) int16_t glob[MAX_GLOB_DIM];

    static constexpr int row_base(int g) { return g < 24 ? 31 * g : 744 + 16 * (g - 24); }
    static constexpr int empty_token(int g) { return g < 24 ? 15 : 0; }

    void set_board(const Board& b) {
#if defined(BGBOT_DCFN_AVX2)
        const auto points = [&](int i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.data() + i)); };
        const __m256i zero = _mm256_setzero_si256();
        const __m256i s = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(
            _mm256_packs_epi32(points(1), points(9)), _mm256_packs_epi32(points(17), zero)),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        const int mine = b[25] + halves_detail::byte_sum(_mm256_max_epi8(s, zero));
        const int theirs = b[0] + halves_detail::byte_sum(_mm256_max_epi8(_mm256_sub_epi8(zero, s), zero));
        const __m256i fifteen = _mm256_setr_epi64x(0x0f0f0f0f0f0f0f0f, 0x0f0f0f0f0f0f0f0f, 0x0f0f0f0f0f0f0f0f, 0);
        const uint32_t rest = static_cast<uint32_t>(b[25]) | static_cast<uint32_t>(b[0]) << 8 |
                              static_cast<uint32_t>(15 - mine) << 16 | static_cast<uint32_t>(15 - theirs) << 24;
        _mm256_store_si256(reinterpret_cast<__m256i*>(token),
                           _mm256_or_si256(_mm256_add_epi8(s, fifteen), _mm256_setr_epi64x(0, 0, 0, rest)));
#else
        int mine = b[25], theirs = b[0];
        std::memset(token, 0, sizeof(token));
        for (int i = 0; i < 24; ++i) {
            mine += std::max(b[i + 1], 0);
            theirs -= std::min(b[i + 1], 0);
            token[i] = static_cast<uint8_t>(b[i + 1] + 15);
        }
        token[24] = static_cast<uint8_t>(b[25]);
        token[25] = static_cast<uint8_t>(b[0]);
        token[26] = static_cast<uint8_t>(15 - mine);
        token[27] = static_cast<uint8_t>(15 - theirs);
#endif
    }

    // Groups whose tokens differ, one bit each.
    static uint32_t changed(const uint8_t* a, const uint8_t* b) {
#if defined(BGBOT_DCFN_AVX2)
        return ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)))));
#else
        uint32_t m = 0;
        for (int g = 0; g < GROUPS; ++g) m |= static_cast<uint32_t>(a[g] != b[g]) << g;
        return m;
#endif
    }

    // Rounds `n` globals, a multiple of eight, and clears the rest of the last 16.
    void set_glob(const float* g, int n) {
#if defined(BGBOT_DCFN_AVX2)
        const __m256 one = _mm256_set1_ps(static_cast<float>(ONE));
        for (int k = 0; k < n; k += 16) {
            const __m256i lo = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(g + k), one));
            const __m256i hi = k + 8 < n ? _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(g + k + 8), one)) : _mm256_setzero_si256();
            _mm256_store_si256(reinterpret_cast<__m256i*>(glob + k), _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xd8));
        }
#else
        for (int k = 0; k < n; ++k)
            glob[k] = static_cast<int16_t>(std::nearbyint(std::clamp(g[k] * ONE, -32768.0f, 32767.0f)));
        for (int k = n; k % 16; ++k) glob[k] = 0;
#endif
    }
};

// Sparse board stem. The file stores FP16 rows; compile() turns them into 16-bit
// fixed point, so 32-bit accumulators are exact: a board reached from another one by
// adding only the rows that differ gets the same result as a full sum.
struct SharedStem {
    int S = 0;
    int S2 = 0;
    int glob_dim = 0;
    AlignedBufU16 E_808;       // [808][2*S] FP16, as loaded (released by compile)
    AlignedBufU16 W_glob;      // [glob_dim][2*S] FP16, as loaded (released by compile)
    AlignedBuf b_stem;         // [2*S] FP32
    AlignedBufI16 rows;        // [808 + glob_dim][2*S], see lane_order
    AlignedBufI32 bias;        // [2*S] in accumulator units
    AlignedBuf scale;          // [2*S] value of one accumulator unit
    AlignedBuf gain;           // [S] scale[j] * scale[S + j]
    bool vnni = has_avx_vnni_runtime();

    static constexpr int ONE = StemInputs::ONE;

    // Rows of one accumulation and their fixed-point factors.
    struct RowList {
        static constexpr int CAPACITY = 2 * StemInputs::GROUPS + MAX_GLOB_DIM + 2;
        int n = 0;
        int32_t at[CAPACITY];      // offset into `rows`
        alignas(4) int16_t x[CAPACITY];
        inline void add(int offset, int value) { at[n] = offset; x[n++] = static_cast<int16_t>(value); }
    };

    // Rows are combined in pairs by an in-lane unpack. Storing the middle two quarters
    // of every 16 channels swapped leaves the 32-bit results in natural order.
    static inline int lane_order(int m) {
#if defined(BGBOT_DCFN_AVX2)
        const int q = (m >> 2) & 3;
        return (q == 1) ? m + 4 : ((q == 2) ? m - 4 : m);
#else
        return m;
#endif
    }

    void compile() {
        if (S % 32 != 0) throw std::runtime_error("Shared stem width must be a multiple of 32");
        const int n_rows = EMB_VOCAB + glob_dim;
        rows.allocate(static_cast<size_t>(n_rows) * S2);
        bias.allocate(static_cast<size_t>(S2));
        scale.allocate(static_cast<size_t>(S2));
        gain.allocate(static_cast<size_t>(S));
        for (int m = 0; m < S2; ++m) {
            auto weight = [&](int r) {
                return fp16_to_fp32_scalar(r < EMB_VOCAB ? E_808.ptr[static_cast<size_t>(r) * S2 + m]
                                                         : W_glob.ptr[static_cast<size_t>(r - EMB_VOCAB) * S2 + m]);
            };
            // Each weight must fit 16 bits and the finished sum 31 bits. Partial sums
            // may wrap. One row per embedding group, plus globals up to two.
            float peak = 1e-12f, range = std::abs(b_stem.ptr[m]);
            for (int r = 0; r < EMB_VOCAB;) {
                float group = 0.0f;
                for (const int end = r + (r < 744 ? 31 : 16); r < end; ++r) group = std::max(group, std::abs(weight(r)));
                peak = std::max(peak, group);
                range += group;
            }
            for (int r = EMB_VOCAB; r < n_rows; ++r) {
                peak = std::max(peak, std::abs(weight(r)));
                range += 2.0f * std::abs(weight(r));
            }
            const float unit = std::max(peak / 32767.0f, range / static_cast<float>((1LL << 31) / ONE));
            const int col = lane_order(m);
            for (int r = 0; r < n_rows; ++r) {
                rows.ptr[static_cast<size_t>(r) * S2 + col] = static_cast<int16_t>(std::lround(weight(r) / unit));
            }
            scale.ptr[m] = unit * (1.0f / ONE);
            bias.ptr[m] = static_cast<int32_t>(std::lround(b_stem.ptr[m] / scale.ptr[m]));
        }
        for (int j = 0; j < S; ++j) gain.ptr[j] = scale.ptr[j] * scale.ptr[S + j];
        E_808.reset();
        W_glob.reset();
    }

    // The rows of `in`, or only their differences from `base`.
    inline void list_rows(const StemInputs& in, const StemInputs* base, RowList& list) const {
        static constexpr auto k_empty = [] {
            std::array<uint8_t, 32> t{};
            for (int g = 0; g < StemInputs::GROUPS; ++g) t[g] = static_cast<uint8_t>(StemInputs::empty_token(g));
            return t;
        }();
        static constexpr auto k_base = [] {
            std::array<int32_t, 32> t{};
            for (int g = 0; g < StemInputs::GROUPS; ++g) t[g] = StemInputs::row_base(g);
            return t;
        }();
        list.n = 0;
        const uint8_t* from = base ? base->token : k_empty.data();
        // An empty group has no row.
        for (uint32_t m = StemInputs::changed(in.token, from); m; m &= m - 1u) {
            const int g = dcfn_v4::ctz32(m);
            if (from[g] != k_empty[g]) list.add((k_base[g] + from[g]) * S2, -ONE);
            if (in.token[g] != k_empty[g]) list.add((k_base[g] + in.token[g]) * S2, ONE);
        }
        int k = 0;
#if defined(BGBOT_DCFN_AVX2)
        for (; k < glob_dim; k += 16) {
            __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(in.glob + k));
            if (base) v = _mm256_subs_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(base->glob + k)));
            uint32_t nz = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, _mm256_setzero_si256()))) & 0x55555555u;
            if (nz == 0) continue;
            alignas(32) int16_t x[16];
            _mm256_store_si256(reinterpret_cast<__m256i*>(x), v);
            for (; nz; nz &= nz - 1) {
                const int i = dcfn_v4::ctz32(nz) >> 1;
                list.add((EMB_VOCAB + k + i) * S2, x[i]);
            }
        }
#else
        for (; k < glob_dim; ++k) {
            const int v = std::clamp(in.glob[k] - (base ? base->glob[k] : 0), -32768, 32767);
            if (v != 0) list.add((EMB_VOCAB + k) * S2, v);
        }
#endif
    }

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
    // For each board: base + sum x * row, written as 2*S accumulators or, gated, as the S
    // products relu(u) * v in FP32. A tile of channels is finished for every board
    // before the next, so the boards of a node share the rows it brings into L1.
    template <bool Gated, bool UseVnni>
    inline void accumulate(int n_boards, const int32_t* const* bases, RowList* lists, void* const* outs) const {
#if defined(BGBOT_DCFN_AVX2)
        for (int b = 0; b < n_boards; ++b) if (lists[b].n & 1) lists[b].add(0, 0);
        for (int m = 0; m < S; m += 32) {
            for (int b = 0; b < n_boards; ++b) {
                const int32_t* base = bases[b] + m;
                const RowList& list = lists[b];
                const auto start = [&](int j) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + j)); };
                __m256i u0 = start(0), u1 = start(8), u2 = start(16), u3 = start(24);
                __m256i v0 = start(S), v1 = start(S + 8), v2 = start(S + 16), v3 = start(S + 24);
                const int16_t* tile = rows.ptr + m;
                for (int i = 0; i < list.n; i += 2) {
                    int32_t pair;
                    std::memcpy(&pair, list.x + i, sizeof(pair));
                    const __m256i x = _mm256_set1_epi32(pair);
                    const int16_t* p = tile + list.at[i];
                    const int16_t* q = tile + list.at[i + 1];
                    const auto load = [](const int16_t* a) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(a)); };
                    __m256i ra = load(p), rb = load(q);
                    u0 = dpwssd_dispatch<UseVnni>(u0, _mm256_unpacklo_epi16(ra, rb), x);
                    u1 = dpwssd_dispatch<UseVnni>(u1, _mm256_unpackhi_epi16(ra, rb), x);
                    ra = load(p + 16); rb = load(q + 16);
                    u2 = dpwssd_dispatch<UseVnni>(u2, _mm256_unpacklo_epi16(ra, rb), x);
                    u3 = dpwssd_dispatch<UseVnni>(u3, _mm256_unpackhi_epi16(ra, rb), x);
                    ra = load(p + S); rb = load(q + S);
                    v0 = dpwssd_dispatch<UseVnni>(v0, _mm256_unpacklo_epi16(ra, rb), x);
                    v1 = dpwssd_dispatch<UseVnni>(v1, _mm256_unpackhi_epi16(ra, rb), x);
                    ra = load(p + S + 16); rb = load(q + S + 16);
                    v2 = dpwssd_dispatch<UseVnni>(v2, _mm256_unpacklo_epi16(ra, rb), x);
                    v3 = dpwssd_dispatch<UseVnni>(v3, _mm256_unpackhi_epi16(ra, rb), x);
                }
                if constexpr (Gated) {
                    float* out = static_cast<float*>(outs[b]) + m;
                    const __m256i zero = _mm256_setzero_si256();
                    const auto gate = [&](int j, __m256i u, __m256i v) {
                        const __m256 p = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_max_epi32(u, zero)), _mm256_cvtepi32_ps(v));
                        _mm256_storeu_ps(out + j, _mm256_mul_ps(p, _mm256_load_ps(gain.ptr + m + j)));
                    };
                    gate(0, u0, v0); gate(8, u1, v1); gate(16, u2, v2); gate(24, u3, v3);
                } else {
                    int32_t* out = static_cast<int32_t*>(outs[b]) + m;
                    const auto store = [&](int j, __m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j), v); };
                    store(0, u0); store(8, u1); store(16, u2); store(24, u3);
                    store(S, v0); store(S + 8, v1); store(S + 16, v2); store(S + 24, v3);
                }
            }
        }
#else
        for (int b = 0; b < n_boards; ++b) {
            // Unsigned arithmetic, because partial sums may wrap.
            uint32_t acc[MAX_S2];
            for (int m = 0; m < S2; ++m) acc[m] = static_cast<uint32_t>(bases[b][m]);
            for (int i = 0; i < lists[b].n; ++i) {
                const int16_t* w = rows.ptr + lists[b].at[i];
                const int32_t x = lists[b].x[i];
                for (int m = 0; m < S2; ++m) acc[m] += static_cast<uint32_t>(x * w[m]);
            }
            for (int m = 0; m < (Gated ? S : S2); ++m) {
                const int32_t a = static_cast<int32_t>(acc[m]);
                if constexpr (Gated) {
                    static_cast<float*>(outs[b])[m] = static_cast<float>(std::max(0, a)) *
                        static_cast<float>(static_cast<int32_t>(acc[S + m])) * gain.ptr[m];
                } else {
                    static_cast<int32_t*>(outs[b])[m] = a;
                }
            }
        }
#endif
    }
#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC pop_options
#endif

    template <bool Gated>
    inline void run(int n_boards, const int32_t* const* bases, RowList* lists, void* const* outs) const {
        if (vnni) accumulate<Gated, true>(n_boards, bases, lists, outs);
        else accumulate<Gated, false>(n_boards, bases, lists, outs);
    }

    // Accumulators of one board, from those of `base` when given.
    inline void accumulators(const StemInputs& in, int32_t* acc, const StemInputs* base = nullptr,
                             const int32_t* base_acc = nullptr) const {
        RowList list;
        list_rows(in, base, list);
        const int32_t* from = base ? base_acc : bias.ptr;
        void* out = acc;
        run<false>(1, &from, &list, &out);
    }

    // Accumulators to FP32 activations.
    inline void values(const int32_t* __restrict acc, float* __restrict out) const {
        for (int m = 0; m < S2; ++m) out[m] = static_cast<float>(acc[m]) * scale.ptr[m];
    }

    // A change of one group from token `a` to token `b`, in accumulator units >> CHANGE_SHIFT.
    // Few enough bits that the changes of one move add up in 16.
    static constexpr int CHANGE_SHIFT = 15;
    void change_row(int group, int a, int b, int16_t* out) const {
        alignas(32) static constexpr int16_t none[MAX_S2]{};
        const auto row = [&](int t) { return t == StemInputs::empty_token(group) ? none : rows.ptr + static_cast<size_t>(StemInputs::row_base(group) + t) * S2; };
        const int16_t* from = row(a);
        const int16_t* to = row(b);
#if defined(BGBOT_DCFN_AVX2)
        for (int m = 0; m < S2; m += 16) {
            const auto load = [&](const int16_t* r) { return _mm256_srai_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(r + m)), 3); };
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + m), _mm256_permute4x64_epi64(_mm256_sub_epi16(load(to), load(from)), 0xd8));
        }
#else
        for (int m = 0; m < S2; ++m) out[m] = static_cast<int16_t>((to[m] >> 3) - (from[m] >> 3));
#endif
    }

    // Gated activations of the accumulators base + change.
    inline void gate(const int32_t* __restrict base, const int16_t* __restrict change, float* __restrict out) const {
#if defined(BGBOT_DCFN_AVX2)
        const auto sum = [&](int j) {
            const __m256i d = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(change + j)));
            return _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + j)), _mm256_slli_epi32(d, CHANGE_SHIFT));
        };
        for (int j = 0; j < S; j += 8) {
            const __m256 u = _mm256_cvtepi32_ps(_mm256_max_epi32(sum(j), _mm256_setzero_si256()));
            const __m256 v = _mm256_cvtepi32_ps(sum(S + j));
            _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(u, v), _mm256_load_ps(gain.ptr + j)));
        }
#else
        const auto sum = [&](int j) { return base[j] + change[j] * (1 << CHANGE_SHIFT); };
        for (int j = 0; j < S; ++j) out[j] = static_cast<float>(std::max(sum(j), 0)) * static_cast<float>(sum(S + j)) * gain.ptr[j];
#endif
    }

    // Gated stem output of one board, from the accumulators of `base` when given.
    inline void h0(const StemInputs& in, float* out, const StemInputs* base = nullptr,
                   const int32_t* base_acc = nullptr) const {
        RowList list;
        list_rows(in, base, list);
        const int32_t* from = base ? base_acc : bias.ptr;
        void* dst = out;
        run<true>(1, &from, &list, &dst);
    }
};

// The board its successors are evaluated from.
struct StemParent {
    StemInputs in;
    const SharedStem* stem = nullptr;
    int spec_id = 0;
    int regime20 = -1;   // -1 in a pure race
    bool race = false;
    alignas(64) int32_t acc[MAX_S2];
};

struct BoardJob { const Board* post; BoardSummaryV6* sum; const StemParent* parent = nullptr; };

struct UnifiedDcfnV6 {
    DcfnV6Header hdr{};
    bool has_outcomes78 = true;
    bool has_cubeless6 = true;
    bool has_ctx_res2 = false;
    bool has_deep_bg_v63 = false;
    bool has_deep_cube_v63 = false;
    bool has_race_chances = false;    // race specialists keep their cubeless logits in columns 6..11 of the 16
    bool use_vnni = false;
    int deep_S = 160;
    int deep_B = 96;
    int deep_M = 128;
    int deep_L = 2;
    int n_cont_specs = 8;
    int n_race_specs = 2;
    int n_cont_stems = 1;
    int n_race_stems = 1;
    int n_specs = 10;
    int total_specs = 10;
    int G = 48;
    int G2 = 96;
    int E = 32;
    int Rh = 48;
    int head_out = 144; // 2*G + E + 16

    std::vector<SharedStem> cont_stems;
    std::vector<SharedStem> race_stems;
    std::vector<SharedStem> deep_cube_stems;
    std::vector<SpecialistV6> specs;

    inline int cont_stem_for_spec(int spec_id) const {
        if (n_cont_stems <= 1) return 0;
        if (n_cont_specs == 35 && n_cont_stems == 20) {
            const int s = std::clamp(spec_id, 0, 34);
            if (s >= 29) return 14 + (s - 29);
            const int h20 = k_spec35_to_h20[s];
            return map_contact20_to_spec(h20, 16); // stems 0..13 identical to v6.2!
        }
        if (n_cont_specs == 32) {
            const int h20 = k_spec32_to_h20[std::clamp(spec_id, 0, 31)];
            return map_contact20_to_spec(h20, n_cont_stems);
        }
        if (n_cont_specs == 20) return map_contact20_to_spec(spec_id, n_cont_stems);
        if (n_cont_stems == n_cont_specs) return std::clamp(spec_id, 0, n_cont_stems - 1);
        return std::clamp((spec_id * n_cont_stems) / std::max(1, n_cont_specs), 0, n_cont_stems - 1);
    }

    inline int race_stem_for_spec(int spec_id) const {
        if (n_race_stems <= 1) return 0;
        const int r_loc = spec_id - n_cont_specs;
        if (n_race_stems == n_race_specs) return std::clamp(r_loc, 0, n_race_stems - 1);
        return std::clamp((r_loc * n_race_stems) / std::max(1, n_race_specs), 0, n_race_stems - 1);
    }

    inline const SharedStem& cont_stem_for(int spec_id) const {
        return cont_stems[static_cast<size_t>(cont_stem_for_spec(spec_id))];
    }

    inline const SharedStem& race_stem_for(int spec_id) const {
        return race_stems[static_cast<size_t>(race_stem_for_spec(spec_id))];
    }

    void load_from_stream(std::ifstream& in, const DcfnV6Header& h) {
        hdr = h;
        use_vnni = has_avx_vnni_runtime();
        has_outcomes78  = (h.flags & 1u) != 0;
        has_cubeless6   = (h.flags & 2u) != 0;
        has_ctx_res2      = (h.flags & 16u) != 0;
        has_deep_bg_v63   = (h.flags & 32u) != 0;
        has_deep_cube_v63 = has_deep_bg_v63 && ((h.flags & 64u) != 0);
        has_race_chances  = (h.flags & 128u) != 0;
        const bool is_int8_file = (h.flags & 8u) != 0;
        const bool is_fp16_file = (h.flags & 4u) != 0;
        if (!is_int8_file && !is_fp16_file) {
            throw std::runtime_error("DCFN v6 expected INT8 (flags bit 3) or FP16 (flags bit 2) weights");
        }
        deep_S = static_cast<int>(h.cont_S);
        deep_B = static_cast<int>(h.cont_B);
        deep_M = static_cast<int>(h.cont_M);
        deep_L = static_cast<int>(h.cont_L);
        if (has_deep_bg_v63) {
            uint32_t d_dims[4]{};
            if (!in.read(reinterpret_cast<char*>(d_dims), sizeof(d_dims))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6.3 deep specialist dims");
            }
            deep_S = static_cast<int>(d_dims[0]);
            deep_B = static_cast<int>(d_dims[1]);
            deep_M = static_cast<int>(d_dims[2]);
            deep_L = static_cast<int>(d_dims[3]);
            if (deep_S <= 0 || deep_S > MAX_S || (deep_S % 16) != 0 ||
                deep_B <= 0 || deep_B > MAX_B || (deep_B % 16) != 0 ||
                deep_M <= 0 || deep_M > MAX_M || (deep_M % 16) != 0 ||
                deep_L <= 0 || deep_L > MAX_L) {
                throw std::runtime_error("Unsupported DCFN v6.3 deep specialist dimensions");
            }
        }
        n_cont_specs = static_cast<int>(h.n_cont_specs);
        n_race_specs = static_cast<int>(h.n_race_specs);
        const int hdr_cs = static_cast<int>((h.flags >> 16) & 0xFFu);
        const int hdr_rs = static_cast<int>((h.flags >> 24) & 0xFFu);
        n_cont_stems = (hdr_cs > 0) ? hdr_cs : 1;
        n_race_stems = (hdr_rs > 0) ? hdr_rs : 1;
        n_specs = n_cont_specs + n_race_specs;
        total_specs = n_specs + (has_deep_cube_v63 ? 6 : 0);
        G = static_cast<int>(h.gate_dim);
        G2 = 2 * G;
        E = static_cast<int>(h.n_experts);
        Rh = static_cast<int>(h.router_hidden);
        head_out = G2 + E + 16;

        if (n_specs <= 0 || n_specs > MAX_SPECS || G <= 0 || G > MAX_G || (G % 8) != 0 ||
            (E != 16 && E != 32) || Rh <= 0 || Rh > MAX_RH || (Rh % 16) != 0 || head_out > MAX_HEAD_OUT)
        {
            throw std::runtime_error("Unsupported DCFN v6 specialist/head dimensions");
        }
        if (h.cont_S > MAX_S || (h.cont_S % 16) != 0 || h.cont_B > MAX_B || (h.cont_B % 16) != 0 ||
            h.cont_M > MAX_M || (h.cont_M % 16) != 0 || h.cont_L == 0 || h.cont_L > MAX_L ||
            h.race_S > MAX_S || (h.race_S % 16) != 0 || h.race_B > MAX_B || (h.race_B % 16) != 0 ||
            h.race_M > MAX_M || (h.race_M % 16) != 0 || h.race_L == 0 || h.race_L > MAX_L)
        {
            throw std::runtime_error("Unsupported DCFN v6 trunk dimensions");
        }

        std::vector<uint16_t> tmp_u16;
        std::vector<int8_t> tmp_i8;
        std::vector<float> tmp_f32, tmp_sw;
        auto read_u16 = [&](std::vector<uint16_t>& buf, size_t cnt) {
            buf.resize(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(uint16_t)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 uint16 tensor");
            }
        };
        auto read_i8 = [&](std::vector<int8_t>& buf, size_t cnt) {
            buf.resize(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(int8_t)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 int8 tensor");
            }
        };
        auto read_f32 = [&](std::vector<float>& buf, size_t cnt) {
            buf.resize(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(cnt * sizeof(float)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 float32 tensor");
            }
        };
        auto read_aligned_u16 = [&](AlignedBufU16& dst, size_t cnt) {
            dst.allocate(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(dst.ptr), static_cast<std::streamsize>(cnt * sizeof(uint16_t)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 aligned uint16 tensor");
            }
        };
        auto read_aligned_f32 = [&](AlignedBuf& dst, size_t cnt) {
            dst.allocate(cnt);
            if (cnt > 0 && !in.read(reinterpret_cast<char*>(dst.ptr), static_cast<std::streamsize>(cnt * sizeof(float)))) {
                throw std::runtime_error("Unexpected EOF reading DCFN v6 aligned float32 tensor");
            }
        };
        auto read_linear_int8 = [&](PackedLinearInt8& dst, int k_in, int m_out, bool has_bias) {
            if (is_int8_file) {
                read_i8(tmp_i8, static_cast<size_t>(k_in) * static_cast<size_t>(m_out));
                read_f32(tmp_sw, static_cast<size_t>(m_out));
                if (has_bias) read_f32(tmp_f32, static_cast<size_t>(m_out));
                dst.pack_from_i8_km(k_in, m_out, tmp_i8.data(), tmp_sw.data(), has_bias ? tmp_f32.data() : nullptr);
            } else {
                read_u16(tmp_u16, static_cast<size_t>(k_in) * static_cast<size_t>(m_out));
                if (has_bias) read_f32(tmp_f32, static_cast<size_t>(m_out));
                dst.pack_from_fp16_km(k_in, m_out, tmp_u16.data(), has_bias ? tmp_f32.data() : nullptr);
            }
        };

        auto load_stem = [&](SharedStem& st, int s_dim, int g_dim) {
            st.S = s_dim;
            st.S2 = 2 * s_dim;
            st.glob_dim = g_dim;
            read_aligned_u16(st.E_808, static_cast<size_t>(EMB_VOCAB) * static_cast<size_t>(st.S2));
            read_aligned_u16(st.W_glob, static_cast<size_t>(g_dim) * static_cast<size_t>(st.S2));
            read_aligned_f32(st.b_stem, static_cast<size_t>(st.S2));
            st.compile();
        };

        cont_stems.resize(static_cast<size_t>(n_cont_stems));
        for (int i = 0; i < n_cont_stems; ++i) {
            const bool is_deep_stem = has_deep_bg_v63 && (i >= 14);
            load_stem(cont_stems[static_cast<size_t>(i)],
                      is_deep_stem ? deep_S : static_cast<int>(h.cont_S),
                      is_deep_stem ? DEEP_GLOB_DIM : CONT_GLOB_DIM);
        }
        race_stems.resize(static_cast<size_t>(n_race_stems));
        for (int i = 0; i < n_race_stems; ++i) {
            load_stem(race_stems[static_cast<size_t>(i)], static_cast<int>(h.race_S), RACE_GLOB_DIM);
        }

        const int total_loaded_specs = n_specs + (has_deep_cube_v63 ? 6 : 0);
        if (total_loaded_specs > MAX_SPECS) {
            throw std::runtime_error("DCFN v6 total specs exceed MAX_SPECS");
        }
        specs.resize(static_cast<size_t>(total_loaded_specs));
        auto load_one_spec = [&](SpecialistV6& sp, int s_dim, int b_dim, int m_dim, int l_cnt) {
            sp.S = s_dim;
            sp.B = b_dim;
            sp.M = m_dim;
            sp.L = l_cnt;
            sp.F = sp.S + sp.B;
            sp.G = G;
            sp.E = E;
            sp.Rh = Rh;
            sp.head_out = head_out;

            read_linear_int8(sp.proj_h0, sp.S, sp.B, /*has_bias=*/true);
            for (int l = 0; l < sp.L; ++l) {
                read_linear_int8(sp.blk_up[l], sp.B, 2 * sp.M, /*has_bias=*/true);
                read_linear_int8(sp.blk_dn[l], sp.M, sp.B,     /*has_bias=*/true);
            }
            read_linear_int8(sp.head_board, sp.F, head_out, /*has_bias=*/true);

            read_aligned_f32(sp.U_ctx_uv, static_cast<size_t>(CTX_DIM) * static_cast<size_t>(G2));
            read_aligned_f32(sp.b_ctx_uv, static_cast<size_t>(G2));
            if (has_ctx_res2) {
                read_aligned_f32(sp.W_g2, static_cast<size_t>(G) * static_cast<size_t>(G2));
                read_aligned_f32(sp.U_ctx_uv2, static_cast<size_t>(CTX_DIM) * static_cast<size_t>(G2));
                read_aligned_f32(sp.b_ctx_uv2, static_cast<size_t>(G2));
            }
            read_aligned_f32(sp.W_egate, static_cast<size_t>(G) * static_cast<size_t>(E));
            read_aligned_f32(sp.W_r1, static_cast<size_t>(ROUTER_IN) * static_cast<size_t>(Rh));
            read_aligned_f32(sp.b_r1, static_cast<size_t>(Rh));
            read_aligned_f32(sp.W_r2, static_cast<size_t>(Rh) * static_cast<size_t>(E));
            read_aligned_f32(sp.b_r2, static_cast<size_t>(E));

            if (has_outcomes78) {
                const int gec_dim = G + E + 6;
                read_u16(tmp_u16, static_cast<size_t>(gec_dim) * OUT_CLASSES);
                sp.W_out78_gec.allocate(static_cast<size_t>(gec_dim) * OUT_PADDED);
                for (int r = 0; r < gec_dim; ++r) {
                    for (int k = 0; k < OUT_CLASSES; ++k) {
                        sp.W_out78_gec.ptr[static_cast<size_t>(r) * OUT_PADDED + k] =
                            fp16_to_fp32_scalar(tmp_u16[static_cast<size_t>(r) * OUT_CLASSES + k]);
                    }
                }
                read_f32(tmp_f32, static_cast<size_t>(CTX_DIM) * OUT_CLASSES);
                sp.W_out78_ctx.allocate(static_cast<size_t>(CTX_DIM) * OUT_PADDED);
                for (int c = 0; c < CTX_DIM; ++c) {
                    std::memcpy(sp.W_out78_ctx.ptr + static_cast<size_t>(c) * OUT_PADDED,
                                tmp_f32.data() + static_cast<size_t>(c) * OUT_CLASSES,
                                OUT_CLASSES * sizeof(float));
                }
                read_f32(tmp_f32, OUT_CLASSES);
                sp.b_out78.allocate(OUT_PADDED);
                std::memcpy(sp.b_out78.ptr, tmp_f32.data(), OUT_CLASSES * sizeof(float));
            }
        };

        for (int i = 0; i < n_specs; ++i) {
            const bool is_race_sp = (i >= n_cont_specs);
            const bool is_deep_sp = has_deep_bg_v63 && (!is_race_sp) && (i >= 29);
            load_one_spec(
                specs[static_cast<size_t>(i)],
                is_race_sp ? static_cast<int>(h.race_S) : (is_deep_sp ? deep_S : static_cast<int>(h.cont_S)),
                is_race_sp ? static_cast<int>(h.race_B) : (is_deep_sp ? deep_B : static_cast<int>(h.cont_B)),
                is_race_sp ? static_cast<int>(h.race_M) : (is_deep_sp ? deep_M : static_cast<int>(h.cont_M)),
                is_race_sp ? static_cast<int>(h.race_L) : (is_deep_sp ? deep_L : static_cast<int>(h.cont_L)));
        }
        deep_cube_stems.clear();
        if (has_deep_cube_v63) {
            deep_cube_stems.resize(6);
            for (int k = 0; k < 6; ++k) {
                load_stem(deep_cube_stems[static_cast<size_t>(k)], deep_S, DEEP_GLOB_DIM);
            }
            for (int k = 0; k < 6; ++k) {
                load_one_spec(specs[static_cast<size_t>(n_specs + k)], deep_S, deep_B, deep_M, deep_L);
            }
        }
    }

    inline int deep_bg_child_pin_v63(const Board& mover_board) const {
        if (!has_deep_bg_v63) return -1;
        const int ps = classify_v6_regime(mover_board, n_cont_specs, n_race_specs);
        return (ps >= 29 && ps < n_cont_specs) ? (100 + ps) : -1;
    }

    // Routes a board to its specialist: fills the summary's board fields and the
    // stem's inputs, and returns the stem.
    inline const SharedStem& route(const Board& post, BoardSummaryV6& sum, StemInputs& in, int pinned = -1,
                                   bool deep_cube = false, int* regime20 = nullptr) const {
        CheckerHalves halves;
        split_checkers(post, halves);
        alignas(64) float glob[MAX_GLOB_DIM];
        bool race = false;
        int spec = classify_and_encode_v6(halves, race, glob, &sum.limits, n_cont_specs, n_race_specs, pinned, regime20);
        const SharedStem* stem;
        if (race) {
            stem = &race_stem_for(spec);
        } else if (deep_cube && has_deep_cube_v63 && spec >= 29 && spec < 35) {
            stem = &deep_cube_stems[static_cast<size_t>(spec - 29)];
            spec += n_specs - 29;
        } else {
            stem = &cont_stem_for(spec);
        }
        sum.spec_id = static_cast<int16_t>(spec);
        std::memcpy(sum.phase16, glob, PHASE_DIM * sizeof(float));
        in.set_board(post);
        in.set_glob(glob, stem->glob_dim);
        return *stem;
    }

    inline void prepare_parent(const Board& post, StemParent& parent) const {
        BoardSummaryV6 sum;
        parent.stem = &route(post, sum, parent.in, -1, false, &parent.regime20);
        parent.spec_id = sum.spec_id;
        parent.race = parent.regime20 < 0;
        parent.stem->accumulators(parent.in, parent.acc);
    }

    // Evaluates the board-only part of `n` boards; at(i) returns the BoardJob of board i.
    template <typename At>
    inline void summarize(int n, At&& at, bool need_cl6 = true, int pinned = -1, bool deep_cube = false) const {
        static constexpr int BATCH = 96;
        struct Scratch {
            StemInputs in[BATCH];
            SharedStem::RowList lists[CHUNK_V6];
            alignas(64) float h0[CHUNK_V6 * MAX_S];
            alignas(64) float head[CHUNK_V6 * MAX_HEAD_OUT];
            alignas(64) int32_t acc[MAX_S2];
        };
        static thread_local Scratch sc;
        for (int start = 0; start < n; start += BATCH) {
            const int count = std::min(BATCH, n - start);
            BoardJob jobs[BATCH];
            const SharedStem* stems[BATCH];
            int16_t next[BATCH], first[MAX_SPECS], last[MAX_SPECS];
            std::fill_n(first, MAX_SPECS, int16_t(-1));
            for (int i = 0; i < count; ++i) {
                jobs[i] = at(start + i);
                stems[i] = &route(*jobs[i].post, *jobs[i].sum, sc.in[i], pinned, deep_cube);
                const int spec = jobs[i].sum->spec_id;
                next[i] = -1;
                if (first[spec] < 0) first[spec] = static_cast<int16_t>(i);
                else next[last[spec]] = static_cast<int16_t>(i);
                last[spec] = static_cast<int16_t>(i);
            }
            for (int spec = 0; spec < total_specs; ++spec) {
                for (int i = first[spec]; i >= 0;) {
                    const SharedStem& stem = *stems[i];
                    int rows[CHUNK_V6], n_rows = 0;
                    for (; i >= 0 && n_rows < CHUNK_V6; i = next[i]) rows[n_rows++] = i;
                    // Boards of another stem than their parent's start from their first sibling.
                    const StemInputs* sibling = nullptr;
                    const int32_t* bases[CHUNK_V6];
                    void* outs[CHUNK_V6];
                    for (int r = 0; r < n_rows; ++r) {
                        const StemInputs& in = sc.in[rows[r]];
                        const StemParent* parent = jobs[rows[r]].parent;
                        const StemInputs* base = nullptr;
                        bases[r] = stem.bias.ptr;
                        if (parent && parent->stem == &stem) {
                            base = &parent->in;
                            bases[r] = parent->acc;
                        } else if (sibling) {
                            base = sibling;
                            bases[r] = sc.acc;
                        } else if (n_rows - r >= 3) {
                            sibling = &in;
                            stem.accumulators(in, sc.acc);
                            base = sibling;
                            bases[r] = sc.acc;
                        }
                        stem.list_rows(in, base, sc.lists[r]);
                        outs[r] = sc.h0 + static_cast<size_t>(r) * stem.S;
                    }
                    stem.template run<true>(n_rows, bases, sc.lists, outs);
                    if (n_rows == 1) {
                        forward_specialist_h0_to_head(spec, sc.h0, 1, jobs[rows[0]].sum->head_buf, head_out, need_cl6);
                        continue;
                    }
                    forward_specialist_h0_to_head(spec, sc.h0, n_rows, sc.head, head_out, need_cl6);
                    for (int r = 0; r < n_rows; ++r) {
                        std::memcpy(jobs[rows[r]].sum->head_buf, sc.head + static_cast<size_t>(r) * head_out,
                                    static_cast<size_t>(head_out) * sizeof(float));
                    }
                }
            }
        }
    }

    inline void summarize_one(const Board& post, BoardSummaryV6& sum, bool deep_cube = false) const {
        summarize(1, [&](int) { return BoardJob{&post, &sum}; }, true, -1, deep_cube);
    }

    // Lazy O(1) per-specialist context compiler into CompiledCtxV6
    inline void ensure_spec_ctx(CompiledCtxV6& cctx, int spec_id, bool need_out78) const {
        const uint64_t bit = (1ULL << static_cast<uint32_t>(spec_id));
        const auto& sp = specs[static_cast<size_t>(spec_id)];
        auto& dst = cctx.specs[spec_id];
        if ((cctx.spec_val_mask & bit) == 0ULL) {
            dcfn_v5::UnifiedDcfnV5::matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, G2, sp.U_ctx_uv.ptr, sp.b_ctx_uv.ptr, dst.c_uv);
            if (has_ctx_res2) {
                dcfn_v5::UnifiedDcfnV5::matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, G2, sp.U_ctx_uv2.ptr, sp.b_ctx_uv2.ptr, dst.c_uv2);
            }
            dcfn_v5::UnifiedDcfnV5::matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, Rh, sp.W_r1.ptr + static_cast<size_t>(PHASE_DIM) * Rh, sp.b_r1.ptr, dst.r_ctx_b);
            cctx.spec_val_mask |= bit;
        }
        if (need_out78 && has_outcomes78 && (cctx.spec_out_mask & bit) == 0ULL) {
            dcfn_v5::UnifiedDcfnV5::matvec_add_rowmajor_t(cctx.ctx23, CTX_DIM, OUT_PADDED, sp.W_out78_ctx.ptr, sp.b_out78.ptr, dst.out78_ctx_b);
            cctx.spec_out_mask |= bit;
        }
    }

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC push_options
#pragma GCC target("avx2,avxvnni")
#endif
    // 1-panel Zero-Spill AVX-VNNI INT8 Micro-Kernel (MR in 1..6 rows, PW = 16 outputs, 32 MACs/instruction!)
    template <int MR, bool Accum, bool UseVnni>
    static inline void run_1panel_int8(const PackedLinearInt8& L, int p,
                                       const uint8_t* __restrict U_q, int ldu,
                                       const float* __restrict row_scales,
                                       float* __restrict B_out, int ldb)
    {
        const int8_t* pan_base = L.W_vnni.ptr + static_cast<size_t>(p) * static_cast<size_t>(L.K4) * 64u;
        const int m0 = p * PW;
#if defined(BGBOT_DCFN_AVX2)
        const __m256i init_lo = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0);
        const __m256i init_hi = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 8);

        __m256i r0_lo = init_lo, r0_hi = init_hi;
        __m256i r1_lo, r1_hi;
        __m256i r2_lo, r2_hi;
        __m256i r3_lo, r3_hi;
        __m256i r4_lo, r4_hi;
        __m256i r5_lo, r5_hi;
        if constexpr (MR >= 2) { r1_lo = init_lo; r1_hi = init_hi; }
        if constexpr (MR >= 3) { r2_lo = init_lo; r2_hi = init_hi; }
        if constexpr (MR >= 4) { r3_lo = init_lo; r3_hi = init_hi; }
        if constexpr (MR >= 5) { r4_lo = init_lo; r4_hi = init_hi; }
        if constexpr (MR >= 6) { r5_lo = init_lo; r5_hi = init_hi; }

        const int32_t* u0 = reinterpret_cast<const int32_t*>(U_q);
        const int32_t* u1 = (MR >= 2) ? reinterpret_cast<const int32_t*>(U_q + ldu) : nullptr;
        const int32_t* u2 = (MR >= 3) ? reinterpret_cast<const int32_t*>(U_q + 2 * ldu) : nullptr;
        const int32_t* u3 = (MR >= 4) ? reinterpret_cast<const int32_t*>(U_q + 3 * ldu) : nullptr;
        const int32_t* u4 = (MR >= 5) ? reinterpret_cast<const int32_t*>(U_q + 4 * ldu) : nullptr;
        const int32_t* u5 = (MR >= 6) ? reinterpret_cast<const int32_t*>(U_q + 5 * ldu) : nullptr;

        for (int k4 = 0; k4 < L.K4; ++k4) {
            const int8_t* wp = pan_base + static_cast<size_t>(k4) * 64u;
            const __m256i wlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp));
            const __m256i whi = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp + 32));

            InputQuad<UseVnni> xv(u0[k4]);
            r0_lo = xv.add(r0_lo, wlo);
            r0_hi = xv.add(r0_hi, whi);
            if constexpr (MR >= 2) {
                xv = InputQuad<UseVnni>(u1[k4]);
                r1_lo = xv.add(r1_lo, wlo);
                r1_hi = xv.add(r1_hi, whi);
            }
            if constexpr (MR >= 3) {
                xv = InputQuad<UseVnni>(u2[k4]);
                r2_lo = xv.add(r2_lo, wlo);
                r2_hi = xv.add(r2_hi, whi);
            }
            if constexpr (MR >= 4) {
                xv = InputQuad<UseVnni>(u3[k4]);
                r3_lo = xv.add(r3_lo, wlo);
                r3_hi = xv.add(r3_hi, whi);
            }
            if constexpr (MR >= 5) {
                xv = InputQuad<UseVnni>(u4[k4]);
                r4_lo = xv.add(r4_lo, wlo);
                r4_hi = xv.add(r4_hi, whi);
            }
            if constexpr (MR >= 6) {
                xv = InputQuad<UseVnni>(u5[k4]);
                r5_lo = xv.add(r5_lo, wlo);
                r5_hi = xv.add(r5_hi, whi);
            }
        }

        const __m256 sw_lo = _mm256_load_ps(L.scale_w.ptr + m0);
        const __m256 sw_hi = _mm256_load_ps(L.scale_w.ptr + m0 + 8);
        const __m256 b_lo  = _mm256_load_ps(L.bias.ptr + m0);
        const __m256 b_hi  = _mm256_load_ps(L.bias.ptr + m0 + 8);

        auto store_row = [&](int r_idx, __m256i ilo, __m256i ihi) {
            const __m256 sx = _mm256_broadcast_ss(row_scales + r_idx);
            float* dst = B_out + static_cast<size_t>(r_idx) * ldb + m0;
            __m256 flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ilo), _mm256_mul_ps(sx, sw_lo), b_lo);
            __m256 fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ihi), _mm256_mul_ps(sx, sw_hi), b_hi);
            if constexpr (Accum) {
                flo = _mm256_add_ps(flo, _mm256_loadu_ps(dst));
                fhi = _mm256_add_ps(fhi, _mm256_loadu_ps(dst + 8));
            }
            _mm256_storeu_ps(dst,     flo);
            _mm256_storeu_ps(dst + 8, fhi);
        };

        store_row(0, r0_lo, r0_hi);
        if constexpr (MR >= 2) store_row(1, r1_lo, r1_hi);
        if constexpr (MR >= 3) store_row(2, r2_lo, r2_hi);
        if constexpr (MR >= 4) store_row(3, r3_lo, r3_hi);
        if constexpr (MR >= 5) store_row(4, r4_lo, r4_hi);
        if constexpr (MR >= 6) store_row(5, r5_lo, r5_hi);
#else
        for (int r = 0; r < MR; ++r) {
            const uint8_t* ur = U_q + static_cast<size_t>(r) * ldu;
            const float sx = row_scales[r];
            float* dst = B_out + static_cast<size_t>(r) * ldb + m0;
            int32_t acc[PW];
            std::memcpy(acc, L.neg_col_sum128.ptr + m0, PW * sizeof(int32_t));
            for (int k4 = 0; k4 < L.K4; ++k4) {
                const int8_t* wp = pan_base + static_cast<size_t>(k4) * 64u;
                for (int u = 0; u < 8; ++u) {
                    int32_t s_lo = 0, s_hi = 0;
                    for (int j = 0; j < 4; ++j) {
                        const int32_t a = static_cast<int32_t>(ur[4 * k4 + j]);
                        s_lo += a * static_cast<int32_t>(wp[u * 4 + j]);
                        s_hi += a * static_cast<int32_t>(wp[32 + u * 4 + j]);
                    }
                    acc[u]     += s_lo;
                    acc[8 + u] += s_hi;
                }
            }
            for (int u = 0; u < PW; ++u) {
                const float val = static_cast<float>(acc[u]) * (sx * L.scale_w.ptr[m0 + u]) + L.bias.ptr[m0 + u];
                if constexpr (Accum) dst[u] += val;
                else dst[u] = val;
            }
        }
#endif
    }

    // Ultra-fast 1-row 4-panel (64 outputs/iter = 8 accumulators hiding 5-cycle vpdpbusd latency!) AVX-VNNI INT8 GEMV for 1P Cube!
    template <bool Accum, bool UseVnni>
    static inline void matvec_int8_1row(const PackedLinearInt8& L,
                                        const float* __restrict x,
                                        uint8_t* __restrict u_tmp,
                                        float* __restrict y)
    {
        const float sx = quantize_row_u8_scalar(x, L.K, u_tmp);
#if defined(BGBOT_DCFN_AVX2)
        const int32_t* u4_ptr = reinterpret_cast<const int32_t*>(u_tmp);
        const __m256 vsx = _mm256_set1_ps(sx);
        const size_t pan_stride = static_cast<size_t>(L.K4) * 64u;
        int p = 0;
        for (; p + 4 <= L.npan; p += 4) {
            const int8_t* pan0 = L.W_vnni.ptr + static_cast<size_t>(p) * pan_stride;
            const int8_t* pan1 = pan0 + pan_stride;
            const int8_t* pan2 = pan1 + pan_stride;
            const int8_t* pan3 = pan2 + pan_stride;
            const int m0 = p * PW;

            __m256i a0 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 +  0);
            __m256i a1 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 +  8);
            __m256i a2 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 16);
            __m256i a3 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 24);
            __m256i a4 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 32);
            __m256i a5 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 40);
            __m256i a6 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 48);
            __m256i a7 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 56);

            for (int k4 = 0; k4 < L.K4; ++k4) {
                const InputQuad<UseVnni> xv(u4_ptr[k4]);
                const size_t off = static_cast<size_t>(k4) * 64u;
                a0 = xv.add(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off)));
                a1 = xv.add(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off + 32)));
                a2 = xv.add(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off)));
                a3 = xv.add(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off + 32)));
                a4 = xv.add(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan2 + off)));
                a5 = xv.add(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan2 + off + 32)));
                a6 = xv.add(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan3 + off)));
                a7 = xv.add(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan3 + off + 32)));
            }

            auto finish8 = [&](int off8, __m256i acc) {
                __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + off8)), _mm256_load_ps(L.bias.ptr + m0 + off8));
                if constexpr (Accum) f = _mm256_add_ps(f, _mm256_loadu_ps(y + m0 + off8));
                _mm256_storeu_ps(y + m0 + off8, f);
            };
            finish8( 0, a0); finish8( 8, a1); finish8(16, a2); finish8(24, a3);
            finish8(32, a4); finish8(40, a5); finish8(48, a6); finish8(56, a7);
        }
        for (; p + 2 <= L.npan; p += 2) {
            const int8_t* pan0 = L.W_vnni.ptr + static_cast<size_t>(p) * pan_stride;
            const int8_t* pan1 = pan0 + pan_stride;
            const int m0 = p * PW;

            __m256i a0 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0);
            __m256i a1 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 8);
            __m256i a2 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 16);
            __m256i a3 = InputQuad<UseVnni>::start(L.neg_col_sum128.ptr + m0 + 24);

            for (int k4 = 0; k4 < L.K4; ++k4) {
                const InputQuad<UseVnni> xv(u4_ptr[k4]);
                const size_t off = static_cast<size_t>(k4) * 64u;
                a0 = xv.add(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off)));
                a1 = xv.add(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan0 + off + 32)));
                a2 = xv.add(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off)));
                a3 = xv.add(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(pan1 + off + 32)));
            }

            __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0)),      _mm256_load_ps(L.bias.ptr + m0));
            __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + 8)),  _mm256_load_ps(L.bias.ptr + m0 + 8));
            __m256 f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + 16)), _mm256_load_ps(L.bias.ptr + m0 + 16));
            __m256 f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), _mm256_mul_ps(vsx, _mm256_load_ps(L.scale_w.ptr + m0 + 24)), _mm256_load_ps(L.bias.ptr + m0 + 24));
            if constexpr (Accum) {
                f0 = _mm256_add_ps(f0, _mm256_loadu_ps(y + m0));
                f1 = _mm256_add_ps(f1, _mm256_loadu_ps(y + m0 + 8));
                f2 = _mm256_add_ps(f2, _mm256_loadu_ps(y + m0 + 16));
                f3 = _mm256_add_ps(f3, _mm256_loadu_ps(y + m0 + 24));
            }
            _mm256_storeu_ps(y + m0,      f0);
            _mm256_storeu_ps(y + m0 + 8,  f1);
            _mm256_storeu_ps(y + m0 + 16, f2);
            _mm256_storeu_ps(y + m0 + 24, f3);
        }
        if (p < L.npan) {
            run_1panel_int8<1, Accum, UseVnni>(L, p, u_tmp, L.K, &sx, y, L.M);
        }
#else
        for (int p = 0; p < L.npan; ++p) {
            run_1panel_int8<1, Accum, false>(L, p, u_tmp, L.K, &sx, y, L.M);
        }
#endif
    }

    template <bool Accum, bool UseVnni>
    static inline void run_linear_int8_batch(const PackedLinearInt8& L,
                                             const float* __restrict A, int lda,
                                             int n_rows,
                                             uint8_t* __restrict U_q,
                                             float* __restrict row_scales,
                                             float* __restrict B_out, int ldb,
                                             int max_panels = -1)
    {
        for (int r = 0; r < n_rows; ++r) {
            row_scales[r] = quantize_row_u8_scalar(A + static_cast<size_t>(r) * lda, L.K, U_q + static_cast<size_t>(r) * L.K);
        }
        const int n_full6 = n_rows / 6;
        const int rem6 = n_rows - n_full6 * 6;
        const int npan_lim = (max_panels > 0 && max_panels < L.npan) ? max_panels : L.npan;
        for (int p = 0; p < npan_lim; ++p) {
            for (int t = 0; t < n_full6; ++t) {
                const int r = t * 6;
                run_1panel_int8<6, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            }
            const int r = n_full6 * 6;
            if (rem6 == 5) run_1panel_int8<5, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 4) run_1panel_int8<4, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 3) run_1panel_int8<3, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 2) run_1panel_int8<2, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
            else if (rem6 == 1) run_1panel_int8<1, Accum, UseVnni>(L, p, U_q + static_cast<size_t>(r) * L.K, L.K, row_scales + r, B_out + static_cast<size_t>(r) * ldb, ldb);
        }
    }

    struct SpecialistScratchV6 {
        alignas(64) float b_buf[CHUNK_V6 * MAX_B];
        alignas(64) float zb_buf[CHUNK_V6 * MAX_M2];
        alignas(64) float gb_buf[CHUNK_V6 * MAX_M];
        alignas(64) float feat_buf[CHUNK_V6 * (MAX_S + MAX_B)];
        alignas(64) uint8_t u8_buf[CHUNK_V6 * (MAX_S + MAX_B)];
        alignas(64) float sc_buf[CHUNK_V6];
    };

#ifdef BGBOT_DCFN_VNNI_PRAGMA
#pragma GCC pop_options
#endif
    static inline SpecialistScratchV6& tls_scratch_v6() {
        static thread_local SpecialistScratchV6 sc;
        return sc;
    }

    template <bool UseVnni>
    inline void forward_specialist_impl(int spec_id,
                                        const float* __restrict h0_rows,
                                        int n_rows,
                                        float* __restrict out_head_rows,
                                        int out_stride,
                                        bool need_cl6 = true) const
    {
        const auto& sp = specs[static_cast<size_t>(spec_id)];
        auto& sc = tls_scratch_v6();
        const int head_panels = need_cl6 ? sp.head_board.npan : ((G2 + E + PW - 1) / PW);

        if (n_rows == 1) {
            matvec_int8_1row<false, UseVnni>(sp.proj_h0, h0_rows, sc.u8_buf, sc.b_buf);
            for (int l = 0; l < sp.L; ++l) {
                matvec_int8_1row<false, UseVnni>(sp.blk_up[l], sc.b_buf, sc.u8_buf, sc.zb_buf);
                dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(sc.zb_buf, sp.M, sc.gb_buf);
                matvec_int8_1row<true, UseVnni>(sp.blk_dn[l], sc.gb_buf, sc.u8_buf, sc.b_buf);
            }
            std::memcpy(sc.feat_buf, h0_rows, static_cast<size_t>(sp.S) * sizeof(float));
            std::memcpy(sc.feat_buf + sp.S, sc.b_buf, static_cast<size_t>(sp.B) * sizeof(float));
            matvec_int8_1row<false, UseVnni>(sp.head_board, sc.feat_buf, sc.u8_buf, out_head_rows);
            return;
        }

        for (int c0 = 0; c0 < n_rows; c0 += CHUNK_V6) {
            const int cn = std::min(CHUNK_V6, n_rows - c0);
            const float* h0_c = h0_rows + static_cast<size_t>(c0) * sp.S;

            run_linear_int8_batch<false, UseVnni>(sp.proj_h0, h0_c, sp.S, cn, sc.u8_buf, sc.sc_buf, sc.b_buf, sp.B);

            for (int l = 0; l < sp.L; ++l) {
                run_linear_int8_batch<false, UseVnni>(sp.blk_up[l], sc.b_buf, sp.B, cn, sc.u8_buf, sc.sc_buf, sc.zb_buf, 2 * sp.M);
                for (int r = 0; r < cn; ++r) {
                    dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(
                        sc.zb_buf + static_cast<size_t>(r) * (2 * sp.M),
                        sp.M,
                        sc.gb_buf + static_cast<size_t>(r) * sp.M);
                }
                run_linear_int8_batch<true, UseVnni>(sp.blk_dn[l], sc.gb_buf, sp.M, cn, sc.u8_buf, sc.sc_buf, sc.b_buf, sp.B);
            }

            for (int r = 0; r < cn; ++r) {
                float* f_dst = sc.feat_buf + static_cast<size_t>(r) * sp.F;
                std::memcpy(f_dst, h0_c + static_cast<size_t>(r) * sp.S, static_cast<size_t>(sp.S) * sizeof(float));
                std::memcpy(f_dst + sp.S, sc.b_buf + static_cast<size_t>(r) * sp.B, static_cast<size_t>(sp.B) * sizeof(float));
            }
            run_linear_int8_batch<false, UseVnni>(
                sp.head_board, sc.feat_buf, sp.F, cn, sc.u8_buf, sc.sc_buf,
                out_head_rows + static_cast<size_t>(c0) * out_stride, out_stride, head_panels);
        }
    }

    inline void forward_specialist_h0_to_head(int spec_id,
                                              const float* __restrict h0_rows,
                                              int n_rows,
                                              float* __restrict out_head_rows,
                                              int out_stride,
                                              bool need_cl6 = true) const
    {
        if (use_vnni) {
            forward_specialist_impl<true>(spec_id, h0_rows, n_rows, out_head_rows, out_stride, need_cl6);
        } else {
            forward_specialist_impl<false>(spec_id, h0_rows, n_rows, out_head_rows, out_stride, need_cl6);
        }
    }

    inline void readout_cubeless5_from_summary(const BoardSummaryV6& sum,
                                               std::array<float, 5>& out_probs,
                                               float& out_cl_eq) const
    {
        if (!has_cubeless6) {
            out_probs = {0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
            out_cl_eq = 0.0f;
            return;
        }
        // The settlement head still reads the first six columns, for races too.
        const bool race = sum.spec_id >= n_cont_specs && sum.spec_id < n_specs;
        const float* logits = sum.head_buf + G2 + E + (race && has_race_chances ? CL_CLASSES : 0);
        const bool m6[CL_CLASSES] = {
            true, sum.limits.max_win >= 1.5f, sum.limits.max_win >= 2.5f && !sum.limits.no_backgammon_win,
            true, sum.limits.max_loss >= 1.5f, sum.limits.max_loss >= 2.5f && !sum.limits.no_backgammon_loss,
        };
        float max_l = -1e30f;
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c] && logits[c] > max_l) max_l = logits[c];
        }
        float q[CL_CLASSES]{};
        float sum_e = 0.0f;
#if defined(BGBOT_DCFN_AVX2)
        alignas(32) float cl_in[8]{};
        alignas(32) float cl_exp[8];
        for (int c = 0; c < CL_CLASSES; ++c) cl_in[c] = logits[c];
        _mm256_store_ps(cl_exp, dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(cl_in), _mm256_set1_ps(max_l))));
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) {
                q[c] = cl_exp[c];
                sum_e += cl_exp[c];
            }
        }
#else
        for (int c = 0; c < CL_CLASSES; ++c) {
            if (m6[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                q[c] = e;
                sum_e += e;
            }
        }
#endif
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

#if defined(BGBOT_DCFN_AVX2)
    // y = init + x^T W for a row-major W[K][M], K a multiple of 4 and M of 16. Eight
    // sums are kept in flight so that no multiply-add waits for the one before it.
    static inline void affine(const float* __restrict x, int K, const float* __restrict W, int M,
                              const float* __restrict init, float* __restrict y) {
        const auto row = [&](int k, int m) { return _mm256_load_ps(W + static_cast<size_t>(k) * M + m); };
        const __m256 zero = _mm256_setzero_ps();
        int m = 0;
        for (; m + 32 <= M; m += 32) {
            __m256 a0 = _mm256_loadu_ps(init + m), a1 = _mm256_loadu_ps(init + m + 8);
            __m256 a2 = _mm256_loadu_ps(init + m + 16), a3 = _mm256_loadu_ps(init + m + 24);
            __m256 b0 = zero, b1 = zero, b2 = zero, b3 = zero;
            for (int k = 0; k < K; k += 2) {
                const __m256 p = _mm256_broadcast_ss(x + k), q = _mm256_broadcast_ss(x + k + 1);
                a0 = _mm256_fmadd_ps(p, row(k, m), a0);
                a1 = _mm256_fmadd_ps(p, row(k, m + 8), a1);
                a2 = _mm256_fmadd_ps(p, row(k, m + 16), a2);
                a3 = _mm256_fmadd_ps(p, row(k, m + 24), a3);
                b0 = _mm256_fmadd_ps(q, row(k + 1, m), b0);
                b1 = _mm256_fmadd_ps(q, row(k + 1, m + 8), b1);
                b2 = _mm256_fmadd_ps(q, row(k + 1, m + 16), b2);
                b3 = _mm256_fmadd_ps(q, row(k + 1, m + 24), b3);
            }
            _mm256_storeu_ps(y + m, _mm256_add_ps(a0, b0));
            _mm256_storeu_ps(y + m + 8, _mm256_add_ps(a1, b1));
            _mm256_storeu_ps(y + m + 16, _mm256_add_ps(a2, b2));
            _mm256_storeu_ps(y + m + 24, _mm256_add_ps(a3, b3));
        }
        for (; m < M; m += 16) {
            __m256 a0 = _mm256_loadu_ps(init + m), a1 = _mm256_loadu_ps(init + m + 8);
            __m256 b0 = zero, b1 = zero, c0 = zero, c1 = zero, d0 = zero, d1 = zero;
            for (int k = 0; k < K; k += 4) {
                const __m256 p = _mm256_broadcast_ss(x + k), q = _mm256_broadcast_ss(x + k + 1);
                const __m256 r = _mm256_broadcast_ss(x + k + 2), t = _mm256_broadcast_ss(x + k + 3);
                a0 = _mm256_fmadd_ps(p, row(k, m), a0);
                a1 = _mm256_fmadd_ps(p, row(k, m + 8), a1);
                b0 = _mm256_fmadd_ps(q, row(k + 1, m), b0);
                b1 = _mm256_fmadd_ps(q, row(k + 1, m + 8), b1);
                c0 = _mm256_fmadd_ps(r, row(k + 2, m), c0);
                c1 = _mm256_fmadd_ps(r, row(k + 2, m + 8), c1);
                d0 = _mm256_fmadd_ps(t, row(k + 3, m), d0);
                d1 = _mm256_fmadd_ps(t, row(k + 3, m + 8), d1);
            }
            _mm256_storeu_ps(y + m, _mm256_add_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(c0, d0)));
            _mm256_storeu_ps(y + m + 8, _mm256_add_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(c1, d1)));
        }
    }
#endif

    template <typename MaskFn, typename OwnerFn, typename OutStruct>
    inline float eval_summary_for_ctx(const BoardSummaryV6& sum,
                                      CompiledCtxV6& cctx,
                                      const CubeInfo& ci,
                                      MaskFn&& mask_fn,
                                      OwnerFn&& owner_fn,
                                      OutStruct* out_outcomes = nullptr) const
    {
        const int sid = sum.spec_id;
        ensure_spec_ctx(cctx, sid, out_outcomes != nullptr);
        const auto& sp = specs[static_cast<size_t>(sid)];
        const auto& sc = cctx.specs[sid];

        const float* pu = sum.head_buf;
        const float* pv = sum.head_buf + G;
        const float* e_base = sum.head_buf + G2;
        const float* z_cl6 = sum.head_buf + G2 + E;

        alignas(32) float g[MAX_G];
        alignas(32) float escore[MAX_E];
        alignas(32) float rlog[MAX_E];
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        for (int j = 0; j < G; j += 8) {
            const __m256 u = _mm256_max_ps(_mm256_add_ps(_mm256_loadu_ps(pu + j), _mm256_loadu_ps(sc.c_uv + j)), zero);
            const __m256 v = _mm256_add_ps(_mm256_loadu_ps(pv + j), _mm256_loadu_ps(sc.c_uv + G + j));
            _mm256_store_ps(g + j, _mm256_mul_ps(u, v));
        }
        if (has_ctx_res2) {
            alignas(32) float z2[MAX_G2];
            std::memcpy(z2, sc.c_uv2, static_cast<size_t>(G2) * sizeof(float));
            for (int j = 0; j < G; ++j) {
                const __m256 gj = _mm256_broadcast_ss(g + j);
                const float* w = sp.W_g2.ptr + static_cast<size_t>(j) * static_cast<size_t>(G2);
                for (int k = 0; k < G2; k += 16) {
                    _mm256_store_ps(z2 + k,     _mm256_fmadd_ps(gj, _mm256_load_ps(w + k),     _mm256_load_ps(z2 + k)));
                    _mm256_store_ps(z2 + k + 8, _mm256_fmadd_ps(gj, _mm256_load_ps(w + k + 8), _mm256_load_ps(z2 + k + 8)));
                }
            }
            for (int j = 0; j < G; j += 8) {
                const __m256 u2 = _mm256_max_ps(_mm256_load_ps(z2 + j), zero);
                const __m256 v2 = _mm256_load_ps(z2 + G + j);
                _mm256_store_ps(g + j, _mm256_fmadd_ps(u2, v2, _mm256_load_ps(g + j)));
            }
        }

        affine(g, G, sp.W_egate.ptr, E, e_base, escore);
        alignas(32) float rh[MAX_RH];
        affine(sum.phase16, PHASE_DIM, sp.W_r1.ptr, Rh, sc.r_ctx_b, rh);
        for (int j = 0; j < Rh; j += 8) {
            _mm256_store_ps(rh + j, _mm256_max_ps(_mm256_load_ps(rh + j), zero));
        }
        affine(rh, Rh, sp.W_r2.ptr, E, sp.b_r2.ptr, rlog);
#else
        for (int j = 0; j < G; ++j) {
            g[j] = std::max(0.0f, pu[j] + sc.c_uv[j]) * (pv[j] + sc.c_uv[G + j]);
        }
        if (has_ctx_res2) {
            alignas(32) float z2[MAX_G2];
            std::memcpy(z2, sc.c_uv2, static_cast<size_t>(G2) * sizeof(float));
            for (int j = 0; j < G; ++j) {
                const float* w = sp.W_g2.ptr + static_cast<size_t>(j) * static_cast<size_t>(G2);
                for (int k = 0; k < G2; ++k) z2[k] += g[j] * w[k];
            }
            for (int j = 0; j < G; ++j) {
                g[j] += std::max(0.0f, z2[j]) * z2[G + j];
            }
        }
        std::memcpy(escore, e_base, static_cast<size_t>(E) * sizeof(float));
        for (int j = 0; j < G; ++j) {
            const float* w = sp.W_egate.ptr + static_cast<size_t>(j) * static_cast<size_t>(E);
            for (int e = 0; e < E; ++e) escore[e] += g[j] * w[e];
        }
        alignas(32) float rh[MAX_RH];
        std::memcpy(rh, sc.r_ctx_b, static_cast<size_t>(Rh) * sizeof(float));
        for (int k = 0; k < PHASE_DIM; ++k) {
            const float* w = sp.W_r1.ptr + static_cast<size_t>(k) * Rh;
            for (int j = 0; j < Rh; ++j) rh[j] += sum.phase16[k] * w[j];
        }
        std::memcpy(rlog, sp.b_r2.ptr, static_cast<size_t>(E) * sizeof(float));
        for (int j = 0; j < Rh; ++j) {
            if (rh[j] <= 0.0f) continue;
            const float* w = sp.W_r2.ptr + static_cast<size_t>(j) * static_cast<size_t>(E);
            for (int e = 0; e < E; ++e) rlog[e] += rh[j] * w[e];
        }
#endif
        float raw_val = 0.0f;
#if defined(BGBOT_DCFN_AVX2)
        if (E == 32) {
            const __m256 rl0 = _mm256_load_ps(rlog);
            const __m256 rl1 = _mm256_load_ps(rlog + 8);
            const __m256 rl2 = _mm256_load_ps(rlog + 16);
            const __m256 rl3 = _mm256_load_ps(rlog + 24);
            __m256 m256 = _mm256_max_ps(_mm256_max_ps(rl0, rl1), _mm256_max_ps(rl2, rl3));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const __m256 vmax_rl = _mm256_set1_ps(_mm_cvtss_f32(m128));
            const __m256 a0 = dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(rl0, vmax_rl));
            const __m256 a1 = dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(rl1, vmax_rl));
            const __m256 a2 = dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(rl2, vmax_rl));
            const __m256 a3 = dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(rl3, vmax_rl));
            const __m256 vsum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            const __m256 vdot = _mm256_add_ps(
                _mm256_fmadd_ps(a0, _mm256_load_ps(escore),      _mm256_mul_ps(a1, _mm256_load_ps(escore + 8))),
                _mm256_fmadd_ps(a2, _mm256_load_ps(escore + 16), _mm256_mul_ps(a3, _mm256_load_ps(escore + 24)))
            );
            __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
            s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
            const float sum_ra = _mm_cvtss_f32(_mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1)));
            __m128 d128 = _mm_add_ps(_mm256_castps256_ps128(vdot), _mm256_extractf128_ps(vdot, 1));
            d128 = _mm_add_ps(d128, _mm_movehl_ps(d128, d128));
            const float dot_ve = _mm_cvtss_f32(_mm_add_ss(d128, _mm_shuffle_ps(d128, d128, 1)));
            raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
        } else {
            const __m256 rl0 = _mm256_load_ps(rlog);
            const __m256 rl1 = _mm256_load_ps(rlog + 8);
            __m256 m256 = _mm256_max_ps(rl0, rl1);
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            const __m256 vmax_rl = _mm256_set1_ps(_mm_cvtss_f32(m128));
            const __m256 a0 = dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(rl0, vmax_rl));
            const __m256 a1 = dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(rl1, vmax_rl));
            const __m256 vsum = _mm256_add_ps(a0, a1);
            const __m256 vdot = _mm256_fmadd_ps(a0, _mm256_load_ps(escore), _mm256_mul_ps(a1, _mm256_load_ps(escore + 8)));
            __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
            s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
            const float sum_ra = _mm_cvtss_f32(_mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1)));
            __m128 d128 = _mm_add_ps(_mm256_castps256_ps128(vdot), _mm256_extractf128_ps(vdot, 1));
            d128 = _mm_add_ps(d128, _mm_movehl_ps(d128, d128));
            const float dot_ve = _mm_cvtss_f32(_mm_add_ss(d128, _mm_shuffle_ps(d128, d128, 1)));
            raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
        }
#else
        float max_rl = rlog[0];
        for (int e = 1; e < E; ++e) if (rlog[e] > max_rl) max_rl = rlog[e];
        float sum_ra = 0.0f;
        float dot_ve = 0.0f;
        for (int e = 0; e < E; ++e) {
            const float a = std::exp(std::clamp(rlog[e] - max_rl, -40.0f, 0.0f));
            sum_ra += a;
            dot_ve += a * escore[e];
        }
        raw_val = (sum_ra > 0.0f) ? (dot_ve / sum_ra) : 0.0f;
#endif

        if (out_outcomes && has_outcomes78) {
            alignas(32) float gec[MAX_G + MAX_E + 8];
            std::memcpy(gec, g, static_cast<size_t>(G) * sizeof(float));
            std::memcpy(gec + G, escore, static_cast<size_t>(E) * sizeof(float));
            std::memcpy(gec + G + E, z_cl6, 6 * sizeof(float));
            const int gec_dim = G + E + 6;

            alignas(32) float logits[OUT_PADDED];
#if defined(BGBOT_DCFN_AVX2)
            __m256 o0 = _mm256_load_ps(sc.out78_ctx_b +  0);
            __m256 o1 = _mm256_load_ps(sc.out78_ctx_b +  8);
            __m256 o2 = _mm256_load_ps(sc.out78_ctx_b + 16);
            __m256 o3 = _mm256_load_ps(sc.out78_ctx_b + 24);
            __m256 o4 = _mm256_load_ps(sc.out78_ctx_b + 32);
            __m256 o5 = _mm256_load_ps(sc.out78_ctx_b + 40);
            __m256 o6 = _mm256_load_ps(sc.out78_ctx_b + 48);
            __m256 o7 = _mm256_load_ps(sc.out78_ctx_b + 56);
            __m256 o8 = _mm256_load_ps(sc.out78_ctx_b + 64);
            __m256 o9 = _mm256_load_ps(sc.out78_ctx_b + 72);
            for (int j = 0; j < gec_dim; ++j) {
                const __m256 x = _mm256_broadcast_ss(gec + j);
                const float* w = sp.W_out78_gec.ptr + static_cast<size_t>(j) * OUT_PADDED;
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
            std::memcpy(logits, sc.out78_ctx_b, OUT_CLASSES * sizeof(float));
            for (int j = 0; j < gec_dim; ++j) {
                const float xv = gec[j];
                if (xv == 0.0f) continue;
                const float* w = sp.W_out78_gec.ptr + static_cast<size_t>(j) * OUT_PADDED;
                for (int c = 0; c < OUT_CLASSES; ++c) logits[c] += xv * w[c];
            }
#endif
            if (!cctx.has_mask_cache) {
                for (int lw = 1; lw <= 3; ++lw) {
                    for (int ll = 1; ll <= 3; ++ll) {
                        const ridge_detail::OutcomeLimits ltmp{static_cast<float>(lw), static_cast<float>(ll), 0, 0};
                        const auto m = mask_fn(ltmp, ci);
                        uint8_t* dst_m = cctx.mask78_cache[(lw - 1) * 3 + (ll - 1)];
                        for (int c = 0; c < OUT_CLASSES; ++c) dst_m[c] = m[c] ? 0xffu : 0u;
                    }
                }
                cctx.has_mask_cache = true;
            }
            const int lw_i = std::clamp(static_cast<int>(sum.limits.max_win), 1, sum.limits.no_backgammon_win ? 2 : 3);
            const int ll_i = std::clamp(static_cast<int>(sum.limits.max_loss), 1, sum.limits.no_backgammon_loss ? 2 : 3);
            const uint8_t* mask = cctx.mask78_cache[(lw_i - 1) * 3 + (ll_i - 1)];
            OutStruct& out = *out_outcomes;
            out.start_cube = std::max(1, ci.cube_value);
            out.start_owner = owner_fn(ci.owner);
            float sum_e = 0.0f;
#if defined(BGBOT_DCFN_AVX2)
            const auto allowed = [&](int q) {
                return _mm256_castsi256_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mask + q))));
            };
            __m256 vmax = _mm256_set1_ps(-1e30f);
            for (int q = 0; q < OUT_PADDED; q += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_blendv_ps(vmax, _mm256_load_ps(logits + q), allowed(q)));
            }
            vmax = _mm256_max_ps(vmax, _mm256_permute2f128_ps(vmax, vmax, 1));
            vmax = _mm256_max_ps(vmax, _mm256_permute_ps(vmax, _MM_SHUFFLE(1, 0, 3, 2)));
            vmax = _mm256_max_ps(vmax, _mm256_permute_ps(vmax, _MM_SHUFFLE(2, 3, 0, 1)));
            __m256 vsum = _mm256_setzero_ps();
            for (int q = 0; q < OUT_PADDED; q += 8) {
                const __m256 e = _mm256_and_ps(allowed(q),
                    dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(_mm256_sub_ps(_mm256_load_ps(logits + q), vmax)));
                _mm256_store_ps(logits + q, e);
                vsum = _mm256_add_ps(vsum, e);
            }
            alignas(32) float part[8];
            _mm256_store_ps(part, vsum);
            for (float x : part) sum_e += x;
#else
            float max_l = -1e30f;
            for (int c = 0; c < OUT_CLASSES; ++c) {
                if (mask[c] && logits[c] > max_l) max_l = logits[c];
            }
            for (int c = 0; c < OUT_CLASSES; ++c) {
                logits[c] = mask[c] ? std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f)) : 0.0f;
                sum_e += logits[c];
            }
#endif
            const float inv = sum_e > 0.0f ? 1.0f / sum_e : 0.0f;
            for (int c = 0; c < OUT_CLASSES; ++c) out.p[c] = logits[c] * inv;
            if (!(sum_e > 0.0f)) out.p[1] = out.p[5] = 0.5f;
        }
        return raw_val;
    }
};

} // namespace dcfn_v6
} // namespace bgbot
