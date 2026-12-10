// SPDX-License-Identifier: MPL-2.0
// Standalone C++ microbenchmark, fast dataset loader, feature encoder,
// and native AVX2 ResReGLUStrategy engine bindings.
// Links read-only against bgbot_lib without modifying bgsage/cpp/.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/encoding.h"
#include "bgbot/neural_net.h"
#include "bgbot/benchmark.h"
#include "bgbot/multipy.h"
#include "bgbot/bearoff.h"
#include "bgbot/cube.h"
#include "bgbot/cube_vig_ridge.h"
#include "bgbot/hybrid_nnue.h"
#include "bgbot/pubeval.h"
#include "bgbot/rollout.h"

#include "fast228.h"
#include "res_reglu_cpu.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include <array>
#include <string>
#include <algorithm>
#include <thread>

namespace py = pybind11;
using py::ssize_t;
using namespace bgbot;
using Clock = std::chrono::steady_clock;

static volatile float g_sink = 0.0f;

// Encode 28 discrete board slots into indices [0..807]
static inline void compute_raw28_indices(const Board& b, int16_t idx[28]) {
    int p_on = b[25];
    int o_on = b[0];
    for (int p = 0; p < 24; ++p) {
        int v = b[p + 1];
        if (v > 0) p_on += v;
        else if (v < 0) o_on -= v;
        int cv = std::clamp(v, -15, 15);
        idx[p] = static_cast<int16_t>(p * 31 + (cv + 15));
    }
    idx[24] = static_cast<int16_t>(744 + std::clamp(b[25], 0, 15));
    idx[25] = static_cast<int16_t>(760 + std::clamp(b[0], 0, 15));
    idx[26] = static_cast<int16_t>(776 + std::clamp(15 - p_on, 0, 15));
    idx[27] = static_cast<int16_t>(792 + std::clamp(15 - o_on, 0, 15));
}

// Fast C++ decoder for 20-char GNUbg position strings
static Board decode_gnubg_pos(const char* s) {
    uint8_t key[10];
    for (int k = 0; k < 10; ++k) {
        key[k] = static_cast<uint8_t>(((s[2 * k] - 'A') << 4) + (s[2 * k + 1] - 'A'));
    }
    Board checkers{};
    int i = 0, j = 0;
    for (int ind = 0; ind < 10; ++ind) {
        uint8_t cur = key[ind];
        for (int b = 0; b < 8; ++b) {
            if (cur & 1) {
                if (j < 24) {
                    if (i == 0) checkers[24 - j] -= 1;
                    else        checkers[j + 1] += 1;
                } else {
                    if (i == 0) checkers[0] += 1;
                    else        checkers[25] += 1;
                }
            } else {
                ++j;
                if (j == 25) { ++i; j = 0; }
            }
            cur >>= 1;
        }
    }
    return checkers;
}

static py::tuple load_gnubg_train_fast(const std::string& filepath) {
    std::ifstream f(filepath, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + filepath);
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    std::vector<int8_t> boards_flat;
    std::vector<float> probs_flat;
    boards_flat.reserve(1300000 * 26);
    probs_flat.reserve(1300000 * 5);

    const char* p = content.data();
    const char* end = p + content.size();
    while (p < end) {
        while (p < end && (*p == '\r' || *p == '\n' || *p == ' ' || *p == '\t')) ++p;
        if (p >= end) break;
        if (*p == '#') {
            while (p < end && *p != '\n') ++p;
            continue;
        }
        if (end - p < 25) break;
        const char* pos_start = p;
        while (p < end && *p > ' ') ++p;
        if (p - pos_start != 20) {
            while (p < end && *p != '\n') ++p;
            continue;
        }
        Board pre = decode_gnubg_pos(pos_start);
        Board post = flip(pre);

        float raw_p[5];
        bool ok = true;
        for (int k = 0; k < 5; ++k) {
            char* next_p = nullptr;
            raw_p[k] = std::strtof(p, &next_p);
            if (next_p == p) { ok = false; break; }
            p = next_p;
        }
        while (p < end && *p != '\n') ++p;
        if (!ok) continue;

        for (int i = 0; i < 26; ++i) boards_flat.push_back(static_cast<int8_t>(post[i]));
        probs_flat.push_back(1.0f - raw_p[0]);
        probs_flat.push_back(raw_p[3]);
        probs_flat.push_back(raw_p[4]);
        probs_flat.push_back(raw_p[1]);
        probs_flat.push_back(raw_p[2]);
    }

    const ssize_t n = static_cast<ssize_t>(probs_flat.size() / 5);
    py::array_t<int8_t> b_arr({n, ssize_t(26)});
    py::array_t<float> p_arr({n, ssize_t(5)});
    std::memcpy(b_arr.mutable_data(), boards_flat.data(), boards_flat.size() * sizeof(int8_t));
    std::memcpy(p_arr.mutable_data(), probs_flat.data(), probs_flat.size() * sizeof(float));
    return py::make_tuple(b_arr, p_arr);
}

static py::tuple load_rollout_train_fast(const std::string& filepath) {
    std::ifstream f(filepath, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + filepath);
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    std::vector<int8_t> boards_flat;
    std::vector<float> probs_flat;
    boards_flat.reserve(300000 * 26);
    probs_flat.reserve(300000 * 5);

    const char* p = content.data();
    const char* end = p + content.size();
    while (p < end) {
        while (p < end && (*p == '\r' || *p == '\n' || *p == ' ' || *p == '\t')) ++p;
        if (p >= end) break;
        if (*p == '#') {
            while (p < end && *p != '\n') ++p;
            continue;
        }
        int b_tmp[26];
        float p_tmp[5];
        bool ok = true;
        for (int i = 0; i < 26; ++i) {
            char* next_p = nullptr;
            b_tmp[i] = static_cast<int>(std::strtol(p, &next_p, 10));
            if (next_p == p) { ok = false; break; }
            p = next_p;
        }
        if (ok) {
            for (int k = 0; k < 5; ++k) {
                char* next_p = nullptr;
                p_tmp[k] = std::strtof(p, &next_p);
                if (next_p == p) { ok = false; break; }
                p = next_p;
            }
        }
        while (p < end && *p != '\n') ++p;
        if (!ok) continue;
        for (int i = 0; i < 26; ++i) boards_flat.push_back(static_cast<int8_t>(b_tmp[i]));
        for (int k = 0; k < 5; ++k) probs_flat.push_back(p_tmp[k]);
    }

    const ssize_t n = static_cast<ssize_t>(probs_flat.size() / 5);
    py::array_t<int8_t> b_arr({n, ssize_t(26)});
    py::array_t<float> p_arr({n, ssize_t(5)});
    std::memcpy(b_arr.mutable_data(), boards_flat.data(), boards_flat.size() * sizeof(int8_t));
    std::memcpy(p_arr.mutable_data(), probs_flat.data(), probs_flat.size() * sizeof(float));
    return py::make_tuple(b_arr, p_arr);
}

static py::array_t<int16_t> encode_raw28_batch(py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np) {
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<int16_t> out({N, ssize_t(28)});
    int16_t* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                compute_raw28_indices(b, dst + i * 28);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_race6_batch(py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np) {
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(nn_exp::RACE6_GLOBALS)});
    float* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            int p_on = 0, o_on = 0;
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                nn_exp::compute_race6_globals(b, p_on, o_on, dst + i * nn_exp::RACE6_GLOBALS);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_contact32_batch(py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np) {
    nn_exp::escape_lut();
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(nn_exp::CONTACT32_GLOBALS)});
    float* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            int p_on = 0, o_on = 0;
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                nn_exp::compute_contact32_globals(b, p_on, o_on, dst + i * nn_exp::CONTACT32_GLOBALS);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_contact44_batch(py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np) {
    nn_exp::escape_lut();
    nn_exp::contain_escape_lut();
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(nn_exp::CONTACT44_GLOBALS)});
    float* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            int p_on = 0, o_on = 0;
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                nn_exp::compute_contact44_globals(b, p_on, o_on, dst + i * nn_exp::CONTACT44_GLOBALS);
            }
        });
    }
    return out;
}

static int verify_fast_regime_routers(py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np) {
    auto info = boards_np.request();
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    int mismatches = 0;
    Board b{};
    for (ssize_t i = 0; i < N; ++i) {
        for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
        if (is_race(b)) continue;
        if (nn_exp::classify_contact_regime6(b) != nn_exp::classify_contact_regime6_ref(b)) ++mismatches;
        if (nn_exp::classify_contact_regime20(b) != nn_exp::classify_contact_regime20_ref(b)) ++mismatches;
    }
    return mismatches;
}

static py::array_t<float> encode_fast228_batch(py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np) {
    nn_exp::escape_lut();  // ensure initialized before threads start
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(nn_exp::FAST228_INPUTS)});
    float* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                nn_exp::compute_fast228_inputs(b, dst + i * nn_exp::FAST228_INPUTS);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_legacy_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
    int n_inputs)
{
    if (n_inputs != 196 && n_inputs != 244) throw std::runtime_error("n_inputs must be 196 or 244");
    init_escape_tables();
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, static_cast<ssize_t>(n_inputs)});
    float* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                if (n_inputs == 196) {
                    auto enc = compute_tesauro_inputs(b);
                    std::memcpy(dst + i * 196, enc.data(), 196 * sizeof(float));
                } else {
                    auto enc = compute_extended_contact_inputs(b);
                    std::memcpy(dst + i * 244, enc.data(), 244 * sizeof(float));
                }
            }
        });
    }
    return out;
}

static py::array_t<float> eval_phased_probs_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
    const std::vector<std::string>& weight_paths,
    const std::vector<int>& hidden_sizes)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(5)});
    float* dst = out.mutable_data();

    init_escape_tables();
    const bool phased = weight_paths.size() >= 22;
    auto strat = std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes, phased);
    for (int i = 0; i < static_cast<int>(weight_paths.size()); ++i) {
        if (strat->nn(i)) strat->nn(i)->ensure_transposed_weights();
    }
    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                auto p = strat->evaluate_probs(b, is_race(b));
                std::memcpy(dst + i * 5, p.data(), 5 * sizeof(float));
            }
        });
    }
    return out;
}

static py::array_t<float> eval_hybrid_probs_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
    const std::string& race_path,
    const std::string& contact_path)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(5)});
    float* dst = out.mutable_data();

    HybridFunnelStrategy strat(race_path, contact_path, CubeVigModel::Janowski);
    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                auto p = strat.evaluate_probs(b, is_race(b));
                std::memcpy(dst + i * 5, p.data(), 5 * sizeof(float));
            }
        });
    }
    return out;
}

static py::array_t<float> encode_ext56_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(56)});
    float* dst = out.mutable_data();

    init_escape_tables();
    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                compute_contact_aux_56(b, dst + i * 56, false);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_ext88_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(88)});
    float* dst = out.mutable_data();

    init_escape_tables();
    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                compute_contact_aux_88(b, dst + i * 88, false);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_bg80_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(80)});
    float* dst = out.mutable_data();

    init_escape_tables();
    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                compute_contact_aux_bg80(b, dst + i * 80, false);
            }
        });
    }
    return out;
}

static py::array_t<float> encode_bg112_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<float> out({N, ssize_t(112)});
    float* dst = out.mutable_data();

    init_escape_tables();
    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                compute_contact_aux_bg112(b, dst + i * 112, false);
            }
        });
    }
    return out;
}

static float verify_constructive16_parity(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    float max_diff = 0.0f;
    Board b{};
    float p_avx[16], o_avx[16], p_sc[16], o_sc[16];
    for (ssize_t i = 0; i < N; ++i) {
        for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
        compute_constructive16_for_test(b, p_avx, o_avx, false);
        compute_constructive16_for_test(b, p_sc, o_sc, true);
        for (int j = 0; j < 16; ++j) {
            max_diff = std::max(max_diff, std::abs(p_avx[j] - p_sc[j]));
            max_diff = std::max(max_diff, std::abs(o_avx[j] - o_sc[j]));
        }
    }
    return max_diff;
}

namespace {

struct FastRoll21 { int d1, d2, w; };
static constexpr std::array<FastRoll21, 21> kFastRolls21 = {{
    {1,1,1}, {2,2,1}, {3,3,1}, {4,4,1}, {5,5,1}, {6,6,1},
    {1,2,2}, {1,3,2}, {1,4,2}, {1,5,2}, {1,6,2},
    {2,3,2}, {2,4,2}, {2,5,2}, {2,6,2},
    {3,4,2}, {3,5,2}, {3,6,2},
    {4,5,2}, {4,6,2},
    {5,6,2}
}};

inline uint32_t fast_hash26(const Board& b) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < 26; ++i) h = (h ^ static_cast<uint32_t>(b[i] + 32)) * 16777619u;
    return h ^ (h >> 16);
}

inline float probs_cl_eq(const std::array<float, 5>& p) {
    return (2.0f * p[0] - 1.0f) + (p[1] - p[3]) + (p[2] - p[4]);
}

// Evaluates post-move board `ep` (mover just played, opponent on roll) at exact 2-ply expectimax
// across all 21 opponent dice rolls, sharing ONE stem base and a 256-slot cross-roll TT.
inline std::array<float, 5> eval_ep_2ply_core(
    const Board& ep,
    const HybridFunnelStrategy& strat,
    const BearoffDB* bdb,
    float* __restrict roll_eq21_out)
{
    const GameResult gr = check_game_over(ep);
    if (gr != GameResult::NOT_OVER) {
        auto tp = terminal_probs(gr);
        if (roll_eq21_out) {
            const float eq = probs_cl_eq(tp);
            for (int r = 0; r < 21; ++r) roll_eq21_out[r] = eq;
        }
        return tp;
    }
    if (bdb && bdb->is_bearoff(ep)) {
        auto bp = bdb->lookup_probs(ep, /*post_move=*/true);
        if (roll_eq21_out) {
            const float eq = probs_cl_eq(bp);
            for (int r = 0; r < 21; ++r) roll_eq21_out[r] = eq;
        }
        return bp;
    }

    const Board ob = flip(ep);
    const bool pre_race = is_race(ob);
    const int parent_head = pre_race ? -1 : strat.head_for_contact(ob);
    bool has_race_base = false, has_cont_base = false, has_pass = false;
    alignas(32) float race_stem[1024], race_inp[160];
    alignas(32) float cont_stem[1024], cont_inp[160];
    std::array<float, 5> pass_opp_p{};

    struct TT1 {
        bool valid = false;
        Board b{};
        std::array<float, 5> p{};
        float val = 0.0f;
    };
    std::array<TT1, 256> tt{};
    CubeInfo centered_ci{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, false, 0};

    std::array<double, 5> sum_p{0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<Board> moves;
    moves.reserve(64);

    for (int r = 0; r < 21; ++r) {
        moves.clear();
        possible_boards(ob, kFastRolls21[r].d1, kFastRolls21[r].d2, moves);
        std::array<float, 5> best_opp_p{};
        if (moves.empty()) {
            if (!has_pass) {
                pass_opp_p = strat.evaluate_probs(ob, ob);
                clamp_probs_to_board(pass_opp_p, ob);
                has_pass = true;
            }
            best_opp_p = pass_opp_p;
        } else {
            float best_val = -1e30f;
            for (const auto& m : moves) {
                auto& slot = tt[fast_hash26(m) & 255u];
                if (!slot.valid || slot.b != m) {
                    const GameResult mgr = check_game_over(m);
                    std::array<float, 5> mp;
                    if (mgr != GameResult::NOT_OVER) {
                        mp = terminal_probs(mgr);
                    } else if (bdb && bdb->is_bearoff(m)) {
                        mp = bdb->lookup_probs(m, /*post_move=*/true);
                    } else if (is_race(m)) {
                        if (!has_race_base) {
                            strat.race_net().save_stem_base(ob, race_stem, race_inp, false);
                            has_race_base = true;
                        }
                        mp = strat.race_net().forward_board_delta(m, ob, race_stem, race_inp, 0, false);
                        clamp_probs_to_board(mp, m);
                    } else {
                        const int eff_h = (parent_head >= 0) ? parent_head : strat.head_for_contact(m);
                        const HybridNNUENet& cnet = strat.net_for_contact_head(eff_h);
                        const int loc_h = strat.local_head_for(eff_h);
                        if (!has_cont_base) {
                            cnet.save_stem_base(ob, cont_stem, cont_inp, false);
                            has_cont_base = true;
                        }
                        mp = cnet.forward_board_delta(m, ob, cont_stem, cont_inp, loc_h, false);
                        clamp_probs_to_board(mp, m);
                    }
                    const float v = post_move_cubeful_equity_1ply(m, mp, centered_ci, -1.0f, CubeVigModel::Janowski);
                    slot = {true, m, mp, v};
                }
                if (slot.val > best_val) {
                    best_val = slot.val;
                    best_opp_p = slot.p;
                }
            }
        }
        const auto mover_r = invert_probs(best_opp_p);
        const int w = kFastRolls21[r].w;
        for (int k = 0; k < 5; ++k) sum_p[k] += w * static_cast<double>(mover_r[k]);
        if (roll_eq21_out) roll_eq21_out[r] = probs_cl_eq(mover_r);
    }

    std::array<float, 5> out_p{};
    for (int k = 0; k < 5; ++k) out_p[k] = static_cast<float>(sum_p[k] * (1.0 / 36.0));
    clamp_probs_to_board(out_p, ep);
    return out_p;
}

// Evaluates post-move board `ep` at 3-ply expectimax (Top-4 1-ply filtered opponent replies per roll,
// scored with exact 2-ply + a 512-slot 2-ply transposition table across the 21 opponent rolls).
inline std::array<float, 5> eval_ep_3ply_core(
    const Board& ep,
    const HybridFunnelStrategy& strat,
    const BearoffDB* bdb,
    float* __restrict roll_eq21_out)
{
    const GameResult gr = check_game_over(ep);
    if (gr != GameResult::NOT_OVER || (bdb && bdb->is_bearoff(ep))) {
        return eval_ep_2ply_core(ep, strat, bdb, roll_eq21_out);
    }

    const Board ob = flip(ep);
    const bool pre_race = is_race(ob);
    const int parent_head = pre_race ? -1 : strat.head_for_contact(ob);
    bool has_race_base = false, has_cont_base = false, has_pass = false;
    alignas(32) float race_stem[1024], race_inp[160];
    alignas(32) float cont_stem[1024], cont_inp[160];
    std::array<float, 5> pass_opp_2p{};

    struct TT1 { bool valid = false; Board b{}; float val1 = 0.0f; };
    struct TT2 { bool valid = false; Board b{}; std::array<float, 5> p2{}; float val2 = 0.0f; };
    std::array<TT1, 256> tt1{};
    std::vector<TT2> tt2(512);
    CubeInfo centered_ci{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, false, 0};

    std::array<double, 5> sum_p{0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<Board> moves;
    moves.reserve(64);
    std::vector<std::pair<float, int>> scored;
    scored.reserve(64);

    for (int r = 0; r < 21; ++r) {
        moves.clear();
        possible_boards(ob, kFastRolls21[r].d1, kFastRolls21[r].d2, moves);
        std::array<float, 5> best_opp_p2{};
        if (moves.empty()) {
            if (!has_pass) {
                pass_opp_2p = eval_ep_2ply_core(ob, strat, bdb, nullptr);
                has_pass = true;
            }
            best_opp_p2 = pass_opp_2p;
        } else if (moves.size() == 1) {
            const auto& m = moves[0];
            auto& s2 = tt2[fast_hash26(m) & 511u];
            if (!s2.valid || s2.b != m) {
                auto p2 = eval_ep_2ply_core(m, strat, bdb, nullptr);
                float v2 = post_move_cubeful_equity_1ply(m, p2, centered_ci, -1.0f, CubeVigModel::Janowski);
                s2 = {true, m, p2, v2};
            }
            best_opp_p2 = s2.p2;
        } else {
            scored.clear();
            for (int i = 0; i < static_cast<int>(moves.size()); ++i) {
                const auto& m = moves[i];
                auto& s1 = tt1[fast_hash26(m) & 255u];
                if (!s1.valid || s1.b != m) {
                    const GameResult mgr = check_game_over(m);
                    std::array<float, 5> mp;
                    if (mgr != GameResult::NOT_OVER) mp = terminal_probs(mgr);
                    else if (bdb && bdb->is_bearoff(m)) mp = bdb->lookup_probs(m, true);
                    else if (is_race(m)) {
                        if (!has_race_base) { strat.race_net().save_stem_base(ob, race_stem, race_inp, false); has_race_base = true; }
                        mp = strat.race_net().forward_board_delta(m, ob, race_stem, race_inp, 0, false);
                        clamp_probs_to_board(mp, m);
                    } else {
                        if (!has_cont_base) { strat.contact_net().save_stem_base(ob, cont_stem, cont_inp, false); has_cont_base = true; }
                        mp = strat.contact_net().forward_board_delta(m, ob, cont_stem, cont_inp, parent_head, false);
                        clamp_probs_to_board(mp, m);
                    }
                    s1 = {true, m, post_move_cubeful_equity_1ply(m, mp, centered_ci, -1.0f, CubeVigModel::Janowski)};
                }
                scored.push_back({s1.val1, i});
            }
            const int k_keep = std::min<int>(4, static_cast<int>(scored.size()));
            std::partial_sort(scored.begin(), scored.begin() + k_keep, scored.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            float best_v2 = -1e30f;
            for (int j = 0; j < k_keep; ++j) {
                const auto& m = moves[scored[j].second];
                auto& s2 = tt2[fast_hash26(m) & 511u];
                if (!s2.valid || s2.b != m) {
                    auto p2 = eval_ep_2ply_core(m, strat, bdb, nullptr);
                    float v2 = post_move_cubeful_equity_1ply(m, p2, centered_ci, -1.0f, CubeVigModel::Janowski);
                    s2 = {true, m, p2, v2};
                }
                if (s2.val2 > best_v2) {
                    best_v2 = s2.val2;
                    best_opp_p2 = s2.p2;
                }
            }
        }
        const auto mover_r = invert_probs(best_opp_p2);
        const int w = kFastRolls21[r].w;
        for (int k = 0; k < 5; ++k) sum_p[k] += w * static_cast<double>(mover_r[k]);
        if (roll_eq21_out) roll_eq21_out[r] = probs_cl_eq(mover_r);
    }

    std::array<float, 5> out_p{};
    for (int k = 0; k < 5; ++k) out_p[k] = static_cast<float>(sum_p[k] * (1.0 / 36.0));
    clamp_probs_to_board(out_p, ep);
    return out_p;
}

} // namespace

static py::tuple eval_2ply_expectimax_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
    const std::string& race_path,
    const std::string& contact_path,
    const std::string& bearoff_path = "")
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);

    py::array_t<float> out_p({N, ssize_t(5)});
    py::array_t<float> out_r({N, ssize_t(21)});
    float* dst_p = out_p.mutable_data();
    float* dst_r = out_r.mutable_data();

    init_escape_tables();
    HybridFunnelStrategy strat(race_path, contact_path, CubeVigModel::Janowski);
    std::unique_ptr<BearoffDB> bdb;
    if (!bearoff_path.empty()) {
        auto db = std::make_unique<BearoffDB>();
        if (db->load(bearoff_path)) bdb = std::move(db);
    }

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        std::atomic<ssize_t> next_chunk{0};
        constexpr ssize_t kTile = 64;
        multipy_parallel_for(nt, nt, [&](int) {
            Board b{};
            while (true) {
                const ssize_t s = next_chunk.fetch_add(kTile, std::memory_order_relaxed);
                if (s >= N) break;
                const ssize_t e = std::min(N, s + kTile);
                for (ssize_t i = s; i < e; ++i) {
                    for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                    auto p2 = eval_ep_2ply_core(b, strat, bdb.get(), dst_r + i * 21);
                    std::memcpy(dst_p + i * 5, p2.data(), 5 * sizeof(float));
                }
            }
        });
    }
    return py::make_tuple(out_p, out_r);
}

static py::tuple eval_3ply_expectimax_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
    const std::string& race_path,
    const std::string& contact_path,
    const std::string& bearoff_path = "")
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);

    py::array_t<float> out_p({N, ssize_t(5)});
    py::array_t<float> out_r({N, ssize_t(21)});
    float* dst_p = out_p.mutable_data();
    float* dst_r = out_r.mutable_data();

    init_escape_tables();
    HybridFunnelStrategy strat(race_path, contact_path, CubeVigModel::Janowski);
    std::unique_ptr<BearoffDB> bdb;
    if (!bearoff_path.empty()) {
        auto db = std::make_unique<BearoffDB>();
        if (db->load(bearoff_path)) bdb = std::move(db);
    }

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        std::atomic<ssize_t> next_chunk{0};
        constexpr ssize_t kTile = 16;
        multipy_parallel_for(nt, nt, [&](int) {
            Board b{};
            while (true) {
                const ssize_t s = next_chunk.fetch_add(kTile, std::memory_order_relaxed);
                if (s >= N) break;
                const ssize_t e = std::min(N, s + kTile);
                for (ssize_t i = s; i < e; ++i) {
                    for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                    auto p3 = eval_ep_3ply_core(b, strat, bdb.get(), dst_r + i * 21);
                    std::memcpy(dst_p + i * 5, p3.data(), 5 * sizeof(float));
                }
            }
        });
    }
    return py::make_tuple(out_p, out_r);
}

// Ultra-fast 32-thread Common-Random-Number (CRN) 2T/3T Rollout Labeler:
// Shares a single L3-resident BearoffDB + HybridFunnelStrategy across all hardware threads,
// gives all candidates within group `g` `[offsets[g], offsets[g+1])` the EXACT same stratified
// dice sequences (Common Random Numbers) + warm cross-sibling SharedPosCache, and clears
// thread-local caches + reseeds independently between groups.
static py::tuple eval_2t_crn_groups_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> offsets_np,
    const std::string& race_path,
    const std::string& contact_path,
    const std::string& bearoff_path = "",
    int n_trials = 72,
    int truncation_depth = 7,
    int decision_ply = 2,
    int truncation_ply = 2,
    int late_ply = 1,
    int late_threshold = 1,
    uint32_t base_seed = 20261225u)
{
    auto b_info = boards_np.request();
    if (b_info.ndim != 2 || b_info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 boards");
    const ssize_t N = b_info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(b_info.ptr);

    auto o_info = offsets_np.request();
    if (o_info.ndim != 1 || o_info.shape[0] < 2) throw std::runtime_error("Expected [G+1] int32 offsets");
    const ssize_t G = o_info.shape[0] - 1;
    const int32_t* offs = static_cast<const int32_t*>(o_info.ptr);
    if (offs[0] != 0 || offs[G] != static_cast<int32_t>(N)) {
        throw std::runtime_error("offsets[0] must be 0 and offsets[G] must equal N");
    }

    py::array_t<float> out_p({N, ssize_t(5)});
    py::array_t<float> out_se(N);
    float* dst_p = out_p.mutable_data();
    float* dst_se = out_se.mutable_data();

    init_escape_tables();
    auto funnel = std::make_shared<HybridFunnelStrategy>(race_path, contact_path, CubeVigModel::Janowski);
    std::unique_ptr<BearoffDB> bdb;
    if (!bearoff_path.empty()) {
        auto db = std::make_unique<BearoffDB>();
        if (db->load(bearoff_path)) bdb = std::move(db);
    }
    std::shared_ptr<Strategy> base_strat = funnel;
    if (bdb) {
        base_strat = std::make_shared<BearoffStrategy>(funnel, bdb.get());
    }

    RolloutConfig cfg;
    cfg.n_trials = n_trials;
    cfg.truncation_depth = truncation_depth;
    cfg.decision_ply = decision_ply;
    cfg.truncation_ply = truncation_ply;
    cfg.late_ply = late_ply;
    cfg.late_threshold = late_threshold;
    cfg.ultra_late_threshold = 9999;
    cfg.enable_vr = true;
    cfg.cubeful_trial_moves = false;
    cfg.n_threads = 1;
    cfg.parallelize_trials = false;
    cfg.filter = MoveFilters::TINY;

    {
        py::gil_scoped_release rel;
        const auto t0 = Clock::now();
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        std::atomic<ssize_t> next_g{0};
        std::atomic<ssize_t> done_boards{0};

        multipy_parallel_for(nt, nt, [&](int) {
            RolloutStrategy rs(base_strat, cfg);
            if (bdb) rs.set_bearoff_db(bdb.get());
            Board b{};

            while (true) {
                const ssize_t g = next_g.fetch_add(1, std::memory_order_relaxed);
                if (g >= G) break;
                const int32_t s = offs[g];
                const int32_t e = offs[g + 1];
                if (e <= s) continue;

                rs.clear_internal_caches();
                rs.set_seed(base_seed + static_cast<uint32_t>(g) * 2654435761u);

                for (int32_t i = s; i < e; ++i) {
                    for (int k = 0; k < 26; ++k) b[k] = src[static_cast<ssize_t>(i) * 26 + k];
                    const GameResult gr = check_game_over(b);
                    if (gr != GameResult::NOT_OVER) {
                        auto tp = terminal_probs(gr);
                        std::memcpy(dst_p + static_cast<ssize_t>(i) * 5, tp.data(), 5 * sizeof(float));
                        dst_se[i] = 0.0f;
                    } else if (bdb && bdb->is_bearoff(b)) {
                        auto bp = bdb->lookup_probs(b, /*post_move=*/true);
                        std::memcpy(dst_p + static_cast<ssize_t>(i) * 5, bp.data(), 5 * sizeof(float));
                        dst_se[i] = 0.0f;
                    } else {
                        auto rr = rs.rollout_position(b);
                        std::memcpy(dst_p + static_cast<ssize_t>(i) * 5, rr.mean_probs.data(), 5 * sizeof(float));
                        dst_se[i] = static_cast<float>(rr.std_error);
                    }
                }

                const ssize_t prev_b = done_boards.fetch_add(e - s, std::memory_order_relaxed);
                const ssize_t cur_b = prev_b + (e - s);
                if ((prev_b / 10000) < (cur_b / 10000) || cur_b == N) {
                    const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
                    std::printf("    [2T-CRN] %zd / %zd boards (%.1f%%) | %.1f boards/s | elapsed=%.1fs\n",
                                cur_b, N, 100.0 * double(cur_b) / std::max<ssize_t>(1, N),
                                double(cur_b) / std::max(1e-6, dt), dt);
                    std::fflush(stdout);
                }
            }
        });
    }
    return py::make_tuple(out_p, out_se);
}

static py::array_t<int8_t> classify_regime27_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<int8_t> out(N);
    int8_t* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                if (is_race(b)) dst[i] = -1;
                else            dst[i] = static_cast<int8_t>(hnfl_detail::classify_contact_regime27(b));
            }
        });
    }
    return out;
}

static py::array_t<int8_t> classify_regime20_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<int8_t> out(N);
    int8_t* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                if (is_race(b)) dst[i] = -1;
                else            dst[i] = static_cast<int8_t>(nn_exp::classify_contact_regime20(b));
            }
        });
    }
    return out;
}

static py::array_t<int8_t> classify_regime6_batch(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np)
{
    auto info = boards_np.request();
    if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8 array");
    const ssize_t N = info.shape[0];
    const int8_t* src = static_cast<const int8_t*>(info.ptr);
    py::array_t<int8_t> out(N);
    int8_t* dst = out.mutable_data();

    {
        py::gil_scoped_release rel;
        const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const ssize_t chunk = (N + nt - 1) / nt;
        multipy_parallel_for(nt, nt, [&](int t) {
            const ssize_t s = t * chunk;
            const ssize_t e = std::min(N, s + chunk);
            Board b{};
            for (ssize_t i = s; i < e; ++i) {
                for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                if (is_race(b)) dst[i] = -1;
                else            dst[i] = static_cast<int8_t>(nn_exp::classify_contact_regime6(b));
            }
        });
    }
    return out;
}

struct FastBMSet {
    std::vector<BenchmarkScenario> scenarios;
    size_t size() const { return scenarios.size(); }
};

static std::shared_ptr<FastBMSet> load_bm_fast(const std::string& filepath, int step = 1) {
    auto out = std::make_shared<FastBMSet>();
    std::ifstream f(filepath);
    if (!f) throw std::runtime_error("Cannot open " + filepath);
    std::string line;
    int move_idx = 0;
    while (std::getline(f, line)) {
        if (line.size() < 25 || line[0] != 'm' || line[1] != ' ') continue;
        if ((move_idx++ % step) != 0) continue;

        std::istringstream iss(line);
        std::string tag, pos_str;
        int d1 = 0, d2 = 0;
        iss >> tag >> pos_str >> d1 >> d2;
        if (pos_str.size() != 20) continue;

        BenchmarkScenario sc;
        sc.start_board = decode_gnubg_pos(pos_str.c_str());
        sc.die1 = d1;
        sc.die2 = d2;

        std::string rpos;
        while (iss >> rpos) {
            if (rpos.size() != 20) break;
            sc.ranked_boards.push_back(decode_gnubg_pos(rpos.c_str()));
            double err = 0.0;
            if (!(iss >> err)) err = 0.0;
            sc.ranked_errors.push_back(err);
        }
        out->scenarios.push_back(std::move(sc));
    }
    return out;
}

static py::dict score_bm_phased(
    const FastBMSet& bm,
    const std::vector<std::string>& weight_paths,
    const std::vector<int>& hidden_sizes,
    int n_threads,
    int n_plies = 1)
{
    init_escape_tables();
    const bool phased = weight_paths.size() >= 22;
    auto base = std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes, phased);
    for (int i = 0; i < static_cast<int>(weight_paths.size()); ++i) {
        if (base->nn(i)) base->nn(i)->ensure_transposed_weights();
    }
    double elapsed_s = 0.0;
    BenchmarkResult r;
    if (n_plies <= 1) {
        py::gil_scoped_release rel;
        auto t0 = Clock::now();
        r = score_benchmarks(*base, bm.scenarios, n_threads);
        elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
    } else {
        auto mp = std::make_shared<MultiPlyStrategy>(base, n_plies, MoveFilters::TINY);
        static auto pubeval = std::make_shared<PubEval>();
        mp->set_move_prefilter(pubeval);
        mp->clear_cache();
        clear_cubeful_eval_cache();
        py::gil_scoped_release rel;
        auto t0 = Clock::now();
        r = score_benchmarks(*mp, bm.scenarios, n_threads);
        elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }
    py::dict d;
    d["er"] = r.score();
    d["count"] = r.count;
    d["elapsed_s"] = elapsed_s;
    return d;
}

// ============================================================================
// Native C++ Engine Wrapper for ResReGLUStrategy (1-ply, N-ply, Cubeful, Benchmarks)
// ============================================================================
class NativeResReGLUEngine {
public:
    std::shared_ptr<nn_exp::ResReGLUStrategy> raw_strat_;
    std::shared_ptr<BearoffDB> bearoff_db_;
    std::shared_ptr<Strategy> eval_strat_;

    NativeResReGLUEngine(const std::string& race_path,
                         const std::string& contact_path,
                         const std::string& bearoff_path = "",
                         bool use_int8 = false,
                         int vig_code = 2)
    {
        nn_exp::escape_lut();
        raw_strat_ = std::make_shared<nn_exp::ResReGLUStrategy>(
            race_path, contact_path, use_int8, vig_code);
        if (!bearoff_path.empty()) {
            bearoff_db_ = std::make_shared<BearoffDB>();
            if (bearoff_db_->load(bearoff_path)) {
                eval_strat_ = std::make_shared<BearoffStrategy>(raw_strat_, bearoff_db_.get());
            } else {
                eval_strat_ = raw_strat_;
            }
        } else {
            eval_strat_ = raw_strat_;
        }
    }

    // Batch evaluate post-move boards in C++ (for 20k rollout benchmark scoring)
    py::array_t<float> evaluate_boards_batch(
        py::array_t<int8_t, py::array::c_style | py::array::forcecast> boards_np,
        bool use_bearoff = false) const
    {
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26) throw std::runtime_error("Expected [N, 26] int8");
        const ssize_t N = info.shape[0];
        const int8_t* src = static_cast<const int8_t*>(info.ptr);
        py::array_t<float> out({N, ssize_t(5)});
        float* dst = out.mutable_data();

        const Strategy& st = use_bearoff ? *eval_strat_ : *raw_strat_;
        {
            py::gil_scoped_release rel;
            const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            const ssize_t chunk = (N + nt - 1) / nt;
            multipy_parallel_for(nt, nt, [&](int t) {
                const ssize_t s = t * chunk;
                const ssize_t e = std::min(N, s + chunk);
                Board b{};
                for (ssize_t i = s; i < e; ++i) {
                    for (int k = 0; k < 26; ++k) b[k] = src[i * 26 + k];
                    auto p = st.evaluate_probs(b, is_race(b));
                    std::memcpy(dst + i * 5, p.data(), 5 * sizeof(float));
                }
            });
        }
        return out;
    }

    // Score a FastBMSet at 1-ply or N-ply
    py::dict score_bm(const FastBMSet& bm, int n_threads = 16, int n_plies = 1) const {
        double elapsed_s = 0.0;
        BenchmarkResult r;
        if (n_plies <= 1) {
            py::gil_scoped_release rel;
            auto t0 = Clock::now();
            r = score_benchmarks(*raw_strat_, bm.scenarios, n_threads);
            elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
        } else {
            auto mp = std::make_shared<MultiPlyStrategy>(eval_strat_, n_plies, MoveFilters::TINY);
            if (bearoff_db_ && bearoff_db_->is_loaded()) mp->set_bearoff_db(bearoff_db_.get());
            static auto pubeval = std::make_shared<PubEval>();
            mp->set_move_prefilter(pubeval);
            mp->clear_cache();
            clear_cubeful_eval_cache();
            py::gil_scoped_release rel;
            auto t0 = Clock::now();
            r = score_benchmarks(*mp, bm.scenarios, n_threads);
            elapsed_s = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        py::dict d;
        d["er"] = r.score();
        d["count"] = r.count;
        d["elapsed_s"] = elapsed_s;
        return d;
    }

    // Single-core C++ micro-profiler matching profile_s11_components
    py::dict profile_micro(
        const std::vector<std::array<int, 26>>& contact_boards_in,
        const std::vector<std::pair<int, int>>& contact_dice,
        const std::vector<std::array<int, 26>>& race_boards_in,
        const std::vector<std::pair<int, int>>& race_dice,
        int repeats) const
    {
        std::vector<Board> c_boards(contact_boards_in.begin(), contact_boards_in.end());
        std::vector<Board> r_boards(race_boards_in.begin(), race_boards_in.end());

        std::vector<std::vector<Board>> c_cands(c_boards.size());
        size_t total_c_cands = 0;
        for (size_t i = 0; i < c_boards.size(); ++i) {
            possible_boards(c_boards[i], contact_dice[i].first, contact_dice[i].second, c_cands[i]);
            total_c_cands += c_cands[i].size();
        }

        std::vector<std::vector<Board>> r_cands(r_boards.size());
        size_t total_r_cands = 0;
        for (size_t i = 0; i < r_boards.size(); ++i) {
            possible_boards(r_boards[i], race_dice[i].first, race_dice[i].second, r_cands[i]);
            total_r_cands += r_cands[i].size();
        }

        py::dict res;
        // 1. Fast228 single-pass encoder timing
        {
            float acc = 0.0f;
            alignas(32) float buf[256];
            auto t0 = Clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                for (const auto& b : c_boards) {
                    nn_exp::compute_fast228_inputs(b, buf);
                    acc += buf[0] + buf[200] + buf[224];
                }
            }
            res["encode_fast228_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                     / (double(repeats) * c_boards.size());
            g_sink = acc;
        }

        // 2. Contact dense board->probs timing (includes encoding + NN forward!)
        {
            float acc = 0.0f;
            auto t0 = Clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                for (const auto& b : c_boards) {
                    int h = raw_strat_->head_for_contact(b);
                    auto out = raw_strat_->contact_net_.forward_board(b, h);
                    acc += out[0];
                }
            }
            res["contact_dense_total_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                          / (double(repeats) * c_boards.size());
            g_sink = acc;
        }

        // 3. Race dense board->probs timing (includes encoding + NN forward!)
        {
            float acc = 0.0f;
            auto t0 = Clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                for (const auto& b : r_boards) {
                    auto out = raw_strat_->race_net_.forward_board(b, 0);
                    acc += out[0];
                }
            }
            res["race_dense_total_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                       / (double(repeats) * r_boards.size());
            g_sink = acc;
        }

        // 4. Contact sibling decision evaluation (per candidate, via best_move_index)
        {
            int acc = 0;
            auto t0 = Clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                for (size_t i = 0; i < c_boards.size(); ++i) {
                    if (c_cands[i].size() > 1) {
                        acc += raw_strat_->best_move_index(c_cands[i], c_boards[i]);
                    }
                }
            }
            res["contact_sibling_per_cand_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                               / (double(repeats) * total_c_cands);
            g_sink = static_cast<float>(acc);
        }

        // 5. Race sibling decision evaluation (per candidate, via best_move_index)
        {
            int acc = 0;
            auto t0 = Clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                for (size_t i = 0; i < r_boards.size(); ++i) {
                    if (r_cands[i].size() > 1) {
                        acc += raw_strat_->best_move_index(r_cands[i], r_boards[i]);
                    }
                }
            }
            res["race_sibling_per_cand_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                            / (double(repeats) * total_r_cands);
            g_sink = static_cast<float>(acc);
        }

        return res;
    }

    // Native C++ cubeful checker play (returns best post-move board + equity) for Money/Match BenchmarkBot!
    py::tuple cubeful_best_checker_move(
        const std::array<int, 26>& board_in, int d1, int d2,
        int cube_value, int owner_code, int away1, int away2, bool is_crawford,
        bool jacoby, bool beaver, int n_plies) const
    {
        Board b = board_in;
        CubeOwner owner = (owner_code == 1) ? CubeOwner::PLAYER
                        : (owner_code == 2) ? CubeOwner::OPPONENT
                        : CubeOwner::CENTERED;
        Board best_board{};
        float best_eq = 0.0f;
        {
            py::gil_scoped_release rel;
            std::vector<Board> cands;
            possible_boards(b, d1, d2, cands);
            if (cands.empty()) {
                best_board = b;
            } else if (cands.size() == 1) {
                best_board = cands[0];
            } else if (n_plies <= 1) {
                CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby, beaver, 0};
                std::vector<double> cl_eqs(cands.size());
                std::vector<std::array<float, 5>> probs(cands.size());
                eval_strat_->batch_evaluate_candidates_equity_probs(cands, b, cl_eqs.data(), probs.data());
                std::vector<float> cf_vals(cands.size());
                const bool use_fitted = fitted_cube_vig_supported(ci, eval_strat_->cube_vig_model());
                for (size_t i = 0; i < cands.size(); ++i) {
                    auto p_copy = probs[i];
                    cf_vals[i] = use_fitted
                        ? checker_vig_from_endpoint_probs(cands[i], p_copy, ci, *eval_strat_)
                        : post_move_cubeful_equity_1ply(cands[i], p_copy, ci, -1.0f, eval_strat_->cube_vig_model());
                }
                int bi = pick_best_with_tiebreak(cf_vals.data(), probs.data(), static_cast<int>(cands.size()));
                best_board = cands[bi];
                best_eq = cf_vals[bi];
            } else {
                // N-ply cubeful checker play (opponent's perspective -> negate & argmax)
                CubeOwner opp_owner = flip_owner(owner);
                CubeInfo opp_ci{cube_value, opp_owner,
                                {std::max(away2, 0), std::max(away1, 0), is_crawford},
                                -1.0f, jacoby, beaver, 0};
                const auto res = cubeful_checker_endpoints_nply(b, cands, opp_ci, *eval_strat_, n_plies, 1);
                std::vector<float> mover_eqs(cands.size());
                std::vector<std::array<float, 5>> mover_probs(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    mover_eqs[i] = -res[i].equity;
                    mover_probs[i] = invert_probs(res[i].probs);
                }
                int bi = pick_best_with_tiebreak(mover_eqs.data(), mover_probs.data(), static_cast<int>(cands.size()));
                best_board = cands[bi];
                best_eq = mover_eqs[bi];
            }
        }
        std::vector<int> out_b(best_board.begin(), best_board.end());
        return py::make_tuple(out_b, best_eq);
    }

    // Native C++ cubeful cube decision (returns (should_double, should_take)) for Money/Match BenchmarkBot!
    py::tuple cubeful_cube_action(
        const std::array<int, 26>& board_in,
        int cube_value, int owner_code, int away1, int away2, bool is_crawford,
        bool jacoby, bool beaver, int n_plies) const
    {
        Board b = board_in;
        CubeOwner owner = (owner_code == 1) ? CubeOwner::PLAYER
                        : (owner_code == 2) ? CubeOwner::OPPONENT
                        : CubeOwner::CENTERED;
        CubeInfo ci{cube_value, owner, {away1, away2, is_crawford}, -1.0f, jacoby, beaver, 0};
        CubeDecision cd{};
        {
            py::gil_scoped_release rel;
            if (n_plies <= 1) {
                Board flipped = flip(b);
                auto opp_p = eval_strat_->evaluate_probs(flipped, is_race(flipped));
                auto roller_p = invert_probs(opp_p);
                clamp_probs_to_board(roller_p, b);
                float cx = -1.0f;
                if (!fitted_cube_vig_supported(ci, eval_strat_->cube_vig_model())) {
                    auto [pp, op] = pip_counts(b);
                    cx = cube_efficiency(roller_p, is_race(b), pp, op, eval_strat_->cube_vig_model(), !ci.is_money());
                }
                cd = evaluate_cube_vig_1ply(b, roller_p, ci, *eval_strat_, cx);
            } else {
                static PubEval pe_filter;
                cd = cube_decision_nply(b, ci, *eval_strat_, n_plies, MoveFilters::TINY, 1, &pe_filter, nullptr);
            }
        }
        return py::make_tuple(cd.should_double, cd.should_take);
    }
};

static py::dict profile_s11_components(
    const std::vector<std::string>& weight_paths,
    const std::vector<int>& hidden_sizes,
    const std::vector<std::array<int, 26>>& contact_boards_in,
    const std::vector<std::pair<int, int>>& contact_dice,
    const std::vector<std::array<int, 26>>& race_boards_in,
    const std::vector<std::pair<int, int>>& race_dice,
    int repeats)
{
    init_escape_tables();
    const bool phased = weight_paths.size() >= 22;
    BackgameAwarePairStrategy s11(weight_paths, hidden_sizes, phased);
    for (int i = 0; i < static_cast<int>(weight_paths.size()); ++i) {
        if (s11.nn(i)) s11.nn(i)->ensure_transposed_weights();
    }

    std::vector<Board> c_boards(contact_boards_in.begin(), contact_boards_in.end());
    std::vector<Board> r_boards(race_boards_in.begin(), race_boards_in.end());

    std::vector<std::vector<Board>> c_cands(c_boards.size());
    size_t total_c_cands = 0;
    for (size_t i = 0; i < c_boards.size(); ++i) {
        possible_boards(c_boards[i], contact_dice[i].first, contact_dice[i].second, c_cands[i]);
        total_c_cands += c_cands[i].size();
    }

    std::vector<std::vector<Board>> r_cands(r_boards.size());
    size_t total_r_cands = 0;
    for (size_t i = 0; i < r_boards.size(); ++i) {
        possible_boards(r_boards[i], race_dice[i].first, race_dice[i].second, r_cands[i]);
        total_r_cands += r_cands[i].size();
    }

    py::dict res;
    {
        float acc = 0.0f;
        auto t0 = Clock::now();
        for (int rep = 0; rep < repeats; ++rep) {
            for (const auto& b : c_boards) {
                auto enc = compute_extended_contact_inputs(b);
                acc += enc[0] + enc[200];
            }
        }
        res["encode_extended_244_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                      / (double(repeats) * c_boards.size());
        g_sink = acc;
    }
    {
        float acc = 0.0f;
        auto t0 = Clock::now();
        for (int rep = 0; rep < repeats; ++rep) {
            for (const auto& b : c_boards) {
                auto out = s11.evaluate_probs(b, false);
                acc += out[0];
            }
        }
        res["s11_contact_dense_total_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                          / (double(repeats) * c_boards.size());
        g_sink = acc;
    }
    {
        int acc = 0;
        std::vector<double> eqs(128);
        auto t0 = Clock::now();
        for (int rep = 0; rep < repeats; ++rep) {
            for (size_t i = 0; i < c_boards.size(); ++i) {
                if (c_cands[i].size() > 1) {
                    if (eqs.size() < c_cands[i].size()) eqs.resize(c_cands[i].size());
                    acc += s11.batch_evaluate_candidates_equity(c_cands[i], c_boards[i], eqs.data());
                }
            }
        }
        res["s11_contact_sibling_per_cand_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                               / (double(repeats) * total_c_cands);
        g_sink = static_cast<float>(acc);
    }
    {
        int acc = 0;
        std::vector<double> eqs(128);
        auto t0 = Clock::now();
        for (int rep = 0; rep < repeats; ++rep) {
            for (size_t i = 0; i < r_boards.size(); ++i) {
                if (r_cands[i].size() > 1) {
                    if (eqs.size() < r_cands[i].size()) eqs.resize(r_cands[i].size());
                    acc += s11.batch_evaluate_candidates_equity(r_cands[i], r_boards[i], eqs.data());
                }
            }
        }
        res["s11_race_sibling_per_cand_ns"] = std::chrono::duration<double, std::nano>(Clock::now() - t0).count()
                                            / (double(repeats) * total_r_cands);
        g_sink = static_cast<float>(acc);
    }
    return res;
}

PYBIND11_MODULE(nn_arch_micro, m) {
    m.def("profile_s11_components", &profile_s11_components);
    py::class_<FastBMSet, std::shared_ptr<FastBMSet>>(m, "FastBMSet")
        .def("size", &FastBMSet::size);
    m.def("load_bm_fast", &load_bm_fast, py::arg("filepath"), py::arg("step") = 1);
    m.def("score_bm_phased", &score_bm_phased,
          py::arg("bm"), py::arg("weight_paths"), py::arg("hidden_sizes"),
          py::arg("n_threads") = 0, py::arg("n_plies") = 1);
    m.def("load_gnubg_train_fast", &load_gnubg_train_fast);
    m.def("load_rollout_train_fast", &load_rollout_train_fast);
    m.def("encode_raw28_batch", &encode_raw28_batch);
    m.def("encode_race6_batch", &encode_race6_batch);
    m.def("encode_contact32_batch", &encode_contact32_batch);
    m.def("encode_contact44_batch", &encode_contact44_batch);
    m.def("verify_fast_regime_routers", &verify_fast_regime_routers);
    m.def("encode_fast228_batch", &encode_fast228_batch);
    m.def("encode_legacy_batch", &encode_legacy_batch);
    m.def("encode_ext56_batch", &encode_ext56_batch);
    m.def("encode_ext88_batch", &encode_ext88_batch);
    m.def("encode_bg80_batch", &encode_bg80_batch);
    m.def("encode_bg112_batch", &encode_bg112_batch);
    m.def("verify_constructive16_parity", &verify_constructive16_parity);
    m.def("eval_2ply_expectimax_batch", &eval_2ply_expectimax_batch,
          py::arg("boards_np"), py::arg("race_path"), py::arg("contact_path"), py::arg("bearoff_path") = "");
    m.def("eval_3ply_expectimax_batch", &eval_3ply_expectimax_batch,
          py::arg("boards_np"), py::arg("race_path"), py::arg("contact_path"), py::arg("bearoff_path") = "");
    m.def("eval_2t_crn_groups_batch", &eval_2t_crn_groups_batch,
          py::arg("boards_np"), py::arg("offsets_np"),
          py::arg("race_path"), py::arg("contact_path"), py::arg("bearoff_path") = "",
          py::arg("n_trials") = 72, py::arg("truncation_depth") = 7,
          py::arg("decision_ply") = 2, py::arg("truncation_ply") = 2,
          py::arg("late_ply") = 1, py::arg("late_threshold") = 1,
          py::arg("base_seed") = 20261225u);
    m.def("eval_phased_probs_batch", &eval_phased_probs_batch);
    m.def("eval_hybrid_probs_batch", &eval_hybrid_probs_batch);
    m.def("classify_regime6_batch", &classify_regime6_batch);
    m.def("classify_regime20_batch", &classify_regime20_batch);
    m.def("classify_regime27_batch", &classify_regime27_batch);

    py::class_<NativeResReGLUEngine, std::shared_ptr<NativeResReGLUEngine>>(m, "NativeResReGLUEngine")
        .def(py::init<const std::string&, const std::string&, const std::string&, bool, int>(),
             py::arg("race_path"), py::arg("contact_path"), py::arg("bearoff_path") = "",
             py::arg("use_int8") = false, py::arg("vig_code") = 2)
        .def("evaluate_boards_batch", &NativeResReGLUEngine::evaluate_boards_batch,
             py::arg("boards_np"), py::arg("use_bearoff") = false)
        .def("score_bm", &NativeResReGLUEngine::score_bm,
             py::arg("bm"), py::arg("n_threads") = 16, py::arg("n_plies") = 1)
        .def("profile_micro", &NativeResReGLUEngine::profile_micro)
        .def("cubeful_best_checker_move", &NativeResReGLUEngine::cubeful_best_checker_move)
        .def("cubeful_cube_action", &NativeResReGLUEngine::cubeful_cube_action);
}
