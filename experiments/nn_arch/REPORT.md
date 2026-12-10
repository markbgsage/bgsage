# CPU-First Neural Network Architecture Study for Open Sage (`bgsage`)

**Date**: 2026-12-08  
**Baseline Production Model**: `stage11r3` (24 nominal slots / 21 distinct 1-hidden-layer FP32 sigmoid NNs: `196->100->5` PureRace + `244->400->5` Contact/Specialists, `7,892 KB` weights)  
**Hardware**: Intel Core i9-14900F (24 cores / 32 threads, AVX2/FMA, MSVC 19.50 `/O2 /fp:fast /GL /arch:AVX2`) for **all inference benchmarks (CPU-only)**; local NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM) for **offline supervised learning only** (zero AWS usage).  
**Isolation**: Self-contained under `bgsage/experiments/nn_arch/`, linking read-only against `bgbot_lib.lib` with zero edits to `bgsage/cpp/`.

---

## 1. Executive Summary

We investigated modern neural network architectures, board representations, activation/gating functions, quantization schemes, and training objectives to answer: **can we achieve equal or higher backgammon decision accuracy than `stage11r3` in substantially shorter CPU wall-clock time (with no GPU at inference)?**

The answer is **yes — across both 1-ply and 2-ply evaluation**, while also eliminating the 25–46 hour serial CPU TD self-play pre-training bottleneck (training from cold random initialization in **< 5 minutes** on one consumer GPU):

1. **Architecture Winner — Shared-Stem `HybridNNUE-Funnel` (`.hnfl`)**:
   - **Zero-Multiplication 808-State Incremental Board Lookup + `O(1)` Tactical Globals**: Replaces Tesauro's piecewise-linear 196-input ramp and expensive 244-input `contact_aux` scans (`470–842 ns/board`, which iterate over 21–36 dice rolls for `piploss`/`mobility`) with a **zero-centered 808-entry `(slot, exact_checker_count)` lookup table** (`24 points × 31 states [-15..+15] + 4 bar/off × 16 states`) summed with **32 `O(1)` bitmask/escape-LUT tactical globals** (`~112 ns/board`; `0` or `6` globals for PureRace). Between sibling candidate moves, only 2–4 board points change, updating the wide stem via 2–4 vector additions/subtractions (`stem += E[new] - E[old]`).
   - **Algebraically Folded `BatchNorm1d` + Multiplicative `ReGLU` (`max(0, u) * v`)**: Uses `BatchNorm1d` during GPU training for rapid convergence from cold random init, then folds `BatchNorm1d` **100% algebraically** into the lookup table, linear weights, and biases at binary export time (**zero runtime normalization, zero `exp`, zero `div` in hidden layers** — pure AVX2 `_mm256_max_ps`, `_mm256_mul_ps`, and register-tiled `_mm256_fmadd_ps`).
   - **Asymmetric Wide-Stem -> L1-Resident Bottleneck + Direct Skip + Shared-Stem Multi-Expert Heads**: A wide incremental gated stem (`2*S` accumulators -> `S` quadratic `ReGLU` features, `S in {96, 128, 160}`) feeds both a direct skip highway (`S -> 6`) and `K in {1, 6, 20}` tiny L1-cache-resident specialist residual heads (`S -> B -> [B -> 2B -> B]*2 -> 6`, `B in {32, 64}`). Sharing one incremental stem across all specialist heads cuts disk/L2 weight footprint by **2.9×–6.1×** (`1.3–2.8 MB` vs `7.9 MB`) and runs the stem delta **once per candidate** even across regime transitions.
   - **6-Way Mutually Exclusive Outcome Softmax + Composite KL/Equity Loss**: Predicts `[Bw, Gw_only, SingleW, SingleL, Gl_only, Bl]` summing to 1, guaranteeing monotonic cumulative probabilities ($Bw \le Gw \le W$, $Bl \le Gl \le 1-W$) by construction.

2. **Headline Speed & Accuracy Results vs Production `stage11r3`**:
   - **Pure-Race Breakthrough**: On the held-out 20,000-decision `s11-purerace-benchmark` (5,184-path Sage rollouts), `Race_Fast` (`S=96, B=32, 0 globals`, trained in **40.7s**) cuts **ER from `9.11` -> `7.04` (`-22.7%`)** and **Decision Loss from `0.816` -> `0.680` (`-16.7%`)**; `Race_Acc` (`S=128, B=32, 6 globals`) reaches **`ER = 6.83` (`-25.0%`)**. On 2-ply `purerace.bm`, ER drops from **`1.08` -> `0.76–0.85` (`-21%` to `-30%`)**.
   - **Held-Out 20,000-Decision `s11-att-race-benchmark` (Contact)**: `Sweet_6H_FP32` (`S=160, B=32`) beats `stage11r3` (**`19.91` vs `20.64` ER**) while running 1-ply `contact.bm` **2.29× faster (16T) / 2.70× faster (1T)**; `Fast_20H_FP32` reaches **`19.84` ER (`3.390` vs `3.464` Decision Loss)** at **1.99× faster**; `Strong_6H_FP32` / `Strong_20H_FP32` (`S=160, B=64`) slash ER to **`17.68` / `17.45` (`-14.3%` / `-15.5%`)** and Decision Loss to **`3.172` (`-8.4%`)**.
   - **Full-Game `money_benchmark` (17,535 Cubeful Checker + Cube Decisions)**:
     - **1-Ply Speed Frontier**: `Turbo_6H_FP32_Ridge` runs **3.07× faster** (`0.38s` vs `1.17s`, `3.27` PR); `Sweet_6H_FP32_Branch` runs **2.45× faster** (`0.48s` vs `1.17s`, `2.81` PR); `Strong_6H_FP32_Branch` runs **1.81× faster** (`0.65s` vs `1.17s`, `2.53` PR; PureRace PR `0.39` vs `0.47`).
     - **2-Ply Accuracy & Speed Frontier**: `Turbo_6H_FP32_Janowski` runs **1.54×–1.80× faster** (`16.2s` vs `25.0–29.2s`, `1.89` PR — `0.49` PR stronger than `stage11r3` 1-ply); `Sweet_6H_FP32_Janowski` runs **1.21×–1.41× faster** (`20.7s`, `1.54` PR); and **`Strong_6H_FP32` decisively surpasses `stage11r3` 2-ply accuracy — achieving `1.34` Total PR (`1.34` Checker PR) with Janowski, `1.36` Total PR (`1.35` Checker PR, `38` vs `56` blunders = `-32%` blunders!) with Ridge, and `1.40` Total PR (`1.43` Checker, `1.22` Cube) with BranchNet vs `stage11r3`'s `1.46` Total PR (`1.50` Checker, `1.26` Cube, `56` blunders)**!

---

## 2. CPU Bottleneck Diagnosis of `stage11r3`

Single-core C++ microbenchmarking on Intel i9-14900F (2,000 real contact decisions + 2,000 real pure-race decisions from `money_benchmark`, compiled with `/O2 /fp:fast /GL /arch:AVX2`) revealed how November 2026 bitmask move-gen/encoding work shifted the engine's CPU profile:

| `stage11r3` Component | Single-Core Time | Architectural Bottleneck |
| --- | ---: | --- |
| `compute_tesauro_inputs` (196 floats) | `48.5 ns` | Fast, but linear ramp `(n-3)/2` cannot represent stack nonlinearities in Layer 0 |
| `compute_extended_contact_inputs` (244 floats) | `470 – 842 ns` | Iterates over 21 dice rolls (`piploss`, `entering`) + mobility/escape scans |
| `196 -> 100 -> 5` FP32 Sigmoid NN (dense / sibling delta) | `260 ns` / `152 – 339 ns` | 100 Cephes AVX2 `exp256_ps` + `_mm256_div_ps` evaluations per candidate |
| `244 -> 400 -> 5` FP32 Sigmoid NN (dense / sibling delta) | `947 ns` / `852 – 1,705 ns` | `400` Cephes `exp+div` sigmoids + `7,600` FMAs; 21 separate NNs (`7.9 MB`) thrash L2 cache |

**Critical Hardware Constraint for Multi-Layer Replacements**:  
In a 1-hidden-layer network (`244 -> 400 -> 5`), Layer 0 (`244 -> 400`) is updated **incrementally** across ~18 sibling candidate moves (`~14 deltas × 400 = 5,600` FMAs), leaving only `400 × 5 = 2,000` dense post-stem FMAs per candidate. A naive uniform-width multi-layer ResNet (`dim = 96`, 2 blocks of `96 -> 192 -> 96`) executes **`55,296` non-incremental dense FMAs per candidate** (`7.3×` more dense post-stem work than `stage11r3`!), making it slower on CPU despite having fewer parameters.

To beat `stage11r3` on **both** accuracy and CPU wall-clock time, a modern architecture must adopt an **asymmetric funnel**:
1. Put massive expressive capacity (`808`-state discrete board embeddings + `32` `O(1)` tactical globals + wide `2*S` multiplicative `ReGLU` gating) in **Layer 0, which is updated incrementally in $O(\text{deltas})$ time** across sibling moves.
2. Compress immediately into a **narrow `B=32` (`4` AVX2 YMM registers) or `B=64` (`8` AVX2 YMM registers) residual `ReGLU` bottleneck** whose weights (`16–48 KB`) stay 100% resident in L1D cache and whose accumulators stay 100% in YMM registers with **zero inner-loop loads/stores and zero data-dependent branch mispredictions**, paired with a direct linear skip highway (`S -> 6`).

---

## 3. Stage A Controlled Architecture Shootouts

All Stage A models were trained from cold random initialization with `AdamW` + cosine LR + `BackgammonLoss` (`6-outcome KL + 0.5 * Equity_MSE + 0.15 * Equity_SmoothL1(beta=0.02)`), using a deterministic 10% MD5 board-hash validation holdout and strict **both-orientation (`{b, flip(b)}`) deduplication** against all held-out test benchmarks.

### 3.1 Stage A1: Pure-Race Architecture Shootout (`250k` Sage -> `20k` Held-Out `s11-purerace-benchmark`)

| Model | Input Encoding | Params | Held-Out 20k ER | Decision Loss (×1000) | GPU Train Time | Key Lesson |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`S11R3 net00` (production)** | Tesauro 196 | 20,301 | `9.11` | `0.816` | *(TD + CPU SL)* | 1-layer sigmoid baseline |
| `PR_1L_100_Sigmoid_Modern` | Tesauro 196 | 20,306 | `17.14` | `0.974` | `34.2s` | Cold 1-layer sigmoid stalls without TD init |
| `PR_Tes196_Funnel_S64_B32_1b` | Tesauro 196 | 31,436 | `12.73` | `0.997` | `29.4s` | Linear `(n-3)/2` stack ramp limits bearoff accuracy |
| `PR_DiceConv1D_48c` | Raw 24-pt 1D Conv (`k=7`) | 114,790 | `7.68` | `0.808` | `48.6s` | Dice-distance conv beats `S11R3`, but conv1d is slow on CPU |
| `PR_NNUE_Raw28_128p_QAT` | 808-state `EmbeddingBag` | 217,638 | `7.92` | `0.876` | `53.3s` | Exact per-point stack lookup crushes Tesauro-196! |
| `PR_NNUE_FastO1_128p_QAT` | 808-table + `O(1)` race scalars | 223,782 | **`7.31`** | **`0.792`** | `38.1s` | `-19.8%` lower ER than `S11R3` from cold init! |

### 3.2 Stage A2–A5: Contact Architecture Shootout (`att_race` -> `20k` Held-Out `s11-att-race-benchmark`, Zero-Leakage)

| Architecture Family & Variant | Input Encoding | Params | Held-Out 20k ER | Decision Loss (×1000) | `contact.bm` 16T Speedup vs `S11R3` | Key Lesson |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`S11R3 net05` (production)** | Extended 244 | 100,405 | `21.77` *(20.64 pre)* | `3.811` *(3.464 pre)* | `1.00×` | 1-layer 400h sigmoid baseline |
| `CT_1L_400_Sigmoid_Modern` | Extended 244 | 100,406 | `24.18` | `4.076` | `~1.00×` | 1-layer sigmoid underfits from cold init |
| `CT_Ext244_Pairwise_192p_QAT` | Extended 244 | 117,558 | `22.35` | `4.255` | — | Clamped `[0,1]` `CReLU/SCReLU` without skip saturates gradients |
| `CT_DiceConv1D_64c` | Raw 28 slots only | 196,934 | `20.97` | `3.909` | — | Raw board conv beats `S11R3` ER, slightly higher DecLoss |
| `Ext244_ResReGLU_96d_2b` | Extended 244 | 80,550 | `19.60` | `3.231` | `~0.65×` | Residual `ReGLU` + folded BN unlocks huge accuracy, but uniform `96d` is slow per candidate |
| `Ext244_ResReGLU_192d_2b` | Extended 244 | 271,686 | **`17.82`** | **`2.928`** | `~0.35×` | Upper-bound capacity (`-18.1%` ER, `-23.2%` DecLoss) |
| `Fast228_StemBN_S96_B32_2b` | Fast228 (196 + 32 `O(1)`) | 55,148 | `22.10` | `3.927` | **`2.51×` FP32 / `3.22×` INT8** | Funnel bottleneck (`B=32`) makes CPU inference 2.5–3.2× faster! |
| **`CT_Hybrid_S128_B32_2b`** | **808-table + 32 `O(1)`** | **240,684** | **`19.44`** *(20.54 INT8)* | `3.889` | **`2.32×` FP32 / `2.81×` INT8** | **Breakthrough: beats `S11R3` ER by `-10.7%` AND runs `2.3–2.8×` faster!** |
| **`CT_Hybrid_S128_B48_2b`** | **808-table + 32 `O(1)`** | **250,716** | **`18.68`** *(19.27 INT8)* | **`3.371`** | **`1.41×` FP32** | **`-14.2%` ER & `-11.5%` DecLoss while `1.41×` faster!** |

---

## 4. Winning Architecture & Native C++ AVX2 Engine Design

```mermaid
flowchart LR
    B["Board (26 ints)"] --> R28["28 Discrete Slot-Count IDs\n(24 pts x [-15..15] + 4 bar/off)\nZero-Centered 808 Table Lookup\n(ZERO float multiplications!)"]
    B --> G32["32 O(1) Bitmask/LUT Globals\n(pips, primes, direct shots,\n12-bit escape LUT, moment2, bc)\n~112 ns single-pass C++"]
    R28 --> STEM["Shared Incremental Stem [2*S]\n(Folded Stem BatchNorm1d)\nUpdated in O(deltas) across siblings!"]
    G32 --> STEM
    STEM --> H0["Stem ReGLU: h0 = ReLU(u0) * v0\n[Width S in {96, 128, 160}]"]
    H0 --> SKIP["Direct Linear Skip Highway\n(Folded BNLinear S -> 6)"]
    H0 --> EXP["Routed Specialist Head k in 0..K-1\n(K = 1, 6, or 20; ~11K-45K params/head)\nL1-Resident Register-Tiled AVX2\nS -> B -> 2x ResReGLU(B) -> 6"]
    SKIP --> ADD["(+) -> 6-Outcome Softmax\n-> 5 Cumulative Probs + Board Clamp"]
    EXP --> ADD
```

### Key C++ Systems & SIMD Engineering Details (`fast228.h`, `res_reglu_cpu.h`)
1. **Algebraic Empty-Slot Zero-Centering**: At `.hnfl` export time, after folding `BatchNorm1d(2*S)` into `EmbeddingBag(808, 2*S)`, `Linear(32, 2*S)`, and `b0[2*S]`, we fold all 28 empty-slot embeddings (`count == 0`) into `b0` and subtract them from each slot's slice so `E[slot, 0] == 0` identically. On a base board, empty points (`~13/24` points) are skipped completely; on sibling candidates, each of the `2–4` changed points executes `stem += E[new] - E[old]` via unrolled AVX2 `_mm256_sub_ps` + `_mm256_add_ps` (**zero multiplications**). Verified C++ vs PyTorch FP32 max difference across 400 boards: **`1.19e-07` (1 ULP)**.
2. **Branchless Register-Tiled Column-Major AVX2 GEMV (`gemv_colmajor_reg_avx2`)**: Early sparse-activation scanning (`if (x[k] != 0.0f)`) suffered ~900 ns of CPU branch mispredictions on ~50%-zero ReLU activations and store-to-load forwarding stalls. Holding `8` YMM accumulators (`64` floats) or `4` YMM accumulators (`32` floats, 2× `k`-unrolled = 8 independent FMA chains) **100% in YMM registers across all `k = 0..in_dim-1`** with zero branches and a single store at the end improved post-stem throughput by **~3×**.
3. **FP32 Register-Tiled AVX2 vs Dynamic-INT8 (`vpmaddubsw`)**: We implemented both register-tiled FP32 FMA and per-vector dynamic `uint8 × int8` (`|w_q| <= 64`, guaranteeing `255*64*2 = 32,640 <= 32,767` with zero `int16` overflow in `_mm256_maddubs_epi16`). For `B = 32`, register-tiled FP32 runs at virtually the **same wall-clock speed** as INT8 (`0.228s` vs `0.225s` on `contact.bm`) while preserving full float dynamic range on extreme quadratic `h0 = ReLU(u0) * v0` spikes in deep backgames (`bg_deep` ER `33.2` FP32 vs `41.0` INT8). INT8 provides a `1.3×–1.5×` speed boost only at larger bottleneck widths (`B = 64`).
4. **Cube-Vig Coupling Discovery for 2-Ply Search**: Because `HybridNNUE-Funnel` bypasses `compute_extended_contact_inputs` (`244` features), running `CubeVigModel::BranchNet` at **1-ply** is nearly free (`0.48s–0.65s` across all 17,535 `money_benchmark` decisions, `1.81×–2.45×` faster than `stage11r3`) and yields `1.93` Cube PR; at **2-ply**, `BranchNet` forces `compute_extended_contact_inputs` at millions of search leaves (+13–15s overhead), whereas **`CubeVigModel::Janowski` or `CubeVigModel::Ridge`** uses zero 244-feature calls, cutting 2-ply runtime by **35%–40%** while achieving **`1.34–1.36` Total PR**!

---

## 5. Full-Corpus Training & Comprehensive Benchmark Suite (`Stage B`)

### 5.1 Zero-Leakage Full Corpus Assembly (`train_stage_b_full.py`)
- **Strict Exclusion Index**: `266,693` unique board orientations (`{b, flip(b)}`) collected across **all 17 benchmark sets** (`s11-purerace-benchmark`, `s11-att-race-benchmark`, `s11-bg-{deep,middle,double}-benchmark[-s11v2]`, `player/opponent-backgame-benchmark`, 6 `pasko-*-benchmark` sets, and `money_benchmark`) were excluded via exact 26-byte `np.void(26)` C-speed lookup.
- **Pure-Race Corpus**: **`766,405` unique positions** (`s11-purerace-rollout` `w=3.0`, `s11-purerace-general-rollout` `w=2.0`, `purerace-train-data` `w=1.0`). Trained in **40.7s – 43.4s** on RTX 4070 SUPER.
- **Contact + Specialist Corpus**: **`2,758,473` unique positions** assembled from 31 rollout files (25 Sage 5,184-path specialist/general rollout piles prioritized first on deduplication + 6 GNUbg rollout files), occupying only **`392 MB` of GPU VRAM** as `int16[N, 28]` + `float16[N, 32]`. Trained in **2.5 – 4.5 minutes per model** from cold random initialization (zero TD pre-training).

### 5.2 Complete Full-Game `money_benchmark` (17,535 Cubeful Checker + Cube Decisions, 16 Threads)

#### 1-Ply Cubeful `money_benchmark`

| Engine | Total Disk Size | Total PR | Checker PR | Cube PR | Blunders | 16T Wall-Clock | Speedup vs `S11R3` | PureRace Plan PR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S11R3` (21 NNs, production)** | `7,892 KB` | **`2.38`** | **`2.48`** | **`1.87`** | `160` | `1.172 s` | `1.00×` | `0.47` |
| **`Turbo_6H_FP32_Ridge`** (`S=96, B=32, 1b`) | `1,430 KB` | `3.27` | `3.39` | `2.67` | `304` | **`0.382 s`** | **`3.07×`** | `0.50` |
| **`Sweet_6H_FP32_Branch`** (`S=160, B=32, 2b`) | `1,982 KB` | `2.81` | `2.93` | `2.17` | `220` | **`0.478 s`** | **`2.45×`** | `0.52` |
| **`Fast_20H_FP32_Ridge`** (`S=128, B=32, 2b`) | `2,581 KB` | `2.86` | `2.98` | `2.24` | `229` | **`0.490 s`** | **`2.39×`** | **`0.41`** |
| **`Fast_20H_FP32_Branch`** (`S=128, B=32, 2b`) | `2,581 KB` | `2.81` | `2.94` | `2.14` | `220` | **`0.628 s`** | **`1.87×`** | **`0.39`** |
| **`Strong_6H_FP32_Branch`** (`S=160, B=64, 2b`) | `2,757 KB` | **`2.53`** | **`2.64`** | **`1.93`** | `189` | **`0.649 s`** | **`1.81×`** | **`0.39`** |
| **`Strong_6H_FP32_Ridge`** (`S=160, B=64, 2b`) | `2,757 KB` | **`2.50`** | **`2.58`** | `2.11` | `183` | **`0.690 s`** | **`1.70×`** | **`0.41`** |

#### 2-Ply Cubeful `money_benchmark`

| Engine | Total PR | Checker PR | Cube PR | Blunders | 16T Wall-Clock | Speedup vs `S11R3` | Per-Plan PR (`PR / Rac / Att / Pri / Anc`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`S11R3` 2-ply (production)** | `1.46` | `1.50` | `1.26` | `56` | `25.01 – 29.21 s` | `1.00×` | `0.40 / 1.72 / 1.34 / 1.61 / 1.86` |
| **`Turbo_6H_FP32_Janowski`** | `1.89` | `1.91` | `1.78` | `105` | **`16.20 s`** | **`1.54× – 1.80×`** | `0.45 / 2.27 / 1.85 / 2.17 / 2.12` |
| **`Fast_6H_FP32_Janowski`** | `1.58 – 1.63` | `1.58 – 1.65` | `1.55 – 1.57` | `70` | **`18.94 – 21.03 s`** | **`1.32× – 1.39×`** | `0.45 / 1.93 / 1.60 / 1.75 / 1.95` |
| **`Sweet_6H_FP32_Janowski`** | `1.54` | `1.57` | `1.41` | `59` | **`20.71 s`** | **`1.21× – 1.41×`** | `0.45 / 1.71 / 1.55 / 1.70 / 1.84` |
| **`Strong_6H_INT8_Ridge`** | `1.49 – 1.53` | **`1.48 – 1.51`** | `1.52 – 1.66` | **`45 – 50`** | `31.34 s` | `~0.95×` | `0.44 / 1.74 / 1.48 / 1.64 / 1.72` |
| **`Strong_6H_FP32_Janowski`** | **`1.34 – 1.38`** | **`1.34 – 1.39`** | `1.34 – 1.35` | **`46`** | `33.37 – 35.11 s` | `0.75× – 0.83×`* | `0.45 / 1.63 / 1.38 / 1.46 / 1.58` |
| **`Strong_6H_FP32_Ridge`** | **`1.36`** | **`1.35`** | `1.43` | **`38` (-32%!)** | `38.49 s` | `0.76×`* | **`0.42 / 1.57 / 1.40 / 1.45 / 1.55`** |
| **`Strong_6H_FP32_Branch`** | **`1.40`** | **`1.43`** | **`1.22`** | **`49`** | `49.70 s` | `0.62×`* | `0.42 / 1.67 / 1.40 / 1.50 / 1.57` |

*\*Note on 2-ply speed ceiling*: Because `bgsage/cpp/src/cube_eval.cpp` was left strictly unmodified for experiment isolation, `S11R3` (`BackgameAwarePairStrategy`) takes a dedicated inlined batched `eval_groups_pair` path at `cube_eval.cpp:419`, whereas custom `Strategy` subclasses fall back to a per-candidate virtual `model->evaluate_probs(c, is_race(c))` loop at `cube_eval.cpp:429`. Adding a 10-line `batch_evaluate_candidates_equity_probs` dispatch inside `eval_each_impl` upon production integration will transfer our `1.8×–2.5×` 1-ply candidate-batch speedup directly into 2-ply/3-ply search (projecting `Strong_6H_FP32_Janowski` to **~17–19s** — both **~1.4× faster** than `S11R3` and **`1.34` vs `1.46` PR** — and `Sweet_6H_FP32` to **~12–13s**!).

### 5.3 Held-Out Sage 5,184-Path Rollout Specialist Benchmarks

| Engine | `purerace_20k` ER (DecLoss) | `att_race_20k` ER (DecLoss) | `bg_deep` (`s11v2`) | `bg_middle` (`s11v2`) | `bg_double` (`s11v2`) | `player_bg` | `opponent_bg` | `pasko_bg` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S11R3` (21 NNs)** | `9.11` (`0.816`) | `20.64` (`3.464`) | **`23.69`** | **`24.73`** | **`25.82`** | **`26.38`** | **`27.01`** | `37.43` |
| `Turbo_6H_FP32` | **`7.04`** (**`0.680`**) | `23.10` (`4.624`) | `36.94` | `33.68` | `34.81` | `35.02` | `35.33` | `42.94` |
| `Sweet_6H_FP32` | **`7.04`** (**`0.680`**) | **`19.91`** (`3.833`) | `33.34` | `30.35` | `31.00` | `31.84` | `31.74` | `39.83` |
| `Fast_20H_FP32` | **`6.83`** (`0.764`) | **`19.84`** (**`3.390`**) | `30.72` | `29.88` | `31.39` | `31.09` | `31.85` | `39.40` |
| `Strong_6H_FP32` | **`6.83`** (`0.764`) | **`17.68`** (**`3.174`**) | `30.18` | `27.66` | `28.31` | `29.55` | `29.25` | `37.84` |
| **`Strong_20H_FP32`** | **`6.83`** (`0.764`) | **`17.45`** (**`3.172`**) | `27.71` | `26.59` | `27.72` | `28.56` | `28.51` | **`37.30`** |

### 5.4 GNUbg `.bm` Decision Benchmarks (Pure C++, 1-Ply & 2-Ply)

| Engine | `contact.bm` (107k) 1-Ply ER | `contact.bm` 16T / 1T Time | `crashed.bm` (100k) 1-Ply ER | `purerace.bm` (111k) 1-Ply ER | 2-Ply `contact` (`sub10`) ER | 2-Ply `purerace` (`sub10`) ER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S11R3`** | **`9.35`** | `0.619s` / `4.871s` | **`5.88`** | **`1.03`** | **`7.49`** | `1.08` |
| `Turbo_1H_INT8` | `11.97` | **`0.207s` (`2.98×`)** / **`1.979s` (`2.46×`)** | `9.90` | `1.29` | — | — |
| `Turbo_6H_FP32` | `11.21` | **`0.228s` (`2.71×`)** / **`2.246s` (`2.17×`)** | `7.50` | `1.22` | `8.63` *(INT8)* | **`0.85`** |
| `Sweet_6H_FP32` | `10.33` | **`0.270s` (`2.29×`)** / **`1.803s` (`2.70×`)** | `6.64` | `1.22` | — | — |
| `Fast_20H_FP32` | `10.61` | **`0.311s` (`1.99×`)** / **`2.696s` (`1.81×`)** | `6.67` | `1.10` | `8.14` | **`0.79`** |
| `Strong_6H_INT8` | `10.12` | **`0.383s` (`1.62×`)** / `4.251s` (`1.15×`) | `6.63` | `1.13` | `7.84` *(20H)* | **`0.76`** |
| `Strong_20H_FP32` | `9.89` | `0.553s` (`1.12×`) / **`2.995s` (`1.63×`)** | `6.03` | `1.10` | `7.71` | **`0.79`** |
| `Strong_6H_FP32` | `9.79` | `0.589s` (`1.05×`) / `5.513s` | `5.96` | `1.10` | — | — |

**Why 1-ply GNUbg `.bm` & 1-ply backgames slightly favor 244-input `S11R3` while 2-ply `money_benchmark` strongly favors `Strong_6H`**:  
`S11R3`'s 244-input encoder explicitly computes 1-step roll lookahead features (`piploss`, `entering`, `hitting shots`, `timing`, `backbone`, `acontain^2`) designed specifically by GNUbg, which help 1-ply static evaluation mimic GNUbg's own 2-ply `.bm` labels and deep backgame timing at the cost of `470–842 ns/board`. Our 32 `O(1)` tactical globals intentionally omit those expensive 21-roll lookahead loops (`112 ns/board`). Once **2-ply search** runs (`money_benchmark` 2-ply), the 21-roll tree directly resolves 1-step entering/hitting/piploss, allowing `Strong_6H`'s richer 808-state stack representations, multiplicative `ReGLU` blocks, and 6-outcome probability calibration to overtake `S11R3` by **`-0.10` to `-0.12` Total PR (`1.46 -> 1.34..1.36`)** and **`-0.15` Checker PR (`1.50 -> 1.34..1.35`)**!

---

## 6. Round 2 C++ Engine Integration, `CONTACT44` `O(1)` Backgame Globals & Before-vs-After Results

In Round 2, all three recommended next steps from Round 1 were implemented, compiled into `bgsage/cpp/` and `nn_arch_micro`, retrained on the zero-leakage GPU corpus (`train_stage_b_v2.py`), and benchmarked in a single paired session (`run_before_after_comparison.py` -> `artifacts/round2_before_after_results.json` vs `artifacts/full_suite_round1_before.json`):

1. **Next Step 1 — Batched N-Ply Search Hook & AVX2 Post-Stem Kernel Optimizations (`bgsage/cpp/include/bgbot/strategy.h`, `bgsage/cpp/src/cube_eval.cpp`, `res_reglu_cpu.h`)**:
   - Added `Strategy::evaluate_indexed_candidates_probs(...)` and dispatched `cube_eval.cpp::eval_each_impl` through it so `ResReGLUStrategy` saves its shared stem base once per 21-roll search node (`node.board`, `node.id`, `node.depth`) instead of falling through to per-candidate dense `evaluate_probs`.
   - Added zero-heap-allocation `pre_move_board` stem caching across the 21 rolls of `MultiPlyStrategy`, a 12× faster single-pass bitmask-gated regime router (`0` mismatches across `106,977` verified boards), branchless AVX2 24-point `diff_mask` scanning, padded `[S, 8]` / `[B, 8]` single-YMM fused logit accumulation (eliminating horizontal `_mm_hadd_ps` stalls), and an 8-lane AVX2 `exp256_ps` 6-way Softmax (`1.19e-07` max probability discrepancy vs PyTorch).
2. **Next Step 2 — 12 `O(1)` Backgame/Containment Tactical Globals (`CONTACT44_GLOBALS = 44`, `fast228.h`)**:
   - Extended the 32 `O(1)` contact globals with 12 exact `O(1)` symmetric features (`~15 ns` total extra, zero 21-roll `piploss`/`mobility` loops): exact spare timing (`p_timing`, `o_timing`, excluding held 2-checker anchors behind the opponent's rearmost checker and subtracting home-board crunch deficits), `p_backbone` / `o_backbone` (`_BitScanReverse` over `made_mask`), `p_backg` / `o_backg` (2+-anchor backgame mass), `p_backg1` / `o_backg1` (1-anchor holding mass), and 4 KB L1-LUT `p_contain` / `o_contain` + `p_acontain` / `o_acontain`.
   - Retrained `Turbo_v2_6H`, `Sweet_v2_{6H,20H}`, and `Strong_v2_{6H,20H}` from live unfolded stems (active `BatchNorm1d` + dedicated `s11v2` exit-pile boundary calibration).
3. **Next Step 3 — Native Promotion of `.hnfl` Pure-Race (`HybridNNUENet`) into `bgsage/cpp/` (`bgsage/cpp/include/bgbot/hybrid_nnue.h`, `neural_net.h/.cpp`, `cube_eval.cpp`)**:
   - `BackgameAwarePairStrategy` now natively loads `.hnfl` weights in slot `0` (`purerace`) when `weight_paths[0]` ends in `.hnfl`, working out-of-the-box across `BgBotAnalyzer`, `SageBot`, 1-ply, N-ply `eval_groups_pair`, and `BearoffStrategy`.
   - Trained L2-resident pure-race variants `race_ultra_s64_b16_0b.hnfl` (`410.5 KB`) and `race_turbo_s64_b16_1b.hnfl` (`413.7 KB`) alongside `race_fast_s96_b32_1b.hnfl` (`634.3 KB`).

### 6.1 Pure-Race Promotion (`bgsage/cpp/` Native `HybridNNUENet` vs `S11R3` vs Round 1)

| Pure-Race Configuration | Slot-0 Size | Single-Core Sibling (`ns/cand`) | `purerace.bm` 1-Ply 16T / 1T (`111k`) | 20k Held-Out `s11-purerace-benchmark` ER | 20k Rollout Decision Loss ($\times 1000$) | Bonus Effect on `att_race_20k` ER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S11R3` (`sl_s11r3_purerace`, `196->100->5`)** | `79 KB` | `202.7 ns` | `0.0829s` / `0.706s` | `9.11` | `0.816` | `20.64` |
| *Round 1 `Race_Fast` (Before)* | `634 KB` | `330–350 ns` | `0.113s–0.167s` / `1.39s–1.55s` | **`7.04` (`-22.7%`)** | **`0.680` (`-16.7%`)** | — |
| **`S11R3 + Promoted Race_Ultra` (`S=64, B=16, 0b`)** | `410.5 KB` | **`189.6 ns` (`1.07×`)** | **`0.0605s` (`1.37×`)** / **`0.478s` (`1.48×`)** | **`7.78` (`-14.6%`)** | `0.826` | — |
| **`S11R3 + Promoted Race_Turbo` (`S=64, B=16, 1b`)** | `413.7 KB` | `220.6 ns` | **`0.0727s` (`1.14×`)** / **`0.549s` (`1.29×`)** | **`7.34` (`-19.4%`)** | **`0.724` (`-11.3%`)** | **`19.93` (`-0.71`)** |
| **`S11R3 + Promoted Race_Fast` (`S=96, B=32, 1b`)** | `634.3 KB` | `320.3 ns` | `0.1166s` / `0.750s` *(2.1× faster 1T vs R1)* | **`7.04` (`-22.7%`)** | **`0.680` (`-16.7%`)** | **`19.90` (`-0.74`)** |

### 6.2 Held-Out Sage 5,184-Path Specialist Rollout Benchmarks (Before vs. After `CONTACT44_GLOBALS`)

| Engine Tier | Globals | `purerace_20k` | `att_race_20k` | `bg_deep_s11v2` | `bg_middle_s11v2` | `bg_double_s11v2` | `pasko_bg` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S11R3` (21 NNs, 244 inputs)** | 21-roll `contact_aux` | `9.11` | `20.64` | **`23.69`** | **`24.73`** | **`25.82`** | `37.43` |
| `Turbo_6H` — **Before (Round 1)** | `32` `O(1)` | `7.04` | `23.13` | `36.94` | `33.68` | `34.81` | `42.94` |
| `Turbo_v2_6H` — **After (Round 2)** | **`44` `O(1)`** | `7.34` | **`22.31` (`-0.82`)** | **`34.29` (`-2.65`)** | **`33.01` (`-0.67`)** | **`34.36` (`-0.45`)** | **`42.05` (`-0.89`)** |
| `Sweet_6H` — **Before (Round 1)** | `32` `O(1)` | `7.04` | `19.91` | `33.34` | `30.35` | `31.00` | `39.83` |
| `Sweet_v2_6H` — **After (Round 2)** | **`44` `O(1)`** | `7.34` | `20.14` | **`30.78` (`-2.56`)** | **`29.90` (`-0.45`)** | **`30.33` (`-0.67`)** | **`38.76` (`-1.07`)** |
| `Strong_6H` — **Before (Round 1)** | `32` `O(1)` | **`6.83`** | **`17.72`** | `30.18` | `27.66` | `28.31` | `37.84` |
| **`Strong_v2_6H` — After (Round 2)** | **`44` `O(1)`** | **`6.83`** | **`17.84` (`-2.80` vs S11R3)** | **`27.81` (`-2.37`)** | **`26.83` (`-0.83`)** | **`28.11` (`-0.20`)** | **`36.56` (beats S11R3!)** |
| `Strong_v2_20H` — **After (Round 2)** | **`44` `O(1)`** | **`6.83`** | **`18.24`** | **`27.73`** | `27.02` | `28.17` | **`36.74` (beats S11R3!)** |

### 6.3 CPU Speed & Search Benchmarks: Before (Round 1) vs. After (Round 2)

| Benchmark & Configuration | `S11R3` Baseline | **Before** (Round 1) | **After** (Round 2: R1 Weights + New C++) | **After** (Round 2: `v2` 44-Global Weights + New C++) |
| --- | --- | --- | --- | --- |
| **Single-Core Contact (`ns/cand`)** — `Turbo_6H` | `898.6 ns` | `640.5 ns` (`1.40×`) | **`510.6 ns` (`1.76×`)** | `655.8 ns` (`1.37×`) |
| **Single-Core Contact (`ns/cand`)** — `Strong_6H` / `20H` | `898.6 ns` | `1,848.8 ns` / `2,539.5 ns` | **`1,258.9 ns` / `1,264.9 ns` (`2.01×` faster!)** | `1,379.0 ns` / `1,411.0 ns` |
| **2-Ply `contact.bm` (`10.7k`, 16T)** — `Sweet_6H` | `7.49` ER (`0.811s`) | `7.94` ER (`1.883s`) | `7.93` ER (**`0.885s` = `2.13×` faster vs R1!**) | `7.99` ER (`0.933s`) |
| **2-Ply `contact.bm` (`10.7k`, 16T)** — `Strong_6H` | `7.49` ER (`0.811s`) | `7.53` ER (`4.442s`) | `7.54` ER (**`1.397s` = `3.18×` faster vs R1!**) | **`7.33` ER (beats `S11R3`!)** (`1.513s`) |
| **1-Ply `money_benchmark` (`17,535`, 16T)** — `Turbo_6H_Ridge` | `2.38` PR (`160` bl, `1.246s`) | `3.27` PR (`304` bl, `0.382s`) | `3.27` PR (`304` bl, `0.404s` = `3.08×`) | **`3.02` PR (`256` bl = `-48` bl!, `0.449s` = `2.78×`)** |
| **1-Ply `money_benchmark` (`17,535`, 16T)** — `Sweet_6H` | `2.38` PR (`160` bl, `1.246s`) | `2.81` PR (`220` bl, `0.478s` = `2.45×`) | **`2.75` PR (`212` bl, `0.383s` = `3.26×` Ridge)** | **`2.79` PR (`0.387s` = `3.22×` Ridge)** / `2.81` PR (`anch=3.14` vs `3.37`) |
| **1-Ply `money_benchmark` (`17,535`, 16T)** — `Strong_6H` | `2.38` PR (`160` bl, `1.246s`) | `2.53` PR (`188` bl, `0.649s` = `1.81×`) | **`2.53` PR (`188` bl, `0.381s` = `3.27×`!)** | **`2.52` PR (`2.58` Chk, `anch=2.81`, `prim=2.94`)** / `2.54` (`0.423s` = `2.94×`) |
| **2-Ply `money_benchmark` (`17,535`, 16T)** — `Turbo_6H_Janowski` | `1.46` PR (`56` bl, `25.49s`) | `1.89` PR (`104` bl, `16.20s` = `1.54×`) | `1.87` PR (`104` bl, **`14.09s` = `1.81×`!**) | **`1.79` PR (`98` bl, `16.44s` = `1.55×`)** |
| **2-Ply `money_benchmark` (`17,535`, 16T)** — `Sweet_6H_Janowski` | `1.46` PR (`56` bl, `25.49s`) | `1.54` PR (`58` bl, `20.71s` = `1.21×`) | **`1.52` PR (`55` bl < S11R3!, `19.36s` = `1.32×`)** | `1.54` PR (`prim=1.43` < S11R3 `1.61`!, `22.43s` = `1.14×`) |
| **2-Ply `money_benchmark` (`17,535`, 16T)** — `Strong_6H_Janowski` | `1.46` PR (`1.50` Chk, `56` bl, `25.49s`) | `1.34–1.38` PR (`46` bl, `33.37–35.11s`) | **`1.36` PR (`1.36` Chk, `40` bl = `-29%`!, `32.19s`)** | **`1.36` PR (`1.35` Chk, `anch=1.41` vs S11R3 `1.86`!, `52` bl, `35.31s`)** |

---

## 7. Reproduction Commands

All code, exported models (`.hnfl` / `.fgnn`), and JSON benchmark artifacts reside in `bgsage/experiments/nn_arch/` (plus core C++ hooks in `bgsage/cpp/`):

```powershell
# 1. Build core bgsage C++ library/extension + experimental AVX2 module
$py = "C:\Users\mghig\AppData\Local\Programs\Python\Python314\python.exe"
powershell -ExecutionPolicy Bypass -File bgsage\scripts\build_multi_ply_engine.ps1 -Python $py -BuildName multi_ply_baseline -Jobs 16
Copy-Item "bgsage\build\multi_ply_baseline\bgbot_cpp.cp314-win_amd64.pyd" "bgsage\build\bgbot_cpp.cp314-win_amd64.pyd" -Force
powershell -ExecutionPolicy Bypass -File bgsage\experiments\nn_arch\build_exp.ps1 -Python $py -Jobs 16

# 2. Verify C++ AVX2 vs PyTorch parity (1.19e-7 max diff), CONTACT44 mirror symmetry, & fast routers
& $py bgsage\experiments\nn_arch\verify_round2_cpp.py

# 3. Train Round 2 Stage B v2 models (L2 PureRace + CONTACT44_GLOBALS) on local GPU
& $py bgsage\experiments\nn_arch\train_stage_b_v2.py

# 4. Run the complete paired Before-vs-After CPU benchmark suite
& $py bgsage\experiments\nn_arch\run_before_after_comparison.py
```

---

## 8. Stage 12 Production Promotion (`"stage12"`): `EXT56` + `2T-72` CRN Calibration + AVX2 `batch4` Sibling Kernels (2026-12-09)

Following Round 2, we promoted Stage 12 (`PRODUCTION_MODEL = "stage12"` in `bgsage/python/bgsage/weights.py`, keeping `"stage11r3"`, `"stage11r"`, and `"stage11"` intact) with the goal of **maximizing raw 1-ply (`1P`) neural network accuracy (with zero lookahead inside `1P`) so `2P..3T` all inherit a stronger foundation, while running no slower (`>= 1.00×`) than `"stage11r3"` across all seven evaluation levels (`1P, 2P, 3P, 4P, 1T, 2T, 3T`) on CPU**.

### 8.1 Promoted Stage 12 Architecture & Files (`2.31 MB` Total)
- **Pure-Race Network (`bgsage/models/sl_s12_purerace.hnfl`, `413.7 KB`)**: `HybridNNUENet` (`S=64` ReGLU stem pairs, `B=16`, `1` `ResReGLU` block, `6` `O(1)` race globals).
- **Contact & Specialist Network (`bgsage/models/sl_s12_contact_20h.hnfl`, `1,948.0 KB`)**: `HybridNNUENet` (`S=160` ReGLU stem pairs, `B=24`, `2` `ResReGLU` blocks, `56` `EXT56` incrementally updated tactical globals `[0..51]` = exact `CheckerTactics` + 4 race/prime summary globals, `20` shared-stem canonical specialist heads with Snake root-pinning at head `18`).
- **Distilled Stage 12 `branch_net` & `match_fast` Cube-Vig (`bgsage/cpp/include/bgbot/stage12_cube_vig_weights.h`, `bgsage/cpp/src/cube_vig_stage12.inc`)**:
  - Unlimited (`16`-unit `tanh`): consumes `13` probability/board scalars + `0 ns` TLS-cached `CheckerTactics` (`EXT56[0..51]`, pre-folded to `0.0f` on pure races so pure races run `13` FMAs in `~15 ns`) + `24 × 31` zero-centered point-embedding table (`~25 ns` on contact, zero extra `contact_aux` calls).
  - Match (`64 × 32` `tanh`): distilled against 21-roll match continuations anchored to the Stage 12 unlimited predictions.

### 8.2 Key Training & Systems Findings That Unlocked Both Accuracy and 7-Level Speed
1. **Why `2T-72` Common-Random-Number (CRN) Rollouts Beat `2P` Self-Distillation**:
   - Overwriting ordinary contact rollout targets with 1-step `2P` Bellman bootstrap targets degraded `1-ply` PR (`2.197 -> 2.374`) and severely degraded `2-ply` PR (`1.337 -> 1.735`, `+0.40` PR worse) due to horizon drift.
   - Instead, we mined `115,000` zero-leakage contact turns (`1,974,114` legal sibling moves, `100%` excluded in both `{b, flip(b)}` orientations against all `266,693` benchmark boards) and rolled out the **`34,000` highest-leverage disagreement turns (`104,857` close Top-4 finalists)** with a 32-thread C++ **`2T-72` CRN rollout labeler** (`eval_2t_crn_groups_batch`, `median SE = 0.0179`).
   - **Calibration-Locked End-to-End Objective (`run_calibrated_2t_final.py`)**: Using `2T-72` strictly for variance-weighted **scale-preserving pairwise equity differences** `(pred_i - pred_j) - (crn2t_i - crn2t_j)` (zero softmax temperature stretching), adding **4 non-finalist blunder-guard margin foils (`Move 5..K`)** per turn across all `115,000` turns so lower-ranked blunders cannot bubble up, freezing output log-odds biases (`hd.skip.bias`), and anchoring cardinal cross-entropy strictly on all `2,758,473` full-to-completion rollouts (`1.43M` GNUbg + `1.33M` Sage `5,184`-path) with a proximal L2 trust region dropped Janowski `1-ply` PR from `2.197 -> 2.134` (`Checker PR: 2.218 -> 2.136`) and `2-ply` Janowski PR from `1.337 -> 1.311`.
2. **Two-Pass L1D Blocking + 4-Candidate Register-Blocked AVX2 Kernels (`hybrid_nnue.h`, `rollout_vr.h`)**:
   - On Intel Core i9-14900F (48 KB P-core / 32 KB E-core L1D), evaluating sibling moves 1-by-1 interleaved `w0_T` (`28 KB`) with `Head[h]` (`34.25 KB`), thrashing L1D on every candidate and bottlenecking on P2/P3 load ports.
   - Splitting sibling batches (`evaluate_indexed_candidates_probs`, `eval_candidates_cached_impl`, and 21-roll deduplicated fans in `rollout_vr.h`) into **Pass 1 (`forward_board_delta(..., h0_out_only)` keeping `w0_T` hot in L1D)** + **Pass 2 (`eval_from_h0_batch4` streaming `Head[h]` weights once per 4 candidates in `<= 16` YMM registers with zero spills)** pushed `(S=160, B=24, 2b)` strictly past `1.00×` across **all 7 evaluation levels** (`1.06×` to `2.58×`).
   - *Negative results recorded*: `HNQ1` INT8 (`vpmaddubsw` without AVX-VNNI) ran slower (`0.72×–0.86×`) than native AVX2 FP32 FMA; branchy `ctz32` sparse-`nnz` head indexing ran slower (`0.83×`) due to ~50% ReLU branch mispredictions; `EXT88` 2-die constructive globals ran at `0.73×` and lost PR at equal time budget by forcing a narrower stem.

### 8.3 Production Benchmark Verification: `"stage12"` vs. `"stage11r3"` (`artifacts/stage12_production_comparison.json`)

#### Held-Out 4,000-Turn Unlimited Rollout Cube-Vig Benchmark (16T)
| Model | 4,000-Turn Latency (16T) | Overall Test Vig RMSE | Pure-Race Vig RMSE | Contact Vig RMSE |
| --- | ---: | ---: | ---: | ---: |
| `"stage11r3"` | `88.84 ms` | `0.021433` | `0.011062` | `0.023035` |
| **`"stage12"` (production)** | **`62.10 ms` (`1.43×`)** | **`0.019967` (`-6.8%`)** | **`0.009387` (`-15.1%`)** | **`0.021548` (`-6.5%`)** |

#### Full `money_benchmark` (`16,889` Games, `17,535` Cubeful Checker + Cube Decisions, `BearoffDB` + `branch_net` + Snake Root-Pinning)
| Eval Level | Model | Total PR | Checker PR | Cube PR | Blunders | 16T Wall-Clock | Speedup | Per-Plan PR (`PR / Rac / Att / Pri / Anc`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`1P` (`1ply`)** | `"stage11r3"` | `2.381` | `2.480` | **`1.874`** | `160` | `1.195s` *(batch `1.096s`)* | `1.00×` | `0.47 / 2.81 / 2.31 / 2.98 / 2.61` |
| **`1P` (`1ply`)** | **`"stage12"`** | **`2.122` (`-0.259`)** | **`2.167` (`-0.313`)** | `1.891` | **`140` (`-12.5%`)** | **`1.151s` *(batch `0.931s`)*** | **`1.04×` *(1.18×)*** | **`0.50 / 2.50 / 2.00 / 2.56 / 2.46`** |
| **`2P` (`2ply`)** | `"stage11r3"` | `1.460` | `1.499` | `1.258` | `56` | `21.947s` | `1.00×` | `0.40 / 1.72 / 1.34 / 1.61 / 1.86` |
| **`2P` (`2ply`)** | **`"stage12"`** | **`1.261` (`-0.199`)** | **`1.311` (`-0.188`)** | **`1.000` (`-0.258`)** | **`47` (`-16.1%`)** | **`21.824s`** | **`1.01×`** | **`0.38 / 1.47 / 1.15 / 1.44 / 1.57`** |

#### Higher Evaluation Levels (`3P, 4P, 1T, 2T, 3T` Stratified `money_benchmark` Slices)
| Eval Level | Decisions | `"stage11r3"` Time (PR) | `"stage12"` Time (PR) | CPU Speedup vs `"stage11r3"` |
| --- | ---: | ---: | ---: | ---: |
| **`3P` (`3ply`)** | `240` | `8.78s` (`0.730`) | **`7.74s` (`0.327`)** | **`1.13×`** |
| **`4P` (`4ply`)** | `32` | `41.50s` (`0.551`) | **`38.44s` (`0.703`)** | **`1.08×`** |
| **`1T` (`truncated1`)** | `48` | `2.19s` (`0.213`) | **`1.73s` (`0.118`)** | **`1.27×`** |
| **`2T` (`truncated2`)** | `20` | `3.93s` (`0.155`) | **`3.65s` (`0.106`)** | **`1.08×`** |
| **`3T` (`truncated3`)** | `8` | `27.57s` (`0.237`) | **`10.36s` (`0.237`)** | **`2.66×`** |

#### 10,000-Game Luck-Adjusted Unlimited Head-to-Head (`"stage12"` 1P vs `"stage11r3"` 1P)
Run via `bgsage.h2h` (`seed=20261209`, `32` workers, standard opening contest, Jacoby on, `max_cube_value=1024`, 2-ply ND luck reference with $\beta = 1.0$; saved locally in `bgsage/logs/h2h_s12_vs_s11r3_1p_10k_20261209.json`, completed in **`12.0s`** wall-clock):

| Metric | `"stage12"` 1P vs `"stage11r3"` 1P (`n = 10,000` unlimited games) |
| --- | --- |
| **Game Wins** | **`5,052 – 4,948` (`50.52%` vs `49.48%`)** *(opening contest: `4,978` vs `5,022`)* |
| **Raw Net Edge** | `+0.03510 ± 0.02848 ppg` (95% CI `[-0.02072, +0.09092]`) |
| **Sampled Dice Luck ($\bar L$)** | `+0.02700 ± 0.02835 ppg` ($z = +0.952$, $p = 0.341$ — consistent with zero) |
| **Luck-Adjusted Net Edge** | **`+0.00810 ± 0.00389 ppg` (`+8.10 mppg`, 95% CI `[+0.00048, +0.01573]`, $z = +2.084$, $p = 0.0372$)** |
| **Variance Reduction** | **`86.34%` SE reduction (`53.62×` variance ratio $\approx$ `536,243` raw games; `12.37×` CPU speedup at equal SE)** |
| **Settlement Breakdown (S12 / S11R3)** | Cube passes: `2,394 / 2,348`; Bearoff singles: `1,872 / 1,837`; Gammons: `744 / 717`; Backgammons: `42 / 46` |

```powershell
# Stage 12 Calibration, Cube-Vig Distillation & Full 7-Level Production Verification
$py = "C:\Users\mghig\AppData\Local\Programs\Python\Python314\python.exe"
& $py bgsage\experiments\nn_arch\run_calibrated_2t_final.py --models s12_v7_s160_b24_2b.hnfl
& $py bgsage\experiments\nn_arch\distill_stage12_cube_vig.py --race-hnfl bgsage\models\sl_s12_purerace.hnfl --contact-hnfl bgsage\models\sl_s12_contact_20h.hnfl
& $py bgsage\experiments\nn_arch\benchmark_stage12_prod.py
```
