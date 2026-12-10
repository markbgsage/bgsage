# Pure-Neural Direct Cubeful Engine (`DirectCubefulEngine` v3): `1..32+` Cube-State Analytics, `snake` PR & `1P–2T` Benchmarks

All code, models, and benchmark harnesses reside strictly inside the isolated git worktree `C:\Users\mghig\.gemini\antigravity\worktrees\bgbot\cubeful_equity_neural_net` (branch `cubeful_equity_neural_net`, with generated binary corpora in `D:\BGBotData\cubeful_direct_corpus\`). The main checkout (`C:\Users\mghig\Dropbox\agents\bgbot`) remains untouched, and `0` AWS ECS/Batch workers remain running.

> [!IMPORTANT]
> **Three Core Architectural Invariants Enforced End-to-End:**
> 1. **Zero Traditional Cubeless Probabilities (`[W, GW, BW, GL, BL]`):** Neither the C++17 AVX2 engine ([direct_cubeful.h](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/cpp/include/bgbot/direct_cubeful.h)) nor the Python interface ([direct_cubeful.py](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/python/bgsage/direct_cubeful.py)) ever computes, normalizes, propagates, or exposes cubeless probabilities or cubeless equity. Normalized **cubeful continuation equity** is the fundamental scalar primitive across `1P`, `2P–4P` search, and `1T–2T` variance-reduced rollouts.
> 2. **100% Pure-Neural Engine (Zero `BearoffDB` or Endgame Lookup Table):** Runtime memory footprint is **`9.80 MB` total** (`859.7 KB` pure-race `.hnfl` + `1,751.1 KB` 20-head contact `.hnfl` + `7,424.9 KB` `.dcfn` v3 78-way HyperNetwork), versus `72+ MB` for Stage 12 (`2.31 MB` `.hnfl` + `70 MB` `BearoffDB`). Pure races and short home-board bearoffs are evaluated directly by an upgraded pure-neural sparse NNUE race trunk (`ni=6, S=128, B=32, 2 ResReGLU blocks`) fused with 8 $O(1)$ roll-count, parity, and crossover features.
> 3. **Complete `78`-Way (`1..32+`) Cube-State & Game-Outcome Analytics With Zero Performance Regression:** Every `cube_action` and `checker_play` call across `1P, 2P, 3P, 4P, 1T, 2T` returns a structurally masked **78-way mutually exclusive joint simplex (`probs78`)** tracking **settled cube levels `1, 2, 4, 8, 16, 32+` × final cube ownership (`centered`, `player`, `opponent`) × settlement mode (`pass` vs `bearoff`) × realized game multiplier (`single`, `gammon-only`, `backgammon`)**, plus $\mathbb{E}[\text{Final Cube}]$, $\mathbb{E}[\text{Cube Turns}]$, tail survival $P(C \ge k)$, and per-cube breakdowns via `IntuitiveCubefulAnalytics` ([direct_cubeful.py](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/python/bgsage/direct_cubeful.py#L43-L250)).

---

## 1. Architecture & Zero-Overhead `78`-Way (`1..32+`) Cube-State Head

```mermaid
flowchart LR
    B["Board State b"] --> STEM["Incremental Sparse NNUE Stems\nContact: 20H S=160, B=24, 2b + EXT56\nRace (No BearoffDB): S=128, B=32, 2b + 14G"]
    STEM --> RES["4th-Order Rational Resonance\nr_k = 1 / (1 + u + u²/2 + u³/6 + u⁴/24)\n(Zero expf, Zero Softmax, O(u⁻⁴) Tail Decay)"]
    RES --> PHI["Board Latent φ\nContact φ_C[64] / Race φ_R[48]\n(8,192-Slot TLS PhiCache)"]
    CTX["Game / Cube / Score Context\nUnlimited (Jacoby, Beaver, Cap)\nMatch 1a..∞ (Probit+Geom MET >25a)"] --> PSI["20-D Universal Payoff-Algebra ψ\nExact Award Utilities u(±1,±2,±3),\nTake-Ratio α, Escalation & Asymmetry"]
    PSI --> HYP["1,024-Slot 4-Way Lazy AVX2 TLS Compiler H(ψ)\n(~1.5 ns Hit; Lazy 78-Way Slice Only When Requested)"]
    PHI --> EQ["Compiled Piecewise-Linear Option Spline\n+ Exact Structural Clamping [low, high]\n→ Branch Cubeful Equity (ND, Take, Beaver)"]
    HYP --> EQ
    PHI --> OUT["10-YMM AVX2 78-Way CubefulOutcomes Head\n+ Finite-State Reachability Mask M_78(b, ci)\n→ Exact Cube {1,2,4,8,16,32+} × Owner × Outcome"]
    HYP --> OUT
```

### How Full `1..32+` Cube-State Detail Runs With Zero Performance Cost
1. **Exact 78-Way Joint Simplex (`probs78`, Padded to `80` = `10` AVX2 YMM Registers)**:
   - **Tier $k = 0$ (`0..7`, settled at `start_cube`, final bearoff owner == `start_owner`)**: `win_pass_0`, `win_{single,gammon,bg}_0`, `loss_pass_0`, `loss_{single,gammon,bg}_0`.
   - **Escalated Tiers $k \in \{1, 2, 3, 4, 5\}$ (`2x, 4x, 8x, 16x, >=32x` of `start_cube`, `14` buckets per tier = `70` buckets)**: `win_pass[k]`, `win_{single,gammon,bg}_pown[k]` (player owns final cube), `win_{single,gammon,bg}_oown[k]` (opponent owns final cube), `loss_pass[k]`, `loss_{single,gammon,bg}_pown[k]`, `loss_{single,gammon,bg}_oown[k]`.
   - **Absolute Cube Mapping**: Relative tier $k$ from `start_cube` projects analytically onto settled absolute cube levels **`{1, 2, 4, 8, 16, 32+}`** via $\min(5, \text{slot}(C_0) + k)$.
2. **Exact Finite-State Reachability Mask `outcome_structural_mask78` ([direct_cubeful.h](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/cpp/include/bgbot/direct_cubeful.h#L670-L744))**:
   - Propagates legal `(tier, owner)` transitions under the exact rules (alternating `player`/`opponent` ownership when `beaver=False`, receiver-retained $+2$-tier jump when `beaver=True`, finite `max_cube_value` caps, match score ceilings, Jacoby, and Crawford/DMP) and masks every unreachable `(cube, owner, pass/bearoff, multiplier)` bucket to $-\infty$ (`0.0` probability) prior to softmax.
3. **1,024-Slot 4-Way Set-Associative Lazy AVX2 Context Compiler ([direct_cubeful.h](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/cpp/include/bgbot/direct_cubeful.h#L1072-L1197))**:
   - Compiles scalar equity spline weights (`1,649` contact or `849` race floats) independently of the 78-way outcome weights (`6,942` contact or `5,070` race floats). Interior `2P–4P` search and `1T–2T` VR nodes **never compile or execute** the 78-way head; at root nodes, `eval_outcomes_from_phi_and_kinks` runs entirely in 10 in-register AVX2 `__m256` accumulators (`~65 ns`).

---

## 2. Official `snake` Backgame `1P` PR Benchmark

Evaluated on the official `snake` backgame rollout reference (`bgsage/backgame_ref_positions/benchmark/snake rollout.jsonl`, `1,073` records $\to$ **`978` non-trivial PR decisions**: `795` checker + `155` double + `28` take, unlimited `jacoby=True, beaver=True`) using the exact `bgsage/scripts/score_backgame_pr.py` scoring formulas (`PR` across all picks and `PR(RO)` across rollout-graded picks + all live cube subdecisions):

| Engine (`1-Ply`) | `BearoffDB`? | `PR` (All) | **`PR(RO)` (Rollout-Graded)** | Checker PR | Cube PR | Double PR | Owned-Cube PR | Take PR | Blunders | RO-Grade Picks | Time |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stage12` (`Janowski`) | 70 MB | 37.90 | 21.40 | 42.35 | 18.56 | 21.84 | 13.75 | 0.40 | 215 | 89.1% | 0.13s |
| `stage12` (`branch_net` Prod) | 70 MB | 37.20 | 21.25 | 41.43 | 18.79 | 22.11 | 13.75 | 0.40 | 218 | 88.9% | 0.11s |
| `stage11r3` | 70 MB | 35.41 | 23.32 | 38.34 | 22.68 | — | — | — | 207 | 90.6% | — |
| **`PureDirectCF_v3_E2E` (`1P`)** | **None** | **`28.13`** | **`16.24`** | **`31.82`** | **`12.11`** | **`14.22`** | **`5.49`** | **`0.40`** | **`169`** | **`91.3%`** | **0.14s** |
| *`PureDirectCF_v3_E2E` (`2P`, ref)* | *None* | *`21.52`* | *`16.43`* | *`23.26`* | *`13.98`* | *`16.49`* | *`7.85`* | *`0.09`* | *`145`* | *`95.2%`* | *0.96s* |

- At **`1P`**, `PureDirectCF_v3_E2E` improves over `stage12` Production by **`-9.06 PR` on full `PR` (`28.13` vs `37.20`)** and **`-5.00 PR` on `PR(RO)` (`16.24` vs `21.25`; `-7.08 PR` vs `stage11r3`'s `23.32`)**, cutting `snake` Checker PR by `-9.61 PR`, Cube PR by `-6.68 PR` (`Owned-Cube PR` from `13.75` down to **`5.49`**), and blunders by **`-49` (`169` vs `218`)**!

---

## 3. `78`-Way (`1..32+`) `CubefulOutcomes` Calibration & Analytics Showcase

### 3.1 AWS Parallelizor 78-Way Rollout Corpus (`720 / 720` Shards in `119.5s`)
Generated `23,040` stratified zero-leakage decisions (`20,736` train in `rollout_rp78_train.npz` + `2,304` held-out calibration validation in `rollout_rp78_calib_val.npz` = **`41,305` VR `record_paths` branches = `1,486,980` simulated complete cubeful games**) across 74 unlimited and match contexts spanning starting cubes `1, 2, 4, 8, 16, 32` and caps `2, 4, 8, 16, 32` ([aws_generate_outcomes78_rp.py](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/experiments/cubeful_net/aws_generate_outcomes78_rp.py), [aws_rp78_manifest.json](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/experiments/cubeful_net/artifacts/aws_rp78_manifest.json); `0` running ECS tasks post-run).

### 3.2 Held-Out Monte-Carlo Calibration Across Cube States `1..32+` (`4,123` Branches / `~148,428` Games)
Audited on `rollout_rp78_calib_val.npz` ([eval_e2e_v3_comprehensive.json](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/experiments/cubeful_net/artifacts/eval_e2e_v3_comprehensive.json)): **78-way Brier = `0.0453`** (`0.00058` MSE per class!), **78-way KL = `0.1930`**, **PyTorch-vs-C++ AVX2 78-way parity = `5.96e-7`**, **max simplex sum error = `3.2e-7`**.

| Settled Cube / Outcome Metric | Mean Predicted | Mean Empirical MC | Calibration Bias | Pearson $r$ |
| :--- | :---: | :---: | :---: | :---: |
| **Settled Cube = `1` (`cube_1`)** | `23.76%` | `23.38%` | `+0.38%` | **`0.9705`** |
| **Settled Cube = `2` (`cube_2`)** | `44.76%` | `45.09%` | `-0.33%` | **`0.9634`** |
| **Settled Cube = `4` (`cube_4`)** | `17.58%` | `17.55%` | `+0.03%` | **`0.9662`** |
| **Settled Cube = `8` (`cube_8`)** | `8.11%` | `8.25%` | `-0.14%` | **`0.9691`** |
| **Settled Cube = `16` (`cube_16`)** | `3.64%` | `3.58%` | `+0.06%` | **`0.9702`** |
| **Settled Cube = `32+` (`cube_32+`)** | `2.15%` | `2.14%` | **`+0.00%`** | **`0.9888`** |
| **Tail Escalation $P(C \ge 4)$ / $P(C \ge 8)$ / $P(C \ge 16)$** | `31.48% / 13.89% / 5.78%` | `31.53% / 13.97% / 5.72%` | `-0.05% / -0.08% / +0.06%` | **`0.9836 / 0.9892 / 0.9868`** |
| **Expected Final Cube $\mathbb{E}[C]$ (`expected_final_cube`)** | `3.7537` | `3.7561` | **`-0.0023`** | **`0.9942`** |
| **Final Cube Owner: `Centered / Player / Opponent`** | `23.76% / 26.77% / 49.47%` | `23.38% / 26.90% / 49.72%` | `+0.38% / -0.13% / -0.25%` | **`0.9705 / 0.9485 / 0.9673`** |
| **Total Cubeful Win (`win_total`)** | `52.55%` | `52.68%` | `-0.13%` | **`0.9646`** |
| **Win by Pass / Win at Bearoff** | `12.49% / 40.06%` | `12.24% / 40.43%` | `+0.24% / -0.38%` | **`0.9091 / 0.9447`** |
| **Realized Gammon+ Win / Backgammon Win** | `9.73% / 0.55%` | `9.73% / 0.58%` | `+0.01% / -0.03%` | **`0.9625 / 0.9079`** |
| **Realized Gammon+ Loss / Backgammon Loss** | `7.20% / 0.34%` | `7.27% / 0.36%` | `-0.08% / -0.03%` | **`0.9539 / 0.7969`** |

### 3.3 `1..32+` Cube-State Readout (`DirectCubefulAnalyzer.format_summary()`)
Example `2P` readout on an unlimited position where the player owns a `4`-cube (`beaver=True`, `ND = +0.369`, no double):
```text
Win   59.8%  [Pass: 32.0% | Single: 16.6% | Gammon: 11.0% | BG: 0.3%]
Loss  40.2%  [Pass:  7.2% | Single: 19.4% | Gammon: 13.1% | BG: 0.5%]
Cube State   [Start: 4 (player) | E[Cube]: 5.89 | E[Turns]: 0.42 | Final Owner Ctr/You/Opp:  0.0%/67.4%/32.6%]
Settled Cube [1:  0.0% | 2:  0.0% | 4: 63.1% | 8: 32.3% | 16:  4.2% | 32+:  0.3%]
  Cube |  P(=C)  P(>=C) |  Win (Pass / 1x / 2x / 3x)        |  Loss (Pass / 1x / 2x / 3x)       | Final Owner (Ctr/You/Opp)
     4 |  63.1%  100.0% |  35.1% (31.4/ 0.7/ 2.9/0.1) |  28.0% ( 0.0/16.1/11.5/0.5) |  0.0% / 63.1% /  0.0%
     8 |  32.3%   36.9% |  23.6% ( 0.0/15.4/ 8.0/0.2) |   8.8% ( 7.2/ 1.0/ 0.6/0.0) |  0.0% /  0.0% / 32.3%
    16 |   4.2%    4.5% |   0.9% ( 0.6/ 0.2/ 0.1/0.0) |   3.3% ( 0.0/ 2.3/ 1.0/0.0) |  0.0% /  4.2% /  0.0%
   32+ |   0.3%    0.3% |   0.2% ( 0.0/ 0.2/ 0.0/0.0) |   0.1% ( 0.0/ 0.0/ 0.0/0.0) |  0.0% /  0.0% /  0.3%
```
And on a long match (`25-away 23-away`, player owns an `8`-cube, `2P`): `E[Cube] = 16.22`, `Settled Cube [1: 0.0% | 2: 0.0% | 4: 0.0% | 8: 24.1% | 16: 62.4% | 32+: 13.5%]`.

---

## 4. Comprehensive Accuracy & Wall-Clock Benchmarks (`1P, 2P, 3P, 4P, 1T, 2T`)

Full benchmark output is saved in [eval_e2e_v3_comprehensive.json](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/experiments/cubeful_net/artifacts/eval_e2e_v3_comprehensive.json). All runs use 6 worker threads (`BearoffDB` enabled for Stage 12; **zero `BearoffDB`** for `PureDirectCF_v3_E2E`).

### 4.1 Official `1-Ply` PR & Wall-Clock Across All 8 Suites (`47,190` Decisions)

| Benchmark Suite | Engine | `BearoffDB`? | Cubeless Probs? | Total PR | `PR(RO)` | Checker PR | Contact PR | Pure-Race PR | Cube PR | Blunders | Wall Time |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`money_17.5k`** | `Stage12_Janowski` | 70 MB | Yes | 2.337 | 2.83 | 2.310 | — | — | 2.477 | 162 | 0.84s |
| *(17,535 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | **2.122** | **2.60** | **2.167** | — | — | 1.891 | **140** | 1.05s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | 2.331 | 2.82 | 2.426 | 2.521 | **1.752** | **1.843** | 148 | **0.55s (`1.9×`)** |
| **`match5pt_18.3k`** | `Stage12_Janowski` | 70 MB | Yes | 2.211 | 2.69 | 2.169 | — | — | 2.523 | **143** | 0.83s |
| *(18,292 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | **2.156** | **2.66** | **2.075** | — | — | 2.763 | 150 | 1.22s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | 2.265 | **2.67** | 2.313 | 2.375 | **1.792** | **1.908** | 156 | **0.51s (`2.4×`)** |
| **`pasko_2.6k`** | `Stage12_Janowski` | 70 MB | Yes | 5.417 | 5.53 | 5.526 | — | — | 4.673 | 76 | 0.14s |
| *(2,561 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | 5.150 | **5.20** | 5.369 | — | — | **3.651** | 72 | 0.13s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | **5.097** | 5.37 | **5.283** | 5.464 | **1.758** | 3.822 | **68** | 0.15s |
| **`snake`** | `Stage12_Janowski` | 70 MB | Yes | 37.897 | 21.40 | 42.348 | — | — | 18.564 | 215 | 0.13s |
| *(978 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | 37.196 | 21.25 | 41.434 | — | — | 18.789 | 218 | 0.11s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | **28.133** | **16.24** | **31.822** | **31.822** | — | **12.107** | **169** | 0.14s |
| **`snake_broad`** | `Stage12_Janowski` | 70 MB | Yes | 27.687 | 14.83 | 31.668 | — | — | 11.679 | 254 | 0.16s |
| *(1,451 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | 27.489 | 14.65 | 31.229 | — | — | 12.451 | 256 | 0.16s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | **21.799** | **13.99** | **25.712** | **25.712** | — | **6.064** | **219** | 0.16s |
| **`21_backgame`** | `Stage12_Janowski` | 70 MB | Yes | 4.937 | **3.38** | 4.947 | — | — | 0.000 | 24 | 0.07s |
| *(1,000 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | 4.938 | 3.42 | 4.948 | — | — | 0.000 | 25 | 0.11s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | **4.693** | 3.54 | **4.702** | **4.702** | — | 0.000 | **21** | **0.09s** |
| **`containment`** | `Stage12_Janowski` | 70 MB | Yes | **7.521** | **5.09** | **8.665** | — | — | **4.221** | **172** | 0.25s |
| *(3,270 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | 8.036 | 5.54 | 8.975 | — | — | 5.326 | 189 | 0.25s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | 8.473 | 5.78 | **8.925** | **8.925** | — | 7.169 | 212 | **0.20s** |
| **`massive_bg`** | `Stage12_Janowski` | 70 MB | Yes | 6.416 | 5.65 | 6.965 | — | — | 3.579 | 91 | 0.09s |
| *(2,103 decs)* | `Stage12_Prod_2Nets` | 70 MB | Yes | 6.341 | 5.54 | 7.014 | — | — | **2.862** | 84 | 0.11s |
| | **`PureDirectCF_v3_E2E`** | **None** | **No (+78 Out)** | **6.178** | **5.30** | **6.654** | **6.654** | — | 3.717 | **83** | 0.14s |

**Key `1-Ply` Findings (`.dcfn` v3 `78`-Way vs Stage 12 & `.dcfn` v2):**
- **Wins 5 of 8 Suites Outright at `1P`** (`pasko_2.6k` `5.097` vs `5.150`; `snake` `28.133` vs `37.196` / `PR(RO)` `16.24` vs `21.25`; `snake_broad` `21.799` vs `27.489`; `21_backgame` `4.693` vs `4.938`; `massive_bg` `6.178` vs `6.341`) and **beats Stage 12 Prod on BOTH Unlimited Cube PR (`1.843` vs `1.891`) and 5pt Match Cube PR (`1.908` vs `2.763`, `-0.855 PR`)**!
- **Matches Stage 12 Prod on `match5pt_18.3k` `PR(RO)` (`2.67` vs `2.66`) while running `2.4×` faster (`0.51s` vs `1.22s`)** with **zero `BearoffDB`** (`Pure-Race PR = 1.752` on `money`, `1.792` on `match5pt`, `1.758` on `pasko`).

---

### 4.2 Multi-Ply (`2P`, `3P`, `4P`) Accuracy & Wall-Clock Shootout

| Dataset & Level | Engine | Total PR | Checker PR | Contact PR | Cube PR | Double PR | Take PR | Blunders | Wall Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`match5pt` 2-Ply** | `Stage12_Janowski` | 1.606 | 1.503 | — | 2.360 | 1.958 | 4.233 | 24 | 6.88s |
| *(3,659 decs)* | `Stage12_Prod_2Nets` | **1.333** | **1.283** | — | 1.696 | 1.499 | 2.615 | 18 | 11.92s |
| | **`PureDirectCF_v3_BifTop`** | 1.448 | 1.468 | 1.381 | **1.298** | **1.069** | **2.368** | **12** | **2.97s (`4.01×`)** |
| **`money` 2-Ply** | `Stage12_Janowski` | 1.443 | 1.416 | — | 1.578 | 1.864 | 0.687 | 16 | 7.41s |
| *(3,507 decs)* | `Stage12_Prod_2Nets` | **1.210** | **1.251** | — | 1.012 | 1.140 | **0.611** | **14** | 9.13s |
| | **`PureDirectCF_v3_BifTop`** | 1.454 | 1.653 | 1.670 | **0.489** | **0.351** | 0.922 | 15 | **2.88s (`3.17×`)** |
| **`match5pt` 3-Ply** | `Stage12_Janowski` | 1.298 | — | — | 1.709 | 1.538 | 2.508 | 6 | 9.81s |
| *(684 decs)* | `Stage12_Prod_2Nets` | 0.944 | — | — | 1.077 | 1.008 | **1.399** | 3 | 17.64s |
| | **`PureDirectCF_v3_E2E`** | **0.780** | — | — | **0.790** | **0.538** | 1.965 | **1** | **1.32s (`13.36×`)** |
| **`money` 3-Ply Cubes** | `Stage12_Janowski` | 1.874 | — | — | 1.874 | 1.672 | 2.530 | 7 | 1.00s |
| *(304 cubes)* | `Stage12_Prod_2Nets` | 0.649 | — | — | 0.649 | 0.416 | **1.404** | **1** | 0.83s |
| | **`PureDirectCF_v3_E2E`** | **0.580** | — | — | **0.580** | **0.172** | 1.903 | 2 | **0.71s (`1.17×`)** |
| **`match5pt` 4-Ply Cubes** | `Stage12_Janowski` | 1.791 | — | — | 1.791 | 1.463 | 3.232 | 3 | 7.06s |
| *(160 cubes)* | `Stage12_Prod_2Nets` | 1.323 | — | — | 1.323 | 0.872 | 3.298 | 2 | 7.62s |
| | **`PureDirectCF_v3_E2E`** | **0.811** | — | — | **0.811** | 0.880 | **0.509** | **1** | **2.88s (`2.65×`)** |

> [!TIP]
> **Multi-Ply Pareto Breakthrough (`3P` & `4P` Simultaneous Accuracy + Speed Dominance):**
> - **`3-Ply` Beats Stage 12 Production on BOTH Match & Unlimited Simultaneously on Accuracy and Speed**:
>   - `match5pt_3ply`: **`0.780` vs `0.944` Total PR (`1` blunder vs `3`) in `1.32s` vs `17.64s` (`13.36×` faster!)**
>   - `money_cube_3ply`: **`0.580` vs `0.649` Cube PR (`0.172` Double PR) in `0.71s` vs `0.83s` (`1.17×` faster!)**
> - **`4-Ply` Beats Stage 12 Production Simultaneously on Accuracy and Speed**:
>   - `match_cube_4ply`: **`0.811` vs `1.323` Cube PR (`-38.7%`, `Take PR = 0.509` vs `3.298`, `1` blunder vs `2`) in `2.88s` vs `7.62s` (`2.65×` faster!)**

---

### 4.3 `1T` & `2T` Truncated Rollouts and Long-Match (`>25-Away`) MET

| Scenario | Level | Engine | `CF_RMSE` | `ND_RMSE` | `DT_RMSE` | Double Disagreements | Take Disagreements | Wall Time |
| :--- | :---: | :--- | ---: | ---: | ---: | :---: | :---: | ---: |
| **`match_2_4`** *(close)* | **`1T`** | `Stage12_Prod_2Nets` | 0.03891 | 0.03644 | **0.04131** | `0 / 5` | `0 / 5` | 0.13s |
| | **`1T`** | **`PureDirectCF_v3_E2E`** | **0.01565** | **0.01299** | 0.04650 | **`0 / 5`** | **`0 / 5`** | 0.50s |
| **`match_5_3`** *(close)* | **`1T`** | `Stage12_Prod_2Nets` | 0.02298 | 0.02276 | 0.02299 | `24 / 60` | `0 / 60` | 0.54s |
| | **`1T`** | **`PureDirectCF_v3_E2E`** | **0.02037** | **0.02085** | **0.02022** | `24 / 60` | `0 / 60` | 1.46s |
| **`match_2_4`** *(close)* | **`2T`** | `Stage12_Prod_2Nets` | **0.02253** | **0.02106** | 0.05125 | `0 / 5` | `0 / 5` | 1.22s |
| | **`2T`** | **`PureDirectCF_v3_E2E`** | 0.03485 | 0.02812 | **0.05094** | `1 / 5` | `1 / 5` | 5.04s |
| **`match_5_3`** *(close)* | **`2T`** | `Stage12_Prod_2Nets` | 0.01911 | 0.01911 | 0.01911 | `9 / 60` | `0 / 60` | 4.24s |
| | **`2T`** | **`PureDirectCF_v3_E2E`** | **0.01773** | **0.01792** | **0.01776** | `17 / 60` | `0 / 60` | 11.97s |

- **Long-Match (`>25-Away`) Analytic Probit + Geometric MET ([match_equity.cpp](file:///C:/Users/mghig/.gemini/antigravity/worktrees/bgbot/cubeful_equity_neural_net/bgsage/cpp/src/match_equity.cpp))**: Eliminates legacy `std::min(away, 25)` zero-spread collapse (`300/300 -> 3/300` at `28a-28a`), lifting `28a-28a` checker agreement from `18.3% -> 81.0%`, double agreement from `79.0% -> 92.0%`, take agreement from `92.0% -> 98.5%`, and asymmetric `20a-26a` double/take agreement from `62.0% -> 90.5%` / `82.5% -> 99.5%`.
