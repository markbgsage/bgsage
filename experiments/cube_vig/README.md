# Reproducing the cube-vig experiment

The S11 `branch_net` option uses the [refreshed fit](BOUNDED_REFIT.md). The engine embeds the fitted coefficients, feature means and scales. The research archive includes the [selected model](artifacts/cube_vig_population_bounded_refresh/models/winner.pkl), [all fitted candidates](artifacts/cube_vig_population_bounded_refresh/models/fits.pkl) and [selection and SHA-256 hashes](artifacts/cube_vig_population_bounded_refresh/models/lock.json).

## Replaying the S11 model

Run the commands below from the engine repository. Build the native module and make the S11R2 checker weights and bearoff database available as described in the [engine README](../../README.md). Research scripts use NumPy, SciPy, scikit-learn, threadpoolctl and PyTorch for refitting. The restore step requires only Python 3.11 or later.

```sh
python experiments/cube_vig/restore_artifacts.py
python experiments/cube_vig/refit_branch.py
python experiments/cube_vig/verify_native_branch.py verify
python experiments/cube_vig/export_branch_weights.py
```

The restore command checks the archived bytes and expands the inputs to their run-relative paths under `logs/`. The [artifact manifest](artifacts/manifest.json) lists every destination and digest. The archive includes the original split draws, refreshed train/validation/test targets, their frozen S11 features and forecasts, and all 62,320 paired rollout batches. Add the `--games` flag to restore and hash-check the 6,400 complete self-play game records used to draw these positions. The three compressed SQLite files expose the original trial seeds and branch estimates by state and replicate. The refit reads the 10,000 training targets, applies the epoch count selected on validation and checks every fitted weight and scaling parameter against the released package. Native parity uses the archived pre-port checker anchors and the 4,000 held-out turns. The exporter reads the tracked package directly.

The historical investigations below used earlier engine builds. Their manifests retain the reference binary hashes. Platform-specific binaries, AWS account and host identifiers, worker scratch directories and private source material are outside the research archive.

The [research report](REPORT.md) compares four estimators with the Sage 1P evaluator frozen for this experiment. The [benchmark protocol](PROTOCOL.md), [equity bounds](BOUNDS.md), and [archive audit](DATA.md) describe the target and the sampling assumptions.

For ordinary unlimited play, use the [pre-roll training, validation and benchmark data](PREROLL_DATA.md) and the [model comparison and inference instructions](PREROLL_MODELS.md). The benchmark measures the equity added by the cube at a naturally occurring turn with the actual stake and owner. The [sampling audit](POPULATION.md) explains the change from the historical challenge set. The commands below reproduce that older experiment.

## Run from the engine checkout

The frozen run lives under `logs/cube_vig/`. The manifest records the archive checksums and the exact game and family assignments. The paired labels are also available as separate gzipped JSONL files for training, validation, and the benchmark. The packed test file can be consumed directly. The fitted models, row-by-row predictions and score breakdowns are in the same directory.

```powershell
$env:BGSAGE_BUILD_DIR = (Resolve-Path 'logs/cube_vig/legacy_wrapper/python').Path
python experiments/cube_vig/prepare_data.py
python experiments/cube_vig/verify_features.py
python experiments/cube_vig/verify_jump.py
python experiments/cube_vig/features.py logs/cube_vig/dataset.jsonl logs/cube_vig/features.npz
python experiments/cube_vig/benchmark.py fit
python experiments/cube_vig/benchmark.py score
python experiments/cube_vig/drivers.py
python experiments/cube_vig/bounds_audit.py
python experiments/cube_vig/verify_run.py
python experiments/cube_vig/plot_results.py
```

The original Windows run used Python 3.14, NumPy, SciPy, scikit-learn, CPU PyTorch, threadpoolctl and Matplotlib. The verified versions are in `logs/cube_vig/verification.json`. Label extraction and native feature generation require the Sage extension and the model and bearoff assets. The selected app binary is pinned under `logs/cube_vig/native/`. Its fingerprint, the weights and the bearoff database are recorded in `features.provenance.json`. The research build directory above also selects the historical Python checker wrapper. Use it in a dedicated shell when reproducing public 1P results. Scoring from the frozen arrays and fits requires no native engine. Rebuilding the archives requires the corresponding source files, including the historical batch records listed in the dataset manifest. [Historical wrapper provenance and replay](PERSPECTIVE.md#reproducing-the-pre-fix-audit)

## Fit a constant life index per production network

Run the following commands from the engine checkout after generating the frozen dataset, features and original model fits.

```powershell
python experiments/cube_vig/network_routes.py
python experiments/cube_vig/network_life.py
python experiments/cube_vig/network_life.py --positions positions.jsonl
```

The first command verifies the selected network or bearoff source against all five archived probabilities. The second fits training-only contact indices and scores the saved constants on validation and test. The third evaluates new positions in the JSONL format below, using the physical network's fitted constant or the native pip-count rule for pure races. [Constants and scores](REPORT.md#constant-cube-life-by-production-network)

## Apply a fitted estimator

`python experiments/cube_vig/predict.py positions.jsonl` evaluates unlabeled positions and prints JSONL with cubeless equity, predicted vig and predicted cubeful equity per model. Each input has the following fields.

| Field | Meaning |
|---|---|
| `id`, `board` | Caller-provided identifier and 26-integer Sage board |
| `perspective` | `pre_roll` for a forced continuation, or `post_move` for the player who just moved |
| `parent_board` | Original pre-move board for a checker candidate, used in specialist routing |
| `owner`, `cube_value` | `centered`, `player`, or `opponent` relative to that board, and the active stake |
| `away1`, `away2`, `is_crawford` | Away scores for the board player and opponent, or both zero for unlimited |
| `jacoby`, `beaver` | Active rules, both false in matches |

For double/take inputs, supply the already-doubled stake and opponent ownership. Outputs use units of that doubled cube. In matches, add vig to the normalized score-aware cubeless equity the tool returns. In unlimited play, the base is full gammon-inclusive cubeless equity, including on a centered Jacoby cube.

The experiment contains research implementations. The public Sage evaluation path continues to use the production model.
