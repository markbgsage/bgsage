# Reproducing Stage 14

For the current bgsage model use [the Stage 14 instructions](../../README.md#experimental-stage-14).
Run `python verify_stage14.py` to compare the current build to the saved
prototype decisions. Use `python time_stage14.py` for paired timing
through the registered model API. Both scripts run from this folder.
The timing script needs only the benchmark and a Release build.

## Archived Swift prototype

The remaining commands reproduce the original prototype based on bgsage
`0c4b3be`. Its source patches require that original base. Do not apply
them to a build that already includes Stage 14. Auditing the original
choices after integration also needs the original Python wrapper, which
is saved in `local/duel/duel.zip` and verified against the benchmark hash.

Use a clean local output directory when retraining. The engine is a research
player for uncapped unlimited games with Jacoby and beavers enabled. It
returns a legal move or a forced pass, plus double and take decisions. There
is no match, equity-reporting or probability-reporting interface. Do not
replace S13 in the registry. The isolated extension has process-wide model
configuration and must run in its own interpreter.

## Using the measured weights

Work from `bgsage/experiments/swift` on Windows x64 with AVX2, F16C, the
Release x64 build of bgsage at `0c4b3be`, and Python 3.14. The three local
weight files are `screen1.bin`, `sieve2.bin` and `absolute2.bin`, under
`local/`. Their combined size is 1,863,108 bytes. They supplement S13.
The hashes are recorded in [results.json](results.json). The S13 model
must be present at `../../models/sl_s13_cubeful.dcfn`. No GPU is needed
for play. The other experiments supply development data and benchmark helpers.

Use an x64 MSVC Developer PowerShell with CMake, Ninja, pybind11 and NumPy.
Build in the experiment folder. The build script copies the required C++
sources into `local/src/`, checks the source anchors and injects the
experimental code into that copy. Production sources and extension remain
unchanged. Keep all generated artifacts out of Git.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python build.py
python engine.py
```

```python
from engine import Swift
from bgsage import STARTING_BOARD

bot = Swift("1ply", threads=1)
post = bot.choose_move(STARTING_BOARD, 3, 1)
decision = bot.cube_action(STARTING_BOARD)
print(post, decision.should_double, decision.should_take)
```

Pass the mover's 26-entry board to both methods. Supply cube value and
owner relative to the mover when the cube has been turned. Owner names
are `centered`, `player` and `opponent`. Start a fresh process for S13
and for each different experiment configuration. Import the experimental
engine before other bgsage modules. Never put this build on a global Python path.

## Training

Use the [whole-turn reproduction](../turns/README.md#reproduction) and its
linked data preparation first. The existing local data for this worktree
can be reused. Required training artifacts include the two DAgger partitions,
the large replay and wide teacher checkpoints, the large cube teacher, the
candidate groups from `parents.py` and `predict.py`, the native S13
capture library and the `contrast_val` validation data. Use PyTorch with CUDA.
The three deployed experimental networks train independently. Capture is
needed by the shared training loader and the direct-residual experiment.
The rejected joint checker/cube student additionally needs frozen S13
readouts and the separate cube data.

```powershell
python distill.py
python capture.py
python cascade.py screen
python cascade.py sieve
python cascade.py absolute
python cascade.py residual
python calibrate.py
python fusion.py
```

The last command calibrates the two-ply ensemble on the separate fresh development
games. GPU reductions and library versions can change checkpoints. The earlier
single-network baseline can be reproduced separately with the following commands.

```powershell
python learn.py
python export.py swift2
python bench.py swift2
```

## Verification

Build the independent kernel probe in the same x64 MSVC environment. The
probe compares all three networks to PyTorch on training-source positions.
The old production library is only linked to the test DLL.

```powershell
Push-Location local
cl /nologo /std:c++17 /EHsc /O2 /arch:AVX2 /fp:fast /MD /LD /Isrc/include ../check.cpp ../../../build/bgbot_lib.lib /link /OUT:check.dll
Pop-Location
python -m unittest -v test_swift
```

## Complete money benchmark

Run the commands below in this experiment directory with the measured
extension and weights. The first command runs both players on all 500
games for each of the eight levels. The last command independently
recalculates each completed PR from the actual actions and reference
equities. It also compares the first three levels with the previous full
runs and regrades all three Paskogammon panels.

```powershell
python full.py --jobs 24
python audit_full.py
```

The runner uses independent processes with one native thread each.
The same command resumes an interrupted run. It validates input hashes,
prevents a second writer and saves records keyed by level, model and
position in `local/full/decisions.sqlite3`. Keep that database and its
WAL together. The local progress file is `local/full/progress.json`.
Only complete paired results enter [FULL.md](FULL.md) and
[full_results.json](full_results.json). Use the original timing report
for latency. Running concurrent PR workers makes latency unrepresentative.

### Split run

For the December 16 comparison, 1P through 4P ran locally. The 1T, 2T
and 3T players ran on Linux with eight native threads each, seed 42,
standard trial counts (72, 360 and 360) and the same weights. The separate
untruncated player runs locally with 1,296 trials and 1P play.
The Linux build uses the same experimental source tree as the Windows build.

```powershell
docker build -f Dockerfile.linux --output type=local,dest=local/linux local/src
```

The external scheduler sends only boards, dice, cube values, owners,
position keys and decision types to [remote.py](remote.py). It writes
the active plan ID into `local/aws/run.txt`, the plan and payload hashes
into `local/aws/<id>/plan.txt` and fully scored records to
`local/aws/<id>/<tag>-<level>.json`. Reference equities stay on the host.
Use the following commands for this layout, with the first in a separate
terminal while the longer rollout runs.

```powershell
python full.py --local-rollout --jobs 24
python full.py --refresh-only
python audit_full.py
```

The audit verifies every recorded action against the reference equities.
It checks Windows and Linux overlap where earlier samples are available
and writes [the reference breakdown](reference_tiers.json). Rerun it after
the last rollout completes to include that row.

## Reproducing the original exploratory comparisons

The original accuracy runs use independent processes, one thread per player.
The experiment tags below reproduce the saved evidence. C runs the final
neural filter, candidate comparison and unchanged cube evaluator. D adds
the two-ply blend. E also blends at 1T. The tag only changes the indicated
entry points. E uses C's decisions at every level except 2P and 1T.

```powershell
python parallel.py 1ply S13 scoutC
python parallel.py 2ply S13 scoutD
python parallel.py 3ply S13 scoutC
python parallel.py 4ply S13 scoutC --games 24
python parallel.py truncated1 S13 scoutE --games 16
python parallel.py truncated2 S13 scoutC --games 3
python parallel.py truncated3 S13 scoutC --games 1
python parallel.py 1ply S13 scoutC --suite pasko
python parallel.py 2ply S13 scoutD --suite pasko
python parallel.py 3ply S13 scoutC --suite pasko
python rollout.py S13
python rollout.py scoutE
python timing.py 1ply 2ply 3ply 4ply truncated1 truncated2 truncated3 rollout --runs 3
python report.py scoutE 3
```

Run timing by itself on an idle machine. Timing uses fresh processes, alternating
order, identical positions, one separate warm-up of each request type, identical
trial counts and seed 42. The 1P call measures move choice for both players.
Deeper calls include the ordinary Python result conversion. The harness excludes
data loading, model initialization and grading. Use the reported medians for
this fixed mix of checker and cube requests. Detailed timing and full decisions
stay under `local/`. Repeated calls on the same positions give timing replicates,
never additional accuracy observations.
