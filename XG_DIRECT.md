# Direct XG analysis

`bgsage.xg_direct` calls the engine of an eXtreme Gammon 2 installed on the
same Windows PC and returns its answers as bgsage results. It uses XG's own
neural networks, opening book, bearoff data and settings. There are no game
files, dialogs, mouse or keyboard involved. XG is a separate commercial
product and isn't included.

## Set up

You need:

- eXtreme Gammon 2, build 2.10.199.2658. The binding checks the hash of the
  executable and refuses any other build.
- Python on Windows with `bgsage` and pywin32 (`pip install "bgsage[xg-direct]"`).
- The plug-in, built once from a source checkout with Visual Studio's C++ tools:

```powershell
.\scripts\build_xg_direct.ps1
```

This writes `build/xg_local.dll`, where a source checkout finds it. For an
installed `bgsage`, set `BGSAGE_XG_DIRECT_DLL` to the full path of that file.

Close XG before starting a session, and don't open it while one is running.

## Analyze positions

```python
from bgsage.xg_direct import STARTING_BOARD, Position, XGAnalyzer

with XGAnalyzer("3ply") as xg:
    checker, cube = xg.analyze([
        Position(STARTING_BOARD, (3, 1)),
        Position(STARTING_BOARD, beaver=False, eval_level="2ply"),
    ])
    print(checker.moves[0].board, checker.moves[0].equity, checker.moves[0].probs)
    print(cube.optimal_action, cube.equity_nd, cube.equity_dt, cube.equity_dp)
    also = xg.checker_play(STARTING_BOARD, 6, 4, away1=5, away2=3)
    match = xg.cube_action(STARTING_BOARD, away1=5, away2=3)
```

Starting XG takes a few seconds, so reuse one session for many positions. Pass
`executable=` if XG isn't in its standard folder.

Boards use the mover's 26-entry Sage format. Cube owners are `centered` for a
cube of 1 and `player` or `opponent` for a turned cube. Match scores are points
away (1 to 25), or both zero for unlimited play. A Crawford game or a cube the
opponent owns can only be asked about checker plays. Levels are `1ply` to
`4ply`, and `truncated1` to `truncated3` for XG Roller, Roller+ and Roller++.

`analyze` returns one `CheckerPlayResult` or `CubeActionResult` per position, in
order. Some details differ from Sage's own results:

- XG keeps at most 32 checker candidates, sometimes fewer than are legal.
- Each move reports the depth XG really used, including `book` answers and
  early exits. XG's choice stays first, so a move searched less deeply can show
  a higher equity than the one above it.
- Cube probabilities come from the no-double line. XG's own recommendation code
  is in `details["xg_flag_double"]`.
- XG has no cube cap in these records, and beavers affect cube decisions only.
- Per-roll tables and full rollouts aren't available.

## Play Sage against XG

Add `--xg-direct` (Python API `xg_direct=True`) to a head-to-head run. It works
for unlimited games and for matches of up to 25 points from any starting score
and position:

```powershell
python -m bgsage.h2h --a 3P --bot-b xg --b 3P --xg-direct --games 100 --max-cube-value 64
python -m bgsage.h2h --match-length 7 --start-scores 4 2 --a 3P --bot-b xg --b 3P --xg-direct --games 100
```

XG sees each decision at the mover's match score and Crawford status. No XG
profile or template file is needed. XG's opening book must be on, which is
checked at the start. The simulator and Sage apply the cube cap, while XG's own
lookahead doesn't know about it.

Results can differ slightly from the Batch Analyze route on the same seeds.
Batch Analyze needs a played move in its file, which XG may search more deeply
than it otherwise would, and it can stop a cube search early.

## How it works

XG can load an external dice plug-in. The binding starts its own hidden XG with
that setting pointing at the plug-in, and then puts the previous setting back.
Inside that process the plug-in calls XG's checker and cube analysis methods and
passes up to 32 positions at a time through shared memory. It supplies no dice,
and nothing goes over a network. Closing the session ends only the XG process it
started. If Python is killed during startup, check XG's dice setting, because
it might not have been restored.

These are undocumented internals of one XG build. The plug-in checks for the
expected code before calling it, and any error or timeout ends the session. A
new XG version needs its addresses worked out again in `cpp/xg_direct/bridge.cpp`.

`python -m pytest tests/test_xg_direct.py` runs the checks that don't need XG.
