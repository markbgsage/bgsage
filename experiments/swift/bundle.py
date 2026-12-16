"""Bundle exactly the tested player and its runtime dependencies for local use."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE/"local"


def bundle():
    files = [ROOT/"LICENSE",ROOT/"scripts/benchmark_money.py",
             ROOT/"models/sl_s13_cubeful.dcfn",
             *sorted((ROOT/"python/bgsage").glob("*.py")),
             *[HERE/k for k in ("engine.py","bench.py","fusion.py","swift.h","build.py")],
             *[OUT/k for k in ("absolute2.bin","screen1.bin","sieve2.bin")],
             next((OUT/"build").glob("bgbot_cpp*.pyd"))]
    path = OUT/"Swift-player.zip"
    with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=4) as z:
        for file in files:
            z.write(file,file.relative_to(ROOT))
        z.writestr("START.md","""# Swift decision player

Local experiment built against bgsage 0c4b3be. For Windows x64 with AVX2,
F16C, Python 3.14, MSVC runtime and NumPy. Extract into a new folder,
then run the commands below in PowerShell. No GPU or training files needed.

```powershell
Set-Location experiments/swift
python engine.py
```

```python
from engine import Swift
from bgsage import STARTING_BOARD
bot = Swift("1ply", threads=1)
print(bot.choose_move(STARTING_BOARD, 3, 1))
print(bot.cube_action(STARTING_BOARD))
```

Use a fresh Python interpreter. Import engine before bgsage. The supported
levels are 1ply, 2ply, 3ply, 4ply, truncated1, truncated2, truncated3 and
rollout. Use the mover's board coordinates. Cube value defaults to 1
and cube owner to centered. Owner may also be player or opponent.
Only uncapped unlimited play with Jacoby and beavers is supported.
The API returns a selected board, None on a pass, or a double/take
assessment. It does not supply ranked analysis or probability estimates.
The native extension is for isolated local testing. Do not install it over
a production engine. The full source and validation report are in the
experiment/jepa-1p worktree under experiments/swift.
""")
    print(path,path.stat().st_size)


if __name__=="__main__":
    bundle()
