"""Shared paths for the standalone whole-turn experiment."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "local"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent / "jepa"))
from prepare import LOCAL as DATA
