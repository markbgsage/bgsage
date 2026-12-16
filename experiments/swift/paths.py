from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
OUT = HERE / "local"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/"turns"))
from base import DATA, ROOT
