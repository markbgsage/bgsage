"""Package the three frozen networks as the Stage 14 companion to Stage 13."""
import hashlib
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1]/"models"/"sl_s14_search.s14"


def pack():
    hashes = json.loads((HERE/"results.json").read_text())["sha256"]
    payload = bytearray(struct.pack("<4sI",b"S14S",1))
    for name in ("screen1.bin","sieve2.bin","absolute2.bin"):
        data = (HERE/"local"/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=hashes[name]:
            raise ValueError("Unexpected weights for "+name)
        payload.extend(data)
    MODEL.write_bytes(payload)
    print(MODEL,len(payload),hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    pack()
