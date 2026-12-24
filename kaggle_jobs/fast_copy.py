"""Copy the mounted Patram weights to local disk with parallel chunk reads.

Loading straight from the mount took 49 minutes, because safetensors reads it in small random pieces."""
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 32 << 20


def fast_copy(src, dst, workers=32):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in src.iterdir():
        if not f.is_file():
            continue
        size = f.stat().st_size
        with open(dst / f.name, "wb") as fh:
            fh.truncate(size)
        jobs += [(f, dst / f.name, o) for o in range(0, size, CHUNK)]

    def run(job):
        a, b, offset = job
        with open(a, "rb", buffering=0) as r, open(b, "r+b", buffering=0) as w:
            r.seek(offset), w.seek(offset)
            left = CHUNK
            while left and (data := r.read(left)):
                w.write(data)
                left -= len(data)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, jobs))
    for f in src.iterdir():
        if f.is_file():
            assert f.stat().st_size == (dst / f.name).stat().st_size, f.name
    return dst


if __name__ == "__main__":
    print("free GB /tmp", shutil.disk_usage("/tmp").free / 1e9, "cpus", os.cpu_count())
    src = next(p.parent for p in Path("/kaggle/input").rglob("model.safetensors.index.json"))
    t = time.time()
    fast_copy(src, "/tmp/patram")
    print(f"copied in {time.time() - t:.0f}s")
