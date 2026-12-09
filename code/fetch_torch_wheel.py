import concurrent.futures
import hashlib
import shutil
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "downloads"
WHEEL = DIRECTORY / "torch-2.5.1+cu121-cp312-cp312-win_amd64.whl"
URL = "https://download-r2.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp312-cp312-win_amd64.whl"
SHA256 = "473d76257636c66b22cbfac6f616d6b522ef3d3473c13decb1afda22a7b059eb"
TOTAL_SIZE = 2_449_331_371
BLOCK = 96 * 1024**2


def get_part(bounds):
    start, end = bounds
    filename = DIRECTORY / f"torch-download-{start}-{end}.part"
    position = start + (filename.stat().st_size if filename.exists() else 0)
    while position <= end:
        stop = min(end, position + 8 * 1024**2 - 1)
        for attempt in range(5):
            try:
                request = urllib.request.Request(URL, headers={"Range": f"bytes={position}-{stop}"})
                with urllib.request.urlopen(request, timeout=14) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != (
                        f"bytes {position}-{stop}/{TOTAL_SIZE}"
                    ):
                        raise RuntimeError("Download server returned an unexpected byte range")
                    data = response.read()
                if len(data) != stop - position + 1:
                    raise RuntimeError("Incomplete range response")
                with filename.open("ab") as handle:
                    handle.write(data)
                position = stop + 1
                break
            except (OSError, RuntimeError) as err:
                print(f"Retry {attempt + 1} for byte range at {position:,}: {err}", flush=True)
                time.sleep(attempt + 1)
        else:
            raise RuntimeError(f"Could not finish byte range {position:,} to {stop:,}")
    print(f"PyTorch download byte range complete {start:,} to {end:,}", flush=True)
    return filename


def main():
    DIRECTORY.mkdir(exist_ok=True)
    existing = WHEEL.stat().st_size if WHEEL.exists() else 0
    if existing < TOTAL_SIZE:
        ranges = [(start, min(start + BLOCK, TOTAL_SIZE) - 1) for start in range(existing, TOTAL_SIZE, BLOCK)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            parts = list(pool.map(get_part, ranges))
        with WHEEL.open("ab") as output:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output, 4 * 1024**2)
    with WHEEL.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("The complete download does not match the official PyTorch SHA-256")
    for part in DIRECTORY.glob("torch-download-*-*.part"):
        part.unlink()
    print(f"Official PyTorch wheel SHA-256 verified: {WHEEL.name}", flush=True)


if __name__ == "__main__":
    main()

