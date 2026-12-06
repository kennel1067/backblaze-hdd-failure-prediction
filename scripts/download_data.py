"""Backblaze Drive Stats 분기별 zip을 data/raw/ 로 내려받는다.

사용법:
    python scripts/download_data.py                 # 기본: 2023 Q1 ~ 2026 Q2
    python scripts/download_data.py 2025Q1 2026Q2   # 구간 지정

이미 받은 파일은 서버 크기와 같으면 건너뛴다.
"""
import os
import sys
import urllib.request

BASE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"
RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


def quarters(start: str, end: str):
    y, q = int(start[:4]), int(start[-1])
    ey, eq = int(end[:4]), int(end[-1])
    while (y, q) <= (ey, eq):
        yield f"data_Q{q}_{y}.zip"
        q += 1
        if q == 5:
            y, q = y + 1, 1


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", -1))


def download(name: str) -> None:
    url = f"{BASE_URL}/{name}"
    dst = os.path.join(RAW_DIR, name)
    size = remote_size(url)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        print(f"[skip] {name} ({size / 1e9:.2f} GB)")
        return
    print(f"[get ] {name} ({size / 1e9:.2f} GB)", flush=True)
    tmp = dst + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if os.path.getsize(tmp) != size:
        raise RuntimeError(f"size mismatch: {name}")
    os.replace(tmp, dst)


def main():
    start, end = (sys.argv[1], sys.argv[2]) if len(sys.argv) == 3 else ("2023Q1", "2026Q2")
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in quarters(start, end):
        download(name)
    print("done")


if __name__ == "__main__":
    main()
