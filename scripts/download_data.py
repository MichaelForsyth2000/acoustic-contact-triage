"""Download the UniqueShip classes we need from Zenodo (CC BY 4.0).

The archive is 17.8 GB, split into two files. This script reads the archive's
table of contents, then asks the server for only the clips we want.
Safe to stop and rerun: clips already on disk are skipped.
"""
import argparse
import ssl
import struct
import time
import urllib.request
import zlib
from pathlib import Path

import certifi

BASE = "https://zenodo.org/api/records/24511980/files/"
PARTS = [("allclass_5hours.z01", 10_737_418_240), ("allclass_5hours.zip", 7_059_560_361)]
TOTAL = sum(size for _, size in PARTS)
CORE = ["cargo", "tanker", "tug", "passengership", "background"]
OUT = Path("data/raw/uniqueship")
TLS = ssl.create_default_context(cafile=certifi.where())


def fetch(part, start, end, tries=6):
    """Bytes start..end (end not included) of one archive part."""
    name, _ = PARTS[part]
    headers = {"Range": f"bytes={start}-{end - 1}"}
    request = urllib.request.Request(f"{BASE}{name}/content", headers=headers)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=120, context=TLS) as reply:
                if reply.status != 206:
                    raise OSError(f"server ignored the range (status {reply.status})")
                data = reply.read()
            if len(data) == end - start:
                return data
            problem = "connection dropped"
        except OSError as error:
            problem = error
        wait = 5 * 2**attempt
        print(f"\n  {problem}; trying again in {wait} s")
        time.sleep(wait)
    raise SystemExit("Download keeps failing. Rerun later to carry on from here.")


def read(start, end):
    """Bytes start..end, treating the two parts as one long file."""
    split = PARTS[0][1]
    if end <= split:
        return fetch(0, start, end)
    if start >= split:
        return fetch(1, start - split, end - split)
    return fetch(0, start, split) + fetch(1, 0, end - split)


def list_files():
    """The zip's table of contents, as dicts sorted by position in the archive."""
    tail_start = TOTAL - 100_000
    tail = read(tail_start, TOTAL)
    end_record = tail.rfind(b"PK\x06\x06")  # zip64 "end of central directory"
    size, offset = struct.unpack("<QQ", tail[end_record + 40 : end_record + 56])
    start = PARTS[0][1] + offset  # the table sits in the second part
    table = read(start, start + size)

    files, i = [], 0
    while table[i : i + 4] == b"PK\x01\x02":
        method, _, _, crc, packed, unpacked, n_name, n_extra, n_comment, disk = struct.unpack(
            "<HHHLLLHHHH", table[i + 10 : i + 36]
        )
        position = struct.unpack("<L", table[i + 42 : i + 46])[0]
        name = table[i + 46 : i + 46 + n_name].decode()
        if position == 0xFFFFFFFF:  # too big for 4 bytes, so it is in the extra field
            extra = table[i + 46 + n_name : i + 46 + n_name + n_extra]
            position = zip64_position(extra, unpacked, packed)
        files.append(
            dict(
                name=name.removeprefix("allclass_5hours/"),
                method=method,
                crc=crc,
                packed=packed,
                start=position + disk * PARTS[0][1],
            )
        )
        i += 46 + n_name + n_extra + n_comment
    return sorted(files, key=lambda f: f["start"])


def zip64_position(extra, unpacked, packed):
    i = 0
    while i < len(extra):
        kind, length = struct.unpack("<HH", extra[i : i + 4])
        if kind == 1:
            skip = 8 * (unpacked == 0xFFFFFFFF) + 8 * (packed == 0xFFFFFFFF)
            return struct.unpack("<Q", extra[i + 4 + skip : i + 12 + skip])[0]
        i += 4 + length
    raise ValueError("zip64 position missing")


def save(files):
    """Fetch files that sit next to each other in one request and unpack them."""
    start = files[0]["start"]
    block = read(start, files[-1]["start"] + files[-1]["packed"] + 1_000)
    for f in files:
        i = f["start"] - start
        n_name, n_extra = struct.unpack("<HH", block[i + 26 : i + 30])
        body = block[i + 30 + n_name + n_extra :][: f["packed"]]
        data = zlib.decompress(body, -15) if f["method"] == 8 else body
        if zlib.crc32(data) != f["crc"]:
            raise SystemExit(f"{f['name']} is damaged. Rerun to try again.")
        path = OUT / f["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.rename(path)  # so a half-written file never looks finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", default=CORE)
    parser.add_argument("--limit", type=int, help="only the first N clips per class")
    args = parser.parse_args()

    print("Reading the archive's table of contents...")
    files = [f for f in list_files() if not f["name"].endswith("/")]
    save_missing("metadata", [f for f in files if f["name"].startswith("fold_")])
    for label in args.classes:
        clips = [f for f in files if f["name"].startswith(f"audio/{label}/")]
        if not clips:
            raise SystemExit(f"No class called {label}")
        save_missing(label, clips[: args.limit])


def save_missing(label, files, per_request=100):
    done = 0
    for i in range(0, len(files), per_request):
        group = [f for f in files[i : i + per_request] if not (OUT / f["name"]).exists()]
        # start a new request wherever there is a big gap (the fold files are far apart)
        while group:
            n = 1
            while n < len(group) and group[n]["start"] - group[n - 1]["start"] < 10_000_000:
                n += 1
            save(group[:n])
            group = group[n:]
        done += len(files[i : i + per_request])
        print(f"\r{label:15s} {done:5d} of {len(files)} files", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
