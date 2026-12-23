"""Download CNN14, check it is the published file, and keep only the numbers (about 300 MB)."""
import hashlib
import ssl
import urllib.request
from pathlib import Path

import certifi
import torch

URL = "https://zenodo.org/api/records/3987831/files/Cnn14_mAP=0.431.pth/content"
MD5 = "541141fa2ee191a88f24a3219fff024e"  # as listed on the Zenodo page
RAW, CLEAN = Path("models/cnn14_original.pth"), Path("models/cnn14.pt")

RAW.parent.mkdir(exist_ok=True)
if not RAW.exists():
    print("Downloading 327 MB...")
    tls = ssl.create_default_context(cafile=certifi.where())
    partial = RAW.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=120, context=tls) as reply, open(partial, "wb") as out:
        while chunk := reply.read(1 << 20):
            out.write(chunk)
            print(f"\r{out.tell() / 1e6:.0f} MB", end="", flush=True)
    partial.rename(RAW)
    print()

if hashlib.md5(RAW.read_bytes()).hexdigest() != MD5:
    raise SystemExit("This is not the published file. Delete it and download again.")

# Safe to open only because the checksum matched.
weights = torch.load(RAW, map_location="cpu", weights_only=False)["model"]
weights["mel"] = weights["logmel_extractor.melW"]
skip = ("spectrogram_extractor", "logmel_extractor", "fc_audioset")
weights = {name: value for name, value in weights.items() if not name.startswith(skip)}
torch.save(weights, CLEAN)
print(f"Checked, and saved {len(weights)} sets of weights to {CLEAN}")
