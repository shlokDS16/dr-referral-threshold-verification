"""One-off: load RETFound_mae_natureCFP.pth with weights_only=True (no unpickling of code), keep the ViT-L encoder keys exactly as
sb_common.build_grader does (drop decoder*, head*, mask_token, decoder_pos_embed, norm.*), and save them as fp32 safetensors so
each training chunk loads 1.2 GB instead of 3.95 GB of RAM (red-team M8).
Run once: python "<PROJECT_ROOT>/shared/scorebank/src/extract_retfound_encoder.py"
Output: shared/scorebank/weights/retfound_encoder.safetensors (git-ignored) and weights/retfound_encoder.json (source sha256
checked against the npj weights manifest, output sha256, key count).
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.stdout.reconfigure(encoding="utf-8")
SRC = Path("<HOME>/Downloads/NRDI review paper/data/weights/RETFound_mae_natureCFP.pth")
EXPECT = "e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485"
OUT = Path(__file__).resolve().parents[1] / "weights"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    s0 = sha(SRC)
    if s0 != EXPECT:
        raise SystemExit(f"source sha256 mismatch: {s0}")
    # The checkpoint stores its training args as argparse.Namespace; allowlist only that plain-data class inside the
    # weights_only loader (no general unpickling). mmap avoids reading 3.95 GB into RAM.
    import argparse
    with torch.serialization.safe_globals([argparse.Namespace]):
        ck = torch.load(SRC, map_location="cpu", weights_only=True, mmap=True)
    sd = ck.get("model", ck)
    keep = {k: v.float().contiguous() for k, v in sd.items() if not (k.startswith("decoder") or k.startswith("head") or k in ("mask_token", "decoder_pos_embed")
                                                                     or k.startswith("norm."))}
    OUT.mkdir(exist_ok=True)
    p = OUT / "retfound_encoder.safetensors"
    save_file(keep, str(p))
    info = dict(source=str(SRC), source_sha256=s0, n_keys=len(keep), out=str(p), out_sha256=sha(p),
                dropped=sorted({k.split(".")[0] for k in sd if k not in keep}))
    (OUT / "retfound_encoder.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
