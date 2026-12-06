#!/usr/bin/env python3
"""OCR output quality metric: how close is a backend's text to the reference set?

Reports per file: exact match, first differing character, and a SequenceMatcher ratio.
Used to judge whether a numerics-changing optimization costs recognition quality,
which byte-identity alone cannot answer.

  python tools/qcmp.py ref_dir cand_dir
"""
import difflib
import io
import os
import sys


def load(d):
    """Keyed by image stem, because the saved name carries the backend: code.gguf.md vs
    code.rust-cuda.md are the same page from two backends."""
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".md"):
            out[f.split(".")[0]] = io.open(os.path.join(d, f), encoding="utf-8").read()
    return out


def firstdiff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    ref, cand = load(sys.argv[1]), load(sys.argv[2])
    tot_r = tot_c = 0
    same = 0
    ratios = []
    for k in sorted(ref):
        if k not in cand:
            print("%-28s MISSING" % k)
            continue
        a, b = ref[k], cand[k]
        d = firstdiff(a, b)
        r = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        ratios.append(r)
        tot_r += len(a)
        tot_c += len(b)
        if d < 0:
            same += 1
        print("%-28s len %5d/%5d ratio %.4f %s" % (
            k, len(a), len(b), r, "identical" if d < 0 else "first diff @%d" % d))
    if ratios:
        print("-> %d/%d identical, mean ratio %.4f, min %.4f, chars %d/%d" % (
            same, len(ratios), sum(ratios) / len(ratios), min(ratios), tot_r, tot_c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
