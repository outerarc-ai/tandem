#!/usr/bin/env python3
"""Compare two bf16 bit dumps (u16 LE) and report error statistics."""
import argparse
import json

import numpy as np


def load_bf16(path):
    u = np.fromfile(path, dtype="<u2")
    return (u.astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a = load_bf16(args.a)
    b = load_bf16(args.b)
    assert a.shape == b.shape, (a.shape, b.shape)
    d = np.abs(a - b)
    rel = float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-30))
    print(
        json.dumps(
            {
                "n": int(a.size),
                "max_abs": float(d.max()),
                "mean_abs": float(d.mean()),
                "rel_l2": rel,
                "exact_frac": float(np.mean(a == b)),
                "within_1ulp_frac": float(
                    np.mean(np.abs(a.view(np.uint32) - b.view(np.uint32)) <= 1)
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
