#!/usr/bin/env python3
"""Repack a safetensors checkpoint with aligned data_start and tensor offsets.

Keeps tensor names, dtypes, shapes and payload bytes unchanged; only pads the
JSON header and gaps between tensors. Useful for zero-copy mmap+pin paths on
AMD 395 where kernels use 16B/32B vector loads.

NOTE: the aligned layout inserts gaps between tensors, which standard
safetensors readers reject (offsets must be contiguous from 0). It is intended
for the Tandem engine; use --restore to convert back to a standard contiguous file.

Usage:
  python3 pack_aligned.py in.safetensors out.safetensors [--align 256]
  python3 pack_aligned.py --restore in.safetensors out.safetensors
  python3 pack_aligned.py --check in.safetensors [--align 256]
"""
import argparse
import json
import os
import struct
import sys


def align_up(x, a):
    return (x + a - 1) // a * a


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("file too small for safetensors length prefix")
        n = struct.unpack("<Q", raw)[0]
        hdr_bytes = f.read(n)
        if len(hdr_bytes) != n:
            raise ValueError("short safetensors header")
        hdr = json.loads(hdr_bytes)
        data_start = 8 + n
    return hdr, data_start


def check(path, align):
    hdr, data_start = read_header(path)
    tensors = 0
    bad = []
    contiguous = True
    expect = 0
    if data_start % align != 0:
        bad.append(f"data_start {data_start} % {align} != 0")
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        tensors += 1
        b, e = meta["data_offsets"]
        if b != expect:
            contiguous = False
        expect = e
        if b % align != 0:
            bad.append(f"{name}: offset {b} % {align} != 0")
        if e < b:
            bad.append(f"{name}: bad offsets {b}..{e}")
    print(f"check {path}: tensors={tensors} data_start={data_start} align={align} "
          f"aligned={'yes' if not bad else 'no'} contiguous={'yes' if contiguous else 'no'}")
    for item in bad[:20]:
        print("  -", item)
    return 0 if not bad else 1


def pack(src, dst, align):
    hdr, data_start = read_header(src)
    if not isinstance(hdr, dict):
        raise ValueError("header is not a JSON object")

    out_entries = {}
    order = []
    cur = 0
    for name, meta in hdr.items():
        if name == "__metadata__":
            out_entries[name] = meta
            continue
        b, e = meta["data_offsets"]
        cur = align_up(cur, align)
        out_entries[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [cur, cur + (e - b)],
        }
        order.append((name, b, e, cur))
        cur += e - b

    # Pad the JSON header with spaces so that 8 + len(header) is aligned.
    base = json.dumps(out_entries, separators=(",", ":")).encode()
    pad = (align - 8 - len(base)) % align
    hdr_bytes = base + b" " * pad
    assert (8 + len(hdr_bytes)) % align == 0

    payload = align_up(cur, align) if order else 0
    tmp = dst + ".tmp"
    with open(tmp, "wb") as o, open(src, "rb") as i:
        o.write(struct.pack("<Q", len(hdr_bytes)))
        o.write(hdr_bytes)
        pos = 0
        for name, b, e, newb in order:
            if newb > pos:
                o.write(b"\0" * (newb - pos))
                pos = newb
            i.seek(data_start + b)
            left = e - b
            while left > 0:
                chunk = i.read(min(8 << 20, left))
                if not chunk:
                    raise IOError("short read: " + name)
                o.write(chunk)
                left -= len(chunk)
                pos += len(chunk)
        if pos < payload:
            o.write(b"\0" * (payload - pos))
    os.replace(tmp, dst)

    hdr2, data_start2 = read_header(dst)
    assert data_start2 % align == 0
    for name, meta in hdr2.items():
        if name == "__metadata__":
            continue
        assert meta["data_offsets"][0] % align == 0, name
    print(f"packed {src} -> {dst}: tensors={len(order)} data_start={data_start2} "
          f"payload={cur} file={os.path.getsize(dst)} align={align}")


def restore(src, dst):
    """Convert an aligned (gapped) pack back to a standard contiguous safetensors."""
    hdr, data_start = read_header(src)
    if not isinstance(hdr, dict):
        raise ValueError("header is not a JSON object")
    out_entries = {}
    order = []
    cur = 0
    for name, meta in hdr.items():
        if name == "__metadata__":
            out_entries[name] = meta
            continue
        b, e = meta["data_offsets"]
        out_entries[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [cur, cur + (e - b)],
        }
        order.append((name, b, e, cur))
        cur += e - b
    hdr_bytes = json.dumps(out_entries, separators=(",", ":")).encode()
    tmp = dst + ".tmp"
    with open(tmp, "wb") as o, open(src, "rb") as i:
        o.write(struct.pack("<Q", len(hdr_bytes)))
        o.write(hdr_bytes)
        pos = 0
        for name, b, e, newb in order:
            assert newb == pos
            i.seek(data_start + b)
            left = e - b
            while left > 0:
                chunk = i.read(min(8 << 20, left))
                if not chunk:
                    raise IOError("short read: " + name)
                o.write(chunk)
                left -= len(chunk)
                pos += len(chunk)
    os.replace(tmp, dst)
    print(f"restored {src} -> {dst}: tensors={len(order)} payload={cur} "
          f"file={os.path.getsize(dst)} (standard contiguous layout)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input .safetensors")
    ap.add_argument("dst", nargs="?", help="output .safetensors (omit with --check)")
    ap.add_argument("--align", type=int, default=256, help="alignment in bytes (default 256)")
    ap.add_argument("--check", action="store_true", help="only check alignment of src")
    ap.add_argument("--restore", action="store_true", help="convert aligned pack back to standard contiguous layout")
    args = ap.parse_args()
    if args.align < 8 or args.align % 8 != 0:
        ap.error("--align must be a multiple of 8 and >= 8")
    if args.check and args.restore:
        ap.error("--check and --restore are mutually exclusive")
    if args.check:
        sys.exit(check(args.src, args.align))
    if not args.dst:
        ap.error("dst is required unless --check is used")
    if args.restore:
        restore(args.src, args.dst)
    else:
        pack(args.src, args.dst, args.align)


if __name__ == "__main__":
    main()
