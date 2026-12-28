# SPDX-FileCopyrightText: Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modifications Copyright 2026 Tandem contributors (Apache-2.0):
# int8 resident/streaming-B GEMM op with out_i32 raw-accumulator streams.

from dataclasses import dataclass, field

import numpy as np
from typing import ClassVar, Dict

from iron.common import (
    MLIROperator,
    AIERuntimeArgSpec,
    KernelObjectArtifact,
    PythonGeneratedMLIRArtifact,
    DesignGenerator,
)
from aie.dialects._aie_enum_gen import AIEArch
from .fused_mm_i8 import fused_mm_i8
from iron.common.compilation import InstsBinArtifact, XclbinArtifact
import aie.utils as aie_utils

from iron.common.host_array import as_numpy
from .design import (
    CT_MAX_K_FOR_N,
    ct_k_for,
    M_CHUNK_FOR_N,
    C_DEPTH,
    compute_rows,
    CT_OUT_LEN,
    Epilogue,
    Gelu,
    K_TILE,
    M_TILE,
    R,
    Rounding,
    S,
    T,
    _default_l1,
    l1_budget,
)


def pack_b_i8(B, k_tile, n_tile, s, t, ct_k):
    """Reorder row-major (K,N) int8 into flm consumption order (cb,kb,kslice,tb,i,s,t)."""
    array = np.ascontiguousarray(as_numpy(B), dtype=np.int8)
    K, N = array.shape
    if K % k_tile or N % n_tile:
        raise ValueError(f"B ({K}, {N}) must tile to ({k_tile}, {n_tile}) to be packed")
    col_a = ct_k // s
    blocked = array.reshape(
        K // k_tile, k_tile // ct_k, col_a, s, N // n_tile, n_tile // t, t
    )
    return np.ascontiguousarray(
        blocked.transpose(4, 0, 1, 5, 2, 3, 6).reshape(-1)
    )


def pack_b_i8_ws(W_nk, weight_scale, k_tile, n_tile, s, t, ct_k):
    """Pack W_nk (N,K) int8 plus per-output-channel f32 scale for the NPU.

    The NPU B stream consumes one (nblock, k_iter, k_chunk) block of
    CT_K*N_TILE int8 values per L1 buffer. Each such chunk is followed by its
    N_TILE float32 scales. For the released `out_i32=True` streams the kernel
    returns raw int32 accumulators and the iGPU consumer applies the scales as
    `bf16(acc * xs * ws)`; legacy bf16-output streams may apply them in the
    NPU epilogue.
    """
    w = np.ascontiguousarray(as_numpy(W_nk), dtype=np.int8)
    if w.ndim != 2:
        raise ValueError(f"W_nk must be 2-D (N,K), got {w.shape}")
    N, K = w.shape
    ws = np.ascontiguousarray(as_numpy(weight_scale), dtype=np.float32).reshape(-1)
    if ws.size != N:
        raise ValueError(f"weight_scale has {ws.size} values, expected N={N}")
    if K % k_tile or N % n_tile:
        raise ValueError(f"W_nk ({N}, {K}) must tile to N%{n_tile} and K%{k_tile}")
    ct_k = int(ct_k)
    n_blocks = N // n_tile
    k_iters = K // k_tile
    kb = k_tile // ct_k
    col_a = ct_k // s
    # (N,K) -> (K,N) consumption order, then (nblock, cb, kb, tb, col_a, s, t).
    b = w.T
    blocked = b.reshape(k_iters, kb, col_a, s, n_blocks, n_tile // t, t)
    chunked = np.ascontiguousarray(
        blocked.transpose(4, 0, 1, 5, 2, 3, 6)
    ).reshape(n_blocks, k_iters, kb, ct_k * n_tile)
    ws_bytes = ws.astype("<f4").view(np.uint8).reshape(n_blocks, 1, 1, n_tile * 4)
    out = np.empty(
        (n_blocks, k_iters, kb, ct_k * n_tile + n_tile * 4), dtype=np.uint8
    )
    out[..., : ct_k * n_tile] = chunked.view(np.uint8)
    out[..., ct_k * n_tile :] = ws_bytes
    return out.reshape(-1).view(np.int8)


@dataclass
class GEMM(MLIROperator):
    """AIE-accelerated int8 GEMM on a 4-row grid, with raw-int32 or bf16 output.

    Configurable tile_n/k_tile/m_chunk and ``out_i32``; the grid is as wide as
    the device: 8 columns on NPU2, 4 on NPU1. See ``design.py``.
    """

    # Every field below is repr=True, so MLIROperator.name derives the artifact
    # stem from all of them. The build cache keys on filename, not on source or
    # flags, so any field that changes the emitted MLIR or the kernel object
    # must reach the stem or a stale build silently satisfies the request.
    M: int
    K: int
    N: int
    # Activation fused into the C drain.
    epilogue: Epilogue = Epilogue.NONE
    # The activations the epilogue can select between at run time. Each one
    # compiled in costs program memory, so a deployment that dispatches two
    # should compile two. Unlike `epilogue`, this is part of the
    # configuration.
    epilogue_modes: tuple[Epilogue, ...] = tuple(Epilogue)
    # Optional (min, max) applied after the activation. The bounds are runtime
    # parameters and the kernel always clamps, so this changes the instruction
    # stream only -- clamped and unclamped callers share one xclbin.
    clamp: tuple[float, float] | None = None
    # n tile width. 64 halves the mmul's accumulator traffic per mac; 128
    # halves A fetches instead. __post_init__ resolves None per device and
    # shape; see the comment there and README.md.
    tile_n: int | None = None
    # k tile. K must be a multiple of it, and it of the compute tile's k slice.
    # 256 is what Gemma 4's per-layer-input projection needs, its K being 256.
    k_tile: int = K_TILE
    # A-tile rows, decoupled from the accumulator's M_TILE (asymmetric tile
    # buffering). __post_init__ resolves None to whatever L1 affords.
    tile_ma: int | None = None
    # Row-blocks folded into one B fetch. __post_init__ resolves None from
    # tile_n, falling back to 1 when it would not divide m_row_blocks.
    m_chunk: int | None = None
    # Rounding for every f32->bf16 conversion; see Rounding in design.py.
    rounding: Rounding = Rounding.CONV_EVEN
    # Arithmetic of the gelu epilogue; see Gelu in design.py. Only the gelu
    # mode reads it.
    gelu: Gelu = Gelu.FP32
    # Diagnostics only (both default off, and neither changes the production
    # config name):
    #   bench_iters > 0 repeats the mmul on the same L1-resident A/B chunk
    #   (`design.py`'s sweep), so device time is dominated by compute.
    #   mmul_off drops the mmul but keeps the dataflow, giving the DMA-only
    #   floor.
    bench_iters: int = 0
    mmul_off: bool = False
    # Emit raw int32 accumulators instead of the bf16 ws epilogue; the iGPU
    # consumer applies ws*xs in fp32 and rounds to bf16 once.
    out_i32: bool = False
    context: object = field(default=None, repr=False)

    _name_aliases: ClassVar[Dict[str, str]] = {
        **MLIROperator._name_aliases,
        "epilogue": "epi",
        "tile_n": "tn",
        "k_tile": "kt",
        "tile_ma": "ma",
        "m_chunk": "mc",
        "rounding": "rnd",
    }

    def __post_init__(self):
        # Resolve both tile knobs here, so the fields hold what the build
        # actually uses. tile_ma especially must reach the artifact name: the
        # design sizes the A object from it and the kernel derives the mmul's
        # rowA from it.
        dev = aie_utils.get_current_device()
        if self.tile_n is None:
            # The trade flips with K on NPU2: one k iteration has too little
            # compute to hide n=64's extra A traffic, so n=128 wins there by
            # ~9% and n=64 by ~20% at K >= 1024. NPU1 has half the columns and
            # a quarter of the per-tile bf16 throughput, so it stays
            # compute-bound and n=64 wins at every K by 1.21-1.38x.
            single_k_iter = self.K // self.k_tile <= 1
            self.tile_n = 128 if (dev.arch == AIEArch.AIE2p and single_k_iter) else 64
        elif self.tile_n not in CT_MAX_K_FOR_N:
            raise ValueError(
                f"tile_n must be one of {sorted(CT_MAX_K_FOR_N)}, got {self.tile_n}"
            )
        # m_chunk falls back to 1 unless it divides m_row_blocks: a partial
        # group is inexpressible, see design.py.
        if self.m_chunk is None:
            want = M_CHUNK_FOR_N[self.tile_n]
            rows = M_TILE * compute_rows(dev)
            m_row_blocks = self.M // rows if self.M % rows == 0 else 0
            fits = m_row_blocks and m_row_blocks % want == 0
            self.m_chunk = want if fits else 1
        if self.tile_ma is None:
            self.tile_ma = _default_l1(
                self.tile_n,
                ct_k_for(self.tile_n),
                self._b_elem_bytes,
                l1_budget(dev),
                self.m_chunk,
                b_iters=self.k_tile // ct_k_for(self.tile_n),
                out_i32=self.out_i32,
            )[0]
        # N only needs to tile to N_TILE: a trailing group of fewer than
        # COLS column-blocks is handled by giving the columns different trip
        # counts. See design.py.
        # B_ITERS = k_tile // ct_max_k counts the B chunks one k step
        # consumes, so a k tile the compute tile's slice does not divide is
        # inexpressible.
        ct_max_k = ct_k_for(self.tile_n)
        if self.k_tile % ct_max_k != 0:
            raise ValueError(
                f"k_tile ({self.k_tile}) must be a multiple of ct_max_k "
                f"({ct_max_k}) for tile_n={self.tile_n}"
            )
        for name, value, unit in (
            ("M", self.M, M_TILE * compute_rows(dev)),
            ("K", self.K, self.k_tile),
            ("N", self.N, self.tile_n),
        ):
            if value % unit != 0:
                raise ValueError(f"{name} ({value}) must be a multiple of {unit}")
        # Coerce so callers may pass the bare string; the enums are StrEnum, so
        # the resolved fields still serialize into artifact names unchanged.
        self.epilogue = Epilogue(self.epilogue)
        self.rounding = Rounding(self.rounding)
        self.gelu = Gelu(self.gelu)
        # Deduplicated, since the mask ORs one bit per mode and a repeat would
        # otherwise have to be tolerated by every consumer of the tuple.
        self.epilogue_modes = tuple(
            dict.fromkeys(Epilogue(m) for m in self.epilogue_modes)
        )
        # A mode the mask leaves out reaches the kernel's default arm, which is
        # NONE -- an unactivated result rather than a build or dispatch error.
        # Refuse instead: this is the caller contradicting itself.
        if (
            self.epilogue is not Epilogue.NONE
            and self.epilogue not in self.epilogue_modes
        ):
            raise ValueError(
                f"epilogue {self.epilogue} is not in epilogue_modes "
                f"{tuple(str(m) for m in self.epilogue_modes)}, so it would not "
                "be compiled in and the kernel would silently apply none"
            )
        if self.clamp is not None:
            lo, hi = self.clamp
            if lo > hi:
                raise ValueError(f"clamp min ({lo}) must be <= max ({hi})")

        MLIROperator.__init__(self, context=self.context)

    @property
    def _epilogue_mask(self) -> int:
        """Bitmask of the modes compiled into the epilogue. Mode 0 is always
        present -- the kernel falls back to it.

        OR rather than sum: ``__post_init__`` deduplicates, but a sum would
        make that a correctness requirement rather than tidiness, since two
        copies of a mode carry into the neighbouring mode's bit.
        """
        mask = 1
        for m in self.epilogue_modes:
            mask |= 1 << Epilogue(m).mode
        return mask

    @property
    def config_name(self) -> str:
        """Stem of the artifacts that do not depend on the shape.

        Everything here shapes the device configuration, and so the xclbin. M,
        K, N, the activation and the clamp bounds are absent: they are runtime
        parameters, so they reach the instruction stream instead -- see
        ``name``.

        ``ck`` needs naming separately because retuning CT_MAX_K_FOR_N moves it
        while tn is unmoved, and tile_ma is caller-overridable. Omitting it
        once served an xclbin built at one ck to a request for another.
        """
        dev = aie_utils.get_current_device().resolve().name
        diag = ""
        if self.bench_iters:
            diag = f"_bench{self.bench_iters}"
        elif self.mmul_off:
            diag = "_nommul"
        return (
            f"FLM_GEMM_tn{self.tile_n}_kt{self.k_tile}_ck{ct_k_for(self.tile_n)}"
            f"_ma{self.tile_ma}_mc{self.m_chunk}"
            f"_em{self._epilogue_mask:x}_{self.rounding}{self._gelu_suffix}_{dev}_"
            f"{'i8i32' if self.out_i32 else 'i8bf16ws'}{diag}"
        )

    @property
    def name(self) -> str:
        """Artifact stem for the instruction stream, which does depend on it.

        The configuration it runs on, then the runtime parameters on top. That
        also inherits ``config_name``'s prefix, which disambiguates from
        ``iron.operators.GEMM`` -- that class would otherwise share a stem and
        satisfy this operator's cache lookups.

        Every runtime parameter has to appear, because the sequence writes them
        as immediates and the build cache keys on filename and mtime: a stem
        that omits one serves the first caller's instruction stream to the
        second and silently applies the first caller's values. The clamp bounds
        go in as raw bit patterns, so bounds that differ only below the printed
        precision still get their own stem.
        """
        base = f"{self.config_name}_M{self.M}_K{self.K}_N{self.N}"
        if self.epilogue != Epilogue.NONE:
            base = f"{base}_epi{self.epilogue}"
        if self.clamp is not None:
            lo, hi = (
                int(np.float32(v).view(np.int32)) & 0xFFFFFFFF for v in self.clamp
            )
            base = f"{base}_cl{lo:08x}{hi:08x}"
        return base

    @property
    def _gelu_suffix(self) -> str:
        """The part of the artifact names that ``gelu`` contributes. Empty for
        the fp32 default."""
        return "" if self.gelu is Gelu.FP32 else f"_gelu_{self.gelu}"

    @property
    def _bfp16_b(self) -> bool:
        return False

    @property
    def _b_elem_bytes(self) -> float:
        return 1

    @property
    def _reference_shape(self) -> tuple[int, int, int]:
        """The shape the configuration-only module is emitted at.

        Its runtime sequence is discarded; only the device body reaches the
        xclbin. The smallest valid shape keeps it cheap and makes the
        shape-independence explicit.
        """
        dev = aie_utils.get_current_device()
        # M must be at least m_chunk row-blocks: a partial group is
        # inexpressible (see design.py), and this module must build.
        return (
            M_TILE * compute_rows(dev) * self.m_chunk,
            self.k_tile,
            self.tile_n * dev.cols,
        )

    def _mlir_artifact(self, filename, M, K, N, epilogue, clamp):
        return PythonGeneratedMLIRArtifact(
            filename,
            DesignGenerator(
                self.operator_dir / "design.py",
                "gemm",
                (),
                {
                    "dev": aie_utils.get_current_device(),
                    "M": M,
                    "K": K,
                    "N": N,
                    "tile_n": self.tile_n,
                    "k_tile": self.k_tile,
                    "tile_ma": self.tile_ma,
                    "m_chunk": self.m_chunk,
                    "epilogue": epilogue,
                    "clamp": clamp,
                    "kernel": self._kernel(),
                    "trace_size": 0,
                    "bench_iters": self.bench_iters,
                    "out_i32": self.out_i32,
                },
            ),
        )

    def get_mlir_artifact(self):
        return self._mlir_artifact(
            f"{self.name}.mlir", self.M, self.K, self.N, self.epilogue, self.clamp
        )

    def set_up_artifacts(self) -> None:
        kernels = self.get_kernel_artifacts()

        # Emitted at a reference shape and activation, so every shape sharing
        # this configuration reuses it. No clamp, not this instance's bounds:
        # they reach only the discarded runtime sequence.
        config_mlir = self._mlir_artifact(
            f"{self.config_name}.mlir",
            *self._reference_shape,
            Epilogue.NONE,
            None,
        )
        self.xclbin_artifact = XclbinArtifact(
            f"{self.config_name}.xclbin",
            mlir_input=config_mlir,
            dependencies=[config_mlir] + kernels,
        )
        shape_mlir = self.get_mlir_artifact()
        self.insts_artifact = InstsBinArtifact(
            f"{self.name}.bin",
            mlir_input=shape_mlir,
            # aiecc compiles the cores on the way to an instruction stream, so
            # this needs the kernel objects too.
            dependencies=[shape_mlir] + kernels,
            # A split leg's pieces outnumber the shim's BD ids, so the
            # compiler recycles finished tasks' ids. Safe here: no task waits
            # on a push issued after it (see design.py's emit_slab).
            extra_flags=["--reclaim-runtime-bds"],
        )
        self.add_artifacts([self.xclbin_artifact, self.insts_artifact])

    def _kernel(self):
        return fused_mm_i8(
            dim_m=M_TILE,
            dim_k=self.k_tile,
            dim_n=self.tile_n,
            band_m=self.tile_ma,
            chunk_k=ct_k_for(self.tile_n),
            out_chunk=CT_OUT_LEN // 2 if self.out_i32 else CT_OUT_LEN,
            c_depth=C_DEPTH,
            mmul_off=self.mmul_off,
            out_i32=self.out_i32,
        )

    def get_kernel_artifacts(self):
        return [KernelObjectArtifact.from_extern(self._kernel())]

    def pack_B(self, B, weight_scale=None):
        """Pack a row-major ``(K, N)`` int8 B (default scales = ones)."""
        K, N = B.shape
        ws = (
            np.ones(N, dtype=np.float32)
            if weight_scale is None
            else weight_scale
        )
        return self.pack_weight(np.asarray(B).T, ws)

    def pack_weight(self, W_nk, weight_scale):
        """Format-spec weight packing: ``W_nk`` (N,K) int8 + scale (N,) f32."""
        return pack_b_i8_ws(
            W_nk,
            weight_scale,
            k_tile=self.k_tile,
            n_tile=self.tile_n,
            s=S,
            t=T,
            ct_k=ct_k_for(self.tile_n),
        )

    def packed_B_size(self, K, N):
        ct_k = ct_k_for(self.tile_n)
        chunks = (N // self.tile_n) * (K // ct_k)
        return chunks * (ct_k * self.tile_n + self.tile_n * 4)

    def get_arg_spec(self):
        from ml_dtypes import bfloat16

        return [
            AIERuntimeArgSpec("in", (self.M, self.K), dtype=np.int8),  # A
            AIERuntimeArgSpec("in", (self.K, self.N), dtype=np.int8),  # B
            AIERuntimeArgSpec(
                "out", (self.M, self.N), dtype=np.int32 if self.out_i32 else bfloat16
            ),  # C
        ]

    def reference(self, A, B):
        from ml_dtypes import bfloat16

        a = as_numpy(A).astype(np.int32)
        b = as_numpy(B).astype(np.int32)
        c = a @ b
        return c.astype(np.int32) if self.out_i32 else c.astype(bfloat16)
