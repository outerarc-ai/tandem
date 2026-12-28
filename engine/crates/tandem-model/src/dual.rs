//! Dual-engine (iGPU + NPU) DiT projections: NPU takes the first `*_NPU_N`
//! columns while the iGPU computes the rest concurrently over a shared
//! `hipHostMalloc` qx buffer (XRT userptr BO); the NPU writes raw int32
//! accumulators and the iGPU consumer applies `bf16(acc * xs * ws)` in fp32
//! (single rounding, bit-identical to the iGPU GEMM epilogue).
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use tandem_npu::{NpuBuffer, NpuContext, NpuInsts};
use crate::block::PinnedBlock;
use crate::dit_weights::{FFN, HIDDEN, INNER};
pub const QKV_N: usize = 3 * INNER; // 21504
pub const FC1_N: usize = 2 * FFN; // 28672
// Default NPU column splits for the released buckets. The per-bucket table
// below is the source of truth; these constants remain for the standalone
// dual-check self-test (M=512 qkv stream).
pub const QKV_NPU_N: usize = 7168; // 56 * 128 (full Q on NPU)
pub const FC1_SPLIT_G_DEFAULT: usize = 9472; // 74 * 128
pub const FC1_SPLIT_U_DEFAULT: usize = 0;
pub const FC2_NPU_N: usize = 1536; // 12 * 128
pub const OUT_NPU_N: usize = 1408; // 11 * 128
/// One NPU instruction-stream bucket. `m_pad` is the padded row count baked
/// into the stream; splits are column counts per projection, calibrated on the
/// 395 for that M. Exact matching keeps padded FLOPs bounded: a larger bucket
/// would spend more time on padding than the iGPU slice it replaces.
#[derive(Clone, Copy, Debug)]
pub struct NpuBucket {
    pub m_pad: usize,
    pub qkv_n: usize,
    pub fc1_g: usize,
    pub fc1_u: usize,
    pub fc2_n: usize,
    pub out_n: usize,
}
pub const BUCKETS: &[NpuBucket] = &[
    NpuBucket { m_pad: 1280, qkv_n: QKV_NPU_N, fc1_g: FC1_SPLIT_G_DEFAULT, fc1_u: FC1_SPLIT_U_DEFAULT, fc2_n: FC2_NPU_N, out_n: OUT_NPU_N },
    NpuBucket { m_pad: 4352, qkv_n: QKV_NPU_N, fc1_g: FC1_SPLIT_G_DEFAULT, fc1_u: FC1_SPLIT_U_DEFAULT, fc2_n: FC2_NPU_N, out_n: OUT_NPU_N },
];
/// Execution strategy selected from the padded row count before loading NPU
/// resources; unsupported shapes fall back to the iGPU-only path explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionPlan {
    Dual { m_pad: usize },
    IgpuOnly { reason: &'static str },
}
pub fn bucket_for(rows: usize) -> Option<&'static NpuBucket> {
    let m = m_pad_for(rows);
    BUCKETS.iter().find(|b| b.m_pad == m)
}
pub fn select_plan(rows: usize, min_rows: usize) -> ExecutionPlan {
    if rows < min_rows {
        return ExecutionPlan::IgpuOnly { reason: "rows below H3_DUAL_MIN_ROWS" };
    }
    match bucket_for(rows) {
        Some(b) => ExecutionPlan::Dual { m_pad: b.m_pad },
        None => ExecutionPlan::IgpuOnly { reason: "no NPU bucket for padded M" },
    }
}
/// Parses a diagnostic split override; invalid values are errors rather than
/// silent fallbacks so a calibration run cannot silently use another split.
fn env_n(name: &str, default: usize, max: usize, allow_zero: bool) -> Result<usize, String> {
    let Ok(v) = std::env::var(name) else { return Ok(default) };
    let n: usize = v.parse().map_err(|_| format!("dual: bad {name}={v:?}"))?;
    let ok = (allow_zero && n == 0) || (n > 0 && n % 128 == 0 && n <= max);
    if !ok {
        return Err(format!("dual: {name}={n} must be a multiple of 128 in {}..={max}", if allow_zero { 0 } else { 128 }));
    }
    Ok(n)
}
fn env_flag(name: &str) -> bool {
    std::env::var(name).map(|v| !v.is_empty() && v != "0").unwrap_or(false)
}
pub const N_TILE: usize = 64;
const S: usize = 8;
const T: usize = 8;
const CT_K: usize = 128;
/// Single NPU xclbin/instruction config for all four projections (k_tile=768,
/// m_chunk=1). A single hw_context avoids the ~2.3 ms per-call context
/// reconfiguration that alternating two xclbins cost.
pub const NPU_PREFIX: &str = "FLM_GEMM_tn64_kt768_ck128_ma64_mc1_emf_conv_even_npu2_i8i32";
pub const NPU_K_TILE: usize = 768;
/// Padded K for the NPU stream of `out` (7168 -> 7680) and `fc2` (14336 -> 15360).
pub const OUT_K_PAD: usize = 7680;
pub const FC2_K_PAD: usize = 15360;
pub const QKV_K: usize = HIDDEN; // 5376
pub const FC1_K: usize = HIDDEN; // 5376
pub const OUT_K: usize = INNER;  // 7168
pub const FC2_K: usize = FFN;    // 14336
/// Padded NPU row count (m_chunk=1, M tile 256 rows) for every projection.
pub fn m_pad_for(rows: usize) -> usize { rows.div_ceil(256) * 256 }
/// Padded NPU row count for `fc2`/`out` (same as `m_pad_for` now that all
/// projections use m_chunk=1).
pub fn m_pad_fc_for(rows: usize) -> usize { m_pad_for(rows) }
/// Byte length of the packed B stream for an `n x k` weight slice.
pub fn packed_len(n: usize, k: usize) -> usize {
    (n / N_TILE) * (k / CT_K) * (CT_K * N_TILE + N_TILE * 4)
}
/// Packs row-major `W[n, k_src]` int8 plus per-output-channel `ws[n]` f32 into
/// the NPU B stream layout (`pack_b_i8_ws` in `npu/iron_i8/op.py`): chunks
/// `(nblock, k_chunk)` of `CT_K * N_TILE` int8 values ordered
/// `(n_tile/T, col_a, S, T)`, each followed by its `N_TILE` f32 scales;
/// columns `k_src..k_dst` are zero for a `k_dst >= k_src` GEMM.
pub fn pack_b_i8_ws_pad(w: &[u8], ws: &[f32], n: usize, k_src: usize, k_dst: usize, out: &mut [u8]) -> Result<(), String> {
    if n == 0 || k_src == 0 || k_dst < k_src || n % N_TILE != 0 || k_src % CT_K != 0 || k_dst % CT_K != 0 {
        return Err(format!("pack_b_i8_ws_pad: n={n} k_src={k_src} k_dst={k_dst} not tile-aligned")); }
    if w.len() != n * k_src || ws.len() != n {
        return Err(format!("pack_b_i8_ws_pad: w len {} / ws len {} != n={n} k_src={k_src}", w.len(), ws.len())); }
    let (n_blocks, k_chunks, col_a) = (n / N_TILE, k_dst / CT_K, CT_K / S);
    let (chunk, stride, total) = (CT_K * N_TILE, CT_K * N_TILE + N_TILE * 4, n_blocks * k_chunks);
    if out.len() != total * stride {
        return Err(format!("pack_b_i8_ws_pad: out len {} != {}", out.len(), total * stride)); }
    let threads = std::env::var("H3_LOAD_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&t| t > 0).unwrap_or(24).min(total);
    let per_thread = total.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ti, part) in out.chunks_mut(per_thread * stride).enumerate() {
            let g0 = ti * per_thread;
            scope.spawn(move || {
                let mut tile = [0u8; N_TILE * CT_K];
                for (local, dst) in part.chunks_mut(stride).enumerate() {
                    let g = g0 + local;
                    let (nb, k_base) = (g / k_chunks, (g % k_chunks) * CT_K);
                    if k_base < k_src {
                        for row in 0..N_TILE {
                            let src = (nb * N_TILE + row) * k_src + k_base;
                            tile[row * CT_K..(row + 1) * CT_K].copy_from_slice(&w[src..src + CT_K]); }
                    } else {
                        tile.fill(0); }
                    for tb in 0..(N_TILE / T) {
                        for ca in 0..col_a {
                            for si in 0..S {
                                let o = ((tb * col_a + ca) * S + si) * T;
                                for ti in 0..T {
                                    dst[o + ti] = tile[(tb * T + ti) * CT_K + ca * S + si]; } } } }
                    for j in 0..N_TILE {
                        dst[chunk + j * 4..chunk + j * 4 + 4].copy_from_slice(&ws[nb * N_TILE + j].to_le_bytes()); } }
            }); }
    });
    Ok(())
}
struct NpuBlockWeights {
    b_qkv: NpuBuffer,
    b_fc1: NpuBuffer,
    b_fc2: NpuBuffer,
    b_out: NpuBuffer,
}
/// One packed weight slice: `n` int8 rows read from `w` (row-major `n x k_src`,
/// already offset to the source rows) packed into `dst` for a `k_dst` GEMM.
struct PackPart {
    dst: (usize, usize),
    w: (usize, usize),
    sc: (usize, usize),
    n: usize,
    k_src: usize,
    k_dst: usize,
}
/// Raw addresses for one block's asynchronous NPU weight packing.
struct PackJob {
    parts: Vec<PackPart>,
}
struct SendJobs(Vec<PackJob>);
unsafe impl Send for SendJobs {}
/// One row-tile's fc1 views on the NPU: A is a `m_pad x HIDDEN` window into the
/// shared `qx` buffer, C a `m_pad x fc1_n` window into `c_fc1`.
struct Fc1Tile {
    a: NpuBuffer,
    c: NpuBuffer,
    insts: usize, // index into `tile_insts`
}
/// NPU side of the dual-engine DiT: one context (single xclbin/instruction
/// config for all four projections, so no per-call context switches),
/// packed weights, shared output buffers and the wrapped activation views.
pub struct DualRunner {
    ctx: NpuContext,
    insts: [NpuInsts; 4], // qkv, out, fc1, fc2 (index = projection bit)
    blocks: Vec<NpuBlockWeights>,
    a_qx: NpuBuffer,
    a_out: NpuBuffer,
    a_fc2: NpuBuffer,
    pub c_qkv: NpuBuffer,
    pub c_fc1: NpuBuffer,
    pub c_fc2: NpuBuffer,
    pub c_out: NpuBuffer,
    pub m_pad: usize,
    pub m_pad_fc: usize,
    /// Per-projection NPU column counts for this bucket (fc1 is split into a
    /// gate prefix and an up prefix, concatenated into one N-column GEMM).
    pub qkv_n: usize,
    pub out_n: usize,
    pub fc2_n: usize,
    pub fc1_n: usize,
    pub split_g: usize,
    pub split_u: usize,
    /// Per row-tile fc1 views (`prep_fc1_tiles`); empty until prepared.
    tiles: Vec<Fc1Tile>,
    /// Cached instruction streams for the tile M values: (m_pad, insts).
    tile_insts: Vec<(usize, NpuInsts)>,
    sync_bo: bool,
    /// Per-projection NPU enable mask (`H3_DUAL_MASK`, default 0xF):
    /// bit0 qkv, bit1 out, bit2 fc1, bit3 fc2.
    mask: u8,
    /// Background packer state: 0 pending, 1 ready, 2 error (per block).
    ready: Arc<Vec<AtomicU8>>,
    packer: Option<std::thread::JoinHandle<()>>,
    synced: Vec<bool>,
    pub prof_ms: [f64; 4],
}
impl Drop for DualRunner {
    fn drop(&mut self) {
        if let Some(h) = self.packer.take() { let _ = h.join(); } } }
fn insts_path(build: &Path, m_pad: usize, k: usize, n: usize) -> PathBuf {
    build.join(format!("{NPU_PREFIX}_M{m_pad}_K{k}_N{n}.bin"))
}
impl DualRunner {
    /// Selects an NPU bucket (exact padded-M match), loads its instruction
    /// streams and packs all block weights asynchronously. `H3_DUAL=0`
    /// disables NPU; missing build/bucket/streams return `Ok(None)` so the
    /// caller uses the iGPU-only strategy.
    /// Safety: `DualRunner` stores raw pointers into `blocks` and the
    /// qx buffers for the background packer. The caller must keep `blocks`
    /// and the qx buffers alive until this value (and its packer thread) is
    /// dropped; `DitRunner` enforces this by declaring `dual` before
    /// `scratch`/`blocks` and taking it in `Drop`.
    pub unsafe fn load(rows: usize, qx_ptr: *mut c_void, qx_bytes: usize, qx_out_ptr: *mut c_void, qx_out_bytes: usize,
                qx_fc2_ptr: *mut c_void, qx_fc2_bytes: usize, blocks: &[PinnedBlock]) -> Result<Option<Self>, String> {
        let dual_on = match std::env::var("H3_DUAL") { Ok(v) => !v.is_empty() && v != "0", Err(_) => true };
        if !dual_on { return Ok(None); }
        let min_rows: usize = std::env::var("H3_DUAL_MIN_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let Some(build) = std::env::var("H3_BUILD").ok().filter(|v| !v.is_empty()) else { return Ok(None) };
        let build = PathBuf::from(build);
        let bucket = match select_plan(rows, min_rows) {
            ExecutionPlan::Dual { m_pad } => *BUCKETS.iter().find(|b| b.m_pad == m_pad).unwrap(),
            ExecutionPlan::IgpuOnly { reason } => {
                if rows >= min_rows {
                    eprintln!("[tandem] dual: {reason} (rows={rows}, m_pad={}); using iGPU only", m_pad_for(rows)); }
                return Ok(None); }
        };
        let (m_pad, m_pad_fc) = (bucket.m_pad, m_pad_fc_for(rows));
        let qkv_n = env_n("H3_QKV_N", bucket.qkv_n, QKV_N - 128, false)?;
        let out_n = env_n("H3_OUT_N", bucket.out_n, HIDDEN - 128, false)?;
        let fc2_n = env_n("H3_FC2_N", bucket.fc2_n, HIDDEN - 128, false)?;
        let g_split = env_n("H3_FC1_G", bucket.fc1_g, FFN, false)?;
        let u_split = env_n("H3_FC1_U", bucket.fc1_u, FFN, true)?;
        if u_split > 0 && g_split != FFN {
            return Err(format!("dual: H3_FC1_U={u_split} requires H3_FC1_G={FFN} (full gate prefix)")); }
        let fc1_n = g_split + u_split;
        if fc1_n > FC1_N - 128 {
            return Err(format!("dual: fc1 NPU slice {fc1_n} leaves fewer than 128 iGPU columns")); }
        let paths = [
            insts_path(&build, m_pad, QKV_K, qkv_n),
            insts_path(&build, m_pad_fc, OUT_K_PAD, out_n),
            insts_path(&build, m_pad, FC1_K, fc1_n),
            insts_path(&build, m_pad_fc, FC2_K_PAD, fc2_n),
        ];
        for p in &paths {
            if !p.exists() {
                eprintln!("[tandem] dual: missing NPU insts {p:?} for rows={rows}; using iGPU only");
                return Ok(None); } }
        let read = |p: &PathBuf| -> Result<Vec<u8>, String> { std::fs::read(p).map_err(|e| format!("{p:?}: {e}")) };
        let ctx = NpuContext::create(build.join(format!("{NPU_PREFIX}.xclbin")), "MLIR_AIE")?;
        let insts = [
            ctx.load_insts(&read(&paths[0])?)?,
            ctx.load_insts(&read(&paths[1])?)?,
            ctx.load_insts(&read(&paths[2])?)?,
            ctx.load_insts(&read(&paths[3])?)?,
        ];
        let (need_h, need_out, need_fc2) = (m_pad * HIDDEN, m_pad_fc * OUT_K_PAD, m_pad_fc * FC2_K_PAD);
        if qx_bytes < need_h {
            return Err(format!("dual: qx buffer {qx_bytes} < need_a {need_h}")); }
        if qx_out_bytes < need_out || qx_fc2_bytes < need_fc2 {
            return Err(format!("dual: padded qx buffers {qx_out_bytes}/{qx_fc2_bytes} < need {need_out}/{need_fc2}")); }
        let (a_qx, a_out, a_fc2) = (ctx.wrap(qx_ptr, need_h)?, ctx.wrap(qx_out_ptr, need_out)?, ctx.wrap(qx_fc2_ptr, need_fc2)?);
        let prof = env_flag("H3_PROFILE");
        let mask: u8 = match std::env::var("H3_DUAL_MASK") {
            Ok(v) => {
                let m = u8::from_str_radix(&v, 16).map_err(|_| format!("dual: bad H3_DUAL_MASK={v:?}"))?;
                if m & !0xF != 0 { return Err(format!("dual: H3_DUAL_MASK={v:?} has bits outside 0xF")); }
                m
            }
            Err(_) => 0xF,
        };
        let t0 = std::time::Instant::now();
        // (n_slice, k_src, k_dst)
        let dims = [(qkv_n, QKV_K, QKV_K), (out_n, OUT_K, OUT_K_PAD), (fc1_n, FC1_K, FC1_K), (fc2_n, FC2_K, FC2_K_PAD)];
        let sizes: [usize; 4] = std::array::from_fn(|i| packed_len(dims[i].0, dims[i].2));
        let total_blocks = blocks.len();
        let per = total_blocks.div_ceil(16usize.min(total_blocks.max(1)));
        let mut npu_blocks: Vec<NpuBlockWeights> = Vec::with_capacity(total_blocks);
        let alloc_results: Vec<Result<Vec<NpuBlockWeights>, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk_i in 0..total_blocks.div_ceil(per) {
                let ctx = ctx.clone();
                let (start, end) = (chunk_i * per, ((chunk_i + 1) * per).min(total_blocks));
                handles.push(scope.spawn(move || {
                    (start..end)
                        .map(|_| {
                            Ok(NpuBlockWeights {
                                b_qkv: ctx.alloc_raw(sizes[0])?,
                                b_fc1: ctx.alloc_raw(sizes[2])?,
                                b_fc2: ctx.alloc_raw(sizes[3])?,
                                b_out: ctx.alloc_raw(sizes[1])?,
                            })
                        })
                        .collect()
                })); }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in alloc_results {
            npu_blocks.extend(r?); }
        let t1 = std::time::Instant::now();
        // Background packing overlaps the first denoise steps; each block is
        // synced on first use in `submit` after its ready flag is published.
        let mut jobs = Vec::with_capacity(total_blocks);
        for (bi, blk) in blocks.iter().enumerate() {
            let nb = &mut npu_blocks[bi];
            let mut job = PackJob { parts: Vec::with_capacity(5) };
            // qkv=0, out=1, fc1=2 (gate then up), fc2=3
            for (idx, dst) in [(0usize, &mut nb.b_qkv), (1, &mut nb.b_out), (3, &mut nb.b_fc2)] {
                let (n, k_src, k_dst) = dims[idx];
                let d = dst.as_mut_slice();
                let (w, ws) = blk.npu_slice(idx, n)?;
                job.parts.push(PackPart { dst: (d.as_mut_ptr() as usize, d.len()), w: (w.as_ptr() as usize, w.len()),
                    sc: (ws.as_ptr() as usize, ws.len()), n, k_src, k_dst }); }
            {
                // fc1: gate prefix at the buffer head, up prefix behind it; the
                // GEMM streams both as one N = g + u weight matrix.
                let bc = nb.b_fc1.as_mut_slice();
                let (d_ptr, d_len) = (bc.as_mut_ptr() as usize, bc.len());
                let g_len = packed_len(g_split, FC1_K);
                if d_len != g_len + packed_len(u_split, FC1_K) {
                    return Err(format!("dual: fc1 B buffer {d_len} != {g_len}+{}", packed_len(u_split, FC1_K))); }
                for (row_off, n, off) in [(0usize, g_split, 0usize), (FFN, u_split, g_len)] {
                    if n == 0 { continue; }
                    let (w, ws) = blk.npu_slice_off(2, row_off, n)?;
                    job.parts.push(PackPart { dst: (d_ptr + off, packed_len(n, FC1_K)),
                        w: (w.as_ptr() as usize, w.len()), sc: (ws.as_ptr() as usize, ws.len()), n, k_src: FC1_K, k_dst: FC1_K }); } }
            jobs.push(job); }
        // Allocate the raw-int32 C buffers before spawning the packer: the
        // packer holds raw pointers into `npu_blocks`, so any fallible
        // operation after spawn could drop `npu_blocks` while the thread is
        // still running. After spawn, construction is infallible.
        let c_qkv = ctx.alloc((m_pad + 256) * qkv_n * 4)?;
        let c_fc1 = ctx.alloc((m_pad + 256) * fc1_n * 4)?;
        let c_fc2 = ctx.alloc((m_pad_fc + 256) * fc2_n * 4)?;
        let c_out = ctx.alloc((m_pad_fc + 256) * out_n * 4)?;
        let ready: Arc<Vec<AtomicU8>> = Arc::new((0..total_blocks).map(|_| AtomicU8::new(0)).collect());
        let ready_t = ready.clone();
        let sj = SendJobs(jobs);
        let packer = std::thread::Builder::new().name("h3-npu-pack".into()).spawn(move || {
            for (bi, job) in sj.0.into_iter().enumerate() {
                let mut ok = true;
                for p in &job.parts {
                    let (w, ws, dst) = unsafe {
                        (std::slice::from_raw_parts(p.w.0 as *const u8, p.w.1),
                         std::slice::from_raw_parts(p.sc.0 as *const f32, p.sc.1),
                         std::slice::from_raw_parts_mut(p.dst.0 as *mut u8, p.dst.1)) };
                    if pack_b_i8_ws_pad(w, ws, p.n, p.k_src, p.k_dst, dst).is_err() { ok = false; } }
                ready_t[bi].store(if ok { 1 } else { 2 }, Ordering::Release); }
        }).map_err(|e| format!("dual: spawn packer: {e}"))?;
        let t2 = std::time::Instant::now();
        if prof {
            eprintln!(
                "[tandem] dual load prof s: alloc={:.2} pack_submit={:.2} (packing async)",
                (t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64()
            ); }
        eprintln!(
            "[tandem] dual: NPU slices qkv N={qkv_n} fc1 N={fc1_n} fc2 N={fc2_n} out N={out_n} \
             m_pad={m_pad}/{m_pad_fc} blocks={}",
            npu_blocks.len()
        );
        Ok(Some(Self {
            ctx,
            insts,
            blocks: npu_blocks,
            a_qx,
            a_out,
            a_fc2,
            c_qkv,
            c_fc1,
            c_fc2,
            c_out,
            m_pad,
            m_pad_fc,
            qkv_n,
            out_n,
            fc2_n,
            fc1_n,
            split_g: g_split,
            split_u: u_split,
            tiles: Vec::new(),
            tile_insts: Vec::new(),
            sync_bo: env_flag("H3_NPU_SYNC"),
            mask,
            ready,
            packer: Some(packer),
            synced: vec![false; total_blocks],
            prof_ms: [0.0; 4],
        }))
    }
    /// Whether projection `bit` (0 qkv, 1 out, 2 fc1, 3 fc2) runs on the NPU.
    pub fn enabled(&self, bit: u8) -> bool { self.mask & (1 << bit) != 0 }
    /// Waits for the background packer and syncs this block's B buffers to the
    /// device once before first use.
    fn ensure_block(&mut self, block: usize) -> Result<(), String> {
        if self.synced[block] { return Ok(()); }
        while self.ready[block].load(Ordering::Acquire) == 0 { std::thread::yield_now(); }
        if self.ready[block].load(Ordering::Acquire) == 2 {
            return Err(format!("dual: NPU weight packing failed for block {block}")); }
        let bw = &self.blocks[block];
        for b in [&bw.b_qkv, &bw.b_fc1, &bw.b_fc2, &bw.b_out] {
            self.ctx.sync_bo(b, false)?; }
        self.synced[block] = true;
        Ok(())
    }
    /// Submits projection `bit` of `block` (0 qkv, 1 out, 2 fc1, 3 fc2).
    pub fn submit(&mut self, bit: usize, block: usize) -> Result<(), String> {
        self.ensure_block(block)?;
        let (a, c, bw) = match bit {
            0 => (&self.a_qx, &self.c_qkv, &self.blocks[block].b_qkv),
            1 => (&self.a_out, &self.c_out, &self.blocks[block].b_out),
            2 => (&self.a_qx, &self.c_fc1, &self.blocks[block].b_fc1),
            _ => (&self.a_fc2, &self.c_fc2, &self.blocks[block].b_fc2),
        };
        unsafe { self.ctx.gemm_submit(&self.insts[bit], a, bw, c, self.sync_bo) } }
    /// Waits for the submitted GEMM and returns the NPU run time in ms.
    pub fn wait(&mut self) -> Result<f64, String> {
        let ms = self.ctx.gemm_wait()?;
        self.prof_ms[1] += ms;
        Ok(ms)
    }
    /// Creates the per-row-tile fc1 A/C views for the tile pipeline
    /// (`spans`: `(row_offset, rows)` per tile). Loads the instruction streams
    /// for each distinct padded M; fails when one is missing so the caller can
    /// fall back to the untiled path.
    pub fn prep_fc1_tiles(&mut self, spans: &[(usize, usize)]) -> Result<(), String> {
        let Ok(build) = std::env::var("H3_BUILD") else { return Err("dual: H3_BUILD unset".into()) };
        let build = PathBuf::from(build);
        let (a_ptr, c_ptr) = (self.a_qx.as_ptr() as *const u8, self.c_fc1.as_ptr() as *const u8);
        let (a_rows, c_rows) = (self.a_qx.as_slice().len() / HIDDEN, self.c_fc1.as_slice().len() / (self.fc1_n * 4));
        let mut tiles = Vec::with_capacity(spans.len());
        let mut insts: Vec<(usize, NpuInsts)> = Vec::new();
        for &(r0, rows) in spans {
            let m_pad = m_pad_for(rows);
            if r0 + m_pad > a_rows || r0 + m_pad > c_rows {
                return Err(format!("dual: fc1 tile rows {r0}+{m_pad} exceed A/C capacity {a_rows}/{c_rows}")); }
            let idx = match insts.iter().position(|(m, _)| *m == m_pad) {
                Some(i) => i,
                None => {
                    let p = insts_path(&build, m_pad, FC1_K, self.fc1_n);
                    let data = std::fs::read(&p).map_err(|e| format!("dual: fc1 tile insts {p:?}: {e}"))?;
                    insts.push((m_pad, self.ctx.load_insts(&data)?));
                    insts.len() - 1 } };
            let a = self.ctx.wrap(unsafe { a_ptr.add(r0 * HIDDEN) } as *mut c_void, m_pad * HIDDEN)?;
            let c = self.ctx.wrap(unsafe { c_ptr.add(r0 * self.fc1_n * 4) } as *mut c_void, m_pad * self.fc1_n * 4)?;
            tiles.push(Fc1Tile { a, c, insts: idx }); }
        self.tiles = tiles;
        self.tile_insts = insts;
        Ok(())
    }
    /// Submits the fc1 GEMM of block `block` for row tile `tile` (the tile
    /// views must be prepared with [`DualRunner::prep_fc1_tiles`]).
    pub fn submit_fc1_tile(&mut self, block: usize, tile: usize) -> Result<(), String> {
        self.ensure_block(block)?;
        let t = self.tiles.get(tile).ok_or_else(|| format!("dual: fc1 tile {tile} not prepared"))?;
        let b = &self.blocks[block].b_fc1;
        let insts = &self.tile_insts[t.insts].1;
        unsafe { self.ctx.gemm_submit(insts, &t.a, b, &t.c, self.sync_bo) } }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plan_selects_exact_buckets_and_falls_back() {
        assert_eq!(m_pad_for(1088), 1280);
        assert_eq!(m_pad_for(4160), 4352);
        assert_eq!(select_plan(1088, 1024), ExecutionPlan::Dual { m_pad: 1280 });
        assert_eq!(select_plan(4160, 1024), ExecutionPlan::Dual { m_pad: 4352 });
        assert!(matches!(select_plan(320, 1024), ExecutionPlan::IgpuOnly { .. }));
        assert!(matches!(select_plan(3000, 1024), ExecutionPlan::IgpuOnly { .. }));
    }
    #[test]
    fn buckets_are_tile_aligned() {
        for b in BUCKETS {
            assert_eq!(b.m_pad % 256, 0);
            assert_eq!(b.qkv_n % 128, 0);
            assert_eq!(b.fc1_g % 128, 0);
            assert_eq!(b.fc1_u % 128, 0);
            assert_eq!(b.fc2_n % 128, 0);
            assert_eq!(b.out_n % 128, 0);
            assert!(b.fc1_g + b.fc1_u <= FC1_N);
        }
    }
}
