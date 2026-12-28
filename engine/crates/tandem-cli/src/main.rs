//! `tandem` — command line entry for the 395-native H3-Image engine.
use std::collections::HashMap;
use std::env;
use std::fs;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tandem_core::bf16::{bf16_to_f32, f32_to_bf16};
use tandem_core::format::pack_b_i8_ws;
use tandem_igpu::{IgpuBuffer, IgpuContext};
use tandem_npu::NpuContext;
fn usage(code: i32) -> ! {
    eprintln!(
        "usage:
  tandem npu-bench --xclbin <path> --insts <path> --m <M> --k <K> --n <N> [--k-tile 512] [--ct-k 128] [--n-tile 64] [--warm 2] [--rounds 5] [--iters 10]
  tandem igpu-bench --m <M> --k <K> --n <N> [--warm 2] [--iters 10] [--dev]
  tandem dit-denoise --ckpt <comfy.safetensors> --pdd <pdd_fused_heads.safetensors> --inputs <dir> --out <dir> --text-len <T> --latent-h <H> --latent-w <W> [--sigmas a,b,...] [--block-limit 50] [--dump-steps]
  tandem te-encode --ckpt <te.safetensors> --ids <u32 bin> --out <dir> [--layer-limit 50]
  tandem vae-decode --vae <vae.safetensors> --inputs <dir> --out <dir> --latent-h <H> --latent-w <W> [--cpu]
  tandem tokenize --vocab <vocab.json> --merges <merges.txt> --text <str> [--ids-out <u32 bin>]
  tandem gpu-selftest | dual-check | info
  tandem bf16-bench --m <M> --n <N> --k <K> [--warm 2] [--iters 10] [--dev]
  tandem attn-bench --rows <S> [--heads 56] [--used <S>] [--iters 5] [--dev]
  tandem generate --model-dir <config dir> --dit <ckpt> --te <te ckpt> --vae <vae ckpt> [--pdd <pdd_fused_heads.safetensors>] --prompt <text> --width 2048 --height 2048 --seed 42 --out <png> [--latent <f32 bin>] [--dump-dir <dir>]"
    );
    std::process::exit(code)
}
struct Args {
    map: HashMap<String, String>,
}
impl Args {
    fn parse(argv: &[String]) -> Self {
        let (mut map, mut i) = (HashMap::new(), 0);
        while i < argv.len() {
            let Some(name) = argv[i].strip_prefix("--") else { eprintln!("unexpected argument: {}", argv[i]); usage(2) };
            let value = if i + 1 < argv.len() && !argv[i + 1].starts_with("--") { i += 1; argv[i].clone() } else { "true".to_string() };
            map.insert(name.to_string(), value);
            i += 1; }
        Self { map } }
    fn get(&self, key: &str) -> Option<&str> { self.map.get(key).map(|s| s.as_str()) }
    fn flag(&self, key: &str) -> bool { self.map.contains_key(key) }
    fn req(&self, key: &str) -> &str {
        self.get(key).unwrap_or_else(|| { eprintln!("missing required --{key}"); usage(2) })
    }
    fn parse_or_exit<T: std::str::FromStr>(&self, key: &str, value: &str) -> T {
        value.parse().unwrap_or_else(|_| { eprintln!("--{key} must be an unsigned integer"); std::process::exit(2) })
    }
    fn req_usize(&self, key: &str) -> usize { self.parse_or_exit(key, self.req(key)) }
    fn usize_or(&self, key: &str, default: usize) -> usize {
        self.get(key).map_or(default, |v| self.parse_or_exit(key, v))
    }
}
/// Deterministic xorshift64* generator so runs are reproducible on any host.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed }) }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn next_i8(&mut self) -> i8 { ((self.next_u32() % 255) as i32 - 127) as i8 }
    fn next_unit(&mut self) -> f32 { ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32) }
}
/// Deterministic splitmix64 + Box-Muller normal generator.
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self { Self(seed ^ 0x9E37_79B9_7F4A_7C15) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_unit(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32) }
    fn next_normal(&mut self) -> f32 {
        let (u1, u2) = (self.next_unit().max(1e-7), self.next_unit());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}
fn load_npu(ctx: &NpuContext, insts_path: &str) -> Result<tandem_npu::NpuInsts, String> {
    let data = fs::read(insts_path).map_err(|e| format!("read {insts_path}: {e}"))?;
    ctx.load_insts(&data)
}
fn up16<'a>(ctx: &'a IgpuContext, v: &[u16]) -> Result<IgpuBuffer<'a>, String> {
    let mut b = ctx.alloc(v.len() * 2)?;
    b.as_u16_mut().copy_from_slice(v);
    Ok(b)
}
fn up32<'a>(ctx: &'a IgpuContext, v: &[f32]) -> Result<IgpuBuffer<'a>, String> {
    let mut b = ctx.alloc(v.len() * 4)?;
    b.as_f32_mut().copy_from_slice(v);
    Ok(b)
}
fn up32i<'a>(ctx: &'a IgpuContext, v: &[i32]) -> Result<IgpuBuffer<'a>, String> {
    let mut b = ctx.alloc(v.len() * 4)?;
    b.as_i32_mut().copy_from_slice(v);
    Ok(b)
}
fn up8<'a>(ctx: &'a IgpuContext, v: &[i8]) -> Result<IgpuBuffer<'a>, String> {
    let mut b = ctx.alloc(v.len())?;
    b.as_mut_slice().copy_from_slice(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) });
    Ok(b)
}
fn alloc_buf<'a>(ctx: &'a IgpuContext, bytes: usize, dev: bool) -> Result<IgpuBuffer<'a>, String> {
    if dev { ctx.alloc_device(bytes) } else { ctx.alloc(bytes) }
}
fn read_u16_file(path: &str) -> Result<Vec<u16>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() % 2 != 0 { return Err(format!("{path}: odd byte length")); }
    Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}
fn read_f32_file(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() % 4 != 0 { return Err(format!("{path}: length not divisible by 4")); }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
fn u16_bytes(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn write_file(path: impl AsRef<std::path::Path>, bytes: &[u8]) -> Result<(), String> {
    fs::write(path.as_ref(), bytes).map_err(|e| format!("write {}: {e}", path.as_ref().display()))
}
fn cmp_bf16(got: &[u16], want: &[u16]) -> (f64, f64, usize) {
    let (mut max_abs, mut sum_e2, mut sum_r2, mut mismatch) = (0f64, 0f64, 0f64, 0usize);
    for (&g, &w) in got.iter().zip(want) {
        if g != w { mismatch += 1; }
        let (gf, wf) = (bf16_to_f32(g) as f64, bf16_to_f32(w) as f64);
        let e = (gf - wf).abs();
        max_abs = max_abs.max(e);
        sum_e2 += e * e;
        sum_r2 += wf * wf; }
    (max_abs, (sum_e2 / sum_r2.max(1e-30)).sqrt(), mismatch)
}
static SELFTEST_FAIL: AtomicUsize = AtomicUsize::new(0);
fn note_fail(n: usize) { if n > 0 { SELFTEST_FAIL.fetch_add(n, Ordering::Relaxed); } }
fn report(name: &str, got: &[u16], want: &[u16]) {
    let (max_abs, rel_l2, mismatch) = cmp_bf16(got, want);
    // bf16 attention and reduction-order tests are approximate (a few ulps);
    // exact kernels must match bit-for-bit. Use a small relative-L2 gate for
    // approximate tests and fail anything above it.
    let tol = if name.contains("attention") { 5e-3 } else { 1e-4 };
    if rel_l2 > tol { note_fail(mismatch); }
    println!("{{\"test\":\"{name}\",\"n\":{},\"max_abs\":{max_abs:.6e},\"rel_l2\":{rel_l2:.6e},\"mismatch\":{mismatch}}}", got.len());
}
fn finish_selftest(cmd: &str) -> Result<(), String> {
    let n = SELFTEST_FAIL.swap(0, Ordering::Relaxed);
    if n > 0 { Err(format!("{cmd}: {n} mismatches")) } else { Ok(()) }
}
fn rand_bf16(rng: &mut Rng, n: usize, scale: f32) -> Vec<u16> { (0..n).map(|_| f32_to_bf16((rng.next_unit() * 2.0 - 1.0) * scale)).collect() }
fn rand_f32(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> { (0..n).map(|_| (rng.next_unit() * 2.0 - 1.0) * scale).collect() }
fn split_qkv(qkv: &[u16], rows: usize, inner: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let (mut q, mut k, mut v) = (vec![0u16; rows * inner], vec![0u16; rows * inner], vec![0u16; rows * inner]);
    for r in 0..rows {
        let base = r * 3 * inner;
        q[r * inner..(r + 1) * inner].copy_from_slice(&qkv[base..base + inner]);
        k[r * inner..(r + 1) * inner].copy_from_slice(&qkv[base + inner..base + 2 * inner]);
        v[r * inner..(r + 1) * inner].copy_from_slice(&qkv[base + 2 * inner..base + 3 * inner]); }
    (q, k, v)
}
fn cmd_npu_bench(args: &Args) -> Result<(), String> {
    let (m, k, n) = (args.req_usize("m"), args.req_usize("k"), args.req_usize("n"));
    let (k_tile, ct_k, n_tile) = (args.usize_or("k-tile", 512), args.usize_or("ct-k", 128), args.usize_or("n-tile", 64));
    let (warm, rounds, iters) = (args.usize_or("warm", 2), args.usize_or("rounds", 5), args.usize_or("iters", 10));
    let ctx = NpuContext::create(args.req("xclbin"), "MLIR_AIE")?;
    let insts = load_npu(&ctx, args.req("insts"))?;
    let mut rng = Rng::new(0xABCD_1234);
    let (mut a, mut w_nk) = (vec![0i8; m * k], vec![0i8; n * k]);
    for v in a.iter_mut() { *v = rng.next_i8(); }
    for v in w_nk.iter_mut() { *v = rng.next_i8(); }
    let ws: Vec<f32> = (0..n).map(|_| 0.002 + rng.next_unit() * 0.018).collect();
    let packed = pack_b_i8_ws(&w_nk, &ws, n, k, k_tile, n_tile, 8, 8, ct_k);
    let (mut ba, mut bb) = (ctx.alloc(m * k)?, ctx.alloc(packed.len())?);
    let bc = ctx.alloc(m * n * 2)?;
    ba.as_mut_slice().copy_from_slice(unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len()) });
    bb.as_mut_slice().copy_from_slice(&packed);
    drop((a, w_nk, ws, packed));
    for _ in 0..warm { unsafe { ctx.gemm(&insts, &ba, &bb, &bc, true, None)? }; }
    let (mut round_medians, mut kernel_medians) = (Vec::new(), Vec::new());
    for _ in 0..rounds {
        let (mut ts, mut ks) = (Vec::new(), Vec::new());
        for _ in 0..iters {
            let (mut km, t0) = (0.0f64, Instant::now());
            unsafe { ctx.gemm(&insts, &ba, &bb, &bc, true, Some(&mut km))? };
            bc.clflush();
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
            ks.push(km); }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ks.sort_by(|a, b| a.partial_cmp(b).unwrap());
        round_medians.push(ts[ts.len() / 2]);
        kernel_medians.push(ks[ks.len() / 2]); }
    let wall_ms = round_medians.iter().cloned().fold(f64::INFINITY, f64::min);
    let kernel_ms = kernel_medians.iter().cloned().fold(f64::INFINITY, f64::min);
    let flops = 2.0 * m as f64 * k as f64 * n as f64;
    println!(
        "{{\"kind\":\"npu_bench\",\"m\":{m},\"k\":{k},\"n\":{n},\"k_tile\":{k_tile},\"ct_k\":{ct_k},\"n_tile\":{n_tile},\"wall_ms\":{wall_ms:.3},\"kernel_ms\":{kernel_ms:.3},\"tops_wall\":{:.3},\"tops_kernel\":{:.3},\"round_medians_wall_ms\":{round_medians:?}}}",
        flops / (wall_ms * 1e-3) / 1e12, flops / (kernel_ms.max(1e-9) * 1e-3) / 1e12
    );
    Ok(())
}
fn cmd_igpu_bench(args: &Args) -> Result<(), String> {
    let (m, k, n) = (args.req_usize("m"), args.req_usize("k"), args.req_usize("n"));
    let (warm, iters) = (args.usize_or("warm", 2), args.usize_or("iters", 10));
    let ctx = IgpuContext::create()?;
    let mut rng = Rng::new(0xABCD_4321);
    let (qx, w): (Vec<i8>, Vec<i8>) = ((0..m * k).map(|_| rng.next_i8()).collect(), (0..n * k).map(|_| rng.next_i8()).collect());
    let (xs, ws): (Vec<f32>, Vec<f32>) = ((0..m).map(|_| 0.005 + rng.next_unit() * 0.02).collect(), (0..n).map(|_| 0.002 + rng.next_unit() * 0.018).collect());
    let dev = args.flag("dev");
    let (mut bqx, mut bw, mut bxs, mut bws) = (alloc_buf(&ctx, m * k, dev)?, alloc_buf(&ctx, n * k, dev)?, alloc_buf(&ctx, m * 4, dev)?, alloc_buf(&ctx, n * 4, dev)?);
    let bout = alloc_buf(&ctx, m * n * 2, dev)?;
    if dev {
        unsafe {
            ctx.copy_h2d(bqx.as_ptr(), qx.as_ptr() as *const std::ffi::c_void, qx.len())?;
            ctx.copy_h2d(bw.as_ptr(), w.as_ptr() as *const std::ffi::c_void, w.len())?;
            ctx.copy_h2d(bxs.as_ptr(), xs.as_ptr() as *const std::ffi::c_void, xs.len() * 4)?;
            ctx.copy_h2d(bws.as_ptr(), ws.as_ptr() as *const std::ffi::c_void, ws.len() * 4)?; }
        ctx.sync()?;
    } else {
        let raw = |p: *const u8, len: usize| unsafe { std::slice::from_raw_parts(p, len) };
        bqx.as_mut_slice().copy_from_slice(raw(qx.as_ptr() as *const u8, qx.len()));
        bw.as_mut_slice().copy_from_slice(raw(w.as_ptr() as *const u8, w.len()));
        bxs.as_mut_slice().copy_from_slice(raw(xs.as_ptr() as *const u8, xs.len() * 4));
        bws.as_mut_slice().copy_from_slice(raw(ws.as_ptr() as *const u8, ws.len() * 4)); }
    drop((qx, w, xs, ws));
    let run = || unsafe { ctx.int8_linear(bqx.as_ptr(), bw.as_ptr(), bxs.as_ptr(), bws.as_ptr(), bout.as_ptr(), m, n, k) };
    for _ in 0..warm { run()?; }
    ctx.sync()?;
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        run()?;
        ctx.sync()?;
        times.push(t0.elapsed().as_secs_f64() * 1e3); }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let gemm_ms = times[times.len() / 2];
    let tops = 2.0 * m as f64 * k as f64 * n as f64 / (gemm_ms * 1e-3) / 1e12;
    println!("{{\"kind\":\"igpu_bench\",\"m\":{m},\"k\":{k},\"n\":{n},\"gemm_ms\":{gemm_ms:.3},\"tops\":{tops:.3}}}");
    Ok(())
}
fn cmd_dit_denoise(args: &Args) -> Result<(), String> {
    use tandem_model::dit::{DitRunner, PDD_IMAGE_SIGMAS};
    use tandem_model::dit_weights::{NUM_BLOCKS, PATCH_DIM, TEXT_DIM};
    let (ckpt, pdd, inputs, out_dir) = (args.req("ckpt"), args.req("pdd"), args.req("inputs"), args.req("out"));
    let (text_len, latent_h, latent_w) = (args.req_usize("text-len"), args.req_usize("latent-h"), args.req_usize("latent-w"));
    let block_limit = args.usize_or("block-limit", NUM_BLOCKS);
    let sigmas: Vec<f32> = match args.get("sigmas") {
        Some(s) => s.split(',').map(|x| x.trim().parse::<f32>().map_err(|e| format!("bad --sigmas entry '{x}': {e}"))).collect::<Result<_, _>>()?,
        None => PDD_IMAGE_SIGMAS.to_vec(),
    };
    let text = read_u16_file(&format!("{inputs}/text.bin"))?;
    if text.len() != text_len * TEXT_DIM { return Err(format!("text.bin len {} != text_len {text_len} * {TEXT_DIM}", text.len())); }
    let latent = read_f32_file(&format!("{inputs}/latent.bin"))?;
    let img_rows = (latent_h / 2) * (latent_w / 2);
    if latent.len() != img_rows * PATCH_DIM { return Err(format!("latent.bin len {} != img_rows {img_rows} * {PATCH_DIM}", latent.len())); }
    let seq_len = (text_len + img_rows + 63) / 64 * 64;
    let ctx = IgpuContext::create()?;
    let t0 = Instant::now();
    let mut runner = DitRunner::load(&ctx, ckpt, pdd, seq_len, block_limit)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let (final_latent, refined, layout) = runner.image_denoise(&text, text_len, &latent, latent_h, latent_w, &sigmas, args.flag("dump-steps"))?;
    let run_ms = t1.elapsed().as_secs_f64() * 1e3;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {out_dir}: {e}"))?;
    write_file(format!("{out_dir}/final_latent.bin"), &f32_bytes(&final_latent))?;
    write_file(format!("{out_dir}/text_refined.bin"), &u16_bytes(&refined))?;
    let (n, sum, sum2) = (final_latent.len() as f64, final_latent.iter().map(|&v| v as f64).sum::<f64>(), final_latent.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>());
    println!(
        "{{\"kind\":\"dit_denoise\",\"text_len\":{text_len},\"latent_h\":{latent_h},\"latent_w\":{latent_w},\"img_rows\":{img_rows},\"seq_len\":{},\"blocks\":{},\"steps\":{},\"load_ms\":{load_ms:.1},\"run_ms\":{run_ms:.1},\"mean\":{:.6},\"rms\":{:.6}}}",
        layout.seq_len, block_limit.min(NUM_BLOCKS), sigmas.len() - 1, sum / n, (sum2 / n).sqrt()
    );
    Ok(())
}
fn cmd_te_encode(args: &Args) -> Result<(), String> {
    use tandem_model::qwen3vl::{TeRunner, TE_LAYERS};
    let (ckpt, ids_path, out_dir) = (args.req("ckpt"), args.req("ids"), args.req("out"));
    let layer_limit = args.usize_or("layer-limit", TE_LAYERS);
    let raw = fs::read(ids_path).map_err(|e| format!("read {ids_path}: {e}"))?;
    if raw.len() % 4 != 0 { return Err("ids file length must be a multiple of 4".into()); }
    let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let ctx = IgpuContext::create()?;
    let t0 = Instant::now();
    let mut runner = TeRunner::load(&ctx, ckpt, ids.len(), layer_limit)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let hidden = runner.forward(&ids)?;
    let run_ms = t1.elapsed().as_secs_f64() * 1e3;
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {out_dir}: {e}"))?;
    write_file(format!("{out_dir}/hidden.bin"), &u16_bytes(&hidden))?;
    let n = hidden.len() as f64;
    let (sum, sum2) = hidden.iter().fold((0f64, 0f64), |(s, s2), &v| { let f = bf16_to_f32(v) as f64; (s + f, s2 + f * f) });
    println!(
        "{{\"kind\":\"te_encode\",\"tokens\":{},\"layers\":{},\"load_ms\":{load_ms:.1},\"run_ms\":{run_ms:.1},\"mean\":{:.6},\"rms\":{:.6},\"first\":[{:.6},{:.6},{:.6},{:.6}]}}",
        ids.len(), layer_limit.min(TE_LAYERS), sum / n, (sum2 / n).sqrt(),
        bf16_to_f32(hidden[0]), bf16_to_f32(hidden[1]), bf16_to_f32(hidden[2]), bf16_to_f32(hidden[3])
    );
    Ok(())
}
fn cmd_vae_decode(args: &Args) -> Result<(), String> {
    use tandem_model::vae::{decode_latent, VaeWeights, VAE_CHANNELS};
    use tandem_model::vae_gpu::VaeGpuRunner;
    let (vae_path, inputs, out_dir) = (args.req("vae"), args.req("inputs"), args.req("out"));
    let (lh, lw) = (args.req_usize("latent-h"), args.req_usize("latent-w"));
    let latent = read_f32_file(&format!("{inputs}/latent.bin"))?;
    if latent.len() != VAE_CHANNELS * lh * lw { return Err(format!("latent.bin len {} != {VAE_CHANNELS} * {lh} * {lw}", latent.len())); }
    let t0 = Instant::now();
    let (pixels, load_ms, run_ms);
    if args.flag("cpu") {
        let weights = VaeWeights::load(vae_path)?;
        load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        pixels = decode_latent(&latent, lh, lw, &weights)?;
        run_ms = t1.elapsed().as_secs_f64() * 1e3;
    } else {
        let ctx = IgpuContext::create()?;
        let mut runner = VaeGpuRunner::load(&ctx, vae_path)?;
        load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        pixels = runner.decode_latent(&latent, lh, lw)?;
        run_ms = t1.elapsed().as_secs_f64() * 1e3; }
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {out_dir}: {e}"))?;
    write_file(format!("{out_dir}/pixels.bin"), &f32_bytes(&pixels))?;
    let (n, sum, sum2) = (pixels.len() as f64, pixels.iter().map(|&v| v as f64).sum::<f64>(), pixels.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>());
    println!(
        "{{\"kind\":\"vae_decode\",\"latent_h\":{lh},\"latent_w\":{lw},\"pixels\":{},\"load_ms\":{load_ms:.1},\"run_ms\":{run_ms:.1},\"mean\":{:.6},\"rms\":{:.6},\"first\":[{:.6},{:.6},{:.6},{:.6}]}}",
        pixels.len(), sum / n, (sum2 / n).sqrt(), pixels[0], pixels[1], pixels[2], pixels[3]
    );
    Ok(())
}
fn cmd_tokenize(args: &Args) -> Result<(), String> {
    use tandem_core::tokenizer::Qwen2Tokenizer;
    let tok = Qwen2Tokenizer::from_files(args.req("vocab"), args.req("merges"))?;
    let ids = tok.encode(args.req("text"))?;
    if let Some(path) = args.get("ids-out") {
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_file(path, &bytes)?; }
    let joined: Vec<String> = ids.iter().map(|v| v.to_string()).collect();
    println!("{{\"kind\":\"tokenize\",\"n\":{},\"ids\":[{}]}}", ids.len(), joined.join(","));
    Ok(())
}
fn cmd_generate(args: &Args) -> Result<(), String> {
    use tandem_core::png::write_rgb_png;
    use tandem_core::tokenizer::Qwen2Tokenizer;
    use tandem_model::dit::{DitRunner, PDD_IMAGE_SIGMAS};
    use tandem_model::dit_weights::{NUM_BLOCKS, PATCH_DIM, TEXT_DIM};
    use tandem_model::qwen3vl::TeRunner;
    use tandem_model::vae::{unpatchify_latent, LATENTS_MEAN, LATENTS_STD};
    use tandem_model::vae_gpu::VaeGpuRunner;
    let (model_dir, dit_ckpt, te_ckpt, vae_ckpt, prompt, out_png) = (
        args.req("model-dir"), args.req("dit"), args.req("te"), args.req("vae"), args.req("prompt"), args.req("out"),
    );
    let (width, height) = (args.req_usize("width"), args.req_usize("height"));
    let seed: u64 = args.get("seed").unwrap_or("42").parse().map_err(|e| format!("bad --seed: {e}"))?;
    if width < 64 || height < 64 || width % 32 != 0 || height % 32 != 0 {
        return Err("width/height must be multiples of 32 and >= 64".into()); }
    let t_start = Instant::now();
    let tok = Qwen2Tokenizer::from_files(format!("{model_dir}/tokenizer/vocab.json"), format!("{model_dir}/tokenizer/merges.txt"))?;
    let ids = tok.encode(prompt)?;
    let text_len = ids.len();
    if text_len == 0 { return Err("empty prompt".into()); }
    let mut ids_pad = ids;
    while ids_pad.len() % 8 != 0 { ids_pad.push(0); }
    eprintln!("[tandem] prompt tokens: {text_len} (padded {})", ids_pad.len());
    let ctx = IgpuContext::create()?;
    let (latent_h, latent_w) = (height / 16, width / 16);
    let img_rows = (latent_h / 2) * (latent_w / 2);
    let latent_init: Vec<f32> = if let Some(path) = args.get("latent") {
        let v = read_f32_file(path)?;
        if v.len() != img_rows * PATCH_DIM { return Err(format!("latent len {} != img_rows {img_rows} * {PATCH_DIM}", v.len())); }
        v
    } else {
        let mut rng = Rng64::new(seed);
        (0..img_rows * PATCH_DIM).map(|_| rng.next_normal()).collect()
    };
    let seq_len = (text_len + img_rows + 63) / 64 * 64;
    let pdd_path = args.get("pdd").map(str::to_string).unwrap_or_else(|| format!("{model_dir}/pdd_fused_heads.safetensors"));
    struct SendBox<T>(T);
    unsafe impl<T> Send for SendBox<T> {}
    struct SendCtx<'a>(&'a IgpuContext);
    impl<'a> SendCtx<'a> {
        fn get(&self) -> &'a IgpuContext { self.0 }
    }
    unsafe impl Send for SendCtx<'_> {}
    unsafe impl Sync for SendCtx<'_> {}
    // TE weights register first (both register calls serialize in the driver);
    // then DiT registration + NPU alloc/pack overlap the TE forward pass.
    let t_te = Instant::now();
    let mut te = TeRunner::load(&ctx, te_ckpt, ids_pad.len(), 50)?;
    let (text_rows, dit) = std::thread::scope(|scope| -> Result<(Vec<u16>, DitRunner), String> {
        let (ctx_s, pdd_ref, seq) = (SendCtx(&ctx), pdd_path.as_str(), seq_len);
        let dit_handle = scope.spawn(move || -> Result<SendBox<DitRunner>, String> {
            let t_dit = Instant::now();
            let d = DitRunner::load(ctx_s.get(), dit_ckpt, pdd_ref, seq, NUM_BLOCKS)?;
            eprintln!("[tandem] DiT loaded in {:.2}s", t_dit.elapsed().as_secs_f64());
            Ok(SendBox(d)) });
        let hidden = te.forward(&ids_pad)?;
        eprintln!("[tandem] TE encode done in {:.2}s", t_te.elapsed().as_secs_f64());
        let text_rows = hidden[..text_len * TEXT_DIM].to_vec();
        let dit = dit_handle.join().map_err(|_| "DiT load thread panicked".to_string())??.0;
        Ok((text_rows, dit))
    })?;
    // TE/Dit pinned buffers are released by process exit; explicit unregister
    // of ~48 GB costs ~0.4 s inside the measured path.
    std::mem::forget(te);
    let t_denoise = Instant::now();
    let ctx_vae = IgpuContext::create()?;
    let mut dit_opt = Some(dit);
    // VAE weight conversion + upload overlap the denoise loop.
    let (latent_rows, pixels) = std::thread::scope(|scope| -> Result<(Vec<f32>, Vec<f32>), String> {
        let ctx_vs = SendCtx(&ctx_vae);
        let vae_handle = scope.spawn(move || VaeGpuRunner::load(ctx_vs.get(), vae_ckpt).map(SendBox));
        let mut dit = dit_opt.take().unwrap();
        let (latent_rows, _refined, _layout) = dit.image_denoise(&text_rows, text_len, &latent_init, latent_h, latent_w, &PDD_IMAGE_SIGMAS, false)?;
        eprintln!("[tandem] denoise done in {:.2}s", t_denoise.elapsed().as_secs_f64());
        std::mem::forget(dit);
        if let Some(dir) = args.get("dump-dir") {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
            write_file(format!("{dir}/latent_rows.bin"), &f32_bytes(&latent_rows))?; }
        let latent = unpatchify_latent(&latent_rows, latent_h, latent_w);
        let mut raw = vec![0f32; latent.len()];
        let plane = latent_h * latent_w;
        for c in 0..24 {
            for i in 0..plane { raw[c * plane + i] = latent[c * plane + i] * LATENTS_STD[c] + LATENTS_MEAN[c]; } }
        let mut vae = vae_handle.join().map_err(|_| "VAE load thread panicked".to_string())??.0;
        let t_vae = Instant::now();
        let pixels = vae.decode_latent(&raw, latent_h, latent_w)?;
        eprintln!("[tandem] VAE decode done in {:.2}s", t_vae.elapsed().as_secs_f64());
        Ok((latent_rows, pixels))
    })?;
    drop(latent_rows);
    let t_post = Instant::now();
    let plane = width * height;
    let mut rgb = vec![0u8; plane * 3];
    for c in 0..3 {
        for i in 0..plane { rgb[i * 3 + c] = (pixels[c * plane + i] * 255.0).clamp(0.0, 255.0) as u8; } }
    eprintln!("[tandem] rgb convert in {:.2}s", t_post.elapsed().as_secs_f64());
    let t_png = Instant::now();
    write_rgb_png(out_png, width, height, &rgb)?;
    eprintln!("[tandem] png encode in {:.2}s", t_png.elapsed().as_secs_f64());
    eprintln!("[tandem] wrote {out_png} in {:.2}s total", t_start.elapsed().as_secs_f64());
    println!(
        "{{\"kind\":\"generate\",\"width\":{width},\"height\":{height},\"text_len\":{text_len},\"img_rows\":{img_rows},\"seq_len\":{seq_len},\"seed\":{seed},\"total_ms\":{:.1}}}",
        t_start.elapsed().as_secs_f64() * 1e3
    );
    Ok(())
}
fn cmd_bf16_bench(args: &Args) -> Result<(), String> {
    let (m, n, k) = (args.req_usize("m"), args.req_usize("n"), args.req_usize("k"));
    let (warm, iters) = (args.usize_or("warm", 2), args.usize_or("iters", 10));
    let ctx = IgpuContext::create()?;
    let mut rng = Rng::new(0x1234_ABCD);
    let a: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(rng.next_unit() * 2.0 - 1.0)).collect();
    let w: Vec<u16> = (0..n * k).map(|_| f32_to_bf16(rng.next_unit() * 2.0 - 1.0)).collect();
    let bias = vec![f32_to_bf16(0.1); n];
    let dev = args.flag("dev");
    let (mut ba, mut bw, mut bb) = (alloc_buf(&ctx, a.len() * 2, dev)?, alloc_buf(&ctx, w.len() * 2, dev)?, alloc_buf(&ctx, bias.len() * 2, dev)?);
    let bout = alloc_buf(&ctx, m * n * 2, dev)?;
    if dev {
        unsafe {
            ctx.copy_h2d(ba.as_ptr(), a.as_ptr() as *const std::ffi::c_void, a.len() * 2)?;
            ctx.copy_h2d(bw.as_ptr(), w.as_ptr() as *const std::ffi::c_void, w.len() * 2)?;
            ctx.copy_h2d(bb.as_ptr(), bias.as_ptr() as *const std::ffi::c_void, bias.len() * 2)?; }
        ctx.sync()?;
    } else {
        ba.as_u16_mut().copy_from_slice(&a);
        bw.as_u16_mut().copy_from_slice(&w);
        bb.as_u16_mut().copy_from_slice(&bias); }
    let run = || unsafe { ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), bout.as_ptr(), m, n, k) };
    for _ in 0..warm { run()?; }
    ctx.sync()?;
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        run()?;
        ctx.sync()?;
        times.push(t0.elapsed().as_secs_f64() * 1e3); }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ms = times[times.len() / 2];
    let tflops = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e-3) / 1e12;
    println!("{{\"kind\":\"bf16_bench\",\"m\":{m},\"n\":{n},\"k\":{k},\"ms\":{ms:.3},\"tflops\":{tflops:.3}}}");
    Ok(())
}
fn cmd_attn_bench(args: &Args) -> Result<(), String> {
    let rows = args.req_usize("rows");
    let (heads, used, iters) = (args.usize_or("heads", 56), args.usize_or("used", rows), args.usize_or("iters", 5));
    let inner = heads * 128;
    let ctx = IgpuContext::create()?;
    let dev = args.flag("dev");
    let mut qkv_host = vec![0u16; (rows + 256) * 3 * inner];
    let mut x: u32 = 0x1234_5678;
    for v in qkv_host.iter_mut().take(rows * 3 * inner) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        *v = f32_to_bf16(((x >> 8) as f32 / 16777216.0 - 0.5) * 0.4); }
    let mut bqkv = alloc_buf(&ctx, qkv_host.len() * 2, dev)?;
    let bout = alloc_buf(&ctx, rows * inner * 2, dev)?;
    let tiles = tandem_model::block::build_tiles(&[0, used, rows]);
    let mut bt = alloc_buf(&ctx, tiles.len() * 4, dev)?;
    if dev {
        unsafe {
            ctx.copy_h2d(bqkv.as_ptr(), qkv_host.as_ptr() as *const std::ffi::c_void, qkv_host.len() * 2)?;
            ctx.copy_h2d(bt.as_ptr(), tiles.as_ptr() as *const std::ffi::c_void, tiles.len() * 4)?; }
        ctx.sync()?;
    } else {
        bqkv.as_u16_mut()[..qkv_host.len()].copy_from_slice(&qkv_host);
        bt.as_i32_mut().copy_from_slice(&tiles); }
    let num_tiles = tiles.len() / 3;
    let vtt = rows.div_ceil(32);
    let bvt = ctx.alloc(heads * vtt * 128 * 32 * 2)?;
    let mut times = Vec::with_capacity(iters);
    for it in 0..iters + 2 {
        let t0 = Instant::now();
        unsafe {
            ctx.v_transpose(bqkv.as_ptr(), bvt.as_ptr(), rows, heads, 3 * inner, 2 * inner)?;
            ctx.attention_packed(bqkv.as_ptr(), bvt.as_ptr(), bout.as_ptr(), bt.as_ptr(), num_tiles, heads, 3 * inner, inner, inner, 2 * inner, vtt)?; }
        ctx.sync()?;
        if it >= 2 { times.push(t0.elapsed().as_secs_f64() * 1e3); } }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ms = times[times.len() / 2];
    let flops = 4.0 * ((used * used + (rows - used) * (rows - used)) as f64) * heads as f64 * 128.0;
    println!("{{\"kind\":\"attn_bench\",\"rows\":{rows},\"heads\":{heads},\"used\":{used},\"tiles\":{num_tiles},\"ms\":{ms:.3},\"tflops\":{:.3}}}", flops / (ms * 1e-3) / 1e12);
    Ok(())
}
fn cmd_info() -> Result<(), String> {
    let d = tandem_model::H3_IMAGE_DIT;
    println!(
        "{{\"engine\":\"tandem\",\"dit_layers\":{},\"hidden\":{},\"heads\":{},\"head_dim\":{},\"ffn\":{},\"text_dim\":{},\"latents_dim\":{},\"seq_2k\":{},\"seq_4k\":{}}}",
        d.num_layers, d.hidden_size, d.num_attention_heads, d.attention_head_dim, d.ffn_hidden_size, d.text_dim, d.latents_dim,
        tandem_model::dit_image_rows(2048) + 64, tandem_model::dit_image_rows(4096) + 64
    );
    Ok(())
}
/// Verifies the dual-engine (iGPU + NPU) data path on the real qkv slice shape
/// M=512, K=5376, N=QKV_NPU_N: NPU vs iGPU equivalence, GPU readback of NPU
/// writes, qx rewrite visibility, int8_linear_ld and the split-view kernels.
fn cmd_dual_check() -> Result<(), String> {
    let ctx = IgpuContext::create()?;
    let build = env::var("H3_BUILD").map_err(|_| "H3_BUILD not set".to_string())?;
    let stem = format!("{build}/{}", tandem_model::dual::NPU_PREFIX);
    let npu = NpuContext::create(format!("{stem}.xclbin"), "MLIR_AIE")?;
    let mut rng = Rng::new(0x5EED_1234);
    for (name, rows, k, n) in [
        ("qkv", 512usize, 5376usize, tandem_model::dual::QKV_NPU_N),
        ("fc1", 512usize, 5376usize, 9472usize),
        ("fc2", 512usize, 15360usize, 1536usize),
        ("out", 512usize, 7680usize, 1408usize),
    ] {
        let insts = load_npu(&npu, &format!("{stem}_M{rows}_K{k}_N{n}.bin"))?;
        let x: Vec<u16> = (0..rows * k).map(|_| f32_to_bf16((rng.next_unit() - 0.5) * 4.0)).collect();
        let w_nk: Vec<i8> = (0..n * k).map(|_| rng.next_i8()).collect();
        let ws: Vec<f32> = (0..n).map(|_| 0.002 + rng.next_unit() * 0.018).collect();
        let bx = up16(&ctx, &x)?;
        let (qx, xs) = (ctx.alloc(rows * k)?, ctx.alloc(rows * 4)?);
        unsafe { ctx.rotate_quantize(bx.as_ptr(), qx.as_ptr(), xs.as_ptr(), rows, k)? };
        ctx.sync()?;
        let (bw_g, bws_g) = (up8(&ctx, &w_nk)?, up32(&ctx, &ws)?);
        let mut bw = npu.alloc_raw(n * k)?;
        bw.as_mut_slice().copy_from_slice(unsafe { std::slice::from_raw_parts(w_nk.as_ptr() as *const u8, w_nk.len()) });
        let packed = pack_b_i8_ws(&w_nk, &ws, n, k, tandem_model::dual::NPU_K_TILE, 64, 8, 8, 128);
        let mut bb = npu.alloc_raw(packed.len())?;
        bb.as_mut_slice().copy_from_slice(&packed);
        npu.sync_bo(&bb, false)?;
        let bc = npu.alloc(rows * n * 4)?;
        let a_qx = npu.wrap(qx.as_ptr(), rows * k)?;
        let c_from_npu = |bc: &tandem_npu::NpuBuffer| -> Vec<i32> {
            bc.clflush();
            bc.as_slice().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let out_g = ctx.alloc(rows * n * 2)?;
        let igpu_ref = |x: &[u16]| -> Result<(Vec<u16>, Vec<f32>), String> {
            let bx = up16(&ctx, x)?;
            unsafe {
                ctx.rotate_quantize(bx.as_ptr(), qx.as_ptr(), xs.as_ptr(), rows, k)?;
                ctx.int8_linear(qx.as_ptr(), bw_g.as_ptr(), xs.as_ptr(), bws_g.as_ptr(), out_g.as_ptr(), rows, n, k)?; }
            ctx.sync()?;
            Ok((out_g.as_u16().to_vec(), xs.as_f32().to_vec()))
        };
        let npu_deq = |c: &[i32], xs_v: &[f32]| -> Vec<u16> {
            (0..rows * n).map(|i| f32_to_bf16(c[i] as f32 * xs_v[i / n] * ws[i % n])).collect()
        };
        let (c_gpu, xs_v) = igpu_ref(&x)?;
        unsafe { npu.gemm(&insts, &a_qx, &bb, &bc, false, None)? };
        let c_npu_raw = c_from_npu(&bc);
        let c_npu = npu_deq(&c_npu_raw, &xs_v);
        let mismatch = (0..rows * n).filter(|&i| c_npu[i] != c_gpu[i]).count();
        eprintln!("{{\"test\":\"dual_npu_i32_vs_igpu_{name}\",\"mismatch\":{mismatch},\"total\":{}}}", rows * n);
        note_fail(mismatch);
        if name == "qkv" {
            let mut x2 = x.clone();
            for v in x2.iter_mut().take(64) { *v = f32_to_bf16(bf16_to_f32(*v) + 1.0); }
            let (c_gpu2, xs_v2) = igpu_ref(&x2)?;
            unsafe { npu.gemm(&insts, &a_qx, &bb, &bc, false, None)? };
            let c_npu2 = npu_deq(&c_from_npu(&bc), &xs_v2);
            let mismatch2 = (0..rows * n).filter(|&i| c_npu2[i] != c_gpu2[i]).count();
            eprintln!("{{\"test\":\"dual_qx_rewrite\",\"mismatch\":{mismatch2},\"total\":{}}}", rows * n);
            note_fail(mismatch2);
        }
    }
    {
        let (r2, k2, n2, ld2) = (64usize, 5376usize, 12800usize, 21504usize);
        let (qx2, w2): (Vec<i8>, Vec<i8>) = ((0..r2 * k2).map(|_| rng.next_i8()).collect(), (0..n2 * k2).map(|_| rng.next_i8()).collect());
        let ws2: Vec<f32> = (0..n2).map(|_| 0.001 + rng.next_unit() * 0.01).collect();
        let xs2: Vec<f32> = (0..r2).map(|_| 0.005 + rng.next_unit() * 0.02).collect();
        let (bqx2, bw2, bws2, bxs2) = (up8(&ctx, &qx2)?, up8(&ctx, &w2)?, up32(&ctx, &ws2)?, up32(&ctx, &xs2)?);
        let (out_ref, out_wide) = (ctx.alloc(r2 * n2 * 2)?, ctx.alloc(r2 * ld2 * 2)?);
        unsafe {
            ctx.int8_linear(bqx2.as_ptr(), bw2.as_ptr(), bxs2.as_ptr(), bws2.as_ptr(), out_ref.as_ptr(), r2, n2, k2)?;
            let dst = (out_wide.as_ptr() as *mut u8).add((ld2 - n2) * 2) as *mut std::ffi::c_void;
            ctx.int8_linear_ld(bqx2.as_ptr(), bw2.as_ptr(), bxs2.as_ptr(), bws2.as_ptr(), dst, r2, n2, k2, ld2)?; }
        ctx.sync()?;
        let (a, b) = (out_ref.as_u16(), out_wide.as_u16());
        let mism = (0..r2 * n2).filter(|&i| a[i] != b[(i / n2) * ld2 + ld2 - n2 + i % n2]).count();
        eprintln!("{{\"test\":\"int8_linear_ld\",\"mismatch\":{mism}}}");
        note_fail(mism); }
    let (rows, heads, inner, split) = (128usize, 56usize, 7168usize, tandem_model::dual::QKV_NPU_N);
    let (qn, kn) = (rand_bf16(&mut rng, 128, 1.0), rand_bf16(&mut rng, 128, 1.0));
    let cs: Vec<u16> = (0..rows * 96).map(|_| f32_to_bf16(rng.next_unit() * 2.0 - 1.0)).collect();
    let xs_v: Vec<f32> = (0..rows).map(|_| 0.01 + rng.next_unit() * 0.05).collect();
    let ws_q: Vec<f32> = (0..3 * inner).map(|_| 0.001 + rng.next_unit() * 0.01).collect();
    let acc_q: Vec<i32> = (0..rows * split).map(|_| (rng.next_unit() * 2.0 - 1.0) as i32 * 100_000).collect();
    let mut qkv = vec![0u16; rows * 3 * inner];
    for r in 0..rows {
        for c in 0..3 * inner {
            qkv[r * 3 * inner + c] = if c < split {
                f32_to_bf16(acc_q[r * split + c] as f32 * xs_v[r] * ws_q[c])
            } else {
                f32_to_bf16(rng.next_unit() * 2.0 - 1.0) }; } }
    let (b_qn, b_kn, b_cs, b_xs, b_wsq) = (up16(&ctx, &qn)?, up16(&ctx, &kn)?, up16(&ctx, &cs)?, up32(&ctx, &xs_v)?, up32(&ctx, &ws_q)?);
    let b_full = up16(&ctx, &qkv)?;
    unsafe { ctx.qk_norm_rope(b_full.as_ptr(), b_qn.as_ptr(), b_kn.as_ptr(), b_cs.as_ptr(), rows, heads, inner, 1e-6, true)? };
    ctx.sync()?;
    let qkv_full = b_full.as_u16().to_vec();
    let mut a1 = qkv.clone();
    for r in 0..rows { for c in 0..split { a1[r * 3 * inner + c] = 0; } }
    let (ba, bb1) = (up16(&ctx, &a1)?, up32i(&ctx, &acc_q)?);
    unsafe { ctx.qk_norm_rope_split(ba.as_ptr(), bb1.as_ptr(), b_xs.as_ptr(), b_wsq.as_ptr(), b_qn.as_ptr(), b_kn.as_ptr(), b_cs.as_ptr(), rows, heads, inner, 1e-6, true, 3 * inner, split, split)? };
    ctx.sync()?;
    let ao = ba.as_u16();
    let mismatch = (0..rows * 3 * inner).filter(|&i| ao[i] != qkv_full[i]).count();
    eprintln!("{{\"test\":\"qk_norm_rope_split\",\"mismatch\":{mismatch},\"total\":{}}}", rows * 3 * inner);
    note_fail(mismatch);
    {
        let (vr, vh, vi) = (100usize, 4usize, 4 * 128usize);
        let vqkv = rand_bf16(&mut rng, vr * 3 * vi, 1.0);
        let bv = up16(&ctx, &vqkv)?;
        let vtt = vr.div_ceil(32);
        let bvt = ctx.alloc(vh * vtt * 128 * 32 * 2)?;
        unsafe { ctx.v_transpose(bv.as_ptr(), bvt.as_ptr(), vr, vh, 3 * vi, 2 * vi)? };
        ctx.sync()?;
        let vt = bvt.as_u16();
        let (mut mism, mut total) = (0usize, 0usize);
        for h in 0..vh {
            for kt in 0..vtt {
                for d in 0..128 {
                    for k in 0..32 {
                        let key = kt * 32 + k;
                        let want = if key < vr { vqkv[key * 3 * vi + 2 * vi + h * 128 + d] } else { 0 };
                        total += 1;
                        if vt[(h * vtt + kt) * 128 * 32 + d * 32 + k] != want { mism += 1; } } } } }
        eprintln!("{{\"test\":\"v_transpose\",\"mismatch\":{mism},\"total\":{total}}}");
        note_fail(mism);
    }
    let (rows2, fc1_split, ff) = (64usize, tandem_model::dual::FC1_SPLIT_G_DEFAULT, 14336usize);
    let xs2: Vec<f32> = (0..rows2).map(|_| 0.01 + rng.next_unit() * 0.05).collect();
    let wsg: Vec<f32> = (0..ff).map(|_| 0.001 + rng.next_unit() * 0.01).collect();
    let acc_g: Vec<i32> = (0..rows2 * fc1_split).map(|_| ((rng.next_unit() * 2.0 - 1.0) * 100_000.0) as i32).collect();
    let mut big = rand_bf16(&mut rng, rows2 * 2 * ff, 2.0);
    for r in 0..rows2 {
        for c in 0..fc1_split {
            big[r * 2 * ff + c] = f32_to_bf16(acc_g[r * fc1_split + c] as f32 * xs2[r] * wsg[c]); } }
    let (b_big, b_xs2, out_ref) = (up16(&ctx, &big)?, up32(&ctx, &xs2)?, ctx.alloc(rows2 * ff * 2)?);
    unsafe { ctx.silu_mul(b_big.as_ptr(), out_ref.as_ptr(), rows2, ff)? };
    ctx.sync()?;
    let want = out_ref.as_u16().to_vec();
    let mut a3 = big.clone();
    for r in 0..rows2 { for c in 0..fc1_split { a3[r * 2 * ff + c] = 0; } }
    let (ba3, bb3, b_wsg, out_sp) = (up16(&ctx, &a3)?, up32i(&ctx, &acc_g)?, up32(&ctx, &wsg)?, ctx.alloc(rows2 * ff * 2)?);
    unsafe { ctx.silu_mul_split(ba3.as_ptr(), bb3.as_ptr(), b_xs2.as_ptr(), b_wsg.as_ptr(), out_sp.as_ptr(), rows2, ff, 2 * ff, fc1_split, fc1_split)? };
    ctx.sync()?;
    let os = out_sp.as_u16();
    let mism_silu = (0..rows2 * ff).filter(|&i| os[i] != want[i]).count();
    eprintln!("{{\"test\":\"silu_mul_split\",\"mismatch\":{mism_silu},\"total\":{}}}", rows2 * ff);
    note_fail(mism_silu);
    let (grows, gcols, gsplit) = (128usize, 5376usize, tandem_model::dual::OUT_NPU_N);
    let (gx, gg) = (rand_bf16(&mut rng, grows * gcols, 1.0), rand_f32(&mut rng, grows * gcols, 2.0));
    let gidx: Vec<i32> = (0..grows).map(|_| (rng.next_unit() * 46.0) as i32).collect();
    let gxs: Vec<f32> = (0..grows).map(|_| 0.01 + rng.next_unit() * 0.05).collect();
    let gws: Vec<f32> = (0..gcols).map(|_| 0.001 + rng.next_unit() * 0.01).collect();
    let acc_r: Vec<i32> = (0..grows * gsplit).map(|_| ((rng.next_unit() * 2.0 - 1.0) * 100_000.0) as i32).collect();
    let mut go = rand_bf16(&mut rng, grows * gcols, 1.0);
    for r in 0..grows {
        for c in 0..gsplit {
            go[r * gcols + c] = f32_to_bf16(acc_r[r * gsplit + c] as f32 * gxs[r] * gws[c]); } }
    let (bgx, bgo, bgg, bgidx, bgxs, bgws) = (up16(&ctx, &gx)?, up16(&ctx, &go)?, up32(&ctx, &gg)?, up32i(&ctx, &gidx)?, up32(&ctx, &gxs)?, up32(&ctx, &gws)?);
    let gout_ref = ctx.alloc(grows * gcols * 2)?;
    unsafe { ctx.gate_residual(bgx.as_ptr(), bgg.as_ptr(), bgo.as_ptr(), bgidx.as_ptr(), gout_ref.as_ptr(), grows, gcols)? };
    ctx.sync()?;
    let mut ga = go.clone();
    for r in 0..grows { for c in 0..gsplit { ga[r * gcols + c] = 0; } }
    let (bga, bgb, gout_sp) = (up16(&ctx, &ga)?, up32i(&ctx, &acc_r)?, ctx.alloc(grows * gcols * 2)?);
    unsafe { ctx.gate_residual_split(bgx.as_ptr(), bgg.as_ptr(), bga.as_ptr(), bgxs.as_ptr(), bgb.as_ptr(), bgws.as_ptr(), bgidx.as_ptr(), gout_sp.as_ptr(), grows, gcols, gsplit)? };
    ctx.sync()?;
    let gm = (0..grows * gcols).filter(|&i| gout_ref.as_u16()[i] != gout_sp.as_u16()[i]).count();
    eprintln!("{{\"test\":\"gate_residual_split\",\"mismatch\":{gm}}}");
    note_fail(gm);
    finish_selftest("dual-check")
}
fn cmd_gpu_selftest() -> Result<(), String> {
    use tandem_model::ops::*;
    use tandem_model::vae::{layernorm_bf16, rmsnorm_no_affine, token_coords_2d, vae_apply_rope, vae_attention};
    let ctx = IgpuContext::create()?;
    let mut rng = Rng::new(0xC0FF_EE01);
    {
        let (rows, cols) = (8usize, 1024usize);
        let (x, w, shift, scale) = (rand_bf16(&mut rng, rows * cols, 2.0), rand_bf16(&mut rng, cols, 1.0), rand_f32(&mut rng, 3 * cols, 0.5), rand_f32(&mut rng, 3 * cols, 0.5));
        let idx: Vec<i32> = (0..rows).map(|i| (i % 3) as i32).collect();
        let (bx, bw, bsh, bsc, bidx, bout) = (up16(&ctx, &x)?, up16(&ctx, &w)?, up32(&ctx, &shift)?, up32(&ctx, &scale)?, up32i(&ctx, &idx)?, ctx.alloc(x.len() * 2)?);
        unsafe { ctx.modulate_rmsnorm(bx.as_ptr(), bw.as_ptr(), bsh.as_ptr(), bsc.as_ptr(), bidx.as_ptr(), bout.as_ptr(), rows, cols, 1e-5)? };
        ctx.sync()?;
        let idxu: Vec<usize> = idx.iter().map(|&v| v as usize).collect();
        report("modulate_rmsnorm", &bout.as_u16()[..rows * cols], &modulate_rmsnorm(&x, &w, &shift, &scale, &idxu, rows, cols, 1e-5)); }
    {
        let (rows, cols) = (4usize, 5376usize);
        let (x, w, shift, scale) = (rand_bf16(&mut rng, rows * cols, 2.0), rand_bf16(&mut rng, cols, 1.0), rand_f32(&mut rng, 2 * cols, 0.5), rand_f32(&mut rng, 2 * cols, 0.5));
        let idx: Vec<i32> = (0..rows).map(|i| (i % 2) as i32).collect();
        let (bx, bw, bsh, bsc, bidx) = (up16(&ctx, &x)?, up16(&ctx, &w)?, up32(&ctx, &shift)?, up32(&ctx, &scale)?, up32i(&ctx, &idx)?);
        let (bh, bqx_ref, bxs_ref, bqx_f, bxs_f) = (ctx.alloc(x.len() * 2)?, ctx.alloc(rows * cols)?, ctx.alloc(rows * 4)?, ctx.alloc(rows * cols)?, ctx.alloc(rows * 4)?);
        unsafe {
            ctx.modulate_rmsnorm(bx.as_ptr(), bw.as_ptr(), bsh.as_ptr(), bsc.as_ptr(), bidx.as_ptr(), bh.as_ptr(), rows, cols, 1e-5)?;
            ctx.rotate_quantize(bh.as_ptr(), bqx_ref.as_ptr(), bxs_ref.as_ptr(), rows, cols)?;
            ctx.modulate_rotq(bx.as_ptr(), bw.as_ptr(), bsh.as_ptr(), bsc.as_ptr(), bidx.as_ptr(), bqx_f.as_ptr(), bxs_f.as_ptr(), rows, cols, 1e-5)?; }
        ctx.sync()?;
        let qmism = bqx_ref.as_slice().iter().zip(bqx_f.as_slice()).filter(|(a, b)| a != b).count();
        let xmism = bxs_ref.as_f32().iter().zip(bxs_f.as_f32()).filter(|(a, b)| a != b).count();
        println!("{{\"test\":\"modulate_rotq\",\"q_mismatch\":{qmism},\"xs_mismatch\":{xmism}}}");
        note_fail(qmism + xmism); }
    {
        let (rows, cols, split) = (8usize, 5376usize, tandem_model::dual::FC2_NPU_N);
        let (xp, g) = (rand_bf16(&mut rng, rows * cols, 1.0), rand_f32(&mut rng, rows * cols, 2.0));
        let (w, shift, scale) = (rand_bf16(&mut rng, cols, 1.0), rand_f32(&mut rng, 2 * cols, 0.5), rand_f32(&mut rng, 2 * cols, 0.5));
        let idx: Vec<i32> = (0..rows).map(|i| (i % 2) as i32).collect();
        let xsin: Vec<f32> = (0..rows).map(|_| 0.01 + rng.next_unit() * 0.05).collect();
        let ws: Vec<f32> = (0..cols).map(|_| 0.001 + rng.next_unit() * 0.01).collect();
        let acc: Vec<i32> = (0..rows * split).map(|_| ((rng.next_unit() * 2.0 - 1.0) * 100_000.0) as i32).collect();
        let mut oth = rand_bf16(&mut rng, rows * cols, 1.0);
        for r in 0..rows {
            for c in 0..split { oth[r * cols + c] = f32_to_bf16(acc[r * split + c] as f32 * xsin[r] * ws[c]); } }
        let (bxp, bg, bw, bsh, bsc, bidx, bws) = (up16(&ctx, &xp)?, up32(&ctx, &g)?, up16(&ctx, &w)?, up32(&ctx, &shift)?, up32(&ctx, &scale)?, up32i(&ctx, &idx)?, up32(&ctx, &ws)?);
        let (bxref, bqxr, bxsr) = (ctx.alloc(rows * cols * 2)?, ctx.alloc(rows * cols)?, ctx.alloc(rows * 4)?);
        let (bxout, bqxf, mut bxsf) = (ctx.alloc(rows * cols * 2)?, ctx.alloc(rows * cols)?, ctx.alloc(rows * 4)?);
        let mut oa = oth.clone();
        for r in 0..rows { for c in 0..split { oa[r * cols + c] = 0; } }
        let (boa, bob, both) = (up16(&ctx, &oa)?, up32i(&ctx, &acc)?, up16(&ctx, &oth)?);
        bxsf.as_f32_mut()[..rows].copy_from_slice(&xsin);
        unsafe {
            ctx.gate_residual(bxp.as_ptr(), bg.as_ptr(), both.as_ptr(), bidx.as_ptr(), bxref.as_ptr(), rows, cols)?;
            ctx.modulate_rotq(bxref.as_ptr(), bw.as_ptr(), bsh.as_ptr(), bsc.as_ptr(), bidx.as_ptr(), bqxr.as_ptr(), bxsr.as_ptr(), rows, cols, 1e-5)?;
            ctx.gate_modulate_rotq(bxp.as_ptr(), bg.as_ptr(), boa.as_ptr(), bxsf.as_ptr(), bob.as_ptr(), bws.as_ptr(), bidx.as_ptr(), bw.as_ptr(), bsh.as_ptr(), bsc.as_ptr(), bxout.as_ptr(), bqxf.as_ptr(), bxsf.as_ptr(), rows, cols, 1e-5, split)?; }
        ctx.sync()?;
        let xm = (0..rows * cols).filter(|&i| bxout.as_u16()[i] != bxref.as_u16()[i]).count();
        let qm = bqxf.as_slice().iter().zip(bqxr.as_slice()).filter(|(a, b)| a != b).count();
        let sm = bxsf.as_f32().iter().zip(bxsr.as_f32()).filter(|(a, b)| a != b).count();
        println!("{{\"test\":\"gate_modulate_rotq\",\"x_mismatch\":{xm},\"q_mismatch\":{qm},\"xs_mismatch\":{sm}}}");
        note_fail(xm + qm + sm); }
    {
        let (rows, half, split) = (8usize, 14336usize, tandem_model::dual::FC1_SPLIT_G_DEFAULT);
        let xsin: Vec<f32> = (0..rows).map(|_| 0.01 + rng.next_unit() * 0.05).collect();
        let ws: Vec<f32> = (0..half).map(|_| 0.001 + rng.next_unit() * 0.01).collect();
        let acc: Vec<i32> = (0..rows * split).map(|_| ((rng.next_unit() * 2.0 - 1.0) * 100_000.0) as i32).collect();
        let mut big = rand_bf16(&mut rng, rows * 2 * half, 2.0);
        for r in 0..rows {
            for c in 0..split { big[r * 2 * half + c] = f32_to_bf16(acc[r * split + c] as f32 * xsin[r] * ws[c]); } }
        let (bxsin, bws) = (up32(&ctx, &xsin)?, up32(&ctx, &ws)?);
        let (bmid, bqxr, bxsr) = (ctx.alloc(rows * half * 2)?, ctx.alloc(rows * half)?, ctx.alloc(rows * 4)?);
        let (bqxf, bxsf) = (ctx.alloc(rows * half)?, ctx.alloc(rows * 4)?);
        let mut a3 = big.clone();
        for r in 0..rows { for c in 0..split { a3[r * 2 * half + c] = 0; } }
        let (ba3, bb3) = (up16(&ctx, &a3)?, up32i(&ctx, &acc)?);
        unsafe {
            ctx.silu_mul_split(ba3.as_ptr(), bb3.as_ptr(), bxsin.as_ptr(), bws.as_ptr(), bmid.as_ptr(), rows, half, 2 * half, split, split)?;
            ctx.rotate_quantize(bmid.as_ptr(), bqxr.as_ptr(), bxsr.as_ptr(), rows, half)?;
            ctx.silu_mul_rotq(ba3.as_ptr(), bb3.as_ptr(), bxsin.as_ptr(), bws.as_ptr(), bqxf.as_ptr(), bxsf.as_ptr(), rows, half, 2 * half, split, split)?; }
        ctx.sync()?;
        let qm = bqxf.as_slice().iter().zip(bqxr.as_slice()).filter(|(a, b)| a != b).count();
        let sm = bxsf.as_f32().iter().zip(bxsr.as_f32()).filter(|(a, b)| a != b).count();
        println!("{{\"test\":\"silu_mul_rotq\",\"q_mismatch\":{qm},\"xs_mismatch\":{sm}}}");
        note_fail(qm + sm); }
    {
        let (rows, cols) = (8usize, 512usize);
        let (x, w) = (rand_bf16(&mut rng, rows * cols, 2.0), rand_bf16(&mut rng, cols, 1.0));
        let (bx, bw, bout, bout2) = (up16(&ctx, &x)?, up16(&ctx, &w)?, ctx.alloc(x.len() * 2)?, ctx.alloc(x.len() * 2)?);
        unsafe {
            ctx.rmsnorm(bx.as_ptr(), bw.as_ptr(), bout.as_ptr(), rows, cols, 1e-5)?;
            ctx.rmsnorm(bx.as_ptr(), std::ptr::null(), bout2.as_ptr(), rows, cols, 1e-5)?; }
        ctx.sync()?;
        report("rmsnorm_w", &bout.as_u16()[..rows * cols], &rmsnorm_bf16(&x, &w, rows, cols, 1e-5));
        report("rmsnorm", &bout2.as_u16()[..rows * cols], &rmsnorm_bf16(&x, &vec![f32_to_bf16(1.0); cols], rows, cols, 1e-5)); }
    {
        let (rows, cols) = (8usize, 1024usize);
        let (x, oth, gate) = (rand_bf16(&mut rng, rows * cols, 1.0), rand_bf16(&mut rng, rows * cols, 1.0), rand_f32(&mut rng, 3 * cols, 1.0));
        let idx: Vec<i32> = (0..rows).map(|i| (i % 3) as i32).collect();
        let (bx, bo, bg, bidx, bout) = (up16(&ctx, &x)?, up16(&ctx, &oth)?, up32(&ctx, &gate)?, up32i(&ctx, &idx)?, ctx.alloc(x.len() * 2)?);
        unsafe { ctx.gate_residual(bx.as_ptr(), bg.as_ptr(), bo.as_ptr(), bidx.as_ptr(), bout.as_ptr(), rows, cols)? };
        ctx.sync()?;
        let idxu: Vec<usize> = idx.iter().map(|&v| v as usize).collect();
        report("gate_residual", &bout.as_u16()[..rows * cols], &gate_residual(&x, &gate, &oth, &idxu, rows, cols)); }
    {
        let (rows, half) = (8usize, 1024usize);
        let hidden = rand_bf16(&mut rng, rows * 2 * half, 2.0);
        let (bh, bout) = (up16(&ctx, &hidden)?, ctx.alloc(rows * half * 2)?);
        unsafe { ctx.silu_mul(bh.as_ptr(), bout.as_ptr(), rows, half)? };
        ctx.sync()?;
        report("silu_mul", &bout.as_u16()[..rows * half], &silu_mul_bf16(&hidden, rows, half)); }
    {
        let (rows, heads) = (8usize, 4usize);
        let inner = heads * 128;
        let (qkv, q_norm, k_norm) = (rand_bf16(&mut rng, rows * 3 * inner, 2.0), rand_bf16(&mut rng, 128, 1.0), rand_bf16(&mut rng, 128, 1.0));
        let positions: Vec<[f64; 3]> = (0..rows).map(|i| [i as f64, (i % 3) as f64 * 0.5, (i / 3) as f64 * 0.25]).collect();
        let inv_freq: Vec<f32> = (0..16).map(|i| 1.0 / 10000f32.powf(i as f32 / 4.0)).collect();
        let cos_sin = rope_cos_sin_cache(&positions, &inv_freq);
        let (bqkv, bqn, bkn, bcs) = (up16(&ctx, &qkv)?, up16(&ctx, &q_norm)?, up16(&ctx, &k_norm)?, up16(&ctx, &cos_sin)?);
        unsafe { ctx.qk_norm_rope(bqkv.as_ptr(), bqn.as_ptr(), bkn.as_ptr(), bcs.as_ptr(), rows, heads, inner, 1e-5, true)? };
        ctx.sync()?;
        let (mut q, mut k, v) = split_qkv(&qkv, rows, inner);
        let (gq, gk, gv) = split_qkv(&bqkv.as_u16()[..rows * 3 * inner], rows, inner);
        q = rmsnorm_bf16(&q, &q_norm, rows * heads, 128, 1e-5);
        k = rmsnorm_bf16(&k, &k_norm, rows * heads, 128, 1e-5);
        apply_rope_bf16(&mut q, &cos_sin, rows, heads);
        apply_rope_bf16(&mut k, &cos_sin, rows, heads);
        report("qk_norm_rope_q", &gq, &q);
        report("qk_norm_rope_k", &gk, &k);
        report("qk_norm_rope_v", &gv, &v); }
    {
        let (rows, heads) = (192usize, 4usize);
        let inner = heads * 128;
        let (q, k, v) = (rand_bf16(&mut rng, rows * inner, 1.5), rand_bf16(&mut rng, rows * inner, 1.5), rand_bf16(&mut rng, rows * inner, 1.5));
        let cu = [0usize, 160, 192];
        let mut qkv = vec![0u16; rows * 3 * inner];
        for r in 0..rows {
            let dst = r * 3 * inner;
            qkv[dst..dst + inner].copy_from_slice(&q[r * inner..(r + 1) * inner]);
            qkv[dst + inner..dst + 2 * inner].copy_from_slice(&k[r * inner..(r + 1) * inner]);
            qkv[dst + 2 * inner..dst + 3 * inner].copy_from_slice(&v[r * inner..(r + 1) * inner]); }
        let tiles = tandem_model::block::build_tiles(&cu);
        let mut bqkv = ctx.alloc((rows + 256) * 3 * inner * 2)?;
        bqkv.as_u16_mut()[..qkv.len()].copy_from_slice(&qkv);
        let (bout, bt) = (ctx.alloc(rows * inner * 2)?, up32i(&ctx, &tiles)?);
        let vtt = rows.div_ceil(32);
        let bvt = ctx.alloc(heads * vtt * 128 * 32 * 2)?;
        unsafe {
            ctx.v_transpose(bqkv.as_ptr(), bvt.as_ptr(), rows, heads, 3 * inner, 2 * inner)?;
            ctx.attention_packed(bqkv.as_ptr(), bvt.as_ptr(), bout.as_ptr(), bt.as_ptr(), tiles.len() / 3, heads, 3 * inner, inner, inner, 2 * inner, vtt)?; }
        ctx.sync()?;
        report("attention_packed", &bout.as_u16()[..rows * inner], &attention_packed(&q, &k, &v, &cu, heads)); }
    {
        // Windowed attention launches (per row-tile descriptor pointer offsets,
        // as used by the tile pipeline) must match the single batch launch.
        let (rows, heads) = (1024usize, 4usize);
        let inner = heads * 128;
        let (q, k, v) = (rand_bf16(&mut rng, rows * inner, 1.5), rand_bf16(&mut rng, rows * inner, 1.5), rand_bf16(&mut rng, rows * inner, 1.5));
        let cu = [0usize, 960, 1024];
        let mut qkv = vec![0u16; rows * 3 * inner];
        for r in 0..rows {
            let dst = r * 3 * inner;
            qkv[dst..dst + inner].copy_from_slice(&q[r * inner..(r + 1) * inner]);
            qkv[dst + inner..dst + 2 * inner].copy_from_slice(&k[r * inner..(r + 1) * inner]);
            qkv[dst + 2 * inner..dst + 3 * inner].copy_from_slice(&v[r * inner..(r + 1) * inner]); }
        let tiles = tandem_model::block::build_tiles(&cu);
        let n = tiles.len() / 3;
        let mut bqkv = ctx.alloc((rows + 256) * 3 * inner * 2)?;
        bqkv.as_u16_mut()[..qkv.len()].copy_from_slice(&qkv);
        let (b_full, b_win, bt) = (ctx.alloc(rows * inner * 2)?, ctx.alloc(rows * inner * 2)?, up32i(&ctx, &tiles)?);
        let vtt = rows.div_ceil(32);
        let bvt = ctx.alloc(heads * vtt * 128 * 32 * 2)?;
        unsafe {
            ctx.v_transpose(bqkv.as_ptr(), bvt.as_ptr(), rows, heads, 3 * inner, 2 * inner)?;
            ctx.attention_packed(bqkv.as_ptr(), bvt.as_ptr(), b_full.as_ptr(), bt.as_ptr(), n, heads, 3 * inner, inner, inner, 2 * inner, vtt)?;
            let mut off = 0;
            while off < n {
                let cnt = 2.min(n - off);
                let p = (bt.as_ptr() as *const u8).add(off * 12) as *const std::ffi::c_void;
                ctx.attention_packed(bqkv.as_ptr(), bvt.as_ptr(), b_win.as_ptr(), p, cnt, heads, 3 * inner, inner, inner, 2 * inner, vtt)?;
                off += cnt; } }
        ctx.sync()?;
        let (a, b) = (b_full.as_u16(), b_win.as_u16());
        let mismatch = a.iter().zip(b).filter(|(x, y)| x != y).count();
        println!("{{\"test\":\"attention_window\",\"tiles\":{n},\"n\":{},\"mismatch\":{mismatch}}}", rows * inner);
        note_fail(mismatch); }
    for &(m, n, k) in &[(37usize, 64usize, 24usize), (130, 192, 96)] {
        let (a, w, bias) = (rand_bf16(&mut rng, m * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
        let (ba, bw, bb, bout) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &bias)?, ctx.alloc(m * n * 2)?);
        unsafe { ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), bout.as_ptr(), m, n, k)? };
        ctx.sync()?;
        let mut want = vec![0u16; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0f32;
                for t in 0..k { acc += bf16_to_f32(a[i * k + t]) * bf16_to_f32(w[j * k + t]); }
                want[i * n + j] = f32_to_bf16(acc + bf16_to_f32(bias[j])); } }
        report(&format!("bf16_linear_{m}x{n}x{k}"), &bout.as_u16()[..m * n], &want); }
    {
        for &(m, n, k) in &[(261usize, 512usize, 64usize), (37, 256, 32)] {
            let (a, w, bias) = (rand_bf16(&mut rng, m * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
            let (mut wt, nk) = (vec![0u16; n * k], k / 32);
            for r in 0..n {
                for kb in 0..nk {
                    let d = ((r / 256) * nk + kb) * 8192 + (r % 256) * 32;
                    wt[d..d + 32].copy_from_slice(&w[r * k + kb * 32..r * k + kb * 32 + 32]); } }
            let (ba, bw, bwt, bb, o1, o2) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &wt)?, up16(&ctx, &bias)?, ctx.alloc(m * n * 2)?, ctx.alloc(m * n * 2)?);
            unsafe {
                ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), o1.as_ptr(), m, n, k)?;
                ctx.bf16_linear_tw(ba.as_ptr(), bwt.as_ptr(), bb.as_ptr(), o2.as_ptr(), m, n, k)?; }
            ctx.sync()?;
            report(&format!("bf16_linear_tw_{m}x{n}x{k}"), &o2.as_u16()[..m * n], &o1.as_u16()[..m * n]); }
    }
    {
        let (n, k, m) = (128usize, 32usize, 261usize);
        let (data, w, bias) = (rand_bf16(&mut rng, m * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
        let a: Vec<u16> = data.iter().chain(&data).copied().collect();
        let (ba, bw, bb, bout) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &bias)?, ctx.alloc(2 * m * n * 2)?);
        unsafe { ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), bout.as_ptr(), 2 * m, n, k)? };
        ctx.sync()?;
        let o = bout.as_u16();
        eprintln!("{{\"test\":\"bf16_linear_place\",\"diff\":{}}}", (0..m * n).filter(|&i| o[i] != o[m * n + i]).count()); }
    for &(m1, m2) in &[(16usize, 32usize), (17, 34), (128, 256), (129, 258), (261, 522)] {
        let (n, k) = (128usize, 32usize);
        let (a, w, bias) = (rand_bf16(&mut rng, m2 * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
        let (ba, bw, bb) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &bias)?);
        let (bfull, bpart) = (ctx.alloc(m2 * n * 2)?, ctx.alloc(m1 * n * 2)?);
        unsafe {
            ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), bfull.as_ptr(), m2, n, k)?;
            let a_off = (m1 * k * 2) as isize;
            ctx.bf16_linear((ba.as_ptr() as *const u8).offset(a_off) as *const std::ffi::c_void, bw.as_ptr(), bb.as_ptr(), bpart.as_ptr(), m1, n, k)?; }
        ctx.sync()?;
        let (full, part) = (bfull.as_u16(), bpart.as_u16());
        let row_mism = |r: usize| (0..n).filter(|&c| full[m1 * n + r * n + c] != part[r * n + c]).count();
        let rws: Vec<usize> = (0..m1).filter(|&r| row_mism(r) > 0).collect();
        let d: usize = rws.iter().map(|&r| row_mism(r)).sum();
        eprintln!("{{\"test\":\"mslice32_{m1}_{m2}\",\"diff\":{d},\"rows\":{rws:?}}}"); }
    {
        let (n, k, m) = (1024usize, 1024usize, 522usize);
        let (a, w, bias) = (rand_bf16(&mut rng, m * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
        let (mut ba, bw, bb) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &bias)?);
        let (b1, b2) = (ctx.alloc(m * n * 2)?, ctx.alloc(m * n * 2)?);
        unsafe { ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), b1.as_ptr(), m, n, k)? };
        ctx.sync()?;
        let mut a2 = a.clone();
        for x in &mut a2[267 * k..268 * k] { *x = 0; }
        ba.as_u16_mut().copy_from_slice(&a2);
        unsafe { ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), b2.as_ptr(), m, n, k)? };
        ctx.sync()?;
        let (o1, o2) = (b1.as_u16(), b2.as_u16());
        let other_diff: usize = (0..m).filter(|&r| r != 267).map(|r| (0..n).filter(|&c| o1[r * n + c] != o2[r * n + c]).count()).sum();
        let row_diff = (0..n).filter(|&c| o1[267 * n + c] != o2[267 * n + c]).count();
        eprintln!("{{\"test\":\"bf16_linear_row_isolation\",\"other_diff\":{other_diff},\"row_diff\":{row_diff}}}"); }
    {
        let (n, k, m) = (1024usize, 1024usize, 522usize);
        let row = rand_bf16(&mut rng, k, 1.0);
        let a: Vec<u16> = row.iter().copied().cycle().take(m * k).collect();
        let (w, bias) = (rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
        let (ba, bw, bb, bout) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &bias)?, ctx.alloc(m * n * 2)?);
        unsafe { ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), bout.as_ptr(), m, n, k)? };
        ctx.sync()?;
        let o = bout.as_u16();
        let rows_diff = (1..m).filter(|&r| (0..n).any(|c| o[c] != o[r * n + c])).count();
        eprintln!("{{\"test\":\"bf16_linear_dup_rows\",\"rows_diff\":{rows_diff}}}");
        note_fail(rows_diff); }
    for &(n, k, m1, m2) in &[(1024usize, 32usize, 261usize, 522usize), (1024, 1024, 261, 522), (1024, 1024, 256, 512), (1024, 64, 261, 522), (1024, 24, 261, 522)] {
        let (a, w, bias) = (rand_bf16(&mut rng, m2 * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_bf16(&mut rng, n, 1.0));
        let (ba, bw, bb) = (up16(&ctx, &a)?, up16(&ctx, &w)?, up16(&ctx, &bias)?);
        let (b2, b2b, b1, b1a) = (ctx.alloc(m2 * n * 2)?, ctx.alloc(m2 * n * 2)?, ctx.alloc(m1 * n * 2)?, ctx.alloc(m1 * n * 2)?);
        unsafe {
            ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), b2.as_ptr(), m2, n, k)?;
            ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), b2b.as_ptr(), m2, n, k)?;
            let a_off = (m1 * k * 2) as isize;
            ctx.bf16_linear((ba.as_ptr() as *const u8).offset(a_off) as *const std::ffi::c_void, bw.as_ptr(), bb.as_ptr(), b1.as_ptr(), m1, n, k)?;
            ctx.bf16_linear(ba.as_ptr(), bw.as_ptr(), bb.as_ptr(), b1a.as_ptr(), m1, n, k)?; }
        let mut bc = ctx.alloc(m1 * k * 2)?;
        bc.as_u16_mut().copy_from_slice(&a[m1 * k..m2 * k]);
        let b1c = ctx.alloc(m1 * n * 2)?;
        unsafe { ctx.bf16_linear(bc.as_ptr(), bw.as_ptr(), bb.as_ptr(), b1c.as_ptr(), m1, n, k)? };
        ctx.sync()?;
        let (full, full_b, tail, tail_c, head) = (b2.as_u16(), b2b.as_u16(), b1.as_u16(), b1c.as_u16(), b1a.as_u16());
        let count = |x: &[u16], y: &[u16]| x.iter().zip(y).filter(|(a, b)| a != b).count();
        eprintln!("mslice copy_vs_full={} copy_vs_tail={}", count(&full[m1 * n..], tail_c), count(tail_c, tail));
        let head_diff = count(&full[..m1 * n], head);
        let (mut mismatch, mut max_abs) = (0usize, 0.0f32);
        for i in 0..m1 * n {
            let (x, y) = (bf16_to_f32(full[m1 * n + i]), bf16_to_f32(tail[i]));
            if x.to_bits() != y.to_bits() { mismatch += 1; max_abs = max_abs.max((x - y).abs()); } }
        eprintln!("{{\"test\":\"bf16_linear_mslice_k{k}\",\"n\":{},\"head_diff\":{head_diff},\"self_diff\":{},\"tail_1ulp\":{mismatch},\"max_abs\":{max_abs:.3e}}}", m1 * n, count(full, full_b)); }
    {
        let (m, n, k) = (13usize, 37usize, 24usize);
        let (a_bf, w_bf, bias) = (rand_bf16(&mut rng, m * k, 1.0), rand_bf16(&mut rng, n * k, 1.0), rand_f32(&mut rng, n, 0.5));
        let (ba, bw, bb, bout) = (up16(&ctx, &a_bf)?, up16(&ctx, &w_bf)?, up32(&ctx, &bias)?, ctx.alloc(m * n * 2)?);
        unsafe { ctx.f32_linear(ba.as_ptr(), true, bw.as_ptr(), true, bb.as_ptr(), bout.as_ptr(), true, m, n, k)? };
        ctx.sync()?;
        let want: Vec<u16> = (0..m * n).map(|i| {
            let (r, c) = (i / n, i % n);
            let acc: f32 = (0..k).map(|t| bf16_to_f32(a_bf[r * k + t]) * bf16_to_f32(w_bf[c * k + t])).sum();
            f32_to_bf16(acc + bias[c])
        }).collect();
        report("f32_linear_bf_bf_bf", &bout.as_u16()[..m * n], &want);
        let (m2, n2, k2) = (5usize, 9usize, 16usize);
        let (a2, w2) = (rand_bf16(&mut rng, m2 * k2, 1.0), rand_f32(&mut rng, n2 * k2, 1.0));
        let (ba2, bw2, bout2) = (up16(&ctx, &a2)?, up32(&ctx, &w2)?, ctx.alloc(m2 * n2 * 4)?);
        unsafe { ctx.f32_linear(ba2.as_ptr(), true, bw2.as_ptr(), false, std::ptr::null(), bout2.as_ptr(), false, m2, n2, k2)? };
        ctx.sync()?;
        let mut max_abs = 0f64;
        for i in 0..m2 * n2 {
            let (r, c) = (i / n2, i % n2);
            let want: f32 = (0..k2).map(|t| bf16_to_f32(a2[r * k2 + t]) * w2[c * k2 + t]).sum();
            max_abs = max_abs.max((bout2.as_f32()[i] as f64 - want as f64).abs()); }
        println!("{{\"test\":\"f32_linear_bf_f32_f32\",\"n\":{},\"max_abs\":{max_abs:.6e}}}", m2 * n2);
        let a3 = rand_f32(&mut rng, m2 * k2, 1.0);
        let (ba3, bout3) = (up32(&ctx, &a3)?, ctx.alloc(m2 * n2 * 2)?);
        unsafe { ctx.f32_linear(ba3.as_ptr(), false, bw2.as_ptr(), false, bb.as_ptr(), bout3.as_ptr(), true, m2, n2, k2)? };
        ctx.sync()?;
        let want3: Vec<u16> = (0..m2 * n2).map(|i| {
            let (r, c) = (i / n2, i % n2);
            let acc: f32 = (0..k2).map(|t| a3[r * k2 + t] * w2[c * k2 + t]).sum();
            f32_to_bf16(acc + bias[c])
        }).collect();
        report("f32_linear_f32_f32_bf", &bout3.as_u16()[..m2 * n2], &want3); }
    {
        let n = 1024usize;
        let (a, b) = (rand_bf16(&mut rng, n, 1.0), rand_bf16(&mut rng, n, 1.0));
        let (ba, bb, bout) = (up16(&ctx, &a)?, up16(&ctx, &b)?, ctx.alloc(n * 2)?);
        unsafe { ctx.add_bf16(ba.as_ptr(), bb.as_ptr(), bout.as_ptr(), n)? };
        ctx.sync()?;
        let want: Vec<u16> = a.iter().zip(&b).map(|(&x, &y)| f32_to_bf16(bf16_to_f32(x) + bf16_to_f32(y))).collect();
        report("add_bf16", &bout.as_u16()[..n], &want); }
    {
        let (nb, out_per_block, hidden, stride) = (2usize, 96768usize, 5376usize, 6 * 3 * 5376usize);
        let (input, w, b) = (rand_f32(&mut rng, 8, 1.0), rand_f32(&mut rng, nb * out_per_block * 8, 0.1), rand_f32(&mut rng, nb * out_per_block, 0.1));
        let (bw, bb, bout) = (up32(&ctx, &w)?, up32(&ctx, &b)?, ctx.alloc(nb * stride * 4)?);
        let mut bin = ctx.alloc(32)?;
        bin.as_f32_mut().copy_from_slice(&input);
        unsafe { ctx.adaln_all(bin.as_ptr(), bw.as_ptr(), bb.as_ptr(), bout.as_ptr(), nb)? };
        ctx.sync()?;
        let got = bout.as_f32();
        let mut max_abs = 0f64;
        for blk in 0..nb {
            for j in 0..out_per_block {
                let mut acc = b[blk * out_per_block + j];
                for d in 0..8 { acc += input[d] * w[(blk * out_per_block + j) * 8 + d]; }
                let (h, t) = (j % hidden, j / hidden);
                max_abs = max_abs.max((got[blk * stride + (t % 6) * 3 * hidden + (t / 6) * hidden + h] as f64 - acc as f64).abs()); } }
        println!("{{\"test\":\"adaln_all\",\"n\":{},\"max_abs\":{max_abs:.6e}}}", nb * stride); }
    {
        let (s, heads, hd, lh, lw) = (9usize, 16usize, 64usize, 2usize, 2usize);
        let qkv = rand_bf16(&mut rng, s * 3 * heads * hd, 2.0);
        let mut coords = token_coords_2d(lh, lw);
        coords.resize(s, (0.0, 0.0));
        let inv_freq: [f32; 8] = std::array::from_fn(|i| 1.0 / 100f32.powf((i as f32) * (4.0 / 32.0)));
        let two_pi = 2.0f32 * std::f32::consts::PI;
        let (mut cos_t, mut sin_t) = (vec![0u16; s * 16], vec![0u16; s * 16]);
        for t in 0..s {
            let (ch, cw) = coords[t];
            for i in 0..16 {
                let (coord, f) = if i < 8 { (ch, i) } else { (cw, i - 8) };
                let angle = two_pi * coord * inv_freq[f];
                cos_t[t * 16 + i] = f32_to_bf16(angle.cos());
                sin_t[t * 16 + i] = f32_to_bf16(angle.sin()); } }
        let (bqkv, bct, bst) = (up16(&ctx, &qkv)?, up16(&ctx, &cos_t)?, up16(&ctx, &sin_t)?);
        let (bq, bk, bv) = (ctx.alloc(s * heads * hd * 2)?, ctx.alloc(s * heads * hd * 2)?, ctx.alloc(s * heads * hd * 2)?);
        unsafe { ctx.vae_qkv_rope(bqkv.as_ptr(), bct.as_ptr(), bst.as_ptr(), bq.as_ptr(), bk.as_ptr(), bv.as_ptr(), s, heads, 1e-5)? };
        ctx.sync()?;
        let (mut q, mut k, mut v) = (vec![0u16; s * heads * hd], vec![0u16; s * heads * hd], vec![0u16; s * heads * hd]);
        for t in 0..s {
            for h in 0..heads {
                let (src, dst) = (t * 3 * heads * hd + h * 3 * hd, (t * heads + h) * hd);
                q[dst..dst + hd].copy_from_slice(&qkv[src..src + hd]);
                k[dst..dst + hd].copy_from_slice(&qkv[src + hd..src + 2 * hd]);
                v[dst..dst + hd].copy_from_slice(&qkv[src + 2 * hd..src + 3 * hd]); } }
        q = rmsnorm_no_affine(&q, s * heads, hd, 1e-5);
        k = rmsnorm_no_affine(&k, s * heads, hd, 1e-5);
        vae_apply_rope(&mut q, &coords);
        vae_apply_rope(&mut k, &coords);
        report("vae_qkv_rope_q", &bq.as_u16()[..s * heads * hd], &q);
        report("vae_qkv_rope_k", &bk.as_u16()[..s * heads * hd], &k);
        report("vae_qkv_rope_v", &bv.as_u16()[..s * heads * hd], &v);
        let (qa, ka, va) = (rand_bf16(&mut rng, s * heads * hd, 1.5), rand_bf16(&mut rng, s * heads * hd, 1.5), rand_bf16(&mut rng, s * heads * hd, 1.5));
        let (bqa, bka, bva, bout) = (up16(&ctx, &qa)?, up16(&ctx, &ka)?, up16(&ctx, &va)?, ctx.alloc(s * heads * hd * 2)?);
        unsafe { ctx.vae_attention(bqa.as_ptr(), bka.as_ptr(), bva.as_ptr(), bout.as_ptr(), s, heads, 1)? };
        ctx.sync()?;
        let want = vae_attention(&qa, &ka, &va, s);
        report("vae_attention", &bout.as_u16()[..s * heads * hd], &want);
        let (qb, kb, vb) = (rand_bf16(&mut rng, s * heads * hd, 1.5), rand_bf16(&mut rng, s * heads * hd, 1.5), rand_bf16(&mut rng, s * heads * hd, 1.5));
        let cat = |x: &[u16], y: &[u16]| -> Vec<u16> { x.iter().chain(y).copied().collect() };
        let (bq2, bk2, bv2, bo2) = (up16(&ctx, &cat(&qa, &qb))?, up16(&ctx, &cat(&ka, &kb))?, up16(&ctx, &cat(&va, &vb))?, ctx.alloc(2 * s * heads * hd * 2)?);
        unsafe { ctx.vae_attention(bq2.as_ptr(), bk2.as_ptr(), bv2.as_ptr(), bo2.as_ptr(), s, heads, 2)? };
        ctx.sync()?;
        let o2 = bo2.as_u16();
        report("vae_attention_batch0", &o2[..s * heads * hd], &want);
        report("vae_attention_batch1", &o2[s * heads * hd..], &vae_attention(&qb, &kb, &vb, s)); }
    {
        let (rows, cols) = (9usize, 1024usize);
        let (x, o, sc) = (rand_bf16(&mut rng, rows * cols, 1.0), rand_bf16(&mut rng, rows * cols, 1.0), rand_bf16(&mut rng, cols, 1.0));
        let (bx, bo, bs, bout) = (up16(&ctx, &x)?, up16(&ctx, &o)?, up16(&ctx, &sc)?, ctx.alloc(x.len() * 2)?);
        unsafe { ctx.scale_residual(bx.as_ptr(), bo.as_ptr(), bs.as_ptr(), bout.as_ptr(), rows, cols)? };
        ctx.sync()?;
        let mut want = vec![0u16; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let prod = bf16_to_f32(f32_to_bf16(bf16_to_f32(o[r * cols + c]) * bf16_to_f32(sc[c])));
                want[r * cols + c] = f32_to_bf16(bf16_to_f32(x[r * cols + c]) + prod); } }
        report("scale_residual", &bout.as_u16()[..rows * cols], &want); }
    {
        let (rows, cols) = (9usize, 1024usize);
        let (x, w, b) = (rand_bf16(&mut rng, rows * cols, 2.0), rand_bf16(&mut rng, cols, 1.0), rand_bf16(&mut rng, cols, 0.5));
        let (bx, bw, bb, bout) = (up16(&ctx, &x)?, up16(&ctx, &w)?, up16(&ctx, &b)?, ctx.alloc(x.len() * 2)?);
        unsafe { ctx.layernorm(bx.as_ptr(), bw.as_ptr(), bb.as_ptr(), bout.as_ptr(), rows, cols, 1e-5)? };
        ctx.sync()?;
        let (wf, bf): (Vec<f32>, Vec<f32>) = (w.iter().map(|&v| bf16_to_f32(v)).collect(), b.iter().map(|&v| bf16_to_f32(v)).collect());
        report("layernorm", &bout.as_u16()[..rows * cols], &layernorm_bf16(&x, &wf, &bf, rows, cols, 1e-5)); }
    {
        let (s, heads, kvh) = (7usize, 4usize, 2usize);
        let (q, k) = (rand_bf16(&mut rng, s * heads * 128, 2.0), rand_bf16(&mut rng, s * kvh * 128, 2.0));
        let (qn, kn) = (rand_bf16(&mut rng, 128, 1.0), rand_bf16(&mut rng, 128, 1.0));
        let positions: Vec<f32> = (0..s).map(|i| i as f32).collect();
        let inv_freq: Vec<f32> = (0..64).map(|i| 1.0 / 5_000_000f32.powf((2 * i) as f32 / 128.0)).collect();
        let (cos, sin) = rope_cos_sin_standard(&positions, &inv_freq);
        let (bq, bk, bqn, bkn, bcs, bsn) = (up16(&ctx, &q)?, up16(&ctx, &k)?, up16(&ctx, &qn)?, up16(&ctx, &kn)?, up16(&ctx, &cos)?, up16(&ctx, &sin)?);
        unsafe { ctx.te_qk_norm_rope(bq.as_ptr(), bk.as_ptr(), bqn.as_ptr(), bkn.as_ptr(), bcs.as_ptr(), bsn.as_ptr(), s, heads, kvh, 1e-6)? };
        ctx.sync()?;
        let (mut wq, mut wk) = (rmsnorm_bf16(&q, &qn, s * heads, 128, 1e-6), rmsnorm_bf16(&k, &kn, s * kvh, 128, 1e-6));
        apply_rope_standard_bf16(&mut wq, &cos, &sin, s, heads, 128);
        apply_rope_standard_bf16(&mut wk, &cos, &sin, s, kvh, 128);
        report("te_qk_norm_rope_q", &bq.as_u16()[..s * heads * 128], &wq);
        report("te_qk_norm_rope_k", &bk.as_u16()[..s * kvh * 128], &wk); }
    {
        let (s, heads, kvh) = (12usize, 8usize, 2usize);
        let (q, k, v) = (rand_bf16(&mut rng, s * heads * 128, 1.5), rand_bf16(&mut rng, s * kvh * 128, 1.5), rand_bf16(&mut rng, s * kvh * 128, 1.5));
        let (bq, bk, bv, bo) = (up16(&ctx, &q)?, up16(&ctx, &k)?, up16(&ctx, &v)?, ctx.alloc(s * heads * 128 * 2)?);
        unsafe { ctx.te_attention_causal_gqa(bq.as_ptr(), bk.as_ptr(), bv.as_ptr(), bo.as_ptr(), s, heads, kvh)? };
        ctx.sync()?;
        report("te_attention_causal_gqa", &bo.as_u16()[..s * heads * 128], &attention_causal_gqa(&q, &k, &v, s, heads, kvh)); }
    {
        let (rows, cols) = (5usize, 1024usize);
        let (g, u) = (rand_bf16(&mut rng, rows * cols, 2.0), rand_bf16(&mut rng, rows * cols, 1.0));
        let (bg, bu, bo) = (up16(&ctx, &g)?, up16(&ctx, &u)?, ctx.alloc(rows * cols * 2)?);
        unsafe { ctx.te_swiglu(bg.as_ptr(), bu.as_ptr(), bo.as_ptr(), rows, cols)? };
        ctx.sync()?;
        let want: Vec<u16> = g.iter().zip(&u).map(|(&gv, &uv)| {
            let gf = bf16_to_f32(gv);
            let sv = bf16_to_f32(f32_to_bf16(gf / (1.0 + (-gf).exp())));
            f32_to_bf16(sv * bf16_to_f32(uv)) }).collect();
        report("te_swiglu", &bo.as_u16()[..rows * cols], &want); }
    finish_selftest("gpu-selftest")
}
fn main() -> ExitCode {
    let argv: Vec<String> = env::args().skip(1).collect();
    if argv.is_empty() { usage(2); }
    if argv.iter().any(|a| matches!(a.as_str(), "-h" | "--help" | "help")) { usage(0); }
    let (cmd, args) = (argv[0].as_str(), Args::parse(&argv[1..]));
    let result = match cmd {
        "npu-bench" => cmd_npu_bench(&args),
        "igpu-bench" => cmd_igpu_bench(&args),
        "dit-denoise" => cmd_dit_denoise(&args),
        "te-encode" => cmd_te_encode(&args),
        "vae-decode" => cmd_vae_decode(&args),
        "tokenize" => cmd_tokenize(&args),
        "gpu-selftest" => cmd_gpu_selftest(),
        "dual-check" => cmd_dual_check(),
        "bf16-bench" => cmd_bf16_bench(&args),
        "attn-bench" => cmd_attn_bench(&args),
        "generate" => cmd_generate(&args),
        "info" => cmd_info(),
        other => { eprintln!("unknown command: {other}"); usage(2); }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("error: {e}"); ExitCode::FAILURE } }
}
