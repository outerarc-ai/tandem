//! MiniCPM co-execution microbenchmark: iGPU int8 GEMM vs NPU iron_i8 GEMM.
//!
//! Modes:
//!   npu    --xclbin ... --insts ... --m --k --n [--warm 3 --iters 30]
//!          [--epoch T --duration S --out file]
//!   igpu   --m --k --n [--warm 3 --iters 30] [--epoch T --out file]
//!   coexec --npu-xclbin ... --npu-insts ... --m --k --n-npu --n-igpu
//!          [--k-tile 512 --ct-k 128 --n-tile 64 --warm 3 --iters 20 --out file]
use std::collections::HashMap;
use std::fs;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tandem_core::format::pack_b_i8_ws;
use tandem_igpu::IgpuContext;
use tandem_npu::NpuContext;

struct Args {
    map: HashMap<String, String>,
}
impl Args {
    fn parse() -> Self {
        let argv: Vec<String> = std::env::args().skip(1).collect();
        let (mut map, mut i) = (HashMap::new(), 0);
        while i < argv.len() {
            let Some(name) = argv[i].strip_prefix("--") else {
                eprintln!("unexpected argument: {}", argv[i]);
                std::process::exit(2);
            };
            let value = if i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                i += 1;
                argv[i].clone()
            } else {
                "true".to_string()
            };
            map.insert(name.to_string(), value);
            i += 1;
        }
        Self { map }
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.map.get(k).map(|s| s.as_str())
    }
    fn req(&self, k: &str) -> &str {
        self.get(k).unwrap_or_else(|| {
            eprintln!("missing --{k}");
            std::process::exit(2)
        })
    }
    fn usize_or(&self, k: &str, d: usize) -> usize {
        self.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    fn f64_or(&self, k: &str, d: f64) -> f64 {
        self.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
    }
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn spin_until(epoch: f64) {
    if epoch <= 0.0 {
        return;
    }
    loop {
        let rem = epoch - now_epoch();
        if rem <= 0.0 {
            break;
        }
        if rem > 0.002 {
            std::thread::sleep(Duration::from_micros(500));
        } else {
            std::hint::spin_loop();
        }
    }
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn fmt_vec(v: &[f64]) -> String {
    let parts: Vec<String> = v.iter().map(|x| format!("{x:.3}")).collect();
    format!("[{}]", parts.join(","))
}

struct NpuBench {
    ctx: NpuContext,
    insts: tandem_npu::NpuInsts,
    a: tandem_npu::NpuBuffer,
    b: tandem_npu::NpuBuffer,
    c: tandem_npu::NpuBuffer,
    sync_bo: bool,
}

impl NpuBench {
    fn new(args: &Args, xclbin_key: &str, insts_key: &str, m: usize, k: usize, n: usize) -> Result<Self, String> {
        let sync_bo = args.usize_or("sync-bo", 1) != 0;
        let k_tile = args.usize_or("k-tile", 512);
        let ct_k = args.usize_or("ct-k", 128);
        let n_tile = args.usize_or("n-tile", 64);
        let ctx = NpuContext::create(args.req(xclbin_key), "MLIR_AIE")?;
        let insts_data = fs::read(args.req(insts_key)).map_err(|e| format!("read insts: {e}"))?;
        let insts = ctx.load_insts(&insts_data)?;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut a_data = vec![0i8; m * k];
        for v in a_data.iter_mut() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *v = ((rng >> 32) % 255) as i8;
        }
        let mut w_nk = vec![0i8; n * k];
        for v in w_nk.iter_mut() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *v = ((rng >> 32) % 255) as i8;
        }
        let ws: Vec<f32> = (0..n).map(|i| 0.002 + (i % 17) as f32 * 0.001).collect();
        let packed = pack_b_i8_ws(&w_nk, &ws, n, k, k_tile, n_tile, 8, 8, ct_k);
        let mut a = ctx.alloc(m * k)?;
        let mut b = ctx.alloc(packed.len())?;
        let c = ctx.alloc_raw(m * n * 4)?;
        a.as_mut_slice()
            .copy_from_slice(unsafe { std::slice::from_raw_parts(a_data.as_ptr() as *const u8, a_data.len()) });
        b.as_mut_slice().copy_from_slice(&packed);
        Ok(Self { ctx, insts, a, b, c, sync_bo })
    }

    fn warm(&self, warm: usize) -> Result<(), String> {
        for _ in 0..warm {
            let mut ms = 0.0;
            unsafe { self.ctx.gemm(&self.insts, &self.a, &self.b, &self.c, self.sync_bo, Some(&mut ms))? };
        }
        Ok(())
    }

    fn run_iters(&self, warm: usize, iters: usize, epoch: f64, duration: f64) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
        self.warm(warm)?;
        spin_until(epoch);
        let t_all = Instant::now();
        let (mut walls, mut kernels) = (Vec::new(), Vec::new());
        while walls.len() < iters {
            if duration > 0.0 && t_all.elapsed().as_secs_f64() >= duration {
                break;
            }
            let t0 = Instant::now();
            let mut ms = 0.0;
            unsafe { self.ctx.gemm(&self.insts, &self.a, &self.b, &self.c, self.sync_bo, Some(&mut ms))? };
            walls.push(t0.elapsed().as_secs_f64() * 1e3);
            kernels.push(ms);
        }
        Ok((walls, kernels, t_all.elapsed().as_secs_f64()))
    }
}

struct IgpuBench<'a> {
    qx: tandem_igpu::IgpuBuffer<'a>,
    qw: tandem_igpu::IgpuBuffer<'a>,
    xs: tandem_igpu::IgpuBuffer<'a>,
    ws: tandem_igpu::IgpuBuffer<'a>,
    out: tandem_igpu::IgpuBuffer<'a>,
    m: usize,
    k: usize,
    n: usize,
}

impl<'a> IgpuBench<'a> {
    fn new(ctx: &'a IgpuContext, m: usize, k: usize, n: usize) -> Result<Self, String> {
        let mut qx = ctx.alloc(m * k)?;
        let mut qw = ctx.alloc(n * k)?;
        let mut xs = ctx.alloc(m * 4)?;
        let mut ws = ctx.alloc(n * 4)?;
        let out = ctx.alloc(m * n * 2)?;
        qx.as_mut_slice().fill(1);
        qw.as_mut_slice().fill(1);
        xs.as_f32_mut().fill(0.01);
        ws.as_f32_mut().fill(0.01);
        Ok(Self { qx, qw, xs, ws, out, m, k, n })
    }

    fn run_once(&self, ctx: &IgpuContext) -> Result<(), String> {
        unsafe {
            ctx.int8_linear(
                self.qx.as_ptr(),
                self.qw.as_ptr(),
                self.xs.as_ptr(),
                self.ws.as_ptr(),
                self.out.as_ptr(),
                self.m,
                self.n,
                self.k,
            )?;
            ctx.sync()?;
        }
        Ok(())
    }

    fn warm(&self, ctx: &IgpuContext, warm: usize) -> Result<(), String> {
        for _ in 0..warm {
            self.run_once(ctx)?;
        }
        Ok(())
    }

    fn run_iters(&self, ctx: &IgpuContext, warm: usize, iters: usize, epoch: f64) -> Result<(Vec<f64>, f64), String> {
        self.warm(ctx, warm)?;
        spin_until(epoch);
        let t_all = Instant::now();
        let mut walls = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            self.run_once(ctx)?;
            walls.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok((walls, t_all.elapsed().as_secs_f64()))
    }
}

fn cmd_npu(args: &Args) -> Result<(), String> {
    let m = args.usize_or("m", 1024);
    let k = args.usize_or("k", 2048);
    let n = args.usize_or("n", 12288);
    let warm = args.usize_or("warm", 3);
    let iters = args.usize_or("iters", 30);
    let bench = NpuBench::new(args, "xclbin", "insts", m, k, n)?;
    let (walls, kernels, elapsed) =
        bench.run_iters(warm, iters, args.f64_or("epoch", 0.0), args.f64_or("duration", 0.0))?;
    let json = format!(
        "{{\"mode\":\"npu\",\"m\":{m},\"k\":{k},\"n\":{n},\"iters\":{},\"median_wall_ms\":{:.4},\"median_kernel_ms\":{:.4},\"elapsed_s\":{:.3},\"wall_ms\":{},\"kernel_ms\":{}}}",
        walls.len(),
        median(&walls),
        median(&kernels),
        elapsed,
        fmt_vec(&walls),
        fmt_vec(&kernels),
    );
    if let Some(out) = args.get("out") {
        fs::write(out, &json).map_err(|e| format!("write {out}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

fn cmd_igpu(args: &Args) -> Result<(), String> {
    let m = args.usize_or("m", 1024);
    let k = args.usize_or("k", 2048);
    let n = args.usize_or("n", 12288);
    let warm = args.usize_or("warm", 3);
    let iters = args.usize_or("iters", 30);
    let ctx = IgpuContext::create()?;
    let bench = IgpuBench::new(&ctx, m, k, n)?;
    let (walls, elapsed) = bench.run_iters(&ctx, warm, iters, args.f64_or("epoch", 0.0))?;
    let flops = 2.0 * m as f64 * k as f64 * n as f64;
    let med = median(&walls);
    let json = format!(
        "{{\"mode\":\"igpu\",\"m\":{m},\"k\":{k},\"n\":{n},\"iters\":{},\"median_wall_ms\":{:.4},\"tops\":{:.3},\"elapsed_s\":{:.3},\"wall_ms\":{}}}",
        walls.len(),
        med,
        flops / (med * 1e-3) / 1e12,
        elapsed,
        fmt_vec(&walls),
    );
    if let Some(out) = args.get("out") {
        fs::write(out, &json).map_err(|e| format!("write {out}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

fn cmd_coexec(args: &Args) -> Result<(), String> {
    let m = args.usize_or("m", 1024);
    let k = args.usize_or("k", 2048);
    let n_npu = args.usize_or("n-npu", 2048);
    let n_igpu = args.usize_or("n-igpu", 10240);
    let warm = args.usize_or("warm", 3);
    let iters = args.usize_or("iters", 20);
    let duration = args.f64_or("duration", 0.0);

    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let args_owned = Args { map: args.map.clone() };
    let npu_handle = std::thread::spawn(move || -> Result<(Vec<f64>, Vec<f64>, f64), String> {
        let bench = NpuBench::new(&args_owned, "npu-xclbin", "npu-insts", m, k, n_npu)?;
        bench.warm(warm)?;
        ready_tx.send(()).map_err(|e| e.to_string())?;
        go_rx.recv().map_err(|e| e.to_string())?;
        let t_all = Instant::now();
        let (mut walls, mut kernels) = (Vec::new(), Vec::new());
        loop {
            if duration > 0.0 {
                if t_all.elapsed().as_secs_f64() >= duration {
                    break;
                }
            } else if walls.len() >= iters {
                break;
            }
            let t0 = Instant::now();
            let mut ms = 0.0;
            unsafe { bench.ctx.gemm(&bench.insts, &bench.a, &bench.b, &bench.c, bench.sync_bo, Some(&mut ms))? };
            walls.push(t0.elapsed().as_secs_f64() * 1e3);
            kernels.push(ms);
        }
        Ok((walls, kernels, t_all.elapsed().as_secs_f64()))
    });

    let ctx = IgpuContext::create()?;
    let igpu_bench = IgpuBench::new(&ctx, m, k, n_igpu)?;
    igpu_bench.warm(&ctx, warm)?;
    ready_rx.recv().map_err(|e| e.to_string())?;
    std::thread::sleep(Duration::from_millis(100));
    let t_ig_all = Instant::now();
    go_tx.send(()).map_err(|e| e.to_string())?;
    let mut iwalls = Vec::new();
    loop {
        if duration > 0.0 {
            if t_ig_all.elapsed().as_secs_f64() >= duration {
                break;
            }
        } else if iwalls.len() >= iters {
            break;
        }
        let t0 = Instant::now();
        igpu_bench.run_once(&ctx)?;
        iwalls.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let ig_elapsed = t_ig_all.elapsed().as_secs_f64();
    let (nwalls, nkernels, npu_elapsed) = npu_handle.join().map_err(|_| "npu thread panicked".to_string())??;

    let ig_med = median(&iwalls);
    let npu_med = median(&nwalls);
    let npu_k_med = median(&nkernels);
    let ig_tops = 2.0 * m as f64 * k as f64 * n_igpu as f64 / (ig_med * 1e-3) / 1e12;
    let npu_tops = 2.0 * m as f64 * k as f64 * n_npu as f64 / (npu_k_med * 1e-3) / 1e12;
    let steady = if ig_med > npu_med { ig_med } else { npu_med };
    let json = format!(
        "{{\"mode\":\"coexec\",\"m\":{m},\"k\":{k},\"n_npu\":{n_npu},\"n_igpu\":{n_igpu},\"iters\":{},\"igpu_iters\":{},\"npu_iters\":{},\
\"igpu_median_ms\":{ig_med:.4},\"npu_median_wall_ms\":{npu_med:.4},\"npu_median_kernel_ms\":{npu_k_med:.4},\
\"steady_ms\":{steady:.4},\"igpu_tops\":{ig_tops:.3},\"npu_kernel_tops\":{npu_tops:.3},\
\"igpu_wall_ms\":{},\"npu_wall_ms\":{},\"npu_kernel_ms\":{},\"igpu_elapsed_s\":{ig_elapsed:.3},\"npu_elapsed_s\":{npu_elapsed:.3}}}",
        iwalls.len(), iwalls.len(), nwalls.len(),
        fmt_vec(&iwalls), fmt_vec(&nwalls), fmt_vec(&nkernels)
    );
    if let Some(out) = args.get("out") {
        fs::write(out, &json).map_err(|e| format!("write {out}: {e}"))?;
    }
    println!("{json}");
    Ok(())
}

fn main() {
    let mut args = Args::parse();
    let mode = args.get("mode").unwrap_or("").to_string();
    if mode.is_empty() {
        eprintln!("usage: minicpm_coexec --mode npu|igpu|coexec ...");
        std::process::exit(2);
    }
    // mode is consumed by parse; keep it in args for NpuBench construction path.
    args.map.insert("mode".into(), mode.clone());
    let res = match mode.as_str() {
        "npu" => cmd_npu(&args),
        "igpu" => cmd_igpu(&args),
        "coexec" => cmd_coexec(&args),
        _ => Err(format!("unknown mode {mode}")),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
