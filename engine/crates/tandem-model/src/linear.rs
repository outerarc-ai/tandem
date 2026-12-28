use std::os::raw::c_void;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use tandem_core::safetensors::SafeTensors;
use tandem_igpu::{IgpuBuffer, IgpuContext};
/// An int8 weight with its packed-B host-pinned buffers.
pub struct PinnedLinear<'a> {
    pub n: usize,
    pub k: usize,
    pub wbuf: IgpuBuffer<'a>,
    pub wsbuf: IgpuBuffer<'a>,
}
impl<'a> PinnedLinear<'a> {
    /// Allocates uninitialized pinned buffers for an `[n, k]` int8 weight and
    /// its `[n]` f32 scale.
    pub fn alloc(ctx: &'a IgpuContext, n: usize, k: usize) -> Result<Self, String> {
        Ok(Self { n, k, wbuf: ctx.alloc_uninit(n * k)?, wsbuf: ctx.alloc_uninit(n * 4)? })
    }
    /// Queues the `{prefix}.weight` (I8) and `{prefix}.weight_scale` (F32) reads.
    pub fn queue(&self, loader: &mut PinnedLoader<'_>, prefix: &str) -> Result<(), String> {
        loader.add(&self.wbuf, &format!("{prefix}.weight"), Some("I8"), Some(&[self.n, self.k]))?;
        loader.add(&self.wsbuf, &format!("{prefix}.weight_scale"), Some("F32"), Some(&[self.n]))
    }
    /// Maps `{prefix}.weight` and `{prefix}.weight_scale` zero-copy from an aligned pack.
    pub fn map(ctx: &'a IgpuContext, st: &SafeTensors, region: &HostRegion<'a>, prefix: &str, n: usize, k: usize) -> Result<Self, String> {
        Ok(Self {
            n, k,
            wbuf: map_tensor(ctx, st, region, &format!("{prefix}.weight"), "I8", &[n, k])?,
            wsbuf: map_tensor(ctx, st, region, &format!("{prefix}.weight_scale"), "F32", &[n])?,
        })
    }
}
extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
/// Read-only mmap of a checkpoint file, pinned for zero-copy iGPU reads.
pub struct HostRegion<'a> {
    ctx: &'a IgpuContext,
    ptr: *mut u8,
    len: usize,
}
impl<'a> HostRegion<'a> {
    /// mmap only; call `register` before any GPU access.
    pub fn map_raw(ctx: &'a IgpuContext, path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let f = std::fs::File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
        let len = f.metadata().map_err(|e| format!("stat {}: {e}", p.display()))?.len() as usize;
        if len == 0 { return Err(format!("{}: empty file", p.display())); }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, f.as_raw_fd(), 0) };
        if ptr as isize == -1 { return Err(format!("mmap {}: failed", p.display())); }
        Ok(Self { ctx, ptr: ptr as *mut u8, len })
    }
    /// Pins the mapping for zero-copy GPU reads (CPU reads are valid before).
    pub fn register(&self) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        self.ctx.host_register(self.ptr as *mut c_void, self.len)?;
        if std::env::var("H3_PROFILE").map(|v| !v.is_empty() && v != "0").unwrap_or(false) { eprintln!("[tandem] mmap register {:.1} GB in {:.3}s", self.len as f64 / 1e9, t0.elapsed().as_secs_f64()); }
        Ok(())
    }
    pub fn map(ctx: &'a IgpuContext, path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let r = Self::map_raw(ctx, path)?;
        if let Err(e) = r.register() { unsafe { munmap(r.ptr as *mut c_void, r.len); } return Err(e); }
        Ok(r)
    }
    pub fn ctx(&self) -> &'a IgpuContext { self.ctx }
    pub fn raw(&self) -> (*mut c_void, usize) { (self.ptr as *mut c_void, self.len) }
    pub fn slice(&self, off: u64, len: usize) -> Result<&[u8], String> {
        let end = off as usize + len;
        if end > self.len { return Err(format!("mapped slice [{off}, {end}) exceeds {}", self.len)); }
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.add(off as usize), len) })
    }
    pub fn at(&self, off: u64) -> *mut c_void { unsafe { self.ptr.add(off as usize) as *mut c_void } }
}
impl Drop for HostRegion<'_> {
    fn drop(&mut self) {
        let _ = self.ctx.host_unregister(self.ptr as *mut c_void);
        unsafe { munmap(self.ptr as *mut c_void, self.len); } }
}
/// Maps a tensor directly out of a pinned aligned checkpoint (zero copy).
pub fn map_tensor<'a>(ctx: &'a IgpuContext, st: &SafeTensors, region: &HostRegion<'a>, name: &str, dtype: &str, shape: &[usize]) -> Result<IgpuBuffer<'a>, String> {
    let info = st.info(name)?;
    if info.dtype != dtype { return Err(format!("{name}: dtype {} != expected {dtype}", info.dtype)); }
    let ok = info.shape == shape || (shape.len() == 1 && info.shape.len() == 2 && info.shape[0] == shape[0] && info.shape[1] == 1);
    if !ok { return Err(format!("{name}: shape {:?} != expected {shape:?}", info.shape)); }
    let off = st.data_start() + info.begin;
    let len = (info.end - info.begin) as usize;
    let align = if dtype == "F32" { 4 } else { 16 };
    if off % align != 0 { return Err(format!("{name}: offset {off} not {align}B aligned (not a 395-aligned pack)")); }
    region.slice(off, len)?;
    Ok(IgpuBuffer::from_raw(ctx, region.at(off), len))
}
/// Checks that all named tensors are load-aligned (used to pick the zero-copy path).
pub fn pack_aligned(st: &SafeTensors, names: &[String]) -> Result<(), String> {
    for n in names {
        let info = st.info(n)?;
        let align = if info.dtype == "F32" { 4 } else { 16 };
        let off = st.data_start() + info.begin;
        if off % align != 0 { return Err(format!("{n}: offset {off} not {align}B aligned")); }
    }
    Ok(())
}
/// A batch of independent `tensor -> pinned buffer` reads executed on a small
/// thread pool. Buffers must outlive `run`.
pub struct PinnedLoader<'s> {
    st: &'s SafeTensors,
    jobs: Vec<(String, usize, usize)>,
}
impl<'s> PinnedLoader<'s> {
    pub fn new(st: &'s SafeTensors) -> Self {
        Self { st, jobs: Vec::new() } }
    /// Queues `name` into `buf`; validates dtype, shape (a 1-D expected shape
    /// also accepts `[n, 1]`) and exact byte length before any I/O.
    pub fn add(&mut self, buf: &IgpuBuffer<'_>, name: &str, dtype: Option<&str>, shape: Option<&[usize]>) -> Result<(), String> {
        assert!(!buf.is_device(), "PinnedLoader needs host-pinned buffers");
        let info = self.st.info(name)?;
        if let Some(d) = dtype {
            if info.dtype != d { return Err(format!("{name}: dtype {} != expected {d}", info.dtype)); } }
        if let Some(want) = shape {
            let ok = info.shape == want || (want.len() == 1 && info.shape.len() == 2 && info.shape[0] == want[0] && info.shape[1] == 1);
            if !ok { return Err(format!("{name}: shape {:?} != expected {want:?}", info.shape)); } }
        let total = (info.end - info.begin) as usize;
        if total != buf.bytes() {
            return Err(format!("{name}: tensor {total} bytes != buffer {} bytes", buf.bytes())); }
        self.jobs.push((name.to_string(), buf.as_ptr() as usize, total));
        Ok(())
    }
    /// Runs all queued reads in parallel (up to `H3_LOAD_THREADS`, default 24).
    pub fn run(self) -> Result<(), String> {
        if self.jobs.is_empty() { return Ok(()); }
        let threads = std::env::var("H3_LOAD_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(24).min(self.jobs.len());
        let (next, errors): (AtomicUsize, Mutex<Vec<String>>) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
        let (st, jobs) = (self.st, &self.jobs);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= jobs.len() { break; }
                    let (name, ptr, len) = &jobs[i];
                    let dst = unsafe { std::slice::from_raw_parts_mut(*ptr as *mut u8, *len) };
                    if let Err(e) = st.read_into(name, dst) {
                        errors.lock().unwrap().push(e);
                        break; }
                }); }
        });
        let mut errs = errors.into_inner().unwrap();
        if errs.is_empty() { Ok(()) } else { Err(errs.remove(0)) } }
}
