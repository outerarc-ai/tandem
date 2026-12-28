//! XDNA2 / AIE2P NPU backend for the 395-native int8 GEMM.
//!
//! Thin safe wrapper over the C ABI in `csrc/npu_bridge.cpp`, which owns XRT
//! objects and HIP host-pinned buffers registered as XRT userptr BOs (so the
//! iGPU and the NPU see the same physical pages).
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
#[repr(C)]
struct NpuContextOpaque {
    _private: [u8; 0],
}
#[repr(C)]
struct NpuInstsOpaque {
    _private: [u8; 0],
}
extern "C" {
    fn h3_npu_create(xclbin_path: *const c_char, kernel_name: *const c_char, err: *mut c_char, err_len: usize) -> *mut NpuContextOpaque;
    fn h3_npu_destroy(ctx: *mut NpuContextOpaque);
    fn h3_npu_alloc(ctx: *mut NpuContextOpaque, bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
    fn h3_npu_alloc_raw(ctx: *mut NpuContextOpaque, bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
    fn h3_npu_wrap(ctx: *mut NpuContextOpaque, ptr: *mut c_void, bytes: usize) -> c_int;
    fn h3_npu_free(ctx: *mut NpuContextOpaque, ptr: *mut c_void) -> c_int;
    fn h3_npu_insts_load(ctx: *mut NpuContextOpaque, data: *const c_void, bytes: usize, out: *mut *mut NpuInstsOpaque) -> c_int;
    fn h3_npu_insts_free(ctx: *mut NpuContextOpaque, insts: *mut NpuInstsOpaque) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn h3_npu_gemm(ctx: *mut NpuContextOpaque, insts: *mut NpuInstsOpaque, a: *mut c_void, a_bytes: usize, b: *mut c_void, b_bytes: usize, c: *mut c_void, c_bytes: usize, sync_bo: c_int, out_ms: *mut f64) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn h3_npu_gemm_submit(ctx: *mut NpuContextOpaque, insts: *mut NpuInstsOpaque, a: *mut c_void, a_bytes: usize, b: *mut c_void, b_bytes: usize, c: *mut c_void, c_bytes: usize, sync_bo: c_int) -> c_int;
    fn h3_npu_gemm_wait(ctx: *mut NpuContextOpaque, out_ms: *mut f64) -> c_int;
    fn h3_npu_sync_bo(ctx: *mut NpuContextOpaque, ptr: *mut c_void, from_device: c_int) -> c_int;
    fn h3_npu_clflush(ptr: *mut c_void, bytes: usize);
    fn h3_npu_last_error() -> *const c_char;
}
fn last_error() -> String {
    unsafe {
        let p = h3_npu_last_error();
        if p.is_null() { String::from("(no error message)") } else { CStr::from_ptr(p).to_string_lossy().into_owned() } }
}
fn check(rc: c_int, what: &str) -> Result<(), String> {
    if rc != 0 { Err(format!("{what} rc={rc}: {}", last_error())) } else { Ok(()) }
}
struct Inner {
    ptr: *mut NpuContextOpaque,
}
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}
impl Drop for Inner {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { h3_npu_destroy(self.ptr) };
            self.ptr = ptr::null_mut(); } }
}
/// An XRT device + loaded xclbin/kernel pair. Clonable; the underlying context
/// is freed when the last handle (context, buffer or insts) is dropped.
#[derive(Clone)]
pub struct NpuContext {
    inner: Arc<Inner>,
}
impl NpuContext {
    pub fn create(xclbin_path: impl AsRef<Path>, kernel_name: &str) -> Result<Self, String> {
        let path = xclbin_path.as_ref();
        let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| format!("xclbin path contains NUL: {e}"))?;
        let cname = CString::new(kernel_name).map_err(|e| format!("kernel name contains NUL: {e}"))?;
        let mut err = [0 as c_char; 512];
        let ptr = unsafe { h3_npu_create(cpath.as_ptr(), cname.as_ptr(), err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            return Err(format!("h3_npu_create({}): {}", path.display(), unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy())); }
        Ok(Self { inner: Arc::new(Inner { ptr }) })
    }
    fn alloc_impl(&self, bytes: usize, raw: bool) -> Result<NpuBuffer, String> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { if raw { h3_npu_alloc_raw(self.inner.ptr, bytes, &mut p) } else { h3_npu_alloc(self.inner.ptr, bytes, &mut p) } };
        if rc != 0 || p.is_null() {
            return Err(format!("h3_npu_alloc({bytes}) rc={rc}: {}", last_error())); }
        Ok(NpuBuffer { ctx: self.clone(), ptr: p, bytes })
    }
    /// Zero-initialized pinned buffer registered as a userptr BO.
    pub fn alloc(&self, bytes: usize) -> Result<NpuBuffer, String> { self.alloc_impl(bytes, false) }
    /// Uninitialized pinned buffer (for multi-GB weight buffers).
    pub fn alloc_raw(&self, bytes: usize) -> Result<NpuBuffer, String> { self.alloc_impl(bytes, true) }
    /// Registers an existing pinned host buffer as a userptr BO (zero-copy
    /// sharing with the iGPU). The caller keeps ownership of the memory.
    pub fn wrap(&self, host_ptr: *mut c_void, bytes: usize) -> Result<NpuBuffer, String> {
        let rc = unsafe { h3_npu_wrap(self.inner.ptr, host_ptr, bytes) };
        check(rc, "h3_npu_wrap")?;
        Ok(NpuBuffer { ctx: self.clone(), ptr: host_ptr, bytes })
    }
    pub fn load_insts(&self, data: &[u8]) -> Result<NpuInsts, String> {
        let mut out: *mut NpuInstsOpaque = ptr::null_mut();
        let rc = unsafe { h3_npu_insts_load(self.inner.ptr, data.as_ptr() as *const c_void, data.len(), &mut out) };
        if rc != 0 || out.is_null() {
            return Err(format!("h3_npu_insts_load({} bytes) rc={rc}: {}", data.len(), last_error())); }
        Ok(NpuInsts { ctx: self.clone(), ptr: out })
    }
    /// Run one GEMM: `C = A @ B` with A int8 [M,K], B packed int8+scales, C bf16 [M,N].
    /// # Safety
    /// Buffers must come from this context and match the loaded instruction stream.
    pub unsafe fn gemm(&self, insts: &NpuInsts, a: &NpuBuffer, b: &NpuBuffer, c: &NpuBuffer, sync_bo: bool, out_ms: Option<&mut f64>) -> Result<(), String> {
        let mut ms = 0.0f64;
        let rc = h3_npu_gemm(self.inner.ptr, insts.ptr, a.ptr, a.bytes, b.ptr, b.bytes, c.ptr, c.bytes, sync_bo as c_int, &mut ms);
        check(rc, "h3_npu_gemm")?;
        if let Some(o) = out_ms {
            *o = ms; }
        Ok(())
    }
    /// Submits a GEMM without waiting; overlap it with iGPU work and call
    /// [`NpuContext::gemm_wait`] before consuming `c`.
    /// # Safety
    /// Same buffer requirements as [`NpuContext::gemm`].
    pub unsafe fn gemm_submit(&self, insts: &NpuInsts, a: &NpuBuffer, b: &NpuBuffer, c: &NpuBuffer, sync_bo: bool) -> Result<(), String> {
        let rc = h3_npu_gemm_submit(self.inner.ptr, insts.ptr, a.ptr, a.bytes, b.ptr, b.bytes, c.ptr, c.bytes, sync_bo as c_int);
        check(rc, "h3_npu_gemm_submit")
    }
    /// Explicit cache sync for one buffer BO (`to_device` or `from_device`).
    pub fn sync_bo(&self, buf: &NpuBuffer, from_device: bool) -> Result<(), String> {
        check(unsafe { h3_npu_sync_bo(self.inner.ptr, buf.ptr, from_device as c_int) }, "h3_npu_sync_bo")
    }
    /// Waits for the in-flight GEMM submitted with [`NpuContext::gemm_submit`].
    pub fn gemm_wait(&self) -> Result<f64, String> {
        let mut ms = 0.0f64;
        check(unsafe { h3_npu_gemm_wait(self.inner.ptr, &mut ms) }, "h3_npu_gemm_wait")?;
        Ok(ms)
    }
}
/// A hipHostMalloc buffer wrapped in an XRT userptr BO (zero-copy shared).
pub struct NpuBuffer {
    ctx: NpuContext,
    ptr: *mut c_void,
    bytes: usize,
}
impl NpuBuffer {
    pub fn as_ptr(&self) -> *mut c_void { self.ptr }
    pub fn as_mut_slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) } }
    pub fn as_slice(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) } }
    /// Invalidate the CPU cache lines covering the buffer after the NPU wrote it.
    pub fn clflush(&self) { unsafe { h3_npu_clflush(self.ptr, self.bytes) }; }
}
unsafe impl Send for NpuBuffer {}
impl Drop for NpuBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { h3_npu_free(self.ctx.inner.ptr, self.ptr) };
            self.ptr = ptr::null_mut(); } }
}
/// Loaded instruction stream for one GEMM shape (a cacheable BO on the NPU).
pub struct NpuInsts {
    ctx: NpuContext,
    ptr: *mut NpuInstsOpaque,
}
impl Drop for NpuInsts {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { h3_npu_insts_free(self.ctx.inner.ptr, self.ptr) };
            self.ptr = ptr::null_mut(); } }
}
