//! Safe wrapper over the C ABI in `csrc/igpu_kernels.hip` (HIP kernels on the
//! gfx1151 iGPU). Host buffers are `hipHostMalloc` (zero-copy for the NPU);
//! device buffers (`alloc_device`) are `hipMalloc` and must be copied.
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_longlong, c_void};
use std::ptr;
#[repr(C)]
pub struct IgpuContextOpaque {
    _private: [u8; 0],
}
extern "C" {
    fn tandem_igpu_create(err: *mut c_char, err_len: usize) -> *mut IgpuContextOpaque;
    fn tandem_igpu_destroy(ctx: *mut IgpuContextOpaque);
    fn tandem_igpu_last_error() -> *const c_char;
    fn tandem_igpu_host_register(ptr: *const c_void, bytes: usize) -> c_int;
    fn tandem_igpu_host_unregister(ptr: *const c_void) -> c_int;
}
/// Declares every context-taking entry point with the leading `ctx` argument.
macro_rules! ffi {
    ($( fn $name:ident ( $($a:ident : $t:ty),* ) -> $ret:ty; )*) => {
        extern "C" { $( fn $name(ctx: *mut IgpuContextOpaque, $($a: $t),*) -> $ret; )* }
    };
}
ffi! {
    fn tandem_igpu_alloc(bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
    fn tandem_igpu_alloc_raw(bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
    fn tandem_igpu_alloc_dev(bytes: usize, out_ptr: *mut *mut c_void) -> c_int;
    fn tandem_igpu_free(ptr: *mut c_void) -> c_int;
    fn tandem_igpu_free_dev(ptr: *mut c_void) -> c_int;
    fn tandem_igpu_copy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn tandem_igpu_copy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn tandem_igpu_memset(dst: *mut c_void, value: c_int, bytes: usize) -> c_int;
    fn tandem_igpu_sync() -> c_int;
    fn tandem_igpu_rotate_quantize(x: *const c_void, qx: *mut c_void, xs: *mut c_void, m: c_int, k: c_int) -> c_int;
    fn tandem_igpu_rotate_quantize_ld(x: *const c_void, qx: *mut c_void, xs: *mut c_void, m: c_int, k: c_int, q_ld: c_longlong) -> c_int;
    fn tandem_igpu_int8_linear(qx: *const c_void, qw: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, m: c_int, n: c_int, k: c_int) -> c_int;
    fn tandem_igpu_int8_linear_ld(qx: *const c_void, qw: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, m: c_int, n: c_int, k: c_int, out_ld: c_longlong, a_ld: c_longlong, vt: *mut c_void, v_start: c_int, vt_tiles: c_int) -> c_int;
    fn tandem_igpu_modulate_rmsnorm(x: *const c_void, w: *const c_void, shift: *const c_void, scale: *const c_void, idx: *const c_void, out: *mut c_void, rows: c_int, cols: c_int, eps: f32) -> c_int;
    fn tandem_igpu_rmsnorm(x: *const c_void, w: *const c_void, out: *mut c_void, rows: c_int, cols: c_int, eps: f32) -> c_int;
    fn tandem_igpu_gate_residual(x: *const c_void, gate: *const c_void, other: *const c_void, idx: *const c_void, out: *mut c_void, rows: c_int, cols: c_int) -> c_int;
    fn tandem_igpu_gate_residual_split(x: *const c_void, gate: *const c_void, other_a: *const c_void, xs: *const c_void, other_b: *const c_void, ws: *const c_void, idx: *const c_void, out: *mut c_void, rows: c_int, cols: c_int, split: c_int) -> c_int;
    fn tandem_igpu_silu_mul(hidden: *const c_void, out: *mut c_void, rows: c_int, half: c_int) -> c_int;
    fn tandem_igpu_silu_mul_split(hidden_a: *const c_void, hidden_b: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, rows: c_int, half: c_int, ld_a: c_longlong, ld_b: c_longlong, split: c_int) -> c_int;
    fn tandem_igpu_modulate_rotq(x: *const c_void, w: *const c_void, shift: *const c_void, scale: *const c_void, idx: *const c_void, qx: *mut c_void, xs: *mut c_void, rows: c_int, cols: c_int, eps: f32) -> c_int;
    fn tandem_igpu_gate_modulate_rotq(x_prev: *const c_void, gate: *const c_void, other_a: *const c_void, xs_in: *const c_void, other_b: *const c_void, ws: *const c_void, idx: *const c_void, w: *const c_void, shift: *const c_void, scale: *const c_void, x_out: *mut c_void, qx: *mut c_void, xs_out: *mut c_void, rows: c_int, cols: c_int, eps: f32, split: c_int) -> c_int;
    fn tandem_igpu_silu_mul_rotq(hidden_a: *const c_void, hidden_b: *const c_void, xs_in: *const c_void, ws: *const c_void, qx: *mut c_void, xs_out: *mut c_void, rows: c_int, half: c_int, ld_a: c_longlong, ld_b: c_longlong, split: c_int) -> c_int;
    fn tandem_igpu_silu_mul_rotq_ld(hidden_a: *const c_void, hidden_b: *const c_void, xs_in: *const c_void, ws: *const c_void, qx: *mut c_void, xs_out: *mut c_void, rows: c_int, half: c_int, ld_a: c_longlong, ld_b: c_longlong, split: c_int, q_ld: c_longlong) -> c_int;
    fn tandem_igpu_silu_mul_rotq_ld2(hidden_a: *const c_void, hidden_b: *const c_void, hidden_c: *const c_void, xs_in: *const c_void, ws: *const c_void, qx: *mut c_void, xs_out: *mut c_void, rows: c_int, half: c_int, ld_a: c_longlong, ld_b: c_longlong, ld_c: c_longlong, split: c_int, split_c: c_int, q_ld: c_longlong) -> c_int;
    fn tandem_igpu_qk_norm_rope(qkv: *mut c_void, q_norm: *const c_void, k_norm: *const c_void, cos_sin: *const c_void, rows: c_int, heads: c_int, inner: c_int, eps: f32, do_rope: c_int) -> c_int;
    fn tandem_igpu_qk_norm_rope_split(qkv_a: *mut c_void, qkv_b: *mut c_void, xs: *const c_void, ws: *const c_void, q_norm: *const c_void, k_norm: *const c_void, cos_sin: *const c_void, rows: c_int, heads: c_int, inner: c_int, eps: f32, do_rope: c_int, ld_a: c_longlong, ld_b: c_longlong, split: c_int) -> c_int;
    fn tandem_igpu_v_transpose(qkv: *const c_void, vt: *mut c_void, rows: c_int, heads: c_int, ld: c_int, v_offset: c_int) -> c_int;
    fn tandem_igpu_attention_packed(qkv: *const c_void, vt: *const c_void, out: *mut c_void, tile_desc: *const c_void, num_tiles: c_int, heads: c_int, ld: c_int, out_stride: c_int, k_offset: c_int, v_offset: c_int, vt_tiles: c_int) -> c_int;
    fn tandem_igpu_bf16_linear(a: *const c_void, w: *const c_void, bias: *const c_void, out: *mut c_void, m: c_int, n: c_int, k: c_int) -> c_int;
    fn tandem_igpu_bf16_linear_tw(a: *const c_void, wt: *const c_void, bias: *const c_void, out: *mut c_void, m: c_int, n: c_int, k: c_int) -> c_int;
    fn tandem_igpu_vae_qkv_rope(qkv: *const c_void, cos_t: *const c_void, sin_t: *const c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, s: c_int, heads: c_int, eps: f32) -> c_int;
    fn tandem_igpu_vae_attention(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, s: c_int, heads: c_int, batch: c_int) -> c_int;
    fn tandem_igpu_scale_residual(x: *const c_void, o: *const c_void, scale: *const c_void, out: *mut c_void, rows: c_int, cols: c_int) -> c_int;
    fn tandem_igpu_layernorm(x: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void, rows: c_int, cols: c_int, eps: f32) -> c_int;
    fn tandem_igpu_f32_linear(a: *const c_void, a_bf16: c_int, w: *const c_void, w_bf16: c_int, bias: *const c_void, out: *mut c_void, out_bf16: c_int, m: c_int, n: c_int, k: c_int) -> c_int;
    fn tandem_igpu_add_bf16(a: *const c_void, b: *const c_void, out: *mut c_void, n: i64) -> c_int;
    fn tandem_igpu_adaln_all(input: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void, n_blocks: c_int) -> c_int;
    fn tandem_igpu_te_qk_norm_rope(q: *mut c_void, k: *mut c_void, q_norm: *const c_void, k_norm: *const c_void, cos_t: *const c_void, sin_t: *const c_void, rows: c_int, heads: c_int, kv_heads: c_int, eps: f32) -> c_int;
    fn tandem_igpu_te_attention_causal_gqa(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, rows: c_int, heads: c_int, kv_heads: c_int) -> c_int;
    fn tandem_igpu_te_swiglu(gate: *const c_void, up: *const c_void, out: *mut c_void, rows: c_int, cols: c_int) -> c_int;
}
fn last_error() -> String {
    unsafe {
        let p = tandem_igpu_last_error();
        if p.is_null() { String::from("(no error message)") } else { CStr::from_ptr(p).to_string_lossy().into_owned() } }
}
macro_rules! sys {
    ($self:expr, $name:ident ( $($a:expr),* )) => {{
        let rc = unsafe { $name($self.ptr, $($a),*) };
        if rc != 0 { Err(format!(concat!(stringify!($name), " rc={}: {}"), rc, last_error())) } else { Ok(()) }
    }};
}
pub struct IgpuContext {
    ptr: *mut IgpuContextOpaque,
}
/// Generates one checked wrapper method per kernel entry point.
macro_rules! ops {
    ($( fn $name:ident ( $($a:ident : $t:ty),* ) => $call:ident ( $($ca:expr),* ); )*) => {
        impl IgpuContext { $(
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn $name(&self, $($a: $t),*) -> Result<(), String> { sys!(self, $call($($ca),*)) }
        )* }
    };
}
ops! {
    fn copy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) => tandem_igpu_copy_h2d(dst, src, bytes);
    fn copy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) => tandem_igpu_copy_d2h(dst, src, bytes);
    fn memset(dst: *mut c_void, value: u8, bytes: usize) => tandem_igpu_memset(dst, value as c_int, bytes);
    fn rotate_quantize(x: *const c_void, qx: *mut c_void, xs: *mut c_void, m: usize, k: usize) => tandem_igpu_rotate_quantize(x, qx, xs, m as c_int, k as c_int);
    fn rotate_quantize_ld(x: *const c_void, qx: *mut c_void, xs: *mut c_void, m: usize, k: usize, q_ld: usize) => tandem_igpu_rotate_quantize_ld(x, qx, xs, m as c_int, k as c_int, q_ld as c_longlong);
    fn int8_linear(qx: *const c_void, qw: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, m: usize, n: usize, k: usize) => tandem_igpu_int8_linear(qx, qw, xs, ws, out, m as c_int, n as c_int, k as c_int);
    fn int8_linear_ld(qx: *const c_void, qw: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, m: usize, n: usize, k: usize, out_ld: usize) => tandem_igpu_int8_linear_ld(qx, qw, xs, ws, out, m as c_int, n as c_int, k as c_int, out_ld as c_longlong, k as c_longlong, std::ptr::null_mut(), 0, 0);
    fn int8_linear_vt(qx: *const c_void, qw: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, m: usize, n: usize, k: usize, out_ld: usize, vt: *mut c_void, v_start: usize, vt_tiles: usize) => tandem_igpu_int8_linear_ld(qx, qw, xs, ws, out, m as c_int, n as c_int, k as c_int, out_ld as c_longlong, k as c_longlong, vt, v_start as c_int, vt_tiles as c_int);
    fn int8_linear_vt_ald(qx: *const c_void, qw: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, m: usize, n: usize, k: usize, out_ld: usize, a_ld: usize, vt: *mut c_void, v_start: usize, vt_tiles: usize) => tandem_igpu_int8_linear_ld(qx, qw, xs, ws, out, m as c_int, n as c_int, k as c_int, out_ld as c_longlong, a_ld as c_longlong, vt, v_start as c_int, vt_tiles as c_int);
    fn modulate_rmsnorm(x: *const c_void, w: *const c_void, shift: *const c_void, scale: *const c_void, idx: *const c_void, out: *mut c_void, rows: usize, cols: usize, eps: f32) => tandem_igpu_modulate_rmsnorm(x, w, shift, scale, idx, out, rows as c_int, cols as c_int, eps);
    fn rmsnorm(x: *const c_void, w: *const c_void, out: *mut c_void, rows: usize, cols: usize, eps: f32) => tandem_igpu_rmsnorm(x, w, out, rows as c_int, cols as c_int, eps);
    fn gate_residual(x: *const c_void, gate: *const c_void, other: *const c_void, idx: *const c_void, out: *mut c_void, rows: usize, cols: usize) => tandem_igpu_gate_residual(x, gate, other, idx, out, rows as c_int, cols as c_int);
    fn gate_residual_split(x: *const c_void, gate: *const c_void, other_a: *const c_void, xs: *const c_void, other_b: *const c_void, ws: *const c_void, idx: *const c_void, out: *mut c_void, rows: usize, cols: usize, split: usize) => tandem_igpu_gate_residual_split(x, gate, other_a, xs, other_b, ws, idx, out, rows as c_int, cols as c_int, split as c_int);
    fn silu_mul(hidden: *const c_void, out: *mut c_void, rows: usize, half: usize) => tandem_igpu_silu_mul(hidden, out, rows as c_int, half as c_int);
    fn silu_mul_split(hidden_a: *const c_void, hidden_b: *const c_void, xs: *const c_void, ws: *const c_void, out: *mut c_void, rows: usize, half: usize, ld_a: usize, ld_b: usize, split: usize) => tandem_igpu_silu_mul_split(hidden_a, hidden_b, xs, ws, out, rows as c_int, half as c_int, ld_a as c_longlong, ld_b as c_longlong, split as c_int);
    fn modulate_rotq(x: *const c_void, w: *const c_void, shift: *const c_void, scale: *const c_void, idx: *const c_void, qx: *mut c_void, xs: *mut c_void, rows: usize, cols: usize, eps: f32) => tandem_igpu_modulate_rotq(x, w, shift, scale, idx, qx, xs, rows as c_int, cols as c_int, eps);
    fn gate_modulate_rotq(x_prev: *const c_void, gate: *const c_void, other_a: *const c_void, xs_in: *const c_void, other_b: *const c_void, ws: *const c_void, idx: *const c_void, w: *const c_void, shift: *const c_void, scale: *const c_void, x_out: *mut c_void, qx: *mut c_void, xs_out: *mut c_void, rows: usize, cols: usize, eps: f32, split: usize) => tandem_igpu_gate_modulate_rotq(x_prev, gate, other_a, xs_in, other_b, ws, idx, w, shift, scale, x_out, qx, xs_out, rows as c_int, cols as c_int, eps, split as c_int);
    fn silu_mul_rotq(hidden_a: *const c_void, hidden_b: *const c_void, xs_in: *const c_void, ws: *const c_void, qx: *mut c_void, xs_out: *mut c_void, rows: usize, half: usize, ld_a: usize, ld_b: usize, split: usize) => tandem_igpu_silu_mul_rotq(hidden_a, hidden_b, xs_in, ws, qx, xs_out, rows as c_int, half as c_int, ld_a as c_longlong, ld_b as c_longlong, split as c_int);
    fn silu_mul_rotq_ld(hidden_a: *const c_void, hidden_b: *const c_void, xs_in: *const c_void, ws: *const c_void, qx: *mut c_void, xs_out: *mut c_void, rows: usize, half: usize, ld_a: usize, ld_b: usize, split: usize, q_ld: usize) => tandem_igpu_silu_mul_rotq_ld(hidden_a, hidden_b, xs_in, ws, qx, xs_out, rows as c_int, half as c_int, ld_a as c_longlong, ld_b as c_longlong, split as c_int, q_ld as c_longlong);
    fn silu_mul_rotq_ld2(hidden_a: *const c_void, hidden_b: *const c_void, hidden_c: *const c_void, xs_in: *const c_void, ws: *const c_void, qx: *mut c_void, xs_out: *mut c_void, rows: usize, half: usize, ld_a: usize, ld_b: usize, ld_c: usize, split: usize, split_c: usize, q_ld: usize) => tandem_igpu_silu_mul_rotq_ld2(hidden_a, hidden_b, hidden_c, xs_in, ws, qx, xs_out, rows as c_int, half as c_int, ld_a as c_longlong, ld_b as c_longlong, ld_c as c_longlong, split as c_int, split_c as c_int, q_ld as c_longlong);
    fn qk_norm_rope(qkv: *mut c_void, q_norm: *const c_void, k_norm: *const c_void, cos_sin: *const c_void, rows: usize, heads: usize, inner: usize, eps: f32, do_rope: bool) => tandem_igpu_qk_norm_rope(qkv, q_norm, k_norm, cos_sin, rows as c_int, heads as c_int, inner as c_int, eps, do_rope as c_int);
    fn qk_norm_rope_split(qkv_a: *mut c_void, qkv_b: *mut c_void, xs: *const c_void, ws: *const c_void, q_norm: *const c_void, k_norm: *const c_void, cos_sin: *const c_void, rows: usize, heads: usize, inner: usize, eps: f32, do_rope: bool, ld_a: usize, ld_b: usize, split: usize) => tandem_igpu_qk_norm_rope_split(qkv_a, qkv_b, xs, ws, q_norm, k_norm, cos_sin, rows as c_int, heads as c_int, inner as c_int, eps, do_rope as c_int, ld_a as c_longlong, ld_b as c_longlong, split as c_int);
    fn v_transpose(qkv: *const c_void, vt: *mut c_void, rows: usize, heads: usize, ld: usize, v_offset: usize) => tandem_igpu_v_transpose(qkv, vt, rows as c_int, heads as c_int, ld as c_int, v_offset as c_int);
    fn attention_packed(qkv: *const c_void, vt: *const c_void, out: *mut c_void, tile_desc: *const c_void, num_tiles: usize, heads: usize, ld: usize, out_stride: usize, k_offset: usize, v_offset: usize, vt_tiles: usize) => tandem_igpu_attention_packed(qkv, vt, out, tile_desc, num_tiles as c_int, heads as c_int, ld as c_int, out_stride as c_int, k_offset as c_int, v_offset as c_int, vt_tiles as c_int);
    fn bf16_linear(a: *const c_void, w: *const c_void, bias: *const c_void, out: *mut c_void, m: usize, n: usize, k: usize) => tandem_igpu_bf16_linear(a, w, bias, out, m as c_int, n as c_int, k as c_int);
    fn bf16_linear_tw(a: *const c_void, wt: *const c_void, bias: *const c_void, out: *mut c_void, m: usize, n: usize, k: usize) => tandem_igpu_bf16_linear_tw(a, wt, bias, out, m as c_int, n as c_int, k as c_int);
    fn vae_qkv_rope(qkv: *const c_void, cos_t: *const c_void, sin_t: *const c_void, q: *mut c_void, k: *mut c_void, v: *mut c_void, s: usize, heads: usize, eps: f32) => tandem_igpu_vae_qkv_rope(qkv, cos_t, sin_t, q, k, v, s as c_int, heads as c_int, eps);
    fn vae_attention(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, s: usize, heads: usize, batch: usize) => tandem_igpu_vae_attention(q, k, v, out, s as c_int, heads as c_int, batch as c_int);
    fn scale_residual(x: *const c_void, o: *const c_void, scale: *const c_void, out: *mut c_void, rows: usize, cols: usize) => tandem_igpu_scale_residual(x, o, scale, out, rows as c_int, cols as c_int);
    fn layernorm(x: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void, rows: usize, cols: usize, eps: f32) => tandem_igpu_layernorm(x, w, b, out, rows as c_int, cols as c_int, eps);
    fn f32_linear(a: *const c_void, a_bf16: bool, w: *const c_void, w_bf16: bool, bias: *const c_void, out: *mut c_void, out_bf16: bool, m: usize, n: usize, k: usize) => tandem_igpu_f32_linear(a, a_bf16 as c_int, w, w_bf16 as c_int, bias, out, out_bf16 as c_int, m as c_int, n as c_int, k as c_int);
    fn add_bf16(a: *const c_void, b: *const c_void, out: *mut c_void, n: usize) => tandem_igpu_add_bf16(a, b, out, n as i64);
    fn adaln_all(input: *const c_void, w: *const c_void, b: *const c_void, out: *mut c_void, n_blocks: usize) => tandem_igpu_adaln_all(input, w, b, out, n_blocks as c_int);
    fn te_qk_norm_rope(q: *mut c_void, k: *mut c_void, q_norm: *const c_void, k_norm: *const c_void, cos_t: *const c_void, sin_t: *const c_void, rows: usize, heads: usize, kv_heads: usize, eps: f32) => tandem_igpu_te_qk_norm_rope(q, k, q_norm, k_norm, cos_t, sin_t, rows as c_int, heads as c_int, kv_heads as c_int, eps);
    fn te_attention_causal_gqa(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, rows: usize, heads: usize, kv_heads: usize) => tandem_igpu_te_attention_causal_gqa(q, k, v, out, rows as c_int, heads as c_int, kv_heads as c_int);
    fn te_swiglu(gate: *const c_void, up: *const c_void, out: *mut c_void, rows: usize, cols: usize) => tandem_igpu_te_swiglu(gate, up, out, rows as c_int, cols as c_int);
}
impl IgpuContext {
    /// Blocks until all queued work on this context's stream completes.
    pub fn sync(&self) -> Result<(), String> {
        let rc = unsafe { tandem_igpu_sync(self.ptr) };
        if rc != 0 { Err(format!("tandem_igpu_sync rc={rc}: {}", last_error())) } else { Ok(()) } }
    /// Pins a host range (e.g. an mmap'd aligned checkpoint) for iGPU access.
    pub fn host_register(&self, ptr: *mut c_void, bytes: usize) -> Result<(), String> {
        let rc = unsafe { tandem_igpu_host_register(ptr, bytes) };
        if rc != 0 { Err(format!("tandem_igpu_host_register rc={rc}: {}", last_error())) } else { Ok(()) }
    }
    pub fn host_unregister(&self, ptr: *mut c_void) -> Result<(), String> {
        let rc = unsafe { tandem_igpu_host_unregister(ptr) };
        if rc != 0 { Err(format!("tandem_igpu_host_unregister rc={rc}: {}", last_error())) } else { Ok(()) }
    }
    pub fn create() -> Result<Self, String> {
        let mut err = [0 as c_char; 512];
        let ptr = unsafe { tandem_igpu_create(err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            err[err.len() - 1] = 0;
            return Err(format!("tandem_igpu_create: {}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy())); }
        Ok(Self { ptr })
    }
    fn alloc_impl(&self, bytes: usize, raw: bool) -> Result<IgpuBuffer<'_>, String> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { if raw { tandem_igpu_alloc_raw(self.ptr, bytes, &mut p) } else { tandem_igpu_alloc(self.ptr, bytes, &mut p) } };
        if rc != 0 || p.is_null() {
            return Err(format!("tandem_igpu_alloc({bytes}) rc={rc}: {}", last_error())); }
        Ok(IgpuBuffer { ctx: self, ptr: p, bytes, device: false, owned: true })
    }
    /// Zeroed hipHostMalloc buffer (visible to the iGPU and, via userptr BOs, the NPU).
    pub fn alloc(&self, bytes: usize) -> Result<IgpuBuffer<'_>, String> { self.alloc_impl(bytes, false) }
    /// Uninitialized pinned buffer, for data overwritten right after allocation.
    pub fn alloc_uninit(&self, bytes: usize) -> Result<IgpuBuffer<'_>, String> { self.alloc_impl(bytes, true) }
    /// Device-local (hipMalloc) buffer; not host-accessible, use copy_h2d/d2h.
    pub fn alloc_device(&self, bytes: usize) -> Result<IgpuBuffer<'_>, String> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { tandem_igpu_alloc_dev(self.ptr, bytes, &mut p) };
        if rc != 0 || p.is_null() {
            return Err(format!("tandem_igpu_alloc_dev({bytes}) rc={rc}: {}", last_error())); }
        Ok(IgpuBuffer { ctx: self, ptr: p, bytes, device: true, owned: true })
    }
}
impl Drop for IgpuContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { tandem_igpu_destroy(self.ptr) };
            self.ptr = ptr::null_mut(); } }
}
pub struct IgpuBuffer<'a> {
    ctx: &'a IgpuContext,
    ptr: *mut c_void,
    bytes: usize,
    device: bool,
    owned: bool,
}
impl<'a> IgpuBuffer<'a> {
    /// Non-owning view over externally managed memory (e.g. a pinned mmap region).
    pub fn from_raw(ctx: &'a IgpuContext, ptr: *mut c_void, bytes: usize) -> IgpuBuffer<'a> {
        IgpuBuffer { ctx, ptr, bytes, device: false, owned: false }
    }
    pub fn as_ptr(&self) -> *mut c_void { self.ptr }
    pub fn bytes(&self) -> usize { self.bytes }
    pub fn is_device(&self) -> bool { self.device }
    fn assert_host(&self) {
        assert!(!self.device, "host-side slice access on a device-only buffer (use copy_h2d/copy_d2h)"); }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.assert_host();
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) } }
    pub fn as_slice(&self) -> &[u8] {
        self.assert_host();
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) } }
    fn view<T>(&self, size: usize) -> &[T] {
        self.assert_host();
        assert_eq!(self.bytes % size, 0, "buffer size {} not a multiple of {size}", self.bytes);
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.bytes / size) } }
    fn view_mut<T>(&mut self, size: usize) -> &mut [T] {
        self.assert_host();
        assert_eq!(self.bytes % size, 0, "buffer size {} not a multiple of {size}", self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.bytes / size) } }
    pub fn as_u16(&self) -> &[u16] { self.view(2) }
    pub fn as_u16_mut(&mut self) -> &mut [u16] { self.view_mut(2) }
    pub fn as_f32(&self) -> &[f32] { self.view(4) }
    pub fn as_f32_mut(&mut self) -> &mut [f32] { self.view_mut(4) }
    pub fn as_i32(&self) -> &[i32] { self.view(4) }
    pub fn as_i32_mut(&mut self) -> &mut [i32] { self.view_mut(4) }
}
impl<'a> Drop for IgpuBuffer<'a> {
    fn drop(&mut self) {
        if self.owned && !self.ptr.is_null() {
            unsafe {
                if self.device { tandem_igpu_free_dev(self.ctx.ptr, self.ptr) } else { tandem_igpu_free(self.ctx.ptr, self.ptr) }
            };
            self.ptr = ptr::null_mut(); } }
}
