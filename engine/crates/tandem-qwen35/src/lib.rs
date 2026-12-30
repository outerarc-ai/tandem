//! Rust bindings for the Tandem Qwen3.5-35B-A3B W8A8 HIP engine (gfx1151).
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int, c_void};

extern "C" {
    fn tandem_qwen35_create(model_dir: *const c_char, max_seq: c_int, err: *mut c_char, errlen: c_int) -> *mut c_void;
    fn tandem_qwen35_destroy(handle: *mut c_void);
    fn tandem_qwen35_generate(handle: *mut c_void, ids: *const c_int, n_in: c_int, n_new: c_int,
                              out_ids: *mut c_int, metrics: *mut c_double) -> c_int;
    fn tandem_qwen35_backend() -> *const c_char;
}

pub struct Engine {
    handle: *mut c_void,
}

impl Engine {
    pub fn new(model_dir: &str, max_seq: usize) -> Result<Self, String> {
        let cdir = CString::new(model_dir).map_err(|_| "bad model dir".to_string())?;
        let mut err = [0i8; 1024];
        let handle = unsafe {
            tandem_qwen35_create(cdir.as_ptr(), max_seq as c_int, err.as_mut_ptr() as *mut c_char, err.len() as c_int)
        };
        if handle.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
            return Err(format!("tandem_qwen35_create failed: {msg}"));
        }
        Ok(Self { handle })
    }

    pub fn generate(&self, ids: &[i32], new_tokens: usize) -> Result<(Vec<i32>, [f64; 3]), String> {
        let mut out = vec![0i32; new_tokens];
        let mut metrics = [0f64; 3];
        let rc = unsafe {
            tandem_qwen35_generate(self.handle, ids.as_ptr(), ids.len() as c_int, new_tokens as c_int,
                                   out.as_mut_ptr(), metrics.as_mut_ptr())
        };
        if rc != 0 {
            return Err(format!("tandem_qwen35_generate failed rc={rc}"));
        }
        Ok((out, metrics))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { tandem_qwen35_destroy(self.handle) };
    }
}

pub fn backend() -> String {
    unsafe { CStr::from_ptr(tandem_qwen35_backend()) }.to_string_lossy().into_owned()
}
