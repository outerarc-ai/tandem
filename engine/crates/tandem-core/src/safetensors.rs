//! Minimal safetensors reader (header JSON + lazy positional reads).
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::Path;
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub begin: u64,
    pub end: u64,
}
pub struct SafeTensors {
    file: File,
    data_start: u64,
    tensors: HashMap<String, TensorInfo>,
}
fn dtype_bytes(d: &str) -> Option<usize> {
    Some(match d {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}
fn nonneg(v: &Json, name: &str) -> Result<u64, String> {
    match v {
        Json::Num(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= u64::MAX as f64 => Ok(*n as u64),
        _ => Err(format!("tensor {name}: shape/offset is not a non-negative integer")),
    }
}
impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let err = |what: &str, e: &dyn std::fmt::Display| format!("{what} {}: {e}", path.display());
        let mut f = File::open(path).map_err(|e| err("open", &e))?;
        let file_len = f.metadata().map_err(|e| err("stat", &e))?.len();
        if file_len < 8 { return Err(format!("{}: file too short for safetensors", path.display())); }
        let mut lb = [0u8; 8];
        f.read_exact(&mut lb).map_err(|e| err("read header len", &e))?;
        let header_len = u64::from_le_bytes(lb);
        if header_len > file_len - 8 {
            return Err(format!("{}: header length {header_len} exceeds file size {file_len}", path.display())); }
        let mut header = vec![0u8; header_len as usize];
        f.read_exact(&mut header).map_err(|e| err("read header", &e))?;
        let text = String::from_utf8(header).map_err(|e| format!("header utf8: {e}"))?;
        let Json::Object(obj) = parse_json(&text)? else { return Err("safetensors header is not a JSON object".into()) };
        let (data_start, data_len) = (8 + header_len, file_len - 8 - header_len);
        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, v) in obj {
            if name == "__metadata__" { continue; }
            let Json::Object(m) = v else { return Err(format!("tensor {name} entry is not an object")) };
            let miss = |what: &str| format!("tensor {name} missing {what}");
            let dtype = match jget(&m, "dtype") { Some(Json::Str(s)) => s.clone(), _ => return Err(miss("dtype")) };
            let shape = match jget(&m, "shape") {
                Some(Json::Array(a)) => a.iter().map(|x| nonneg(x, &name).map(|v| v as usize)).collect::<Result<Vec<_>, _>>()?,
                _ => return Err(miss("shape")),
            };
            let (begin, end) = match jget(&m, "data_offsets") {
                Some(Json::Array(a)) if a.len() == 2 => (nonneg(&a[0], &name)?, nonneg(&a[1], &name)?),
                _ => return Err(miss("data_offsets")),
            };
            if end < begin || end > data_len {
                return Err(format!("tensor {name}: offsets [{begin}, {end}) outside data section of {data_len} bytes")); }
            if let Some(size) = dtype_bytes(&dtype) {
                let elems = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d as u64)).ok_or_else(|| format!("tensor {name}: shape overflow"))?;
                let want = elems.checked_mul(size as u64).ok_or_else(|| format!("tensor {name}: byte size overflow"))?;
                if want != end - begin {
                    return Err(format!("tensor {name}: {dtype} shape {shape:?} implies {want} bytes, data_offsets span {}", end - begin)); } }
            if tensors.insert(name.clone(), TensorInfo { dtype, shape, begin, end }).is_some() {
                return Err(format!("duplicate tensor entry: {name}")); } }
        Ok(Self { file: f, data_start, tensors })
    }
    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors.get(name).ok_or_else(|| format!("tensor not found: {name}"))
    }
    /// Byte offset of the data section in the file (8 + header length).
    pub fn data_start(&self) -> u64 { self.data_start }
    /// Positional read: safe to share one `SafeTensors` across threads.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<(), String> {
        let t = self.info(name)?;
        let total = (t.end - t.begin) as usize;
        if dst.len() != total { return Err(format!("{name}: destination {} bytes != tensor bytes {total}", dst.len())); }
        self.file.read_exact_at(dst, self.data_start + t.begin).map_err(|e| format!("read {name} ({total} bytes): {e}"))
    }
    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>, String> {
        let t = self.info(name)?;
        let mut buf = vec![0u8; (t.end - t.begin) as usize];
        self.read_into(name, &mut buf)?;
        Ok(buf)
    }
    pub fn read_raw_range(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>, String> {
        let t = self.info(name)?;
        let total = (t.end - t.begin) as usize;
        let end = offset.checked_add(len).ok_or_else(|| format!("{name}: range offset {offset} + len {len} overflows"))?;
        if end > total { return Err(format!("{name}: range [{offset}, {end}) exceeds tensor bytes {total}")); }
        let mut buf = vec![0u8; len];
        self.file.read_exact_at(&mut buf, self.data_start + t.begin + offset as u64).map_err(|e| format!("read {name} ({len} bytes): {e}"))?;
        Ok(buf)
    }
    pub fn read_i8(&self, name: &str) -> Result<Vec<i8>, String> {
        Ok(self.read_raw(name)?.into_iter().map(|b| b as i8).collect())
    }
    fn read_dtype(&self, name: &str, dtype: &str) -> Result<Vec<u8>, String> {
        let info = self.info(name)?;
        if info.dtype != dtype { return Err(format!("{name}: expected {dtype}, got {}", info.dtype)); }
        self.read_raw(name)
    }
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.read_dtype(name, "F32")?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    pub fn read_f16_as_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.read_dtype(name, "F16")?.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
    pub fn read_bf16_bits(&self, name: &str) -> Result<Vec<u16>, String> {
        Ok(self.read_dtype(name, "BF16")?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }
    pub fn read_bf16_as_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.read_bf16_bits(name)?.into_iter().map(crate::bf16::bf16_to_f32).collect())
    }
}
/// IEEE 754 binary16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, frac) = (((h >> 15) & 1) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let (mut f, mut e) = (frac, -14i32);
            while (f & 0x400) == 0 { f <<= 1; e -= 1; }
            (sign << 31) | (((e + 127) as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
fn jget<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}
pub(crate) enum Json { Null, Bool, Num(f64), Str(String), Array(Vec<Json>), Object(Vec<(String, Json)>) }
pub(crate) fn parse_json(text: &str) -> Result<Json, String> { JsonParser { s: text.as_bytes(), i: 0 }.parse() }
pub(crate) fn json_object(v: &Json) -> Option<&[(String, Json)]> {
    match v { Json::Object(m) => Some(m), _ => None }
}
pub(crate) fn json_num(v: &Json) -> Option<f64> {
    match v { Json::Num(n) => Some(*n), _ => None }
}
struct JsonParser<'a> { s: &'a [u8], i: usize }
impl<'a> JsonParser<'a> {
    fn parse(&mut self) -> Result<Json, String> {
        let v = self.value()?;
        self.ws();
        if self.i != self.s.len() { return Err(format!("trailing JSON at byte {}", self.i)); }
        Ok(v)
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') { self.i += 1; } }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.s.get(self.i) == Some(&c) { self.i += 1; Ok(()) } else { Err(format!("expected '{}' at byte {}", c as char, self.i)) } }
    fn list<T>(&mut self, close: u8, mut f: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        let mut out = Vec::new();
        self.ws();
        if self.s.get(self.i) == Some(&close) { self.i += 1; return Ok(out); }
        loop {
            out.push(f(self)?);
            self.ws();
            if self.s.get(self.i) == Some(&b',') { self.i += 1; continue; }
            self.expect(close)?;
            return Ok(out); } }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.s.get(self.i) {
            None => Err("unexpected end of JSON".into()),
            Some(b'{') => {
                self.expect(b'{')?;
                Ok(Json::Object(self.list(b'}', |p| { p.ws(); let k = p.string()?; p.expect(b':')?; Ok((k, p.value()?)) })?))
            }
            Some(b'[') => { self.expect(b'[')?; Ok(Json::Array(self.list(b']', |p| p.value())?)) }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.lit(b"true").map(|_| Json::Bool),
            Some(b'f') => self.lit(b"false").map(|_| Json::Bool),
            Some(b'n') => self.lit(b"null").map(|_| Json::Null),
            Some(_) => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') { self.i += 1; }
                let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
                Ok(Json::Num(text.parse().map_err(|e| format!("bad number '{text}': {e}"))?))
            } } }
    fn lit(&mut self, word: &[u8]) -> Result<(), String> {
        if self.s[self.i..].starts_with(word) { self.i += word.len(); Ok(()) } else { Err(format!("bad literal at byte {}", self.i)) } }
    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|e| format!("json utf8: {e}")),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or("unterminated escape")?;
                    self.i += 1;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let hex = self.s.get(self.i..self.i + 4).ok_or("short \\u escape")?;
                            let cp = u32::from_str_radix(std::str::from_utf8(hex).map_err(|e| e.to_string())?, 16).map_err(|e| format!("bad \\u escape: {e}"))?;
                            self.i += 4;
                            out.extend_from_slice(char::from_u32(cp).unwrap_or('\u{fffd}').encode_utf8(&mut [0u8; 4]).as_bytes()); }
                        other => out.push(other),
                    } }
                other => out.push(other),
            } }
        Err("unterminated string".into())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_values() {
        assert_eq!((f16_to_f32(0x3C00), f16_to_f32(0xBC00), f16_to_f32(0x0000), f16_to_f32(0x7BFF)), (1.0, -1.0, 0.0, 65504.0));
        assert!((f16_to_f32(0x0001) - 5.9604645e-8).abs() < 1e-12);
        assert!((f16_to_f32(0x3555) - 0.33325195).abs() < 1e-7); }
    #[test]
    fn reads_tiny_safetensors() {
        let dir = std::env::temp_dir().join("h3_safetensors_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        for v in [1.0f32, 2.0, 3.0, 4.0] { bytes.extend_from_slice(&v.to_le_bytes()); }
        std::fs::write(&path, bytes).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!((st.info("a").unwrap().shape.clone(), st.read_f32("a").unwrap(), st.info("missing").is_err()), (vec![2, 2], vec![1.0, 2.0, 3.0, 4.0], true)); }
}
