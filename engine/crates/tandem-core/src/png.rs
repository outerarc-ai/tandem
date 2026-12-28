//! Minimal RGB8 PNG writer (zlib stream with stored deflate blocks).
use std::fs::File;
use std::io::Write;
use std::path::Path;
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 }; }
        *slot = c; }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8); }
    crc ^ 0xFFFF_FFFF
}
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521; }
    (b << 16) | a
}
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut pos = 0usize;
    loop {
        let len = (data.len() - pos).min(65535);
        let last = pos + len == data.len();
        out.push(if last { 0x01 } else { 0x00 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&data[pos..pos + len]);
        pos += len;
        if last {
            break; } }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}
fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}
/// Write `rgb` (row-major, 3 bytes per pixel) as an 8-bit RGB PNG.
pub fn write_rgb_png(path: impl AsRef<Path>, width: usize, height: usize, rgb: &[u8]) -> Result<(), String> {
    if width == 0 || height == 0 || width > 0xFFFF_FFFF || height > 0xFFFF_FFFF {
        return Err(format!("write_rgb_png: invalid size {width}x{height}")); }
    let expect = width.checked_mul(height).and_then(|p| p.checked_mul(3)).ok_or_else(|| format!("write_rgb_png: size {width}x{height} overflows"))?;
    if rgb.len() != expect {
        return Err(format!("write_rgb_png: rgb len {} != {width}*{height}*3", rgb.len())); }
    let mut scanlines = Vec::with_capacity((width * 3 + 1) * height);
    for y in 0..height {
        scanlines.push(0u8);
        scanlines.extend_from_slice(&rgb[y * width * 3..(y + 1) * width * 3]); }
    let zdata = zlib_stored(&scanlines);
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &zdata);
    write_chunk(&mut out, b"IEND", &[]);
    File::create(path.as_ref()).and_then(|mut f| f.write_all(&out)).map_err(|e| format!("write {}: {e}", path.as_ref().display()))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crc_and_adler_known_values() {
        assert_eq!((crc32(b"123456789"), adler32(b"Wikipedia")), (0xCBF4_3926, 0x11E6_0398)); }
    #[test]
    fn writes_small_png() {
        let dir = std::env::temp_dir().join("h3_png_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.png");
        write_rgb_png(&path, 2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        assert!(bytes.windows(4).any(|w| w == b"IDAT") && bytes.windows(4).any(|w| w == b"IEND")); }
}
