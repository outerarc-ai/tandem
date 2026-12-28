//! Minimal bf16 conversion helpers (round-to-nearest-even, torch-compatible).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040; }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
/// Round an f32 through bf16 and back, i.e. `bf16(x)` in f32 arithmetic.
#[inline]
pub fn round_bf16(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_exact() {
        for &v in &[0.0f32, 1.0, -2.5, 0.125, 65536.0, 1.0 / 1024.0] {
            let b = f32_to_bf16(v);
            assert_eq!(bf16_to_f32(b), v); } }
    #[test]
    fn rounds_to_nearest_even() {
        let half = f32::from_bits(0x3F80_8000);
        assert_eq!(f32_to_bf16(half), 0x3F80);
        let half2 = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16(half2), 0x3F82); }
}
