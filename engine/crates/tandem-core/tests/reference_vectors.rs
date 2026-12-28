//! Cross-check tandem-core against Python reference vectors in `engine/testdata/`.
use std::fs;
use std::path::PathBuf;
use tandem_core::format::{pack_b_i8_ws, packed_b_size, rotate_quantize_activation, rotate_quantize_weight_bf16};
fn testdata(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(name);
    fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}
fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn check_scales(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let max_rel = got.iter().zip(want).map(|(g, w)| (g - w).abs() / w.abs().max(1e-30)).fold(0f32, f32::max);
    assert!(max_rel < 1e-5, "scale max rel diff {max_rel}");
}
fn check_quant(got: &[i8], want: &[i8], what: &str) {
    assert_eq!(got.len(), want.len());
    let diffs: Vec<i32> = got.iter().zip(want).map(|(&g, &w)| g as i32 - w as i32).filter(|&d| d != 0).collect();
    assert!(diffs.is_empty(), "{what} quant differs in {}/{} elements", diffs.len(), got.len());
}
const N: usize = 128;
const K: usize = 512;
const M: usize = 8;
#[test]
fn weight_rotation_and_quant_match_python() {
    let (qw, ws) = rotate_quantize_weight_bf16(&u16s(&testdata("w_bf16.bin")), N, K);
    check_scales(&ws, &f32s(&testdata("w_ws.bin")));
    check_quant(&qw, &testdata("w_q.bin").into_iter().map(|b| b as i8).collect::<Vec<_>>(), "weight");
}
#[test]
fn activation_rotation_and_quant_match_python() {
    let xf: Vec<f32> = u16s(&testdata("x_bf16.bin")).iter().map(|&b| tandem_core::bf16::bf16_to_f32(b)).collect();
    let (qx, xs) = rotate_quantize_activation(&xf, M, K);
    check_scales(&xs, &f32s(&testdata("x_xs.bin")));
    check_quant(&qx, &testdata("x_q.bin").into_iter().map(|b| b as i8).collect::<Vec<_>>(), "activation");
}
#[test]
fn packed_b_matches_python_exactly() {
    let qw: Vec<i8> = testdata("w_q.bin").into_iter().map(|b| b as i8).collect();
    let packed = pack_b_i8_ws(&qw, &f32s(&testdata("w_ws.bin")), N, K, 256, 64, 8, 8, 128);
    assert_eq!(packed.len(), packed_b_size(K, N, 256, 64, 128), "packed size");
    assert!(packed == testdata("packed_b.bin"), "packed B bytes differ from Python reference");
}
