//! Qwen2 byte-level BPE tokenizer (text-only, `add_special_tokens=False`):
//! NFC normalize -> Split regex -> ByteLevel mapping -> BPE merges.
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;
use crate::safetensors::{json_num, json_object, parse_json};
const SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub struct Qwen2Tokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    byte_encoder: [char; 256],
    regex: Regex,
}
fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256usize {
        if matches!(b as u16, 33..=126 | 161..=172 | 174..=255) {
            table[b] = b as u8 as char;
        } else {
            table[b] = char::from_u32(256 + n).expect("valid bmp char");
            n += 1; } }
    table
}
impl Qwen2Tokenizer {
    pub fn load(vocab_json: &str, merges_txt: &str) -> Result<Self, String> {
        let vocab_val = parse_json(vocab_json)?;
        let obj = json_object(&vocab_val).ok_or("vocab.json is not an object")?;
        let mut vocab = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            let id = json_num(v).ok_or_else(|| format!("vocab[{k:?}] is not a number"))?;
            if id < 0.0 || id.fract() != 0.0 || id > u32::MAX as f64 {
                return Err(format!("vocab[{k:?}] id {id} is not a u32")); }
            vocab.insert(k.clone(), id as u32); }
        let mut merges = HashMap::with_capacity(151387);
        for (rank, line) in merges_txt.lines().enumerate() {
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() || line.starts_with("#version") {
                continue; }
            let mut parts = line.split(' ');
            let (a, b) = (parts.next().ok_or("bad merge line")?, parts.next().ok_or("bad merge line")?);
            if parts.next().is_some() {
                return Err(format!("bad merge line: {line:?}")); }
            merges.insert((a.to_string(), b.to_string()), rank as u32); }
        Ok(Self { vocab, merges, byte_encoder: bytes_to_unicode(), regex: Regex::new(SPLIT_PATTERN).map_err(|e| format!("regex: {e}"))? })
    }
    pub fn from_files(vocab_path: impl AsRef<Path>, merges_path: impl AsRef<Path>) -> Result<Self, String> {
        let read = |p: &Path| fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()));
        Self::load(&read(vocab_path.as_ref())?, &read(merges_path.as_ref())?)
    }
    fn bpe(&self, piece: &str) -> Result<Vec<u32>, String> {
        let mut symbols: Vec<String> = piece.bytes().map(|b| self.byte_encoder[b as usize].to_string()).collect();
        while symbols.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&r) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i)); } } }
            let Some((_, idx)) = best else { break };
            let (pa, pb) = (symbols[idx].clone(), symbols[idx + 1].clone());
            let mut next = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == pa && symbols[i + 1] == pb {
                    next.push(format!("{pa}{pb}"));
                    i += 2;
                } else {
                    next.push(symbols[i].clone());
                    i += 1; } }
            symbols = next; }
        symbols.iter().map(|s| self.vocab.get(s).copied().ok_or_else(|| format!("token not in vocab: {s:?}"))).collect()
    }
    /// Tokenize `text` without adding special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let norm: String = text.nfc().collect();
        let mut ids = Vec::new();
        for m in self.regex.find_iter(&norm) {
            ids.extend(self.bpe(m.map_err(|e| format!("regex match: {e}"))?.as_str())?); }
        Ok(ids)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_encoder_covers_all_bytes() {
        let t = bytes_to_unicode();
        let seen: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(seen.len(), 256);
        assert_eq!((t[b'A' as usize], t[0x20]), ('A', '\u{0120}')); }
}
