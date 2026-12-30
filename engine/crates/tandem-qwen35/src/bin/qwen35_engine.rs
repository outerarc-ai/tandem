use std::env;
use std::fs;
use tandem_qwen35::{backend, Engine};

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut model = "/models/Qwen3.5-35B-A3B-W8A8".to_string();
    let mut max_seq: usize = 10240;
    let mut max_new: usize = 64;
    let mut warmup: usize = 1;
    let mut iters: usize = 1;
    let mut ids: Vec<i32> = Vec::new();
    let mut out_json: Option<String> = None;
    let mut tokens_out: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { model = args[i + 1].clone(); i += 2; }
            "--max-seq" => { max_seq = args[i + 1].parse().unwrap(); i += 2; }
            "--max-new" => { max_new = args[i + 1].parse().unwrap(); i += 2; }
            "--warmup" => { warmup = args[i + 1].parse().unwrap(); i += 2; }
            "--iters" => { iters = args[i + 1].parse().unwrap(); i += 2; }
            "--ids" => {
                for s in args[i + 1].split(|c: char| c == ',' || c.is_whitespace()) {
                    if !s.is_empty() { ids.push(s.parse().unwrap()); }
                }
                i += 2;
            }
            "--ids-file" => {
                let txt = fs::read_to_string(&args[i + 1]).expect("read ids file");
                for s in txt.split(|c: char| c == ',' || c.is_whitespace()) {
                    if !s.is_empty() { ids.push(s.parse().unwrap()); }
                }
                i += 2;
            }
            "--out-json" => { out_json = Some(args[i + 1].clone()); i += 2; }
            "--tokens-out" => { tokens_out = Some(args[i + 1].clone()); i += 2; }
            other => { eprintln!("unknown arg: {other}"); std::process::exit(2); }
        }
    }
    if ids.is_empty() {
        eprintln!("no input ids");
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    let engine = Engine::new(&model, max_seq).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
    let init_s = t0.elapsed().as_secs_f64();
    eprintln!("[tandem-qwen35] backend={} model={} max_seq={} init={:.2}s prompt_tokens={}",
              backend(), model, max_seq, init_s, ids.len());

    let mut pre_ms = Vec::new();
    let mut dec_tok_s = Vec::new();
    let mut last_tokens = Vec::new();
    let mut iter_desc: Vec<String> = Vec::new();
    for it in 0..(warmup + iters) {
        let (tokens, m) = engine.generate(&ids, max_new).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1); });
        let pre = m[0];
        let dec = m[1];
        let n_dec = m[2];
        let toks_s = if n_dec > 0.0 && dec > 0.0 { n_dec / (dec / 1000.0) } else { 0.0 };
        let is_measured = it >= warmup;
        if is_measured {
            pre_ms.push(pre);
            dec_tok_s.push(toks_s);
            let tok_str: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
            iter_desc.push(format!(
                "{{\"prefill_ms\": {:.3}, \"ttft_ms\": {:.3}, \"decode_ms\": {:.3}, \"decode_steps\": {:.0}, \"decode_tok_s\": {:.3}, \"tokens\": [{}]}}",
                pre, pre, dec, n_dec, toks_s, tok_str.join(", ")
            ));
            last_tokens = tokens;
        }
        eprintln!("[tandem-qwen35] iter {} prefill={:.2}ms decode_tok_s={:.2} (steps={:.0}, {:.2}ms/tok)",
                  it, pre, toks_s, n_dec, if n_dec > 0.0 { dec / n_dec } else { 0.0 });
    }
    let med_pre = median(&mut pre_ms.clone());
    let med_tok_s = median(&mut dec_tok_s.clone());
    let json = format!(
        "{{\n  \"engine\": \"tandem-qwen35\",\n  \"backend\": \"{}\",\n  \"model\": \"{}\",\n  \"max_seq\": {},\n  \"prompt_tokens\": {},\n  \"max_new\": {},\n  \"warmup\": {},\n  \"iters\": {},\n  \"init_s\": {:.3},\n  \"median_prefill_ms\": {:.3},\n  \"median_decode_tok_s\": {:.3},\n  \"runs\": [\n    {}\n  ]\n}}\n",
        backend(), model, max_seq, ids.len(), max_new, warmup, iters, init_s, med_pre, med_tok_s, iter_desc.join(",\n    ")
    );
    if let Some(p) = out_json { fs::write(p, &json).expect("write json"); }
    if let Some(p) = tokens_out {
        let s: Vec<String> = last_tokens.iter().map(|t| t.to_string()).collect();
        fs::write(p, s.join("\n") + "\n").expect("write tokens");
    }
    println!("{{ \"median_prefill_ms\": {:.3}, \"median_decode_tok_s\": {:.3} }}", med_pre, med_tok_s);
}
