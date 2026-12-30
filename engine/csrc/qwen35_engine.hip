// Task-local Tandem Qwen3.5-35B-A3B W8A8 text-only engine (gfx1151 iGPU).
// Zero-copy weights: safetensors shards are mmap'd + hipHostRegister'd and read
// directly by HIP kernels; activations/workspaces are hipHostMalloc pinned (UVA).
#include "q35_common.cuh"
#include "q35_dense.inc"
#include "q35_moe.inc"
#include "q35_gdn_attn.inc"
#include "q35_mtp.inc"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <chrono>
#include <memory>
#include <mutex>

extern "C" {
void* h3_npu_create(const char* xclbin_path, const char* kernel_name, char* err, size_t err_len);
void h3_npu_destroy(void* handle);
int h3_npu_alloc(void* handle, size_t nbytes, void** out_ptr);
int h3_npu_alloc_raw(void* handle, size_t nbytes, void** out_ptr);
int h3_npu_wrap(void* handle, void* ptr, size_t nbytes);
int h3_npu_free(void* handle, void* ptr);
int h3_npu_insts_load(void* handle, const void* data, size_t bytes, void** out);
int h3_npu_insts_free(void* handle, void* insts_handle);
int h3_npu_gemm(void* handle, void* insts_handle, void* A, size_t a_bytes, void* B, size_t b_bytes,
                void* C, size_t c_bytes, int sync_bo, double* out_ms);
int h3_npu_gemm_submit(void* handle, void* insts_handle, void* A, size_t a_bytes, void* B, size_t b_bytes,
                       void* C, size_t c_bytes, int sync_bo);
int h3_npu_gemm_wait(void* handle, double* out_ms);
int h3_npu_sync_bo(void* handle, void* ptr, int from_device);
}

namespace {

constexpr int kLayers = 40, kHidden = 2048, kVocab = 248320, kExperts = 256, kTopK = 8;
constexpr int kI = 512, kGDNH = 16, kGDNHV = 32, kGDNK = 128, kGDNV = 128;
constexpr int kAttnH = 16, kAttnKV = 2, kAttnHD = 256, kAttnOut = kAttnH * kAttnHD;
constexpr int kQkvDim = 8192;  // 2048*2 + 4096
constexpr float kEps = 1e-6f;
constexpr float kGdnScale = 0.08838834764831845f;  // 128^-0.5
constexpr float kAttnScale = 0.0625f;              // 256^-0.5

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// ---------------- lightweight event profiler (TANDEM_Q35_PROFILE=1) ----------------
enum ProfCat {
    PC_EMBED, PC_NORM, PC_GDN_PROJ, PC_CONV, PC_GDN_PREP, PC_GDN_REC, PC_GDN_GATED,
    PC_OUT_PROJ, PC_ATTN_PROJ, PC_ATTN_PREP, PC_ATTN_CORE, PC_GATE_MUL, PC_O_PROJ,
    PC_ROUTER, PC_ROUTER_G, PC_TOPK, PC_SHARED, PC_MOE, PC_MOE_GU, PC_MOE_Q, PC_MOE_DN,
    PC_COMBINE, PC_LMHEAD, PC_NUM
};
static const char* const kProfNames[PC_NUM] = {
    "embed", "norm", "gdn_proj", "conv", "gdn_prep", "gdn_rec", "gdn_gated",
    "out_proj", "attn_proj", "attn_prep", "attn_core", "gate_mul", "o_proj",
    "router", "router_g", "topk", "shared", "moe", "moe_gu", "moe_q", "moe_dn",
    "combine", "lmhead"
};
struct ProfEv { int cat; hipEvent_t s, e; };
static bool g_prof_on = false;
static std::mutex g_prof_mtx;
static thread_local hipEvent_t g_prof_start[PC_NUM];
static std::vector<ProfEv> g_prof_evs;
static inline void prof_begin(void* e, int cat);
static inline void prof_end(void* e, int cat);
static void prof_report(void* e, const char* tag);

static bool parse_safetensors_header(const std::string& hdr, const std::string& path, uint64_t data_start,
                                     std::unordered_map<std::string, struct RawTensor>& out, std::string& err);

struct RawTensor { int shard; uint64_t offset; std::string dtype; std::vector<uint64_t> shape; };

struct Shard {
    std::string path;
    int fd = -1;
    void* map = nullptr;
    size_t size = 0;
    bool registered = false;
};

struct TensorInfo { const void* ptr = nullptr; std::string dtype; std::vector<uint64_t> shape; };

struct Layer {
    bool is_attn = false;
    // norms (f32, gemma weights include +1)
    const float* in_ln = nullptr;
    const float* post_ln = nullptr;
    // dense W8A8 (w row-major for decode, wp blocked layout for prefill if available)
    struct Lin { const signed char* w = nullptr; const float* s = nullptr; const signed char* wp = nullptr; };
    // GDN
    Lin qkv, z, a, b, out;
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* gdn_norm_w = nullptr;
    u16* conv_state = nullptr;
    float* gdn_state = nullptr;
    // attention
    Lin q, k, v, o;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    u16* k_cache = nullptr;
    u16* v_cache = nullptr;
    u16* vT_cache = nullptr;     // pre-transposed tiled V cache for WMMA prefill PV
    // shared expert
    Lin sg, su, sd;
    const u16* shared_gate_w = nullptr;  // bf16 [1,2048]
    // router
    const u16* router_w = nullptr;       // bf16 [256,2048]
    // experts pointer tables (hipHostMalloc)
    const signed char** e_gate_w = nullptr;
    const signed char** e_up_w = nullptr;
    const signed char** e_down_w = nullptr;
    const u16** e_gate_s = nullptr;
    const u16** e_up_s = nullptr;
    const u16** e_down_s = nullptr;
    const signed char** e_gate_wp = nullptr;
    const signed char** e_up_wp = nullptr;
    const signed char** e_down_wp = nullptr;
};

struct Workspace {
    hipStream_t stream = nullptr;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    hipEvent_t npu_qx_ev = nullptr;
    void* npu_a = nullptr;
    void* npu_c = nullptr;
    bool npu_a_wrapped = false;
    u16 *h = nullptr, *xn = nullptr, *sub_out = nullptr, *shared_out = nullptr, *routed = nullptr;
    signed char *qx_a = nullptr, *qx_b = nullptr;
    float *xs_a = nullptr, *xs_b = nullptr;
    u16 *b4096_0 = nullptr, *b4096_1 = nullptr, *b4096_2 = nullptr, *b4096_3 = nullptr;
    float *qn = nullptr, *kn = nullptr;
    float *g_arr = nullptr, *beta_arr = nullptr;
    u16 *qkv = nullptr, *mix = nullptr, *kraw = nullptr, *vraw = nullptr;
    u16 *sg = nullptr, *su = nullptr, *sact = nullptr;
    u16 *logits = nullptr, *sgate = nullptr;
    int *topk_ids = nullptr;
    float *topk_w = nullptr;
    int *pair_orig = nullptr;
    int *tile_expert = nullptr, *tile_pos0 = nullptr, *tile_nvalid = nullptr;
    int *tile_count = nullptr;
    u16 *gate_pair = nullptr, *up_pair = nullptr;
    signed char *inter_q = nullptr;
    float *inter_s = nullptr;
    u16 *down_pair = nullptr;
    u16 *a_buf = nullptr, *b_buf = nullptr;
    int *ids_buf = nullptr;
    int *gen_ids = nullptr;
    float *part_max = nullptr;
    int *part_arg = nullptr;
    u16 *lm_logits = nullptr;
    int *batch_slots = nullptr;  // pinned per-row slot ids for batch decode kernels
    int *batch_pos = nullptr;    // pinned per-row positions
    hipGraphExec_t graph_exec[17] = {nullptr};  // captured batch decode graphs B=1..16
};

struct NpuState {
    bool on = false;
    int n_split = 4096;
    int n_igpu = 4096;
    int n_z = 0;
    int gdn_n = 4096;
    int min_t = 768;
    int max_mpad = 0;
    void* ctx = nullptr;
    std::mutex mtx;  // serializes single in-flight NPU GEMM across workspaces
    void* a[2] = {nullptr, nullptr};
    void* c[2] = {nullptr, nullptr};
    bool a_wrapped[2] = {false, false};
    size_t a_bytes = 0, c_bytes = 0, b_slice_bytes = 0, gdn_b_bytes = 0;
    std::vector<void*> qkv_b;
    std::unordered_map<long long, void*> insts;
    std::string build_dir;
};

struct PackedTensor { uint64_t offset = 0; uint32_t N = 0, K = 0, BN = 0, BK = 0; };

struct MtpPacked {
    int fd = -1;
    void* map = nullptr;
    size_t size = 0;
    bool registered = false;
    std::unordered_map<std::string, PackedTensor> packed;
};

struct MtpState {
    bool ready = false;
    Layer layer;                 // 1-layer full-attention + MoE draft layer
    Layer::Lin fc;               // [2048, 4096] int8 W8A8
    const float* pre_fc_norm_emb = nullptr;  // f32, +1 included
    const float* pre_fc_norm_hid = nullptr;
    const float* norm = nullptr;             // mtp.norm, +1 included
    int max_seq_d = 0;           // draft KV capacity (max_seq + 32)
    size_t kv_bytes = 0, vt_bytes = 0;
    u16* k_cache_base = nullptr;
    u16* v_cache_base = nullptr;
    u16* vT_cache_base = nullptr;
    int draft_len[16] = {0};
    u16* hidden_slots = nullptr; // [batch_max, 2048] bf16 last draft hidden
    u16* hidden_save = nullptr;  // [max_seq, 2048] bf16 main hidden rows
    u16* gdn_save_qkv = nullptr; // [30, 16, 8192] bf16 pre-conv GDN projection
    u16* gdn_save_a = nullptr;   // [30, 16, 32] bf16
    u16* gdn_save_b = nullptr;   // [30, 16, 32] bf16
    u16* backup_conv = nullptr;  // per-slot conv state snapshot
    float* backup_gdn = nullptr; // per-slot gdn state snapshot
    u16* slot_hidden = nullptr;  // [batch_max][max_seq][2048] bf16 main hidden rows per slot
    int* slot_ids = nullptr;     // [batch_max][max_seq] prompt token ids per slot
    struct MtpSlot {
        bool active = false;
        bool prefilled = false;
        bool adaptive = false;
        bool fallback = false;
        int bad_rounds = 0;
        int n_draft = 8;
        int N = 0;
        int pending = 0;
        int d1 = 0;
        int max_new = 0;
        int gen = 0;
        long long rounds = 0, proposed = 0, accepted = 0;
        long long fallback_steps = 0;
    } slots[16];
    MtpPacked pk;
    std::mutex mtx;
};

struct Qwen35 {
    int max_seq = 0;
    int max_pairs = 0;
    int max_tiles = 2048;
    std::string err;
    std::vector<Shard> shards;
    std::unordered_map<std::string, TensorInfo> tensors;
    int packed_fd = -1;
    void* packed_map = nullptr;
    size_t packed_size = 0;
    bool packed_registered = false;
    std::unordered_map<std::string, PackedTensor> packed;
    std::vector<Layer> layers;
    const float* final_norm = nullptr;
    const u16* embed = nullptr;
    const u16* lm_head = nullptr;
    int lmhead_fd = -1;
    void* lmhead_map = nullptr;
    size_t lmhead_size = 0;
    bool lmhead_registered = false;
    const signed char* lm_head_q = nullptr;
    const float* lm_head_qs = nullptr;
    float* inv_freq = nullptr;  // f32[32] host/pinned
    Workspace ws[2];
    bool ws_ready[2] = {false, false};
    std::mutex ws_mtx, req_mtx, step_mtx;
    std::vector<void*> pinned_owned;
    std::vector<const float*> stored_f32;
    int num_attn_layers = 10;
    size_t conv_bytes = 0, gdn_bytes = 0;
    size_t req_kv_bytes = 0, req_vt_bytes = 0;  // per-request slab bytes
    // Shared per-request state pools (slot index selects an isolated slab).
    u16* k_cache_base = nullptr;
    u16* v_cache_base = nullptr;
    u16* vT_cache_base = nullptr;
    u16* conv_base = nullptr;
    float* gdn_base = nullptr;
    int batch_max = 16;
    struct ReqSlot {
        bool active = false;
        int pos = 0, max_new = 0, gen = 0, last = 0;
        bool mtp = false;
    } reqs[16];
    NpuState npu;
    MtpState mtp;
};

// Per-thread active workspace: allows two host threads (requests) to run
// concurrent forwards with independent activation buffers and HIP streams.
static thread_local int g_tl_ws = 0;
static inline Workspace& cur_ws(Qwen35* e) { return e->ws[g_tl_ws]; }
static thread_local hipStream_t g_tl_stream_override = nullptr;
// True only while batch_step launches/captures a single graph-backed decode
// step (host writes pinned slot/pos once then syncs); normal async-queued decode
// loops (generate/MTP) must use scalar-arg kernels instead.
static thread_local bool g_dec_pinned_ok = false;
static inline hipStream_t cur_st(Qwen35* e) { return g_tl_stream_override ? g_tl_stream_override : e->ws[g_tl_ws].stream; }

static inline u16* slot_u16(u16* base, size_t slab_bytes, int slot) {
    return reinterpret_cast<u16*>(reinterpret_cast<char*>(base) + (size_t)slot * slab_bytes);
}
static inline float* slot_f32(float* base, size_t slab_bytes, int slot) {
    return reinterpret_cast<float*>(reinterpret_cast<char*>(base) + (size_t)slot * slab_bytes);
}

static std::string g_dump_dir;
static void dump_buf(Qwen35* e, const std::string& name, const void* ptr, size_t bytes) {
    if (g_dump_dir.empty()) return;
    hipStreamSynchronize(cur_st(e));
    FILE* f = std::fopen((g_dump_dir + "/" + name + ".bin").c_str(), "wb");
    if (!f) return;
    std::fwrite(ptr, 1, bytes, f);
    std::fclose(f);
}

static inline void prof_begin(void* h, int cat) {
    if (!g_prof_on) return;
    Qwen35* e = (Qwen35*)h;
    hipEvent_t s;
    if (hipEventCreate(&s) != hipSuccess) return;
    hipEventRecord(s, cur_st(e));
    g_prof_start[cat] = s;
}
static inline void prof_end(void* h, int cat) {
    if (!g_prof_on) return;
    Qwen35* e = (Qwen35*)h;
    hipEvent_t s;
    if (hipEventCreate(&s) != hipSuccess) return;
    hipEventRecord(s, cur_st(e));
    std::lock_guard<std::mutex> lk(g_prof_mtx);
    g_prof_evs.push_back({cat, g_prof_start[cat], s});
}
static void prof_report(void* h, const char* tag) {
    if (!g_prof_on) return;
    Qwen35* e = (Qwen35*)h;
    hipStreamSynchronize(cur_st(e));
    std::lock_guard<std::mutex> lk(g_prof_mtx);
    double sums[PC_NUM] = {0};
    int cnts[PC_NUM] = {0};
    for (auto& pe : g_prof_evs) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, pe.s, pe.e) == hipSuccess) { sums[pe.cat] += ms; cnts[pe.cat]++; }
        hipEventDestroy(pe.s);
        hipEventDestroy(pe.e);
    }
    double total = 0.0;
    for (int i = 0; i < PC_NUM; ++i) total += sums[i];
    fprintf(stderr, "[prof %s] sum=%.3f ms\n", tag, total);
    for (int i = 0; i < PC_NUM; ++i)
        if (cnts[i]) fprintf(stderr, "  %-10s %8.3f ms (%d)\n", kProfNames[i], sums[i], cnts[i]);
    fflush(stderr);
    g_prof_evs.clear();
}

static bool set_err(Qwen35* e, const std::string& m) {
    if (e) e->err = m;
    std::fprintf(stderr, "[tandem_qwen35] %s\n", m.c_str());
    return false;
}

// ---------------- safetensors header parsing ----------------
static void skip_ws(const char*& p) { while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') ++p; }
static std::string parse_json_string(const char*& p) {
    std::string s;
    if (*p != '"') return s;
    ++p;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) { ++p; s.push_back(*p++); }
        else s.push_back(*p++);
    }
    if (*p == '"') ++p;
    return s;
}
static void skip_json_value(const char*& p) {
    skip_ws(p);
    if (*p == '"') { parse_json_string(p); return; }
    if (*p == '{') {
        int depth = 0;
        while (*p) {
            if (*p == '"') { parse_json_string(p); continue; }
            if (*p == '{') depth++;
            if (*p == '}') { depth--; if (depth == 0) { ++p; return; } }
            ++p;
        }
        return;
    }
    if (*p == '[') {
        int depth = 0;
        while (*p) {
            if (*p == '"') { parse_json_string(p); continue; }
            if (*p == '[') depth++;
            if (*p == ']') { depth--; if (depth == 0) { ++p; return; } }
            ++p;
        }
        return;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']') ++p;
}
static bool parse_u64_array(const char*& p, std::vector<uint64_t>& out) {
    skip_ws(p);
    if (*p != '[') return false;
    ++p;
    while (*p) {
        skip_ws(p);
        if (*p == ']') { ++p; return true; }
        if (*p == ',') { ++p; continue; }
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, 10);
        if (end == p) return false;
        out.push_back((uint64_t)v);
        p = end;
    }
    return false;
}

static bool parse_safetensors_header(const std::string& hdr, const std::string& path, uint64_t data_start,
                                     std::unordered_map<std::string, RawTensor>& out, std::string& err) {
    (void)path;
    const char* p = hdr.c_str();
    skip_ws(p);
    if (*p != '{') { err = "safetensors header: expected '{'"; return false; }
    ++p;
    while (*p) {
        skip_ws(p);
        if (*p == ',') { ++p; continue; }
        if (*p == '}') break;
        if (*p != '"') { err = "safetensors header: expected key"; return false; }
        const std::string key = parse_json_string(p);
        skip_ws(p);
        if (*p != ':') { err = "safetensors header: expected ':'"; return false; }
        ++p;
        skip_ws(p);
        if (key == "__metadata__") { skip_json_value(p); continue; }
        if (*p != '{') { err = "safetensors header: expected tensor obj"; return false; }
        ++p;
        RawTensor t;
        t.offset = 0;
        int64_t begin = -1;
        while (*p) {
            skip_ws(p);
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; break; }
            if (*p != '"') { err = "safetensors tensor obj: expected field"; return false; }
            const std::string f = parse_json_string(p);
            skip_ws(p);
            if (*p != ':') { err = "safetensors tensor obj: expected ':'"; return false; }
            ++p;
            skip_ws(p);
            if (f == "dtype") {
                t.dtype = parse_json_string(p);
            } else if (f == "shape") {
                if (!parse_u64_array(p, t.shape)) { err = "bad shape"; return false; }
            } else if (f == "data_offsets") {
                std::vector<uint64_t> v;
                if (!parse_u64_array(p, v) || v.size() != 2) { err = "bad data_offsets"; return false; }
                begin = (int64_t)v[0];
                t.offset = data_start + v[0];
            } else {
                skip_json_value(p);
            }
        }
        if (begin < 0) { err = "tensor missing data_offsets: " + key; return false; }
        out[key] = t;
    }
    return true;
}

// ---------------- host helpers ----------------
static bool load_shards(Qwen35* e, const std::string& dir) {
    DIR* dp = opendir(dir.c_str());
    if (!dp) return set_err(e, "cannot open model dir: " + dir);
    std::vector<std::string> files;
    while (dirent* de = readdir(dp)) {
        std::string name = de->d_name;
        if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors" &&
            name.find("mtp") == std::string::npos)
            files.push_back(name);
    }
    closedir(dp);
    if (files.empty()) return set_err(e, "no .safetensors shards in " + dir);
    std::sort(files.begin(), files.end());
    std::unordered_map<std::string, RawTensor> raw;
    for (const auto& f : files) {
        Shard sh;
        sh.path = dir + "/" + f;
        sh.fd = open(sh.path.c_str(), O_RDONLY);
        if (sh.fd < 0) return set_err(e, "open failed: " + sh.path);
        struct stat st;
        if (fstat(sh.fd, &st) != 0) return set_err(e, "fstat failed: " + sh.path);
        sh.size = (size_t)st.st_size;
        sh.map = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
        if (sh.map == MAP_FAILED) { sh.map = nullptr; return set_err(e, "mmap failed: " + sh.path); }
        uint64_t hlen = 0;
        std::memcpy(&hlen, sh.map, 8);
        if (hlen > sh.size || hlen > (1ull << 31)) return set_err(e, "bad header length: " + sh.path);
        std::string hdr((const char*)sh.map + 8, (size_t)hlen);
        const int shard_idx = (int)e->shards.size();
        std::unordered_map<std::string, RawTensor> local;
        if (!parse_safetensors_header(hdr, sh.path, 8 + hlen, local, e->err)) return false;
        for (auto& kv : local) {
            RawTensor t = kv.second;
            t.shard = shard_idx;
            raw[kv.first] = t;
        }
        if (hipHostRegister(sh.map, sh.size, hipHostRegisterDefault) != hipSuccess)
            return set_err(e, "hipHostRegister failed for " + sh.path + " (" + std::to_string(sh.size) + " bytes)");
        sh.registered = true;
        e->shards.push_back(sh);
    }
    for (auto& kv : raw) {
        const Shard& sh = e->shards[kv.second.shard];
        TensorInfo ti;
        ti.ptr = (const char*)sh.map + kv.second.offset;
        ti.dtype = kv.second.dtype;
        ti.shape = kv.second.shape;
        e->tensors[kv.first] = ti;
    }
    return true;
}

// optional blocked-layout packed int8 weights (env TANDEM_Q35_PACKED)
static bool load_packed(Qwen35* e) {
    const char* path = std::getenv("TANDEM_Q35_PACKED");
    if (!path || !path[0]) return true;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return set_err(e, std::string("open packed failed: ") + path);
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return set_err(e, "fstat packed failed"); }
    const size_t sz = (size_t)st.st_size;
    void* mp = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) { close(fd); return set_err(e, "mmap packed failed"); }
    const unsigned char* p = (const unsigned char*)mp;
    if (sz < 16 || std::memcmp(p, "Q35PACK1", 8) != 0) {
        munmap(mp, sz); close(fd);
        return set_err(e, "bad packed magic");
    }
    uint64_t count = 0;
    std::memcpy(&count, p + 8, 8);
    size_t cur = 16;
    for (uint64_t i = 0; i < count; ++i) {
        if (cur + 4 > sz) { munmap(mp, sz); close(fd); return set_err(e, "truncated packed header"); }
        uint32_t nl = 0;
        std::memcpy(&nl, p + cur, 4); cur += 4;
        if (cur + nl + 24 > sz) { munmap(mp, sz); close(fd); return set_err(e, "truncated packed entry"); }
        std::string name((const char*)p + cur, nl); cur += nl;
        PackedTensor pt;
        std::memcpy(&pt.offset, p + cur, 8);
        std::memcpy(&pt.N, p + cur + 8, 4);
        std::memcpy(&pt.K, p + cur + 12, 4);
        std::memcpy(&pt.BN, p + cur + 16, 4);
        std::memcpy(&pt.BK, p + cur + 20, 4);
        cur += 24;
        if (pt.offset + (uint64_t)pt.N * pt.K > sz) {
            munmap(mp, sz); close(fd);
            return set_err(e, "packed tensor out of range: " + name);
        }
        e->packed[name] = pt;
    }
    if (hipHostRegister(mp, sz, hipHostRegisterDefault) != hipSuccess) {
        munmap(mp, sz); close(fd);
        return set_err(e, "hipHostRegister failed for packed file (" + std::to_string(sz) + " bytes)");
    }
    e->packed_fd = fd;
    e->packed_map = mp;
    e->packed_size = sz;
    e->packed_registered = true;
    std::fprintf(stderr, "[tandem_qwen35] packed weights: %zu tensors, %.2f GB\n",
                 e->packed.size(), (double)sz / 1e9);
    return true;
}

static const signed char* packed_ptr(Qwen35* e, const std::string& name, int N, int K, int BN, int BK) {
    auto it = e->packed.find(name);
    if (it == e->packed.end()) return nullptr;
    const PackedTensor& pt = it->second;
    if ((int)pt.N != N || (int)pt.K != K || (int)pt.BN != BN || (int)pt.BK != BK) return nullptr;
    return (const signed char*)e->packed_map + pt.offset;
}

static bool load_lmhead_q(Qwen35* e) {
    const char* path = std::getenv("TANDEM_Q35_LMHEAD_Q8");
    if (!path || !path[0]) return true;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return set_err(e, std::string("open lmhead q8 failed: ") + path);
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return set_err(e, "fstat lmhead q8 failed"); }
    const size_t sz = (size_t)st.st_size;
    void* mp = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) { close(fd); return set_err(e, "mmap lmhead q8 failed"); }
    const unsigned char* p = (const unsigned char*)mp;
    uint32_t N = 0, K = 0;
    uint64_t soff = 0, woff = 0;
    if (sz < 64 || std::memcmp(p, "Q35LMH8\0", 8) != 0) {
        munmap(mp, sz); close(fd); return set_err(e, "bad lmhead q8 magic");
    }
    std::memcpy(&N, p + 8, 4); std::memcpy(&K, p + 12, 4);
    std::memcpy(&soff, p + 16, 8); std::memcpy(&woff, p + 24, 8);
    if ((int)N != kVocab || (int)K != kHidden || soff + (uint64_t)N * 4 > sz ||
        woff + (uint64_t)N * K > sz) {
        munmap(mp, sz); close(fd); return set_err(e, "bad lmhead q8 layout");
    }
    if (hipHostRegister(mp, sz, hipHostRegisterDefault) != hipSuccess) {
        munmap(mp, sz); close(fd); return set_err(e, "hipHostRegister failed for lmhead q8");
    }
    e->lmhead_fd = fd;
    e->lmhead_map = mp;
    e->lmhead_size = sz;
    e->lmhead_registered = true;
    e->lm_head_qs = (const float*)(p + soff);
    e->lm_head_q = (const signed char*)(p + woff);
    std::fprintf(stderr, "[tandem_qwen35] lm_head int8 per-row loaded (%.2f GB)\n", (double)sz / 1e9);
    return true;
}

static const TensorInfo* find_t(Qwen35* e, const std::string& name) {
    auto it = e->tensors.find(name);
    if (it == e->tensors.end()) {
        set_err(e, "missing tensor: " + name);
        return nullptr;
    }
    return &it->second;
}

static void* alloc_pin(Qwen35* e, size_t bytes, bool zero = false) {
    if (bytes == 0) bytes = 256;
    bytes = align_up(bytes, 256);
    void* p = nullptr;
    if (hipHostMalloc(&p, bytes, hipHostMallocDefault) != hipSuccess) {
        set_err(e, "hipHostMalloc failed for " + std::to_string(bytes) + " bytes");
        return nullptr;
    }
    if (zero) std::memset(p, 0, bytes);
    e->pinned_owned.push_back(p);
    return p;
}

static inline float bf2f_cpu(u16 b) {
    unsigned int u = (unsigned int)b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
// bf16 tensor -> f32 pinned copy (optionally +1 for Gemma RMSNorm weights)
static const float* conv_bf16_f32(Qwen35* e, const std::string& name, bool add_one) {
    const TensorInfo* t = find_t(e, name);
    if (!t) return nullptr;
    if (t->dtype != "BF16") { set_err(e, "expected BF16 for " + name); return nullptr; }
    uint64_t n = 1;
    for (auto d : t->shape) n *= d;
    float* p = (float*)alloc_pin(e, n * 4);
    if (!p) return nullptr;
    const u16* src = (const u16*)t->ptr;
    for (uint64_t i = 0; i < n; ++i) p[i] = bf2f_cpu(src[i]) + (add_one ? 1.0f : 0.0f);
    e->stored_f32.push_back(p);
    return p;
}
static const signed char* mtp_packed_ptr(Qwen35* e, const std::string& name, int N, int K, int BN, int BK) {
    auto it = e->mtp.pk.packed.find(name);
    if (it == e->mtp.pk.packed.end()) return nullptr;
    const PackedTensor& pt = it->second;
    if ((int)pt.N != N || (int)pt.K != K || (int)pt.BN != BN || (int)pt.BK != BK) return nullptr;
    return (const signed char*)e->mtp.pk.map + pt.offset;
}
static bool get_lin_impl(Qwen35* e, const std::string& base, const std::string& wname, int N, int K,
                         Layer::Lin& ln, bool is_mtp) {
    const TensorInfo* w = find_t(e, base + wname + ".weight");
    if (!w) return false;
    const TensorInfo* s = find_t(e, base + wname + ".weight_scale");
    if (!s) return false;
    if (w->dtype != "I8" || w->shape.size() != 2 || (int)w->shape[0] != N || (int)w->shape[1] != K) {
        set_err(e, "bad shape/dtype for " + base + wname + ".weight");
        return false;
    }
    if (s->dtype != "BF16") { set_err(e, "scale dtype not BF16: " + base + wname); return false; }
    ln.w = (const signed char*)w->ptr;
    ln.wp = is_mtp ? mtp_packed_ptr(e, base + wname + ".weight", N, K, 256, 128)
                   : packed_ptr(e, base + wname + ".weight", N, K, 256, 128);
    const u16* sb = (const u16*)s->ptr;
    uint64_t sn = 1;
    for (auto d : s->shape) sn *= d;
    if ((int)sn != N) { set_err(e, "bad scale numel for " + base + wname); return false; }
    float* sp = (float*)alloc_pin(e, (size_t)N * 4);
    if (!sp) return false;
    for (int i = 0; i < N; ++i) sp[i] = bf2f_cpu(sb[i]);
    e->stored_f32.push_back(sp);
    ln.s = sp;
    return true;
}
static bool get_lin(Qwen35* e, const std::string& base, const std::string& wname, int N, int K,
                    Layer::Lin& ln) {
    return get_lin_impl(e, base, wname, N, K, ln, false);
}
// Load an extra safetensors shard (e.g. quantized MTP) into e->tensors; the mmap
// is registered and appended to e->shards so existing cleanup paths free it.
static bool load_extra_shard(Qwen35* e, const std::string& path) {
    Shard sh;
    sh.path = path;
    sh.fd = open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) return set_err(e, "mtp open failed: " + path);
    struct stat st;
    if (fstat(sh.fd, &st) != 0) return set_err(e, "mtp fstat failed: " + path);
    sh.size = (size_t)st.st_size;
    sh.map = mmap(nullptr, sh.size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (sh.map == MAP_FAILED) { sh.map = nullptr; return set_err(e, "mtp mmap failed: " + path); }
    uint64_t hlen = 0;
    std::memcpy(&hlen, sh.map, 8);
    if (hlen > sh.size || hlen > (1ull << 31)) return set_err(e, "mtp bad header length");
    std::string hdr((const char*)sh.map + 8, (size_t)hlen);
    const int shard_idx = (int)e->shards.size();
    std::unordered_map<std::string, RawTensor> local;
    if (!parse_safetensors_header(hdr, path, 8 + hlen, local, e->err)) return false;
    if (hipHostRegister(sh.map, sh.size, hipHostRegisterDefault) != hipSuccess)
        return set_err(e, "mtp hipHostRegister failed (" + std::to_string(sh.size) + " bytes)");
    sh.registered = true;
    e->shards.push_back(sh);
    for (auto& kv : local) {
        RawTensor t = kv.second;
        t.shard = shard_idx;
        const Shard& sr = e->shards[shard_idx];
        TensorInfo ti;
        ti.ptr = (const char*)sr.map + t.offset;
        ti.dtype = t.dtype;
        ti.shape = t.shape;
        e->tensors[kv.first] = ti;
    }
    return true;
}
static bool load_mtp_packed(Qwen35* e, const std::string& path) {
    MtpPacked& pk = e->mtp.pk;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return set_err(e, "mtp packed open failed: " + path);
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return set_err(e, "mtp packed fstat failed"); }
    const size_t sz = (size_t)st.st_size;
    void* mp = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) { close(fd); return set_err(e, "mtp packed mmap failed"); }
    const unsigned char* p = (const unsigned char*)mp;
    if (sz < 16 || std::memcmp(p, "Q35PACK1", 8) != 0) {
        munmap(mp, sz); close(fd);
        return set_err(e, "mtp packed bad magic");
    }
    uint64_t count = 0;
    std::memcpy(&count, p + 8, 8);
    size_t cur = 16;
    for (uint64_t i = 0; i < count; ++i) {
        if (cur + 4 > sz) { munmap(mp, sz); close(fd); return set_err(e, "mtp packed truncated"); }
        uint32_t nl = 0;
        std::memcpy(&nl, p + cur, 4); cur += 4;
        if (cur + nl + 24 > sz) { munmap(mp, sz); close(fd); return set_err(e, "mtp packed truncated"); }
        std::string name((const char*)p + cur, nl); cur += nl;
        PackedTensor pt;
        std::memcpy(&pt.offset, p + cur, 8);
        std::memcpy(&pt.N, p + cur + 8, 4);
        std::memcpy(&pt.K, p + cur + 12, 4);
        std::memcpy(&pt.BN, p + cur + 16, 4);
        std::memcpy(&pt.BK, p + cur + 20, 4);
        cur += 24;
        if (pt.offset + (uint64_t)pt.N * pt.K > sz) {
            munmap(mp, sz); close(fd); return set_err(e, "mtp packed out of range: " + name);
        }
        pk.packed[name] = pt;
    }
    if (hipHostRegister(mp, sz, hipHostRegisterDefault) != hipSuccess) {
        munmap(mp, sz); close(fd);
        return set_err(e, "mtp packed hipHostRegister failed");
    }
    pk.fd = fd; pk.map = mp; pk.size = sz; pk.registered = true;
    return true;
}

}  // namespace

static bool alloc_workspace_transient(Qwen35* e, Workspace& w) {
    const int S = e->max_seq;
    const int P = e->max_pairs;
    const int bm = e->batch_max;
    auto A = [&](size_t bytes) { return alloc_pin(e, bytes); };
    w.h = (u16*)A((size_t)S * kHidden * 2);
    w.xn = (u16*)A((size_t)S * kHidden * 2);
    w.sub_out = (u16*)A((size_t)S * kHidden * 2);
    w.shared_out = (u16*)A((size_t)S * kHidden * 2);
    w.routed = (u16*)A((size_t)S * kHidden * 2);
    w.qx_a = (signed char*)A((size_t)S * 4096);
    w.qx_b = (signed char*)A((size_t)S * 512);
    w.xs_a = (float*)A((size_t)S * 4);
    w.xs_b = (float*)A((size_t)S * 4);
    w.b4096_0 = (u16*)A((size_t)S * 4096 * 2);
    w.b4096_1 = (u16*)A((size_t)S * 4096 * 2);
    w.b4096_2 = (u16*)A((size_t)S * 4096 * 2);
    w.b4096_3 = (u16*)A((size_t)S * 4096 * 2);
    w.qn = (float*)A((size_t)S * 2048 * 4);
    w.kn = (float*)A((size_t)S * 2048 * 4);
    w.g_arr = (float*)A((size_t)S * 32 * 4);
    w.beta_arr = (float*)A((size_t)S * 32 * 4);
    w.qkv = (u16*)A((size_t)S * 8192 * 2);
    w.mix = (u16*)A((size_t)S * 8192 * 2);
    w.kraw = (u16*)A((size_t)S * 512 * 2);
    w.vraw = (u16*)A((size_t)S * 512 * 2);
    w.sg = (u16*)A((size_t)S * 512 * 2);
    w.su = (u16*)A((size_t)S * 512 * 2);
    w.sact = (u16*)A((size_t)S * 512 * 2);
    w.logits = (u16*)A((size_t)S * 256 * 2);
    w.sgate = (u16*)A((size_t)S * 2);
    w.a_buf = (u16*)A((size_t)S * 32 * 2);
    w.b_buf = (u16*)A((size_t)S * 32 * 2);
    w.topk_ids = (int*)A((size_t)S * 8 * 4);
    w.topk_w = (float*)A((size_t)S * 8 * 4);
    w.pair_orig = (int*)A((size_t)P * 4);
    w.tile_expert = (int*)A((size_t)e->max_tiles * 4);
    w.tile_pos0 = (int*)A((size_t)e->max_tiles * 4);
    w.tile_nvalid = (int*)A((size_t)e->max_tiles * 4);
    w.tile_count = (int*)A(4);
    w.gate_pair = (u16*)A((size_t)P * 512 * 2);
    w.up_pair = (u16*)A((size_t)P * 512 * 2);
    w.inter_q = (signed char*)A((size_t)P * 512);
    w.inter_s = (float*)A((size_t)P * 4);
    w.down_pair = (u16*)A((size_t)P * 2048 * 2);
    w.ids_buf = (int*)A((size_t)S * 4);
    w.gen_ids = (int*)A((size_t)S * 4);
    w.batch_slots = (int*)A(16 * 4);
    w.batch_pos = (int*)A(16 * 4);
    const int nb = (kVocab + 7) / 8;
    w.part_max = (float*)A((size_t)nb * bm * 4);
    w.part_arg = (int*)A((size_t)nb * bm * 4);
    w.lm_logits = (u16*)A((size_t)kVocab * 2);
    return e->err.empty();
}

static bool alloc_workspace(Qwen35* e) {
    const int S = e->max_seq;
    const int bm = e->batch_max;
    Workspace& w = e->ws[0];
    if (!alloc_workspace_transient(e, w)) return false;
    auto A = [&](size_t bytes) { return alloc_pin(e, bytes); };
    const size_t kv_bytes = (size_t)e->num_attn_layers * 2 * S * 256 * 2;
    const size_t padded_seq = (size_t)((S + 31) / 32) * 32;
    const size_t vt_bytes = (size_t)e->num_attn_layers * 2 * padded_seq * 256 * 2;
    e->req_kv_bytes = kv_bytes;
    e->req_vt_bytes = vt_bytes;
    e->k_cache_base = (u16*)A(kv_bytes * bm);
    e->v_cache_base = (u16*)A(kv_bytes * bm);
    e->vT_cache_base = (u16*)A(vt_bytes * bm);
    e->conv_bytes = (size_t)30 * 8192 * 3 * 2;
    e->gdn_bytes = (size_t)30 * 32 * 128 * 128 * 4;
    e->conv_base = (u16*)A(e->conv_bytes * bm);
    e->gdn_base = (float*)A(e->gdn_bytes * bm);
    e->ws_ready[0] = true;
    return e->err.empty();
}

static bool build_layers(Qwen35* e) {
    e->layers.resize(kLayers);
    // rope inverse frequencies for partial rotary (rotary_dim=64, theta=1e7)
    float* invf = (float*)alloc_pin(e, 32 * 4);
    for (int j = 0; j < 32; ++j) invf[j] = std::pow(1e7f, -2.0f * (float)j / 64.0f);
    e->inv_freq = invf;
    // global tensors
    const TensorInfo* emb = find_t(e, "model.language_model.embed_tokens.weight");
    if (!emb || emb->dtype != "BF16" || emb->shape.size() != 2 || (int)emb->shape[0] != kVocab ||
        (int)emb->shape[1] != kHidden)
        return set_err(e, "bad embed_tokens");
    e->embed = (const u16*)emb->ptr;
    const TensorInfo* lmh = find_t(e, "lm_head.weight");
    if (!lmh || lmh->dtype != "BF16" || lmh->shape.size() != 2 || (int)lmh->shape[0] != kVocab ||
        (int)lmh->shape[1] != kHidden)
        return set_err(e, "bad lm_head");
    e->lm_head = (const u16*)lmh->ptr;
    e->final_norm = conv_bf16_f32(e, "model.language_model.norm.weight", true);
    if (!e->final_norm) return false;
    for (int i = 0; i < kLayers; ++i) {
        Layer& L = e->layers[i];
        L.is_attn = (i % 4 == 3);
        const std::string base = "model.language_model.layers." + std::to_string(i) + ".";
        L.in_ln = conv_bf16_f32(e, base + "input_layernorm.weight", true);
        L.post_ln = conv_bf16_f32(e, base + "post_attention_layernorm.weight", true);
        if (!L.in_ln || !L.post_ln) return false;
        // shared expert dense
        if (!get_lin(e, base + "mlp.shared_expert.", "gate_proj", kI, kHidden, L.sg)) return false;
        if (!get_lin(e, base + "mlp.shared_expert.", "up_proj", kI, kHidden, L.su)) return false;
        if (!get_lin(e, base + "mlp.shared_expert.", "down_proj", kHidden, kI, L.sd)) return false;
        const TensorInfo* rw = find_t(e, base + "mlp.gate.weight");
        if (!rw || rw->dtype != "BF16" || rw->shape.size() != 2 || (int)rw->shape[0] != kExperts ||
            (int)rw->shape[1] != kHidden)
            return set_err(e, "bad router " + base);
        L.router_w = (const u16*)rw->ptr;
        const TensorInfo* sgw = find_t(e, base + "mlp.shared_expert_gate.weight");
        if (!sgw || sgw->dtype != "BF16" || sgw->shape.size() != 2 || (int)sgw->shape[1] != kHidden)
            return set_err(e, "bad shared_expert_gate " + base);
        L.shared_gate_w = (const u16*)sgw->ptr;
        // expert pointer arrays
        L.e_gate_w = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_up_w = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_down_w = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_gate_wp = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_up_wp = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_down_wp = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_gate_s = (const u16**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_up_s = (const u16**)alloc_pin(e, kExperts * sizeof(void*));
        L.e_down_s = (const u16**)alloc_pin(e, kExperts * sizeof(void*));
        if (!L.e_gate_w || !L.e_up_w || !L.e_down_w || !L.e_gate_wp || !L.e_up_wp || !L.e_down_wp ||
            !L.e_gate_s || !L.e_up_s || !L.e_down_s) return false;
        for (int x = 0; x < kExperts; ++x) {
            const std::string eb = base + "mlp.experts." + std::to_string(x) + ".";
            auto get = [&](const char* nm, int n0, int k0) -> const void* {
                const TensorInfo* t = find_t(e, eb + nm);
                if (!t) return nullptr;
                if (t->dtype != "I8" || t->shape.size() != 2 || (int)t->shape[0] != n0 || (int)t->shape[1] != k0) {
                    set_err(e, "bad expert tensor " + eb + nm);
                    return nullptr;
                }
                return t->ptr;
            };
            auto gets = [&](const char* nm, int n0) -> const u16* {
                const TensorInfo* t = find_t(e, eb + nm);
                if (!t || t->dtype != "BF16") { set_err(e, "bad expert scale " + eb + nm); return nullptr; }
                uint64_t n = 1; for (auto d : t->shape) n *= d;
                if ((int)n != n0) { set_err(e, "bad expert scale numel " + eb + nm); return nullptr; }
                return (const u16*)t->ptr;
            };
            L.e_gate_w[x] = (const signed char*)get("gate_proj.weight", kI, kHidden);
            L.e_up_w[x] = (const signed char*)get("up_proj.weight", kI, kHidden);
            L.e_down_w[x] = (const signed char*)get("down_proj.weight", kHidden, kI);
            L.e_gate_wp[x] = packed_ptr(e, eb + "gate_proj.weight", kI, kHidden, 256, 128);
            L.e_up_wp[x] = packed_ptr(e, eb + "up_proj.weight", kI, kHidden, 256, 128);
            L.e_down_wp[x] = packed_ptr(e, eb + "down_proj.weight", kHidden, kI, 256, 128);
            L.e_gate_s[x] = gets("gate_proj.weight_scale", kI);
            L.e_up_s[x] = gets("up_proj.weight_scale", kI);
            L.e_down_s[x] = gets("down_proj.weight_scale", kHidden);
            if (!e->err.empty()) return false;
        }
        if (L.is_attn) {
            if (!get_lin(e, base + "self_attn.", "q_proj", 8192, kHidden, L.q)) return false;
            if (!get_lin(e, base + "self_attn.", "k_proj", 512, kHidden, L.k)) return false;
            if (!get_lin(e, base + "self_attn.", "v_proj", 512, kHidden, L.v)) return false;
            if (!get_lin(e, base + "self_attn.", "o_proj", kHidden, 4096, L.o)) return false;
            L.q_norm_w = conv_bf16_f32(e, base + "self_attn.q_norm.weight", true);
            L.k_norm_w = conv_bf16_f32(e, base + "self_attn.k_norm.weight", true);
            if (!L.q_norm_w || !L.k_norm_w) return false;
            const int ai = i / 4;
            const size_t stride = (size_t)2 * e->max_seq * 256;
            const size_t padded_seq = (size_t)((e->max_seq + 31) / 32) * 32;
            const size_t vt_stride = (size_t)2 * padded_seq * 256;
            L.k_cache = e->k_cache_base + (size_t)ai * stride;
            L.v_cache = e->v_cache_base + (size_t)ai * stride;
            L.vT_cache = e->vT_cache_base + (size_t)ai * vt_stride;
        } else {
            if (!get_lin(e, base + "linear_attn.", "in_proj_qkv", kQkvDim, kHidden, L.qkv)) return false;
            if (!get_lin(e, base + "linear_attn.", "in_proj_z", 4096, kHidden, L.z)) return false;
            if (!get_lin(e, base + "linear_attn.", "in_proj_a", 32, kHidden, L.a)) return false;
            if (!get_lin(e, base + "linear_attn.", "in_proj_b", 32, kHidden, L.b)) return false;
            if (!get_lin(e, base + "linear_attn.", "out_proj", kHidden, 4096, L.out)) return false;
            L.conv_w = conv_bf16_f32(e, base + "linear_attn.conv1d.weight", false);
            L.a_log = conv_bf16_f32(e, base + "linear_attn.A_log", false);
            L.dt_bias = conv_bf16_f32(e, base + "linear_attn.dt_bias", false);
            L.gdn_norm_w = conv_bf16_f32(e, base + "linear_attn.norm.weight", false);
            if (!L.conv_w || !L.a_log || !L.dt_bias || !L.gdn_norm_w) return false;
            const int gi = i - i / 4;
            L.conv_state = e->conv_base + (size_t)gi * 8192 * 3;
            L.gdn_state = e->gdn_base + (size_t)gi * 32 * 128 * 128;
        }
    }
    return true;
}

// ---------------- launches ----------------
static void quant_rows(Qwen35* e, const u16* x, signed char* qx, float* xs, int M, int K) {
    q35_quant_rows_kernel<<<M, 256, 0, cur_st(e)>>>(x, qx, xs, M, K);
}
static void gemm_qx(Qwen35* e, const signed char* qx, const float* xs, const signed char* w,
                    const float* ws, u16* out, int M, int N, int K, const signed char* wp = nullptr,
                    int out_stride = 0) {
    if (wp) {
        const int ostride = out_stride > 0 ? out_stride : N;
        const bool small_ok = (M <= 32) ||
                              (M <= 512 && N <= 2048 && K <= 2048 && (N % 128) == 0 && (K % 128) == 0);
        if (small_ok) {
            dim3 grid((M + 15) / 16, (N + 127) / 128);
            q35_gemm_i8_packed_smallm_kernel<<<grid, 256, 0, cur_st(e)>>>(qx, wp, xs, ws, out, M, N, K, ostride);
        } else {
            dim3 grid((M + 127) / 128, (N + 255) / 256);
            q35_gemm_i8_packed_kernel<<<grid, Q_THREADS, 0, cur_st(e)>>>(qx, wp, xs, ws, out, M, N, K, ostride);
        }
    } else {
        // Non-packed small projections (e.g. GDN in_proj_a/b N=32): the generic
        // GEMM is 1 block and ~70us; use multi-row GEMV for M=2..16 instead.
        if (M >= 2 && M <= 16 && (K % 512) == 0 && K <= 4096 && (long long)M * K <= 32768) {
            const int grid = (N + 7) / 8;
            const size_t smem = (size_t)M * K;
            const int ostride = out_stride > 0 ? out_stride : N;
            switch (M) {
                case 2: q35_gemv_i8_multi_kernel<2><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 3: q35_gemv_i8_multi_kernel<3><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 4: q35_gemv_i8_multi_kernel<4><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 5: q35_gemv_i8_multi_kernel<5><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 6: q35_gemv_i8_multi_kernel<6><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 7: q35_gemv_i8_multi_kernel<7><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 8: q35_gemv_i8_multi_kernel<8><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 9: q35_gemv_i8_multi_kernel<9><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 10: q35_gemv_i8_multi_kernel<10><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 11: q35_gemv_i8_multi_kernel<11><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 12: q35_gemv_i8_multi_kernel<12><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 13: q35_gemv_i8_multi_kernel<13><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 14: q35_gemv_i8_multi_kernel<14><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 15: q35_gemv_i8_multi_kernel<15><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                case 16: q35_gemv_i8_multi_kernel<16><<<grid, 256, smem, cur_st(e)>>>(qx, xs, w, ws, out, N, K, ostride); return;
                default: break;
            }
        }
        dim3 grid((N + 255) / 256, (M + 127) / 128);
        q35_gemm_i8_kernel<<<grid, Q_THREADS, 0, cur_st(e)>>>(qx, w, xs, ws, out, M, N, K);
    }
}
static void gemv1(Qwen35* e, const u16* x, const signed char* w, const float* ws, u16* out, int N, int K) {
    q35_gemv_m1_kernel<<<(N + 7) / 8, 256, 0, cur_st(e)>>>(x, w, ws, out, N, K);
}
static void gemv_i8(Qwen35* e, const signed char* xq, const float* xs, const signed char* w,
                    const float* ws, u16* out, int N, int K) {
    if (K <= 4096 && (K % 512) == 0)
        q35_gemv_i8_kernel<<<(N + 7) / 8, 256, 0, cur_st(e)>>>(xq, xs, w, ws, out, N, K);
    else
        q35_gemv_i8_generic_kernel<<<(N + 7) / 8, 256, 0, cur_st(e)>>>(xq, xs, w, ws, out, N, K);
}
static bool q35_env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0';
}
static void q35_npu_pack_b_slice(unsigned char* dst, const signed char* w, const float* ws,
                                 int row_off, int n, int k) {
    constexpr int NT = 64, CT = 128, S = 8, TT = 8, COL_A = CT / S;
    const int n_blocks = n / NT, k_chunks = k / CT;
    const int chunk = NT * CT, stride = chunk + NT * 4;
    for (int nb = 0; nb < n_blocks; ++nb) {
        for (int kb = 0; kb < k_chunks; ++kb) {
            unsigned char* d = dst + (long long)(nb * k_chunks + kb) * stride;
            for (int tb = 0; tb < NT / TT; ++tb) {
                for (int ca = 0; ca < COL_A; ++ca) {
                    for (int si = 0; si < S; ++si) {
                        const int o = ((tb * COL_A + ca) * S + si) * TT;
                        for (int ti = 0; ti < TT; ++ti) {
                            const int row = tb * TT + ti;
                            const int col = ca * S + si;
                            d[o + ti] = (unsigned char)w[(long long)(row_off + nb * NT + row) * k +
                                                        kb * CT + col];
                        }
                    }
                }
            }
            for (int j = 0; j < NT; ++j) {
                const float sc = ws[row_off + nb * NT + j];
                std::memcpy(d + chunk + j * 4, &sc, 4);
            }
        }
    }
}
static void q35_npu_pack_b_combined(unsigned char* dst, const signed char* wq, const float* wsq,
                                    int q_off, int nq, const signed char* wz, const float* wsz,
                                    int z_off, int nz, int k) {
    constexpr int NT = 64, CT = 128, S = 8, TT = 8, COL_A = CT / S;
    const int n_blocks = (nq + nz) / NT, k_chunks = k / CT;
    const int chunk = NT * CT, stride = chunk + NT * 4;
    for (int nb = 0; nb < n_blocks; ++nb) {
        const bool is_q = (nb * NT < nq);
        const signed char* w = is_q ? wq : wz;
        const float* ws = is_q ? wsq : wsz;
        const int base = is_q ? (q_off + nb * NT) : (z_off + (nb * NT - nq));
        for (int kb = 0; kb < k_chunks; ++kb) {
            unsigned char* d = dst + (long long)(nb * k_chunks + kb) * stride;
            for (int tb = 0; tb < NT / TT; ++tb) {
                for (int ca = 0; ca < COL_A; ++ca) {
                    for (int si = 0; si < S; ++si) {
                        const int o = ((tb * COL_A + ca) * S + si) * TT;
                        for (int ti = 0; ti < TT; ++ti) {
                            const int row = tb * TT + ti;
                            const int col = ca * S + si;
                            d[o + ti] = (unsigned char)w[(long long)(base + row) * k + kb * CT + col];
                        }
                    }
                }
            }
            for (int j = 0; j < NT; ++j) {
                const float sc = ws[base + j];
                std::memcpy(d + chunk + j * 4, &sc, 4);
            }
        }
    }
}
static void q35_npu_free_state(Qwen35* e) {
    NpuState& np = e->npu;
    if (np.ctx) {
        for (void* b : np.qkv_b) if (b) h3_npu_free(np.ctx, b);
        for (auto& kv : np.insts) if (kv.second) h3_npu_insts_free(np.ctx, kv.second);
        for (int i = 0; i < 2; ++i) {
            if (np.a[i]) h3_npu_free(np.ctx, np.a[i]);
            if (np.c[i]) h3_npu_free(np.ctx, np.c[i]);
        }
        h3_npu_destroy(np.ctx);
    }
    for (int i = 0; i < 2; ++i) {
        if (e->ws[i].npu_qx_ev) hipEventDestroy(e->ws[i].npu_qx_ev);
        e->ws[i].npu_qx_ev = nullptr;
    }
    np.ctx = nullptr;
    np.on = false;
    for (int i = 0; i < 2; ++i) { np.a[i] = nullptr; np.c[i] = nullptr; np.a_wrapped[i] = false; }
    np.qkv_b.clear();
    np.insts.clear();
}
static void q35_npu_init(Qwen35* e) {
    NpuState& np = e->npu;
    if (!q35_env_flag("TANDEM_Q35_NPU")) return;
    np.n_split = 4096;
    if (const char* v = std::getenv("TANDEM_Q35_NPU_N")) {
        int n = std::atoi(v);
        if (n > 0 && n < kQkvDim && (n % 256) == 0) np.n_split = n;
    }
    np.n_igpu = kQkvDim - np.n_split;
    np.n_z = 0;
    if (const char* v = std::getenv("TANDEM_Q35_NPU_Z")) {
        int n = std::atoi(v);
        if (n >= 0 && n <= 4096 && (n % 256) == 0) np.n_z = n;
    }
    np.gdn_n = np.n_split + np.n_z;
    np.min_t = 768;
    if (const char* v = std::getenv("TANDEM_Q35_NPU_MIN_T")) np.min_t = std::atoi(v);
    const char* bd = std::getenv("TANDEM_Q35_NPU_BUILD");
    np.build_dir = bd ? bd : "npu_build/build";
    const std::string prefix = "FLM_GEMM_tn64_kt512_ck128_ma64_mc1_emf_conv_even_npu2_i8i32";
    char err[512] = {0};
    void* ctx = h3_npu_create((np.build_dir + "/" + prefix + ".xclbin").c_str(), "MLIR_AIE", err, sizeof(err));
    if (!ctx) {
        std::fprintf(stderr, "[q35-npu] disabled (xclbin): %s\n", err);
        return;
    }
    np.ctx = ctx;
    np.max_mpad = ((e->max_seq + 255) / 256) * 256;
    if (np.max_mpad < 256) np.max_mpad = 256;
    const int qx_rows_cap = std::min(np.max_mpad, e->max_seq * 2);
    const size_t a_bytes = (size_t)qx_rows_cap * kHidden;
    const size_t c_bytes = (size_t)np.max_mpad * std::max(np.gdn_n, np.n_split) * 4;
    np.b_slice_bytes = (size_t)(np.n_split / 64) * (kHidden / 128) * (64 * 128 + 64 * 4);
    np.gdn_b_bytes = (size_t)(np.gdn_n / 64) * (kHidden / 128) * (64 * 128 + 64 * 4);
    Workspace& w0 = e->ws[0];
    if (hipEventCreateWithFlags(&w0.npu_qx_ev, hipEventDisableTiming) != hipSuccess) w0.npu_qx_ev = nullptr;
    if (h3_npu_wrap(ctx, w0.qx_a, a_bytes) == 0) {
        np.a[0] = w0.qx_a;
        np.a_wrapped[0] = true;
        w0.npu_a = w0.qx_a;
        w0.npu_a_wrapped = true;
        np.max_mpad = qx_rows_cap;
    } else if (h3_npu_alloc(ctx, a_bytes, &np.a[0]) != 0) {
        std::fprintf(stderr, "[q35-npu] alloc/wrap A failed: %s\n", __func__);
        q35_npu_free_state(e);
        return;
    } else {
        w0.npu_a = np.a[0];
    }
    if (h3_npu_alloc(ctx, c_bytes, &np.c[0]) != 0) {
        std::fprintf(stderr, "[q35-npu] alloc C failed: %s\n", __func__);
        q35_npu_free_state(e);
        return;
    }
    w0.npu_c = np.c[0];
    np.a_bytes = a_bytes;
    np.c_bytes = c_bytes;
    np.qkv_b.assign(kLayers, nullptr);
    const int row_off = kQkvDim - np.n_split;
    const char* attn_env = std::getenv("TANDEM_Q35_NPU_ATTN");
    const bool use_attn = !(attn_env && attn_env[0] == '0' && attn_env[1] == 0);
    int n_bufs = 0;
    for (int li = 0; li < kLayers; ++li) {
        const bool is_attn = e->layers[li].is_attn;
        if (is_attn && !use_attn) continue;
        void* b = nullptr;
        const size_t bbytes = is_attn ? np.b_slice_bytes : np.gdn_b_bytes;
        if (h3_npu_alloc_raw(ctx, bbytes, &b) != 0) {
            std::fprintf(stderr, "[q35-npu] alloc B failed li=%d\n", li);
            q35_npu_free_state(e);
            return;
        }
        if (is_attn) {
            const Layer::Lin& src = e->layers[li].q;
            q35_npu_pack_b_slice((unsigned char*)b, src.w, src.s, row_off, np.n_split, kHidden);
        } else {
            const Layer::Lin& q = e->layers[li].qkv;
            const Layer::Lin& z = e->layers[li].z;
            q35_npu_pack_b_combined((unsigned char*)b, q.w, q.s, row_off, np.n_split,
                                    z.w, z.s, 4096 - np.n_z, np.n_z, kHidden);
        }
        if (h3_npu_sync_bo(ctx, b, 0) != 0) {
            std::fprintf(stderr, "[q35-npu] sync B failed li=%d\n", li);
            h3_npu_free(ctx, b);
            q35_npu_free_state(e);
            return;
        }
        np.qkv_b[li] = b;
        ++n_bufs;
    }
    np.on = true;
    std::fprintf(stderr, "[q35-npu] enabled: attn_q_npu=%d gdn_qkv+z_npu=%d (q=%d,z=%d) attn=%d layers=%d mpad_max=%d A=%.1fMB C=%.1fMB\n",
                 np.n_split, np.gdn_n, np.n_split, np.n_z, (int)use_attn, n_bufs, np.max_mpad,
                 np.a_bytes / 1e6, np.c_bytes / 1e6);
}
static void* q35_npu_get_insts(Qwen35* e, int mpad, int n_cols) {
    NpuState& np = e->npu;
    const long long key = ((long long)mpad << 20) | n_cols;
    auto it = np.insts.find(key);
    if (it != np.insts.end()) return it->second;
    const std::string prefix = "FLM_GEMM_tn64_kt512_ck128_ma64_mc1_emf_conv_even_npu2_i8i32";
    const std::string path = np.build_dir + "/" + prefix + "_M" + std::to_string(mpad) +
                             "_K2048_N" + std::to_string(n_cols) + ".bin";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { np.insts[key] = nullptr; return nullptr; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf((size_t)sz);
    size_t got = std::fread(buf.data(), 1, (size_t)sz, f);
    std::fclose(f);
    if (got != (size_t)sz) { np.insts[key] = nullptr; return nullptr; }
    void* h = nullptr;
    if (h3_npu_insts_load(np.ctx, buf.data(), buf.size(), &h) != 0) {
        std::fprintf(stderr, "[q35-npu] load insts failed mpad=%d N=%d: %s\n", mpad, n_cols, path.c_str());
        np.insts[key] = nullptr;
        return nullptr;
    }
    np.insts[key] = h;
    return h;
}
// Attach a secondary workspace to the NPU context: its own A (wrapped qx_a or
// allocated) and C buffers so two requests never alias NPU I/O memory.
static void q35_npu_attach_workspace(Qwen35* e, Workspace& w, int wi) {
    NpuState& np = e->npu;
    if (!np.on || wi < 1 || wi > 1) return;
    std::lock_guard<std::mutex> lk(np.mtx);
    if (hipEventCreateWithFlags(&w.npu_qx_ev, hipEventDisableTiming) != hipSuccess) w.npu_qx_ev = nullptr;
    if (h3_npu_wrap(np.ctx, w.qx_a, np.a_bytes) == 0) {
        np.a[wi] = w.qx_a;
        np.a_wrapped[wi] = true;
        w.npu_a = w.qx_a;
        w.npu_a_wrapped = true;
    } else if (h3_npu_alloc(np.ctx, np.a_bytes, &np.a[wi]) != 0) {
        std::fprintf(stderr, "[q35-npu] ws%d alloc A failed\n", wi);
        return;
    } else {
        w.npu_a = np.a[wi];
    }
    if (h3_npu_alloc(np.ctx, np.c_bytes, &np.c[wi]) != 0) {
        std::fprintf(stderr, "[q35-npu] ws%d alloc C failed\n", wi);
        if (!w.npu_a_wrapped) h3_npu_free(np.ctx, w.npu_a);
        w.npu_a = nullptr;
        return;
    }
    w.npu_c = np.c[wi];
}
static bool ensure_ws_secondary(Qwen35* e) {
    std::lock_guard<std::mutex> lk(e->ws_mtx);
    if (e->ws_ready[1]) return true;
    Workspace& w = e->ws[1];
    if (!alloc_workspace_transient(e, w)) return false;
    if (hipStreamCreate(&w.stream) != hipSuccess) {
        set_err(e, "hipStreamCreate ws1 failed");
        return false;
    }
    q35_npu_attach_workspace(e, w, 1);
    e->ws_ready[1] = true;
    return true;
}
static void dense_auto(Qwen35* e, const u16* x, const Layer::Lin& ln, u16* out, int T, int N, int K,
                       signed char* qx, float* xs) {
    if (T == 1) {
        gemv1(e, x, ln.w, ln.s, out, N, K);
    } else {
        quant_rows(e, x, qx, xs, T, K);
        gemm_qx(e, qx, xs, ln.w, ln.s, out, T, N, K, ln.wp);
    }
}
static void bf16_gemm_router(Qwen35* e, const u16* A, const u16* W, u16* out, int M, int N, int K,
                             bool use_multi = false) {
    if (N <= 256 && (K % 8) == 0) {
        if (use_multi && M >= 2 && M <= 16) {
            dim3 grid((N + 7) / 8, 1);
            q35_router_bf16_multi_kernel<<<grid, 256, 0, cur_st(e)>>>(A, W, out, M, N, K);
        } else if (M <= 16) {
            dim3 grid((N + 127) / 128, 1);
            q35_router_bf16_wmma_m16_kernel<<<grid, 256, 0, cur_st(e)>>>(A, W, out, M, N, K);
        } else {
            dim3 grid((N + 63) / 64, (M + 31) / 32);
            q35_router_bf16_wmma_n64_kernel<<<grid, 128, 0, cur_st(e)>>>(A, W, out, M, N, K);
        }
        return;
    }
    dim3 grid((N + 255) / 256, (M + 255) / 256);
    q35_bf16_gemm_kernel<<<grid, QB_THREADS, 0, cur_st(e)>>>(A, W, out, M, N, K);
}
static void run_lm_head(Qwen35* e, const u16* x, int* out_token, bool keep_logits = false) {
    const int nb = (kVocab + 7) / 8;
    if (e->lm_head_q && kHidden == 2048) {
        quant_rows(e, x, cur_ws(e).qx_a, cur_ws(e).xs_a, 1, kHidden);
        q35_lm_head_i8_kernel<<<nb, 256, 0, cur_st(e)>>>(cur_ws(e).qx_a, cur_ws(e).xs_a, e->lm_head_q,
                                                         e->lm_head_qs, kVocab, kHidden,
                                                         cur_ws(e).part_max, cur_ws(e).part_arg,
                                                         keep_logits ? 1 : 0, cur_ws(e).lm_logits);
    } else {
        q35_lm_head_kernel<<<nb, 256, 0, cur_st(e)>>>(x, e->lm_head, kVocab, kHidden,
                                                     cur_ws(e).part_max, cur_ws(e).part_arg, keep_logits ? 1 : 0,
                                                     cur_ws(e).lm_logits);
    }
    q35_argmax_reduce_kernel<<<1, 256, 0, cur_st(e)>>>(cur_ws(e).part_max, cur_ws(e).part_arg, nb, out_token);
}

static void forward_layers(Qwen35* e, int T, int pos_offset, int state_slot = 0,
                           int n_batch = 0, const int* req_slots = nullptr, const int* req_positions = nullptr,
                           bool chunk_mode = false, int chunk_rows = 0, int chunk_slot = -1, int chunk_pos = 0,
                           bool save_gdn = false,
                           int n_seg = 0, const int* seg_slots = nullptr, const int* seg_offs = nullptr,
                           const int* seg_lens = nullptr) {
    const bool dec = (T == 1 && n_batch == 0);
    Workspace& w = cur_ws(e);
    if (n_batch > 0) {
        if (req_slots) for (int r = 0; r < n_batch; ++r) w.batch_slots[r] = req_slots[r];
        if (req_positions) for (int r = 0; r < n_batch; ++r) w.batch_pos[r] = req_positions[r];
    }
    if (dec && g_dec_pinned_ok) { w.batch_slots[0] = state_slot; w.batch_pos[0] = pos_offset; }
    // initial input_layernorm for layer 0 (h holds raw embeddings)
    prof_begin(e, PC_NORM);
    q35_gemma_norm_kernel<<<T, 256, 0, cur_st(e)>>>(w.h, e->layers[0].in_ln, w.xn, T, kHidden, kEps);
    quant_rows(e, w.xn, w.qx_a, w.xs_a, T, kHidden);
    prof_end(e, PC_NORM);
    if (!g_dump_dir.empty()) {
        dump_buf(e, "00_embed_h", w.h, (size_t)T * kHidden * 2);
        dump_buf(e, "00_xn_in", w.xn, (size_t)T * kHidden * 2);
    }
    for (int li = 0; li < kLayers; ++li) {
        Layer& L = e->layers[li];
        if (li == 3 && !g_dump_dir.empty()) {
            dump_buf(e, "30_h_pre", w.h, (size_t)T * kHidden * 2);
            dump_buf(e, "30_xn_pre", w.xn, (size_t)T * kHidden * 2);
        }
        u16* h = w.h;
        u16* xn = w.xn;
        if (!L.is_attn) {
            prof_begin(e, PC_GDN_PROJ);
            if (dec) {
                gemv_i8(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, kQkvDim, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, 4096, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, 32, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, 32, kHidden);
            } else {
                bool npu_ok = false;
                int npu_n = e->npu.n_split, nrem = kQkvDim - npu_n;
                void* insts = nullptr;
                if (e->npu.on && e->npu.qkv_b[li] && w.npu_a && w.npu_c && T >= e->npu.min_t) {
                    const int mpad = ((T + 255) / 256) * 256;
                    std::lock_guard<std::mutex> lk(e->npu.mtx);
                    if (mpad <= e->npu.max_mpad) insts = q35_npu_get_insts(e, mpad, e->npu.gdn_n);
                }
                const int zrem = 4096 - e->npu.n_z;
                if (insts && w.npu_a_wrapped) {
                    // Let iGPU remainder start immediately after producer; wait producer event
                    // only before NPU reads wrapped A, then overlap NPU with iGPU remainder.
                    hipEventRecord(w.npu_qx_ev, cur_st(e));
                    gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, nrem, kHidden, L.qkv.wp, kQkvDim);
                    gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, zrem, kHidden, L.z.wp, 4096);
                    gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                    hipEventSynchronize(w.npu_qx_ev);
                    double npu_ms = 0.0;
                    int rc = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        if (h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                               e->npu.qkv_b[li], e->npu.gdn_b_bytes,
                                               w.npu_c, e->npu.c_bytes, 0) == 0)
                            rc = h3_npu_gemm_wait(e->npu.ctx, &npu_ms);
                    }
                    if (rc == 0) {
                        npu_ok = true;
                        q35_npu_dual_consumer_kernel<<<T, 256, 0, cur_st(e)>>>(
                            (const int*)w.npu_c, w.xs_a, L.qkv.s, w.qkv, kQkvDim, nrem, npu_n,
                            L.z.s, w.b4096_0, 4096, zrem, e->npu.n_z, T);
                    } else {
                        std::fprintf(stderr, "[q35-npu] gemm failed rc=%d\n", rc);
                    }
                } else if (insts) {
                    hipStreamSynchronize(cur_st(e));
                    if (!w.npu_a_wrapped) {
                        std::memcpy(w.npu_a, w.qx_a, (size_t)T * kHidden);
                        h3_npu_sync_bo(e->npu.ctx, w.npu_a, 0);
                    }
                    double npu_ms = 0.0;
                    int rc = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        if (h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                               e->npu.qkv_b[li], e->npu.gdn_b_bytes,
                                               w.npu_c, e->npu.c_bytes, 0) == 0) {
                            gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, nrem, kHidden, L.qkv.wp, kQkvDim);
                            gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, zrem, kHidden, L.z.wp, 4096);
                            gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                            gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                            rc = h3_npu_gemm_wait(e->npu.ctx, &npu_ms);
                        }
                    }
                    if (rc == 0) {
                        npu_ok = true;
                        q35_npu_dual_consumer_kernel<<<T, 256, 0, cur_st(e)>>>(
                            (const int*)w.npu_c, w.xs_a, L.qkv.s, w.qkv, kQkvDim, nrem, npu_n,
                            L.z.s, w.b4096_0, 4096, zrem, e->npu.n_z, T);
                    } else {
                        std::fprintf(stderr, "[q35-npu] gemm failed rc=%d\n", rc);
                    }
                }
                if (!npu_ok) {
                    gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, kQkvDim, kHidden, L.qkv.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, 4096, kHidden, L.z.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                }
            }
            prof_end(e, PC_GDN_PROJ);
            if (save_gdn) {
                const int gi = li - li / 4;
                const int gk = 16;
                hipMemcpyAsync(e->mtp.gdn_save_qkv + (size_t)gi * gk * 8192, w.qkv,
                               (size_t)T * 8192 * 2, hipMemcpyDeviceToDevice, cur_st(e));
                hipMemcpyAsync(e->mtp.gdn_save_a + (size_t)gi * gk * 32, w.a_buf,
                               (size_t)T * 32 * 2, hipMemcpyDeviceToDevice, cur_st(e));
                hipMemcpyAsync(e->mtp.gdn_save_b + (size_t)gi * gk * 32, w.b_buf,
                               (size_t)T * 32 * 2, hipMemcpyDeviceToDevice, cur_st(e));
            }
            if (li == 0 && !g_dump_dir.empty()) {
                dump_buf(e, "01_qkv_raw", w.qkv, (size_t)T * 8192 * 2);
                dump_buf(e, "01_z", w.b4096_0, (size_t)T * 4096 * 2);
                dump_buf(e, "01_a", w.a_buf, (size_t)T * 32 * 2);
                dump_buf(e, "01_b", w.b_buf, (size_t)T * 32 * 2);
            }
            u16* mixb = w.qkv;
            prof_begin(e, PC_CONV);
            if (n_batch > 0) {
                mixb = w.mix;
                q35_conv1d_batch_kernel<<<dim3(32, n_batch), 256, 0, cur_st(e)>>>(
                    w.qkv, L.conv_w, L.conv_state, (long long)e->conv_bytes, w.batch_slots, w.mix, kQkvDim);
                if (chunk_rows > 0) {
                    u16* cs = slot_u16(L.conv_state, e->conv_bytes, chunk_slot);
                    u16* qp = w.qkv + (size_t)n_batch * 8192;
                    u16* mp = w.mix + (size_t)n_batch * 8192;
                    if (chunk_pos == 0) {
                        dim3 cg((chunk_rows + 63) / 64, 32);
                        q35_conv1d_prefill_kernel<<<cg, 256, 0, cur_st(e)>>>(qp, L.conv_w, cs, mp,
                                                                             chunk_rows, kQkvDim);
                    } else {
                        q35_conv1d_kernel<<<32, 256, 0, cur_st(e)>>>(qp, L.conv_w, cs, mp, chunk_rows, kQkvDim);
                    }
                }
            } else if (dec) {
                if (g_dec_pinned_ok) {
                    q35_conv1d_batch_kernel<<<dim3(32, 1), 256, 0, cur_st(e)>>>(
                        w.qkv, L.conv_w, L.conv_state, (long long)e->conv_bytes, w.batch_slots, w.qkv, kQkvDim);
                } else {
                    u16* cs = slot_u16(L.conv_state, e->conv_bytes, state_slot);
                    q35_conv1d_kernel<<<32, 256, 0, cur_st(e)>>>(w.qkv, L.conv_w, cs, w.qkv, T, kQkvDim);
                }
            } else if (chunk_mode) {
                mixb = w.mix;
                u16* cs = slot_u16(L.conv_state, e->conv_bytes, state_slot);
                if (pos_offset == 0) {
                    dim3 cg((T + 63) / 64, 32);
                    q35_conv1d_prefill_kernel<<<cg, 256, 0, cur_st(e)>>>(w.qkv, L.conv_w, cs,
                                                                         w.mix, T, kQkvDim);
                } else {
                    q35_conv1d_kernel<<<32, 256, 0, cur_st(e)>>>(w.qkv, L.conv_w, cs,
                                                                 w.mix, T, kQkvDim);
                }
            } else {
                mixb = w.mix;
                if (n_seg > 0) {
                    for (int r = 0; r < n_seg; ++r) {
                        const int off = seg_offs[r], len = seg_lens[r];
                        u16* cs = slot_u16(L.conv_state, e->conv_bytes, seg_slots[r]);
                        dim3 cg((len + 63) / 64, 32);
                        q35_conv1d_prefill_kernel<<<cg, 256, 0, cur_st(e)>>>(
                            w.qkv + (size_t)off * 8192, L.conv_w, cs,
                            w.mix + (size_t)off * 8192, len, kQkvDim);
                    }
                } else {
                    u16* cs = slot_u16(L.conv_state, e->conv_bytes, state_slot);
                    dim3 cg((T + 63) / 64, 32);
                    q35_conv1d_prefill_kernel<<<cg, 256, 0, cur_st(e)>>>(w.qkv, L.conv_w, cs,
                                                                         w.mix, T, kQkvDim);
                }
            }
            prof_end(e, PC_CONV);
            if (li == 0 && !g_dump_dir.empty()) dump_buf(e, "02_mix", mixb, (size_t)T * 8192 * 2);
            prof_begin(e, PC_GDN_PREP);
            if (n_batch > 0) {
                q35_gdn_prep_kernel<<<n_batch, 256, 0, cur_st(e)>>>(
                    w.mix, L.a_log, L.dt_bias, w.a_buf, w.b_buf, w.qn, w.kn,
                    w.g_arr, w.beta_arr, n_batch, kGdnScale);
                if (chunk_rows > 0) {
                    q35_gdn_prep_kernel<<<chunk_rows, 256, 0, cur_st(e)>>>(
                        w.mix + (size_t)n_batch * 8192, L.a_log, L.dt_bias, w.a_buf + (size_t)n_batch * 32,
                        w.b_buf + (size_t)n_batch * 32, w.qn + (size_t)n_batch * 2048,
                        w.kn + (size_t)n_batch * 2048, w.g_arr + (size_t)n_batch * 32,
                        w.beta_arr + (size_t)n_batch * 32, chunk_rows, kGdnScale);
                }
            } else {
                q35_gdn_prep_kernel<<<T, 256, 0, cur_st(e)>>>(mixb, L.a_log, L.dt_bias, w.a_buf, w.b_buf,
                                                              w.qn, w.kn, w.g_arr, w.beta_arr, T, kGdnScale);
            }
            prof_end(e, PC_GDN_PREP);
            if (li == 0 && !g_dump_dir.empty()) {
                dump_buf(e, "03_qn", w.qn, (size_t)T * 2048 * 4);
                dump_buf(e, "03_kn", w.kn, (size_t)T * 2048 * 4);
                dump_buf(e, "03_g", w.g_arr, (size_t)T * 32 * 4);
                dump_buf(e, "03_beta", w.beta_arr, (size_t)T * 32 * 4);
            }
            prof_begin(e, PC_GDN_REC);
            if (n_batch > 0) {
                q35_gdn_recur_batch_kernel<<<dim3(256, n_batch), 128, 0, cur_st(e)>>>(
                    w.qn, w.kn, w.mix, w.g_arr, w.beta_arr, L.gdn_state,
                    (long long)e->gdn_bytes, w.batch_slots, w.b4096_1);
                if (chunk_rows > 0) {
                    float* gs = slot_f32(L.gdn_state, e->gdn_bytes, chunk_slot);
                    q35_gdn_recur_kernel<<<256, 128, 0, cur_st(e)>>>(
                        w.qn + (size_t)n_batch * 2048, w.kn + (size_t)n_batch * 2048,
                        w.mix + (size_t)n_batch * 8192, w.g_arr + (size_t)n_batch * 32,
                        w.beta_arr + (size_t)n_batch * 32, gs, w.b4096_1 + (size_t)n_batch * 4096, chunk_rows);
                }
            } else if (dec) {
                if (g_dec_pinned_ok) {
                    q35_gdn_recur_batch_kernel<<<dim3(256, 1), 128, 0, cur_st(e)>>>(
                        w.qn, w.kn, mixb, w.g_arr, w.beta_arr, L.gdn_state,
                        (long long)e->gdn_bytes, w.batch_slots, w.b4096_1);
                } else {
                    float* gs = slot_f32(L.gdn_state, e->gdn_bytes, state_slot);
                    q35_gdn_recur_kernel<<<256, 128, 0, cur_st(e)>>>(w.qn, w.kn, mixb, w.g_arr, w.beta_arr,
                                                                     gs, w.b4096_1, T);
                }
            } else {
                if (n_seg > 0) {
                    for (int r = 0; r < n_seg; ++r) {
                        const int off = seg_offs[r], len = seg_lens[r];
                        float* gs = slot_f32(L.gdn_state, e->gdn_bytes, seg_slots[r]);
                        q35_gdn_recur_kernel<<<256, 128, 0, cur_st(e)>>>(
                            w.qn + (size_t)off * 2048, w.kn + (size_t)off * 2048,
                            mixb + (size_t)off * 8192, w.g_arr + (size_t)off * 32,
                            w.beta_arr + (size_t)off * 32, gs, w.b4096_1 + (size_t)off * 4096, len);
                    }
                } else {
                    float* gs = slot_f32(L.gdn_state, e->gdn_bytes, state_slot);
                    q35_gdn_recur_kernel<<<256, 128, 0, cur_st(e)>>>(w.qn, w.kn, mixb, w.g_arr, w.beta_arr,
                                                                     gs, w.b4096_1, T);
                }
            }
            prof_end(e, PC_GDN_REC);
            if (li == 0 && !g_dump_dir.empty()) dump_buf(e, "04_gdn_o", w.b4096_1, (size_t)T * 4096 * 2);
            prof_begin(e, PC_GDN_GATED);
            const int gblocks = (T * 32 + 7) / 8;
            q35_rmsnorm_gated_kernel<<<gblocks, 256, 0, cur_st(e)>>>(w.b4096_1, w.b4096_0, L.gdn_norm_w,
                                                                     w.b4096_2, T, 32, 128, kEps);
            prof_end(e, PC_GDN_GATED);
            if (li == 0 && !g_dump_dir.empty()) dump_buf(e, "05_gated", w.b4096_2, (size_t)T * 4096 * 2);
            prof_begin(e, PC_OUT_PROJ);
            if (dec) {
                quant_rows(e, w.b4096_2, w.qx_b, w.xs_b, 1, 4096);
                gemv_i8(e, w.qx_b, w.xs_b, L.out.w, L.out.s, w.sub_out, kHidden, 4096);
            } else {
                dense_auto(e, w.b4096_2, L.out, w.sub_out, T, kHidden, 4096, w.qx_a, w.xs_a);
            }
            prof_end(e, PC_OUT_PROJ);
            if (li == 0 && !g_dump_dir.empty()) dump_buf(e, "06_outproj", w.sub_out, (size_t)T * kHidden * 2);
        } else {
            prof_begin(e, PC_ATTN_PROJ);
            if (dec) {
                gemv_i8(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, 8192, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, 512, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, 512, kHidden);
            } else {
                bool npu_ok = false;
                int npu_n = e->npu.n_split, nrem = kQkvDim - npu_n;
                void* insts = nullptr;
                if (e->npu.on && e->npu.qkv_b[li] && w.npu_a && w.npu_c && T >= e->npu.min_t) {
                    const int mpad = ((T + 255) / 256) * 256;
                    std::lock_guard<std::mutex> lk(e->npu.mtx);
                    if (mpad <= e->npu.max_mpad) insts = q35_npu_get_insts(e, mpad, npu_n);
                }
                if (insts && w.npu_a_wrapped) {
                    hipEventRecord(w.npu_qx_ev, cur_st(e));
                    gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, nrem, kHidden, L.q.wp, kQkvDim);
                    gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                    hipEventSynchronize(w.npu_qx_ev);
                    double npu_ms = 0.0;
                    int rc = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        if (h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                               e->npu.qkv_b[li], e->npu.b_slice_bytes,
                                               w.npu_c, e->npu.c_bytes, 0) == 0)
                            rc = h3_npu_gemm_wait(e->npu.ctx, &npu_ms);
                    }
                    if (rc == 0) {
                        npu_ok = true;
                        q35_npu_qkv_consumer_kernel<<<T, 256, 0, cur_st(e)>>>(
                            (const int*)w.npu_c, w.xs_a, L.q.s, w.qkv, T, kQkvDim, nrem, npu_n);
                    } else {
                        std::fprintf(stderr, "[q35-npu] attn gemm failed rc=%d\n", rc);
                    }
                } else if (insts) {
                    hipStreamSynchronize(cur_st(e));
                    if (!w.npu_a_wrapped) {
                        std::memcpy(w.npu_a, w.qx_a, (size_t)T * kHidden);
                        h3_npu_sync_bo(e->npu.ctx, w.npu_a, 0);
                    }
                    double npu_ms = 0.0;
                    int rc = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        if (h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                               e->npu.qkv_b[li], e->npu.b_slice_bytes,
                                               w.npu_c, e->npu.c_bytes, 0) == 0) {
                            gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, nrem, kHidden, L.q.wp, kQkvDim);
                            gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                            gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                            rc = h3_npu_gemm_wait(e->npu.ctx, &npu_ms);
                        }
                    }
                    if (rc == 0) {
                        npu_ok = true;
                        q35_npu_qkv_consumer_kernel<<<T, 256, 0, cur_st(e)>>>(
                            (const int*)w.npu_c, w.xs_a, L.q.s, w.qkv, T, kQkvDim, nrem, npu_n);
                    } else {
                        std::fprintf(stderr, "[q35-npu] attn gemm failed rc=%d\n", rc);
                    }
                }
                if (!npu_ok) {
                    gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, 8192, kHidden, L.q.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                }
            }
            prof_end(e, PC_ATTN_PROJ);
            if (li == 3 && !g_dump_dir.empty()) {
                dump_buf(e, "31_qraw", w.qkv, (size_t)T * 8192 * 2);
                dump_buf(e, "31_kraw", w.kraw, (size_t)T * 512 * 2);
                dump_buf(e, "31_vraw", w.vraw, (size_t)T * 512 * 2);
            }
            prof_begin(e, PC_ATTN_PREP);
            const int blocks = (T * 20 + 7) / 8;
            const int ntiles = (e->max_seq + 31) / 32;
            if (n_batch > 0) {
                const int bblocks = (n_batch * 20 + 7) / 8;
                q35_attn_prep_batch_kernel<<<bblocks, 256, 0, cur_st(e)>>>(
                    w.qkv, w.kraw, w.vraw, L.q_norm_w, L.k_norm_w, e->inv_freq,
                    w.b4096_3, w.b4096_0, L.k_cache, L.v_cache, L.vT_cache,
                    (long long)e->req_kv_bytes, (long long)e->req_vt_bytes,
                    w.batch_slots, w.batch_pos, n_batch, e->max_seq, ntiles);
                if (chunk_rows > 0) {
                    u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, chunk_slot);
                    u16* vc = slot_u16(L.v_cache, e->req_kv_bytes, chunk_slot);
                    u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, chunk_slot);
                    const int cblocks = (chunk_rows * 20 + 7) / 8;
                    q35_attn_prep_kernel<<<cblocks, 256, 0, cur_st(e)>>>(
                        w.qkv + (size_t)n_batch * 8192, w.kraw + (size_t)n_batch * 512,
                        w.vraw + (size_t)n_batch * 512, L.q_norm_w, L.k_norm_w, e->inv_freq,
                        w.b4096_3 + (size_t)n_batch * 4096, w.b4096_0 + (size_t)n_batch * 4096,
                        kc, vc, vtc, chunk_rows, chunk_pos, e->max_seq, ntiles);
                }
            } else if (dec) {
                if (g_dec_pinned_ok) {
                    q35_attn_prep_batch_kernel<<<((1 * 20 + 7) / 8), 256, 0, cur_st(e)>>>(
                        w.qkv, w.kraw, w.vraw, L.q_norm_w, L.k_norm_w, e->inv_freq,
                        w.b4096_3, w.b4096_0, L.k_cache, L.v_cache, L.vT_cache,
                        (long long)e->req_kv_bytes, (long long)e->req_vt_bytes,
                        w.batch_slots, w.batch_pos, 1, e->max_seq, ntiles);
                } else {
                    u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, state_slot);
                    u16* vc = slot_u16(L.v_cache, e->req_kv_bytes, state_slot);
                    u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, state_slot);
                    q35_attn_prep_kernel<<<blocks, 256, 0, cur_st(e)>>>(w.qkv, w.kraw, w.vraw, L.q_norm_w,
                        L.k_norm_w, e->inv_freq, w.b4096_3, w.b4096_0, kc, vc, vtc,
                        T, pos_offset, e->max_seq, ntiles);
                }
            } else {
                if (n_seg > 0) {
                    for (int r = 0; r < n_seg; ++r) {
                        const int off = seg_offs[r], len = seg_lens[r];
                        u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, seg_slots[r]);
                        u16* vc = slot_u16(L.v_cache, e->req_kv_bytes, seg_slots[r]);
                        u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, seg_slots[r]);
                        const int sblocks = (len * 20 + 7) / 8;
                        q35_attn_prep_kernel<<<sblocks, 256, 0, cur_st(e)>>>(
                            w.qkv + (size_t)off * 8192, w.kraw + (size_t)off * 512,
                            w.vraw + (size_t)off * 512, L.q_norm_w, L.k_norm_w, e->inv_freq,
                            w.b4096_3 + (size_t)off * 4096, w.b4096_0 + (size_t)off * 4096,
                            kc, vc, vtc, len, 0, e->max_seq, ntiles);
                    }
                } else {
                    u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, state_slot);
                    u16* vc = slot_u16(L.v_cache, e->req_kv_bytes, state_slot);
                    u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, state_slot);
                    q35_attn_prep_kernel<<<blocks, 256, 0, cur_st(e)>>>(w.qkv, w.kraw, w.vraw, L.q_norm_w,
                        L.k_norm_w, e->inv_freq, w.b4096_3, w.b4096_0, kc, vc, vtc,
                        T, pos_offset, e->max_seq, ntiles);
                }
            }
            prof_end(e, PC_ATTN_PREP);
            if (li == 3 && !g_dump_dir.empty()) {
                dump_buf(e, "32_q_out", w.b4096_3, (size_t)T * 4096 * 2);
                dump_buf(e, "32_gate", w.b4096_0, (size_t)T * 4096 * 2);
            }
            if (n_batch > 0) {
                prof_begin(e, PC_ATTN_CORE);
                q35_attn_decode_batch_kernel<<<dim3(16, n_batch), 256, 0, cur_st(e)>>>(
                    w.b4096_3, L.k_cache, L.v_cache, (long long)e->req_kv_bytes,
                    w.batch_slots, w.batch_pos, w.b4096_1, e->max_seq);
                if (chunk_rows > 0) {
                    u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, chunk_slot);
                    u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, chunk_slot);
                    dim3 gd((chunk_rows + ATTN_ROWS - 1) / ATTN_ROWS, 16);
                    q35_attn_prefill_kernel<<<gd, ATTN_THREADS, 0, cur_st(e)>>>(
                        w.b4096_3 + (size_t)n_batch * 4096, kc, vtc,
                        w.b4096_1 + (size_t)n_batch * 4096, chunk_rows, chunk_pos, e->max_seq);
                }
                prof_end(e, PC_ATTN_CORE);
                prof_begin(e, PC_GATE_MUL);
                q35_gate_mul_quant_kernel<<<T, 256, 0, cur_st(e)>>>(w.b4096_1, w.b4096_0, w.qx_a, w.xs_a, T);
                prof_end(e, PC_GATE_MUL);
                prof_begin(e, PC_O_PROJ);
                gemm_qx(e, w.qx_a, w.xs_a, L.o.w, L.o.s, w.sub_out, T, kHidden, 4096, L.o.wp);
                prof_end(e, PC_O_PROJ);
            } else if (dec) {
                prof_begin(e, PC_ATTN_CORE);
                if (g_dec_pinned_ok) {
                    q35_attn_decode_batch_kernel<<<dim3(16, 1), 256, 0, cur_st(e)>>>(
                        w.b4096_3, L.k_cache, L.v_cache, (long long)e->req_kv_bytes,
                        w.batch_slots, w.batch_pos, w.b4096_1, e->max_seq);
                } else {
                    u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, state_slot);
                    u16* vc = slot_u16(L.v_cache, e->req_kv_bytes, state_slot);
                    q35_attn_decode_kernel<<<16, 256, 0, cur_st(e)>>>(w.b4096_3, kc, vc,
                                                                      w.b4096_1, pos_offset + 1, e->max_seq);
                }
                prof_end(e, PC_ATTN_CORE);
                if (li == 3 && !g_dump_dir.empty()) dump_buf(e, "33_attn_out", w.b4096_1, (size_t)T * 4096 * 2);
                prof_begin(e, PC_GATE_MUL);
                q35_gate_mul_quant_kernel<<<1, 256, 0, cur_st(e)>>>(w.b4096_1, w.b4096_0, w.qx_b, w.xs_b, 1);
                prof_end(e, PC_GATE_MUL);
                prof_begin(e, PC_O_PROJ);
                gemv_i8(e, w.qx_b, w.xs_b, L.o.w, L.o.s, w.sub_out, kHidden, 4096);
                prof_end(e, PC_O_PROJ);
            } else {
                prof_begin(e, PC_ATTN_CORE);
                if (n_seg > 0) {
                    for (int r = 0; r < n_seg; ++r) {
                        const int off = seg_offs[r], len = seg_lens[r];
                        u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, seg_slots[r]);
                        u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, seg_slots[r]);
                        dim3 gd((len + ATTN_ROWS - 1) / ATTN_ROWS, 16);
                        q35_attn_prefill_kernel<<<gd, ATTN_THREADS, 0, cur_st(e)>>>(
                            w.b4096_3 + (size_t)off * 4096, kc, vtc,
                            w.b4096_1 + (size_t)off * 4096, len, 0, e->max_seq);
                    }
                } else {
                    u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, state_slot);
                    u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, state_slot);
                    dim3 gd((T + ATTN_ROWS - 1) / ATTN_ROWS, 16);
                    q35_attn_prefill_kernel<<<gd, ATTN_THREADS, 0, cur_st(e)>>>(w.b4096_3, kc, vtc,
                                                                                 w.b4096_1, T, pos_offset, e->max_seq);
                }
                prof_end(e, PC_ATTN_CORE);
                if (li == 3 && !g_dump_dir.empty()) dump_buf(e, "33_attn_out", w.b4096_1, (size_t)T * 4096 * 2);
                prof_begin(e, PC_GATE_MUL);
                q35_gate_mul_quant_kernel<<<T, 256, 0, cur_st(e)>>>(w.b4096_1, w.b4096_0, w.qx_a, w.xs_a, T);
                prof_end(e, PC_GATE_MUL);
                prof_begin(e, PC_O_PROJ);
                gemm_qx(e, w.qx_a, w.xs_a, L.o.w, L.o.s, w.sub_out, T, kHidden, 4096, L.o.wp);
                prof_end(e, PC_O_PROJ);
                if (li == 3 && !g_dump_dir.empty()) {
                    dump_buf(e, "34_qx_gate", w.qx_a, (size_t)T * 4096);
                    dump_buf(e, "34_xs_gate", w.xs_a, (size_t)T * 4);
                }
            }
            if (li == 3 && !g_dump_dir.empty()) dump_buf(e, "35_outproj", w.sub_out, (size_t)T * kHidden * 2);
        }
        prof_begin(e, PC_NORM);
        q35_add_gemma_norm_quant_kernel<<<T, 256, 0, cur_st(e)>>>(h, w.sub_out, L.post_ln, h, xn,
                                                                  w.qx_a, w.xs_a, T, kHidden, kEps);
        prof_end(e, PC_NORM);
        if ((li == 0 || li == 3) && !g_dump_dir.empty()) {
            const std::string pre = li == 0 ? "10_" : "40_";
            dump_buf(e, pre + "h_post", h, (size_t)T * kHidden * 2);
            dump_buf(e, pre + "xn_post", xn, (size_t)T * kHidden * 2);
        }

        if (dec) {
            prof_begin(e, PC_ROUTER_G);
            q35_router_decode_v2<<<129, 256, 0, cur_st(e)>>>(xn, L.router_w, L.shared_gate_w,
                                                              w.logits, w.sgate, kHidden);
            prof_end(e, PC_ROUTER_G);
            prof_begin(e, PC_TOPK);
            q35_topk_softmax_warp_kernel<<<1, 32, 0, cur_st(e)>>>(w.logits, w.topk_ids, w.topk_w, 1, kExperts);
            prof_end(e, PC_TOPK);
        } else {
            prof_begin(e, PC_ROUTER_G);
            bf16_gemm_router(e, xn, L.router_w, w.logits, T, kExperts, kHidden, n_batch > 0);
            prof_end(e, PC_ROUTER_G);
            prof_begin(e, PC_TOPK);
            q35_topk_softmax_warp_kernel<<<T, 32, 0, cur_st(e)>>>(w.logits, w.topk_ids, w.topk_w, T, kExperts);
            prof_end(e, PC_TOPK);
            prof_begin(e, PC_ROUTER);
            q35_bf16_dot1_kernel<<<T, 256, 0, cur_st(e)>>>(xn, L.shared_gate_w, w.sgate, T, kHidden);
            prof_end(e, PC_ROUTER);
        }
        if (li == 0 && !g_dump_dir.empty()) {
            dump_buf(e, "11_router", w.logits, (size_t)T * 256 * 2);
            dump_buf(e, "11_tids", w.topk_ids, (size_t)T * 8 * 4);
            dump_buf(e, "11_tw", w.topk_w, (size_t)T * 8 * 4);
            dump_buf(e, "11_sgate", w.sgate, (size_t)T * 2);
        }

        prof_begin(e, PC_SHARED);
        if (dec) {
            q35_gemv_i8_kernel<<<kI / 8, 256, 0, cur_st(e)>>>(w.qx_a, w.xs_a, L.sg.w, L.sg.s,
                                                               w.sg, kI, kHidden);
            q35_gemv_i8_kernel<<<kI / 8, 256, 0, cur_st(e)>>>(w.qx_a, w.xs_a, L.su.w, L.su.s,
                                                               w.su, kI, kHidden);
            q35_silu_mul_quant_kernel<<<1, 256, 0, cur_st(e)>>>(w.sg, w.su, w.qx_b, w.xs_b, 1, kI);
            gemv_i8(e, w.qx_b, w.xs_b, L.sd.w, L.sd.s, w.shared_out, kHidden, kI);
        } else {
            gemm_qx(e, w.qx_a, w.xs_a, L.sg.w, L.sg.s, w.sg, T, kI, kHidden, L.sg.wp);
            gemm_qx(e, w.qx_a, w.xs_a, L.su.w, L.su.s, w.su, T, kI, kHidden, L.su.wp);
            q35_silu_mul_quant_kernel<<<T, 256, 0, cur_st(e)>>>(w.sg, w.su, w.qx_b, w.xs_b, T, kI);
            gemm_qx(e, w.qx_b, w.xs_b, L.sd.w, L.sd.s, w.shared_out, T, kHidden, kI, L.sd.wp);
        }
        prof_end(e, PC_SHARED);

        if (dec) {
            prof_begin(e, PC_MOE_GU);
            dim3 gu_g(kI / 8, kTopK * 2);
            q35_moe_gateup_gemv_decode<<<gu_g, 256, 0, cur_st(e)>>>(w.qx_a, w.xs_a, w.topk_ids,
                L.e_gate_w, L.e_up_w, L.e_gate_s, L.e_up_s, w.gate_pair, w.up_pair, kHidden, kI, kTopK);
            prof_end(e, PC_MOE_GU);
            prof_begin(e, PC_MOE_Q);
            q35_silu_mul_quant_kernel<<<kTopK, 256, 0, cur_st(e)>>>(w.gate_pair, w.up_pair, w.inter_q,
                                                                    w.inter_s, kTopK, kI);
            prof_end(e, PC_MOE_Q);
            prof_begin(e, PC_MOE_DN);
            q35_moe_down_decode_kernel<<<kHidden / 8, 256, 0, cur_st(e)>>>(w.inter_q, w.inter_s,
                w.topk_ids, w.topk_w, L.e_down_w, L.e_down_s, w.routed, kHidden, kI, kTopK, 1.0f);
            prof_end(e, PC_MOE_DN);
        } else {
            prof_begin(e, PC_MOE);
            const bool packed_ok_all = L.e_gate_wp && L.e_gate_wp[0] && L.e_up_wp && L.e_up_wp[0] &&
                                       L.e_down_wp && L.e_down_wp[0];
            if (n_batch > 0 && chunk_rows == 0 && T <= 16 && packed_ok_all) {
                // Device-side routing + persistent fixed-grid kernels (no host sync,
                // graph-capturable); union of active experts weighted read once.
                const int P = T * kTopK;
                q35_moe_route_batch_kernel<<<1, 256, 0, cur_st(e)>>>(
                    w.topk_ids, P, kExperts, w.tile_expert, w.tile_pos0, w.tile_nvalid,
                    w.pair_orig, w.tile_count);
                constexpr int kPersistBlocks = 256;
                q35_moe_gemm_expert_persist_kernel<false, 512, 128, 128><<<kPersistBlocks, 512, 0, cur_st(e)>>>(
                    w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, w.tile_count,
                    L.e_gate_wp, L.e_gate_s, w.xs_a, nullptr, w.gate_pair, kI, kHidden);
                q35_moe_gemm_expert_persist_kernel<false, 512, 128, 128><<<kPersistBlocks, 512, 0, cur_st(e)>>>(
                    w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, w.tile_count,
                    L.e_up_wp, L.e_up_s, w.xs_a, nullptr, w.up_pair, kI, kHidden);
                q35_silu_mul_quant_kernel<<<P, 256, 0, cur_st(e)>>>(w.gate_pair, w.up_pair, w.inter_q,
                                                                    w.inter_s, P, kI);
                q35_moe_gemm_expert_persist_kernel<true, 512, 128, 128><<<kPersistBlocks, 512, 0, cur_st(e)>>>(
                    w.inter_q, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, w.tile_count,
                    L.e_down_wp, L.e_down_s, w.inter_s, w.topk_w, w.down_pair, kHidden, kI);
                q35_moe_combine_kernel<<<T, 256, 0, cur_st(e)>>>(w.down_pair, w.routed, T, kHidden, kTopK);
            } else {
            hipStreamSynchronize(cur_st(e));
            int counts[kExperts] = {0};
            const int P = T * kTopK;
            const int* tids = w.topk_ids;
            for (int p = 0; p < P; ++p) counts[tids[p]]++;
            int offs[kExperts + 1];
            offs[0] = 0;
            for (int x = 0; x < kExperts; ++x) offs[x + 1] = offs[x] + counts[x];
            int cur[kExperts];
            std::memcpy(cur, offs, sizeof(int) * kExperts);
            int* porig = w.pair_orig;
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < kTopK; ++s) {
                    const int ex = tids[t * kTopK + s];
                    porig[cur[ex]++] = t * kTopK + s;
                }
            int tiles = 0;
            const int moe_bm = MOE_BM;
            const bool packed_ok = L.e_gate_wp && L.e_gate_wp[0] && L.e_up_wp && L.e_up_wp[0] &&
                                   L.e_down_wp && L.e_down_wp[0];
            int b_off[4] = {0, 0, 0, 0}, b_cnt[4] = {0, 0, 0, 0};
            if (packed_ok) {
                // bucket active experts by routed-pair count: <=32, <=64, >64
                for (int b = 0; b < 3; ++b) {
                    b_off[b] = tiles;
                    for (int x = 0; x < kExperts; ++x) {
                        const int c = counts[x];
                        if (c <= 0 || tiles >= e->max_tiles) continue;
                        const bool in_b = (b == 2);
                        if (!in_b) continue;
                        w.tile_expert[tiles] = x;
                        w.tile_pos0[tiles] = offs[x];
                        w.tile_nvalid[tiles] = c;
                        ++tiles;
                    }
                    b_cnt[b] = tiles - b_off[b];
                }
            } else {
                for (int x = 0; x < kExperts; ++x) {
                    const int c = counts[x], base = offs[x];
                    for (int j = 0; j < c; j += moe_bm) {
                        if (tiles >= e->max_tiles) break;
                        w.tile_expert[tiles] = x;
                        w.tile_pos0[tiles] = base + j;
                        int nv = c - j;
                        if (nv > moe_bm) nv = moe_bm;
                        w.tile_nvalid[tiles] = nv;
                        ++tiles;
                    }
                }
            }
            if (packed_ok) {
                auto run_gate_bucket = [&](auto tag_cap, int b) {
                    constexpr int CAP = decltype(tag_cap)::value;
                    if (!b_cnt[b]) return;
                    dim3 gg(kI / 128, b_cnt[b]);
                    const int off = b_off[b];
                    q35_moe_gemm_expert_dyn_kernel<false, 512, 128, CAP><<<gg, 512, 0, cur_st(e)>>>(
                        w.qx_a, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                        w.tile_nvalid + off, L.e_gate_wp, L.e_gate_s, w.xs_a, nullptr,
                        w.gate_pair, kI, kHidden);
                    q35_moe_gemm_expert_dyn_kernel<false, 512, 128, CAP><<<gg, 512, 0, cur_st(e)>>>(
                        w.qx_a, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                        w.tile_nvalid + off, L.e_up_wp, L.e_up_s, w.xs_a, nullptr,
                        w.up_pair, kI, kHidden);
                };
                auto run_down_bucket = [&](auto tag_cap, int b) {
                    constexpr int CAP = decltype(tag_cap)::value;
                    if (!b_cnt[b]) return;
                    dim3 gd(kHidden / 128, b_cnt[b]);
                    const int off = b_off[b];
                    q35_moe_gemm_expert_dyn_kernel<true, 512, 128, CAP><<<gd, 512, 0, cur_st(e)>>>(
                        w.inter_q, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                        w.tile_nvalid + off, L.e_down_wp, L.e_down_s, w.inter_s, w.topk_w,
                        w.down_pair, kHidden, kI);
                };
                struct TC32 { enum { value = 32 }; };
                struct TC64 { enum { value = 64 }; };
                struct TC128 { enum { value = 128 }; };
                run_gate_bucket(TC32{}, 0);
                run_gate_bucket(TC64{}, 1);
                run_gate_bucket(TC128{}, 2);
                q35_silu_mul_quant_kernel<<<P, 256, 0, cur_st(e)>>>(w.gate_pair, w.up_pair, w.inter_q,
                                                                    w.inter_s, P, kI);
                run_down_bucket(TC32{}, 0);
                run_down_bucket(TC64{}, 1);
                run_down_bucket(TC128{}, 2);
            } else {
                dim3 grp_g(2, tiles);
                dim3 grp_d(8, tiles);
                q35_moe_gemm_group_kernel64<false><<<grp_g, 512, 0, cur_st(e)>>>(
                    w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_gate_w,
                    L.e_gate_s, w.xs_a, nullptr, w.gate_pair, kI, kHidden);
                q35_moe_gemm_group_kernel64<false><<<grp_g, 512, 0, cur_st(e)>>>(
                    w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_up_w,
                    L.e_up_s, w.xs_a, nullptr, w.up_pair, kI, kHidden);
                q35_silu_mul_quant_kernel<<<P, 256, 0, cur_st(e)>>>(w.gate_pair, w.up_pair, w.inter_q,
                                                                    w.inter_s, P, kI);
                q35_moe_gemm_group_kernel64<true><<<grp_d, 512, 0, cur_st(e)>>>(
                    w.inter_q, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_down_w,
                    L.e_down_s, w.inter_s, w.topk_w, w.down_pair, kHidden, kI);
            }
            q35_moe_combine_kernel<<<T, 256, 0, cur_st(e)>>>(w.down_pair, w.routed, T, kHidden, kTopK);
            if (li == 0 && !g_dump_dir.empty()) {
                dump_buf(e, "15_sg", w.sg, (size_t)T * 512 * 2);
                dump_buf(e, "15_su", w.su, (size_t)T * 512 * 2);
                dump_buf(e, "15_sact", w.sact, (size_t)T * 512 * 2);
                dump_buf(e, "15_shared_out", w.shared_out, (size_t)T * kHidden * 2);
                dump_buf(e, "16_gate_pair", w.gate_pair, (size_t)T * 8 * 512 * 2);
                dump_buf(e, "16_up_pair", w.up_pair, (size_t)T * 8 * 512 * 2);
                dump_buf(e, "16_inter_q", w.inter_q, (size_t)T * 8 * 512);
                dump_buf(e, "16_inter_s", w.inter_s, (size_t)T * 8 * 4);
                dump_buf(e, "17_down_pair", w.down_pair, (size_t)T * 8 * kHidden * 2);
            }
            }
        }
        prof_end(e, PC_MOE);
        if (li == 0 && !g_dump_dir.empty()) {
            if (dec) {
                dump_buf(e, "15_sg", w.sg, (size_t)512 * 2);
                dump_buf(e, "15_su", w.su, (size_t)512 * 2);
                dump_buf(e, "15_sact", w.sact, (size_t)512 * 2);
                dump_buf(e, "15_shared_out", w.shared_out, (size_t)kHidden * 2);
                dump_buf(e, "16_inter_dec", w.gate_pair, (size_t)8 * 512 * 2);
            }
            dump_buf(e, "18_routed", w.routed, (size_t)T * kHidden * 2);
        }
        const float* next_w = (li + 1 < kLayers) ? e->layers[li + 1].in_ln : e->final_norm;
        prof_begin(e, PC_COMBINE);
        if (li + 1 < kLayers) {
            q35_combine_shared_norm_kernel<true><<<T, 256, 0, cur_st(e)>>>(
                h, w.routed, w.shared_out, w.sgate, next_w, h, xn, w.qx_a, w.xs_a, T, kHidden, kEps);
        } else {
            q35_combine_shared_norm_kernel<false><<<T, 256, 0, cur_st(e)>>>(
                h, w.routed, w.shared_out, w.sgate, next_w, h, xn, w.qx_a, w.xs_a, T, kHidden, kEps);
        }
            prof_end(e, PC_COMBINE);
        if ((li == 0 || li == 3) && !g_dump_dir.empty()) {
            const std::string pre = li == 0 ? "20_" : "50_";
            dump_buf(e, pre + "h_next", h, (size_t)T * kHidden * 2);
            dump_buf(e, pre + "xn_next", xn, (size_t)T * kHidden * 2);
        }
    }
}

// Single-request per-layer forward context used by the layer-interleaved
// cross-request scheduler. Supports dec (T=1) and prefill/chunk (T>=1), with
// an async-NPU suspend point inside GDN/attention projections so another
// request's layer can execute on the same HIP stream while the NPU runs.
struct FwdCtx {
    int T = 0;
    int pos_offset = 0;
    int state_slot = 0;
    bool chunk_mode = false;
    bool dec = false;
    int ws = 0;
    int li = 0;
    int phase = 0;          // 0: start of layer, 1: resume after async NPU submit
    bool allow_npu = true;
    bool suspended = false;
    int npu_mode = 0;       // 1: gdn qkv/z, 2: attn qkv
    void* npu_insts = nullptr;
    int npu_n = 0, nrem = 0, zrem = 0;
};

static void fwd_ctx_begin(Qwen35* e, FwdCtx& c) {
    g_tl_ws = c.ws;
    Workspace& w = cur_ws(e);
    q35_gemma_norm_kernel<<<c.T, 256, 0, cur_st(e)>>>(w.h, e->layers[0].in_ln, w.xn, c.T, kHidden, kEps);
    quant_rows(e, w.xn, w.qx_a, w.xs_a, c.T, kHidden);
    c.li = 0;
    c.phase = 0;
    c.suspended = false;
    c.npu_mode = 0;
}

static void fwd_ctx_one_layer(Qwen35* e, FwdCtx& c) {
    g_tl_ws = c.ws;
    Workspace& w = cur_ws(e);
    Layer& L = e->layers[c.li];
    const int T = c.T;
    const int li = c.li;
    const int pos_offset = c.pos_offset;
    const int state_slot = c.state_slot;
    const bool dec = c.dec;
    hipStream_t st = cur_st(e);
    u16* h = w.h;
    u16* xn = w.xn;
    c.suspended = false;

    if (!L.is_attn) {
        // ---- GDN projection (phase 0) ----
        if (c.phase == 0) {
            if (dec) {
                gemv_i8(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, kQkvDim, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, 4096, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, 32, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, 32, kHidden);
            } else {
                int npu_n = e->npu.n_split, nrem = kQkvDim - npu_n;
                void* insts = nullptr;
                if (c.allow_npu && e->npu.on && e->npu.qkv_b[li] && w.npu_a && w.npu_c &&
                    T >= e->npu.min_t) {
                    const int mpad = ((T + 255) / 256) * 256;
                    std::lock_guard<std::mutex> lk(e->npu.mtx);
                    if (mpad <= e->npu.max_mpad) insts = q35_npu_get_insts(e, mpad, e->npu.gdn_n);
                }
                const int zrem = 4096 - e->npu.n_z;
                if (insts && w.npu_a_wrapped) {
                    hipEventRecord(w.npu_qx_ev, st);
                    gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, nrem, kHidden, L.qkv.wp, kQkvDim);
                    gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, zrem, kHidden, L.z.wp, 4096);
                    gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                    hipEventSynchronize(w.npu_qx_ev);
                    int sret = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        sret = h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                                  e->npu.qkv_b[li], e->npu.gdn_b_bytes,
                                                  w.npu_c, e->npu.c_bytes, 0);
                    }
                    if (sret == 0) {
                        c.npu_mode = 1;
                        c.npu_insts = insts;
                        c.npu_n = npu_n;
                        c.nrem = nrem;
                        c.zrem = zrem;
                        c.phase = 1;
                        c.suspended = true;
                        return;
                    }
                    gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, kQkvDim, kHidden, L.qkv.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, 4096, kHidden, L.z.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                } else if (insts) {
                    hipStreamSynchronize(st);
                    if (!w.npu_a_wrapped) {
                        std::memcpy(w.npu_a, w.qx_a, (size_t)T * kHidden);
                        h3_npu_sync_bo(e->npu.ctx, w.npu_a, 0);
                    }
                    int rc = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        if (h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                               e->npu.qkv_b[li], e->npu.gdn_b_bytes,
                                               w.npu_c, e->npu.c_bytes, 0) == 0) {
                            gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, nrem, kHidden, L.qkv.wp, kQkvDim);
                            gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, zrem, kHidden, L.z.wp, 4096);
                            gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                            gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                            rc = h3_npu_gemm_wait(e->npu.ctx, nullptr);
                        }
                    }
                    if (rc != 0) {
                        gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, kQkvDim, kHidden, L.qkv.wp);
                        gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, 4096, kHidden, L.z.wp);
                        gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                        gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                    }
                } else {
                    gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, kQkvDim, kHidden, L.qkv.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, 4096, kHidden, L.z.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
                }
                c.phase = 0;
            }
        } else {
            // phase 1: finish async GDN NPU GEMM and merge consumer
            int rc = -1;
            {
                std::lock_guard<std::mutex> lk(e->npu.mtx);
                rc = h3_npu_gemm_wait(e->npu.ctx, nullptr);
            }
            if (rc == 0) {
                q35_npu_dual_consumer_kernel<<<T, 256, 0, st>>>(
                    (const int*)w.npu_c, w.xs_a, L.qkv.s, w.qkv, kQkvDim, c.nrem, c.npu_n,
                    L.z.s, w.b4096_0, 4096, c.zrem, e->npu.n_z, T);
            } else {
                std::fprintf(stderr, "[q35-npu] interleaved gdn gemm failed rc=%d\n", rc);
                gemm_qx(e, w.qx_a, w.xs_a, L.qkv.w, L.qkv.s, w.qkv, T, kQkvDim, kHidden, L.qkv.wp);
                gemm_qx(e, w.qx_a, w.xs_a, L.z.w, L.z.s, w.b4096_0, T, 4096, kHidden, L.z.wp);
                gemm_qx(e, w.qx_a, w.xs_a, L.a.w, L.a.s, w.a_buf, T, 32, kHidden, L.a.wp);
                gemm_qx(e, w.qx_a, w.xs_a, L.b.w, L.b.s, w.b_buf, T, 32, kHidden, L.b.wp);
            }
            c.phase = 0;
            c.npu_mode = 0;
        }
        // ---- conv / GDN / out_proj ----
        u16* mixb = w.qkv;
        if (dec) {
            u16* cs = slot_u16(L.conv_state, e->conv_bytes, state_slot);
            q35_conv1d_kernel<<<32, 256, 0, st>>>(w.qkv, L.conv_w, cs, w.qkv, T, kQkvDim);
            q35_gdn_prep_kernel<<<T, 256, 0, st>>>(mixb, L.a_log, L.dt_bias, w.a_buf, w.b_buf,
                                                   w.qn, w.kn, w.g_arr, w.beta_arr, T, kGdnScale);
            float* gs = slot_f32(L.gdn_state, e->gdn_bytes, state_slot);
            q35_gdn_recur_kernel<<<256, 128, 0, st>>>(w.qn, w.kn, mixb, w.g_arr, w.beta_arr, gs, w.b4096_1, T);
        } else {
            mixb = w.mix;
            u16* cs = slot_u16(L.conv_state, e->conv_bytes, state_slot);
            if (c.chunk_mode && pos_offset != 0) {
                q35_conv1d_kernel<<<32, 256, 0, st>>>(w.qkv, L.conv_w, cs, w.mix, T, kQkvDim);
            } else {
                dim3 cg((T + 63) / 64, 32);
                q35_conv1d_prefill_kernel<<<cg, 256, 0, st>>>(w.qkv, L.conv_w, cs, w.mix, T, kQkvDim);
            }
            q35_gdn_prep_kernel<<<T, 256, 0, st>>>(mixb, L.a_log, L.dt_bias, w.a_buf, w.b_buf,
                                                   w.qn, w.kn, w.g_arr, w.beta_arr, T, kGdnScale);
            float* gs = slot_f32(L.gdn_state, e->gdn_bytes, state_slot);
            q35_gdn_recur_kernel<<<256, 128, 0, st>>>(w.qn, w.kn, mixb, w.g_arr, w.beta_arr, gs, w.b4096_1, T);
        }
        const int gblocks = (T * 32 + 7) / 8;
        q35_rmsnorm_gated_kernel<<<gblocks, 256, 0, st>>>(w.b4096_1, w.b4096_0, L.gdn_norm_w,
                                                          w.b4096_2, T, 32, 128, kEps);
        if (dec) {
            quant_rows(e, w.b4096_2, w.qx_b, w.xs_b, 1, 4096);
            gemv_i8(e, w.qx_b, w.xs_b, L.out.w, L.out.s, w.sub_out, kHidden, 4096);
        } else {
            dense_auto(e, w.b4096_2, L.out, w.sub_out, T, kHidden, 4096, w.qx_a, w.xs_a);
        }
    } else {
        // ---- attention projection (phase 0 / resume phase 1) ----
        if (c.phase == 0) {
            if (dec) {
                gemv_i8(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, 8192, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, 512, kHidden);
                gemv_i8(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, 512, kHidden);
            } else {
                int npu_n = e->npu.n_split, nrem = kQkvDim - npu_n;
                void* insts = nullptr;
                if (c.allow_npu && e->npu.on && e->npu.qkv_b[li] && w.npu_a && w.npu_c &&
                    T >= e->npu.min_t) {
                    const int mpad = ((T + 255) / 256) * 256;
                    std::lock_guard<std::mutex> lk(e->npu.mtx);
                    if (mpad <= e->npu.max_mpad) insts = q35_npu_get_insts(e, mpad, npu_n);
                }
                if (insts && w.npu_a_wrapped) {
                    hipEventRecord(w.npu_qx_ev, st);
                    gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, nrem, kHidden, L.q.wp, kQkvDim);
                    gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                    hipEventSynchronize(w.npu_qx_ev);
                    int sret = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        sret = h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                                  e->npu.qkv_b[li], e->npu.b_slice_bytes,
                                                  w.npu_c, e->npu.c_bytes, 0);
                    }
                    if (sret == 0) {
                        c.npu_mode = 2;
                        c.npu_insts = insts;
                        c.npu_n = npu_n;
                        c.nrem = nrem;
                        c.phase = 1;
                        c.suspended = true;
                        return;
                    }
                    gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, 8192, kHidden, L.q.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                } else if (insts) {
                    hipStreamSynchronize(st);
                    if (!w.npu_a_wrapped) {
                        std::memcpy(w.npu_a, w.qx_a, (size_t)T * kHidden);
                        h3_npu_sync_bo(e->npu.ctx, w.npu_a, 0);
                    }
                    int rc = -1;
                    {
                        std::lock_guard<std::mutex> lk(e->npu.mtx);
                        if (h3_npu_gemm_submit(e->npu.ctx, insts, w.npu_a, e->npu.a_bytes,
                                               e->npu.qkv_b[li], e->npu.b_slice_bytes,
                                               w.npu_c, e->npu.c_bytes, 0) == 0) {
                            gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, nrem, kHidden, L.q.wp, kQkvDim);
                            gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                            gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                            rc = h3_npu_gemm_wait(e->npu.ctx, nullptr);
                        }
                    }
                    if (rc != 0) {
                        gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, 8192, kHidden, L.q.wp);
                        gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                        gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                    }
                } else {
                    gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, 8192, kHidden, L.q.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                    gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
                }
                c.phase = 0;
            }
        } else {
            int rc = -1;
            {
                std::lock_guard<std::mutex> lk(e->npu.mtx);
                rc = h3_npu_gemm_wait(e->npu.ctx, nullptr);
            }
            if (rc == 0) {
                q35_npu_qkv_consumer_kernel<<<T, 256, 0, st>>>(
                    (const int*)w.npu_c, w.xs_a, L.q.s, w.qkv, T, kQkvDim, c.nrem, c.npu_n);
            } else {
                std::fprintf(stderr, "[q35-npu] interleaved attn gemm failed rc=%d\n", rc);
                gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, 8192, kHidden, L.q.wp);
                gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
                gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
            }
            c.phase = 0;
            c.npu_mode = 0;
        }
        // ---- attention prep / core / gate / o_proj ----
        const int blocks = (T * 20 + 7) / 8;
        const int ntiles = (e->max_seq + 31) / 32;
        u16* kc = slot_u16(L.k_cache, e->req_kv_bytes, state_slot);
        u16* vc = slot_u16(L.v_cache, e->req_kv_bytes, state_slot);
        u16* vtc = slot_u16(L.vT_cache, e->req_vt_bytes, state_slot);
        q35_attn_prep_kernel<<<blocks, 256, 0, st>>>(w.qkv, w.kraw, w.vraw, L.q_norm_w,
            L.k_norm_w, e->inv_freq, w.b4096_3, w.b4096_0, kc, vc, vtc,
            T, pos_offset, e->max_seq, ntiles);
        if (dec) {
            q35_attn_decode_kernel<<<16, 256, 0, st>>>(w.b4096_3, kc, vc, w.b4096_1, pos_offset + 1, e->max_seq);
            q35_gate_mul_quant_kernel<<<1, 256, 0, st>>>(w.b4096_1, w.b4096_0, w.qx_b, w.xs_b, 1);
            gemv_i8(e, w.qx_b, w.xs_b, L.o.w, L.o.s, w.sub_out, kHidden, 4096);
        } else {
            dim3 gd((T + ATTN_ROWS - 1) / ATTN_ROWS, 16);
            q35_attn_prefill_kernel<<<gd, ATTN_THREADS, 0, st>>>(w.b4096_3, kc, vtc, w.b4096_1,
                                                                 T, pos_offset, e->max_seq);
            q35_gate_mul_quant_kernel<<<T, 256, 0, st>>>(w.b4096_1, w.b4096_0, w.qx_a, w.xs_a, T);
            gemm_qx(e, w.qx_a, w.xs_a, L.o.w, L.o.s, w.sub_out, T, kHidden, 4096, L.o.wp);
        }
    }

    // ---- residual + post norm ----
    q35_add_gemma_norm_quant_kernel<<<T, 256, 0, st>>>(h, w.sub_out, L.post_ln, h, xn,
                                                       w.qx_a, w.xs_a, T, kHidden, kEps);
    // ---- router ----
    if (dec) {
        q35_router_decode_v2<<<129, 256, 0, st>>>(xn, L.router_w, L.shared_gate_w, w.logits, w.sgate, kHidden);
        q35_topk_softmax_warp_kernel<<<1, 32, 0, st>>>(w.logits, w.topk_ids, w.topk_w, 1, kExperts);
    } else {
        bf16_gemm_router(e, xn, L.router_w, w.logits, T, kExperts, kHidden);
        q35_topk_softmax_warp_kernel<<<T, 32, 0, st>>>(w.logits, w.topk_ids, w.topk_w, T, kExperts);
        q35_bf16_dot1_kernel<<<T, 256, 0, st>>>(xn, L.shared_gate_w, w.sgate, T, kHidden);
    }
    // ---- shared expert ----
    if (dec) {
        q35_gemv_i8_kernel<<<kI / 8, 256, 0, st>>>(w.qx_a, w.xs_a, L.sg.w, L.sg.s, w.sg, kI, kHidden);
        q35_gemv_i8_kernel<<<kI / 8, 256, 0, st>>>(w.qx_a, w.xs_a, L.su.w, L.su.s, w.su, kI, kHidden);
        q35_silu_mul_quant_kernel<<<1, 256, 0, st>>>(w.sg, w.su, w.qx_b, w.xs_b, 1, kI);
        gemv_i8(e, w.qx_b, w.xs_b, L.sd.w, L.sd.s, w.shared_out, kHidden, kI);
    } else {
        gemm_qx(e, w.qx_a, w.xs_a, L.sg.w, L.sg.s, w.sg, T, kI, kHidden, L.sg.wp);
        gemm_qx(e, w.qx_a, w.xs_a, L.su.w, L.su.s, w.su, T, kI, kHidden, L.su.wp);
        q35_silu_mul_quant_kernel<<<T, 256, 0, st>>>(w.sg, w.su, w.qx_b, w.xs_b, T, kI);
        gemm_qx(e, w.qx_b, w.xs_b, L.sd.w, L.sd.s, w.shared_out, T, kHidden, kI, L.sd.wp);
    }
    // ---- routed MoE ----
    if (dec) {
        dim3 gu_g(kI / 8, kTopK * 2);
        q35_moe_gateup_gemv_decode<<<gu_g, 256, 0, st>>>(w.qx_a, w.xs_a, w.topk_ids,
            L.e_gate_w, L.e_up_w, L.e_gate_s, L.e_up_s, w.gate_pair, w.up_pair, kHidden, kI, kTopK);
        q35_silu_mul_quant_kernel<<<kTopK, 256, 0, st>>>(w.gate_pair, w.up_pair, w.inter_q,
                                                        w.inter_s, kTopK, kI);
        q35_moe_down_decode_kernel<<<kHidden / 8, 256, 0, st>>>(w.inter_q, w.inter_s,
            w.topk_ids, w.topk_w, L.e_down_w, L.e_down_s, w.routed, kHidden, kI, kTopK, 1.0f);
    } else {
        hipStreamSynchronize(st);
        int counts[kExperts] = {0};
        const int P = T * kTopK;
        const int* tids = w.topk_ids;
        for (int p = 0; p < P; ++p) counts[tids[p]]++;
        int offs[kExperts + 1];
        offs[0] = 0;
        for (int x = 0; x < kExperts; ++x) offs[x + 1] = offs[x] + counts[x];
        int cur[kExperts];
        std::memcpy(cur, offs, sizeof(int) * kExperts);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < kTopK; ++s) {
                const int ex = tids[t * kTopK + s];
                w.pair_orig[cur[ex]++] = t * kTopK + s;
            }
        int tiles = 0;
        const int moe_bm = MOE_BM;
        const bool packed_ok = L.e_gate_wp && L.e_gate_wp[0] && L.e_up_wp && L.e_up_wp[0] &&
                               L.e_down_wp && L.e_down_wp[0];
        int b_off[3] = {0, 0, 0}, b_cnt[3] = {0, 0, 0};
        if (packed_ok) {
            for (int b = 0; b < 3; ++b) {
                b_off[b] = tiles;
                if (b != 2) continue;
                for (int x = 0; x < kExperts; ++x) {
                    const int c = counts[x];
                    if (c <= 0 || tiles >= e->max_tiles) continue;
                    w.tile_expert[tiles] = x;
                    w.tile_pos0[tiles] = offs[x];
                    w.tile_nvalid[tiles] = c;
                    ++tiles;
                }
                b_cnt[b] = tiles - b_off[b];
            }
            auto run_gu = [&](auto tag_cap, int b) {
                constexpr int CAP = decltype(tag_cap)::value;
                if (!b_cnt[b]) return;
                dim3 gg(kI / 128, b_cnt[b]);
                const int off = b_off[b];
                q35_moe_gemm_expert_dyn_kernel<false, 512, 128, CAP><<<gg, 512, 0, st>>>(
                    w.qx_a, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                    w.tile_nvalid + off, L.e_gate_wp, L.e_gate_s, w.xs_a, nullptr,
                    w.gate_pair, kI, kHidden);
                q35_moe_gemm_expert_dyn_kernel<false, 512, 128, CAP><<<gg, 512, 0, st>>>(
                    w.qx_a, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                    w.tile_nvalid + off, L.e_up_wp, L.e_up_s, w.xs_a, nullptr,
                    w.up_pair, kI, kHidden);
            };
            auto run_dn = [&](auto tag_cap, int b) {
                constexpr int CAP = decltype(tag_cap)::value;
                if (!b_cnt[b]) return;
                dim3 gd(kHidden / 128, b_cnt[b]);
                const int off = b_off[b];
                q35_moe_gemm_expert_dyn_kernel<true, 512, 128, CAP><<<gd, 512, 0, st>>>(
                    w.inter_q, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                    w.tile_nvalid + off, L.e_down_wp, L.e_down_s, w.inter_s, w.topk_w,
                    w.down_pair, kHidden, kI);
            };
            struct TC32 { enum { value = 32 }; };
            struct TC64 { enum { value = 64 }; };
            struct TC128 { enum { value = 128 }; };
            run_gu(TC32{}, 0);
            run_gu(TC64{}, 1);
            run_gu(TC128{}, 2);
            q35_silu_mul_quant_kernel<<<P, 256, 0, st>>>(w.gate_pair, w.up_pair, w.inter_q, w.inter_s, P, kI);
            run_dn(TC32{}, 0);
            run_dn(TC64{}, 1);
            run_dn(TC128{}, 2);
        } else {
            for (int x = 0; x < kExperts; ++x) {
                const int c = counts[x], base = offs[x];
                for (int j = 0; j < c; j += moe_bm) {
                    if (tiles >= e->max_tiles) break;
                    w.tile_expert[tiles] = x;
                    w.tile_pos0[tiles] = base + j;
                    int nv = c - j;
                    if (nv > moe_bm) nv = moe_bm;
                    w.tile_nvalid[tiles] = nv;
                    ++tiles;
                }
            }
            dim3 grp_g(2, tiles), grp_d(8, tiles);
            q35_moe_gemm_group_kernel64<false><<<grp_g, 512, 0, st>>>(
                w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_gate_w,
                L.e_gate_s, w.xs_a, nullptr, w.gate_pair, kI, kHidden);
            q35_moe_gemm_group_kernel64<false><<<grp_g, 512, 0, st>>>(
                w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_up_w,
                L.e_up_s, w.xs_a, nullptr, w.up_pair, kI, kHidden);
            q35_silu_mul_quant_kernel<<<P, 256, 0, st>>>(w.gate_pair, w.up_pair, w.inter_q, w.inter_s, P, kI);
            q35_moe_gemm_group_kernel64<true><<<grp_d, 512, 0, st>>>(
                w.inter_q, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_down_w,
                L.e_down_s, w.inter_s, w.topk_w, w.down_pair, kHidden, kI);
        }
        q35_moe_combine_kernel<<<T, 256, 0, st>>>(w.down_pair, w.routed, T, kHidden, kTopK);
    }
    const float* next_w = (li + 1 < kLayers) ? e->layers[li + 1].in_ln : e->final_norm;
    if (li + 1 < kLayers) {
        q35_combine_shared_norm_kernel<true><<<T, 256, 0, st>>>(
            h, w.routed, w.shared_out, w.sgate, next_w, h, xn, w.qx_a, w.xs_a, T, kHidden, kEps);
    } else {
        q35_combine_shared_norm_kernel<false><<<T, 256, 0, st>>>(
            h, w.routed, w.shared_out, w.sgate, next_w, h, xn, w.qx_a, w.xs_a, T, kHidden, kEps);
    }
    c.li += 1;
    c.phase = 0;
    c.npu_mode = 0;
}

static bool build_mtp(Qwen35* e) {
    MtpState& mt = e->mtp;
    const char* q8 = std::getenv("TANDEM_Q35_MTP_Q8");
    const char* pk = std::getenv("TANDEM_Q35_MTP_PACKED");
    if (!q8 || !q8[0]) return false;
    auto fail = [&](const char* why) {
        std::fprintf(stderr, "[q35-mtp] disabled: %s (%s)\n", why, e->err.c_str());
        e->err.clear();
        return false;
    };
    if (!load_extra_shard(e, q8)) return fail("load mtp safetensors");
    if (pk && pk[0] && !load_mtp_packed(e, pk)) return fail("load mtp packed");
    const std::string base = "mtp.layers.0.";
    Layer& L = mt.layer;
    L.is_attn = true;
    L.in_ln = conv_bf16_f32(e, base + "input_layernorm.weight", true);
    L.post_ln = conv_bf16_f32(e, base + "post_attention_layernorm.weight", true);
    mt.pre_fc_norm_emb = conv_bf16_f32(e, "mtp.pre_fc_norm_embedding.weight", true);
    mt.pre_fc_norm_hid = conv_bf16_f32(e, "mtp.pre_fc_norm_hidden.weight", true);
    mt.norm = conv_bf16_f32(e, "mtp.norm.weight", true);
    if (!L.in_ln || !L.post_ln || !mt.pre_fc_norm_emb || !mt.pre_fc_norm_hid || !mt.norm)
        return fail("norms");
    if (!get_lin_impl(e, "mtp.", "fc", kHidden, 4096, mt.fc, true)) return fail("fc");
    if (!get_lin_impl(e, base + "mlp.shared_expert.", "gate_proj", kI, kHidden, L.sg, true))
        return fail("shared gate");
    if (!get_lin_impl(e, base + "mlp.shared_expert.", "up_proj", kI, kHidden, L.su, true))
        return fail("shared up");
    if (!get_lin_impl(e, base + "mlp.shared_expert.", "down_proj", kHidden, kI, L.sd, true))
        return fail("shared down");
    const TensorInfo* rw = find_t(e, base + "mlp.gate.weight");
    if (!rw || rw->dtype != "BF16" || rw->shape.size() != 2 || (int)rw->shape[0] != kExperts ||
        (int)rw->shape[1] != kHidden) return fail("router");
    L.router_w = (const u16*)rw->ptr;
    const TensorInfo* sgw = find_t(e, base + "mlp.shared_expert_gate.weight");
    if (!sgw || sgw->dtype != "BF16" || sgw->shape.size() != 2 || (int)sgw->shape[1] != kHidden)
        return fail("shared gate weight");
    L.shared_gate_w = (const u16*)sgw->ptr;
    L.e_gate_w = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_up_w = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_down_w = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_gate_wp = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_up_wp = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_down_wp = (const signed char**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_gate_s = (const u16**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_up_s = (const u16**)alloc_pin(e, kExperts * sizeof(void*));
    L.e_down_s = (const u16**)alloc_pin(e, kExperts * sizeof(void*));
    if (!L.e_gate_w || !L.e_up_w || !L.e_down_w || !L.e_gate_wp || !L.e_up_wp || !L.e_down_wp ||
        !L.e_gate_s || !L.e_up_s || !L.e_down_s) return fail("expert ptr arrays");
    for (int x = 0; x < kExperts; ++x) {
        const std::string eb = base + "mlp.experts." + std::to_string(x) + ".";
        auto get = [&](const char* nm, int n0, int k0) -> const void* {
            const TensorInfo* t = find_t(e, eb + nm);
            if (!t) return nullptr;
            if (t->dtype != "I8" || t->shape.size() != 2 || (int)t->shape[0] != n0 || (int)t->shape[1] != k0) {
                set_err(e, "bad mtp expert tensor " + eb + nm);
                return nullptr;
            }
            return t->ptr;
        };
        auto gets = [&](const char* nm, int n0) -> const u16* {
            const TensorInfo* t = find_t(e, eb + nm);
            if (!t || t->dtype != "BF16") { set_err(e, "bad mtp expert scale " + eb + nm); return nullptr; }
            uint64_t n = 1; for (auto d : t->shape) n *= d;
            if ((int)n != n0) { set_err(e, "bad mtp expert scale numel " + eb + nm); return nullptr; }
            return (const u16*)t->ptr;
        };
        L.e_gate_w[x] = (const signed char*)get("gate_proj.weight", kI, kHidden);
        L.e_up_w[x] = (const signed char*)get("up_proj.weight", kI, kHidden);
        L.e_down_w[x] = (const signed char*)get("down_proj.weight", kHidden, kI);
        L.e_gate_wp[x] = mtp_packed_ptr(e, eb + "gate_proj.weight", kI, kHidden, 256, 128);
        L.e_up_wp[x] = mtp_packed_ptr(e, eb + "up_proj.weight", kI, kHidden, 256, 128);
        L.e_down_wp[x] = mtp_packed_ptr(e, eb + "down_proj.weight", kHidden, kI, 256, 128);
        L.e_gate_s[x] = gets("gate_proj.weight_scale", kI);
        L.e_up_s[x] = gets("up_proj.weight_scale", kI);
        L.e_down_s[x] = gets("down_proj.weight_scale", kHidden);
        if (!e->err.empty()) return fail("mtp experts");
    }
    if (!get_lin_impl(e, base + "self_attn.", "q_proj", 8192, kHidden, L.q, true)) return fail("q");
    if (!get_lin_impl(e, base + "self_attn.", "k_proj", 512, kHidden, L.k, true)) return fail("k");
    if (!get_lin_impl(e, base + "self_attn.", "v_proj", 512, kHidden, L.v, true)) return fail("v");
    if (!get_lin_impl(e, base + "self_attn.", "o_proj", kHidden, 4096, L.o, true)) return fail("o");
    L.q_norm_w = conv_bf16_f32(e, base + "self_attn.q_norm.weight", true);
    L.k_norm_w = conv_bf16_f32(e, base + "self_attn.k_norm.weight", true);
    if (!L.q_norm_w || !L.k_norm_w) return fail("attn norms");
    mt.max_seq_d = e->max_seq + 32;
    const int S = mt.max_seq_d;
    const size_t padded = (size_t)((S + 31) / 32) * 32;
    mt.kv_bytes = (size_t)2 * S * 256 * 2;
    mt.vt_bytes = (size_t)2 * padded * 256 * 2;
    auto A = [&](size_t b) { return alloc_pin(e, b); };
    mt.k_cache_base = (u16*)A(mt.kv_bytes * e->batch_max);
    mt.v_cache_base = (u16*)A(mt.kv_bytes * e->batch_max);
    mt.vT_cache_base = (u16*)A(mt.vt_bytes * e->batch_max);
    L.k_cache = mt.k_cache_base;
    L.v_cache = mt.v_cache_base;
    L.vT_cache = mt.vT_cache_base;
    mt.hidden_slots = (u16*)A((size_t)e->batch_max * kHidden * 2);
    mt.hidden_save = (u16*)A((size_t)e->max_seq * kHidden * 2);
    mt.gdn_save_qkv = (u16*)A((size_t)30 * 16 * 8192 * 2);
    mt.gdn_save_a = (u16*)A((size_t)30 * 16 * 32 * 2);
    mt.gdn_save_b = (u16*)A((size_t)30 * 16 * 32 * 2);
    mt.backup_conv = (u16*)A(e->conv_bytes);
    mt.backup_gdn = (float*)A(e->gdn_bytes);
    mt.slot_hidden = (u16*)A((size_t)e->batch_max * e->max_seq * kHidden * 2);
    mt.slot_ids = (int*)A((size_t)e->batch_max * e->max_seq * 4);
    if (!e->err.empty()) return fail("alloc");
    mt.ready = true;
    std::fprintf(stderr, "[q35-mtp] loaded: fc+attn+256 experts (int8), packed_tensors=%zu, draft_kv=%.1fMB\n",
                 mt.pk.packed.size(), (double)(mt.kv_bytes * 2 + mt.vt_bytes) * e->batch_max / 1e6);
    return true;
}

static void mtp_layer_forward(Qwen35* e, int T, int pos_offset, int slot) {
    MtpState& mt = e->mtp;
    Layer& L = mt.layer;
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    const int S = mt.max_seq_d;
    const int ntiles = (S + 31) / 32;
    q35_gemma_norm_kernel<<<T, 256, 0, st>>>(w.h, L.in_ln, w.xn, T, kHidden, kEps);
    quant_rows(e, w.xn, w.qx_a, w.xs_a, T, kHidden);
    if (T == 1) {
        gemv_i8(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, 8192, kHidden);
        gemv_i8(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, 512, kHidden);
        gemv_i8(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, 512, kHidden);
    } else {
        gemm_qx(e, w.qx_a, w.xs_a, L.q.w, L.q.s, w.qkv, T, 8192, kHidden, L.q.wp);
        gemm_qx(e, w.qx_a, w.xs_a, L.k.w, L.k.s, w.kraw, T, 512, kHidden, L.k.wp);
        gemm_qx(e, w.qx_a, w.xs_a, L.v.w, L.v.s, w.vraw, T, 512, kHidden, L.v.wp);
    }
    u16* kc = slot_u16(L.k_cache, mt.kv_bytes, slot);
    u16* vc = slot_u16(L.v_cache, mt.kv_bytes, slot);
    u16* vtc = slot_u16(L.vT_cache, mt.vt_bytes, slot);
    const int blocks = (T * 20 + 7) / 8;
    q35_attn_prep_kernel<<<blocks, 256, 0, st>>>(w.qkv, w.kraw, w.vraw, L.q_norm_w, L.k_norm_w,
        e->inv_freq, w.b4096_3, w.b4096_0, kc, vc, vtc, T, pos_offset, S, ntiles);
    if (T == 1) {
        q35_attn_decode_kernel<<<16, 256, 0, st>>>(w.b4096_3, kc, vc, w.b4096_1, pos_offset + 1, S);
    } else {
        dim3 gd((T + ATTN_ROWS - 1) / ATTN_ROWS, 16);
        q35_attn_prefill_kernel<<<gd, ATTN_THREADS, 0, st>>>(w.b4096_3, kc, vtc, w.b4096_1, T, pos_offset, S);
    }
    q35_gate_mul_quant_kernel<<<T, 256, 0, st>>>(w.b4096_1, w.b4096_0, w.qx_a, w.xs_a, T);
    if (T == 1) gemv_i8(e, w.qx_a, w.xs_a, L.o.w, L.o.s, w.sub_out, kHidden, 4096);
    else gemm_qx(e, w.qx_a, w.xs_a, L.o.w, L.o.s, w.sub_out, T, kHidden, 4096, L.o.wp);
    q35_add_gemma_norm_quant_kernel<<<T, 256, 0, st>>>(w.h, w.sub_out, L.post_ln, w.h, w.xn,
                                                       w.qx_a, w.xs_a, T, kHidden, kEps);
    if (T == 1) {
        q35_router_decode_v2<<<129, 256, 0, st>>>(w.xn, L.router_w, L.shared_gate_w, w.logits, w.sgate, kHidden);
        q35_topk_softmax_warp_kernel<<<1, 32, 0, st>>>(w.logits, w.topk_ids, w.topk_w, 1, kExperts);
    } else {
        bf16_gemm_router(e, w.xn, L.router_w, w.logits, T, kExperts, kHidden);
        q35_topk_softmax_warp_kernel<<<T, 32, 0, st>>>(w.logits, w.topk_ids, w.topk_w, T, kExperts);
        q35_bf16_dot1_kernel<<<T, 256, 0, st>>>(w.xn, L.shared_gate_w, w.sgate, T, kHidden);
    }
    if (T == 1) {
        q35_gemv_i8_kernel<<<kI / 8, 256, 0, st>>>(w.qx_a, w.xs_a, L.sg.w, L.sg.s, w.sg, kI, kHidden);
        q35_gemv_i8_kernel<<<kI / 8, 256, 0, st>>>(w.qx_a, w.xs_a, L.su.w, L.su.s, w.su, kI, kHidden);
        q35_silu_mul_quant_kernel<<<1, 256, 0, st>>>(w.sg, w.su, w.qx_b, w.xs_b, 1, kI);
        gemv_i8(e, w.qx_b, w.xs_b, L.sd.w, L.sd.s, w.shared_out, kHidden, kI);
    } else {
        gemm_qx(e, w.qx_a, w.xs_a, L.sg.w, L.sg.s, w.sg, T, kI, kHidden, L.sg.wp);
        gemm_qx(e, w.qx_a, w.xs_a, L.su.w, L.su.s, w.su, T, kI, kHidden, L.su.wp);
        q35_silu_mul_quant_kernel<<<T, 256, 0, st>>>(w.sg, w.su, w.qx_b, w.xs_b, T, kI);
        gemm_qx(e, w.qx_b, w.xs_b, L.sd.w, L.sd.s, w.shared_out, T, kHidden, kI, L.sd.wp);
    }
    if (T == 1) {
        dim3 gu_g(kI / 8, kTopK * 2);
        q35_moe_gateup_gemv_decode<<<gu_g, 256, 0, st>>>(w.qx_a, w.xs_a, w.topk_ids,
            L.e_gate_w, L.e_up_w, L.e_gate_s, L.e_up_s, w.gate_pair, w.up_pair, kHidden, kI, kTopK);
        q35_silu_mul_quant_kernel<<<kTopK, 256, 0, st>>>(w.gate_pair, w.up_pair, w.inter_q,
                                                         w.inter_s, kTopK, kI);
        q35_moe_down_decode_kernel<<<kHidden / 8, 256, 0, st>>>(w.inter_q, w.inter_s,
            w.topk_ids, w.topk_w, L.e_down_w, L.e_down_s, w.routed, kHidden, kI, kTopK, 1.0f);
    } else {
        hipStreamSynchronize(st);
        int counts[kExperts] = {0};
        const int P = T * kTopK;
        const int* tids = w.topk_ids;
        for (int p = 0; p < P; ++p) counts[tids[p]]++;
        int offs[kExperts + 1];
        offs[0] = 0;
        for (int x = 0; x < kExperts; ++x) offs[x + 1] = offs[x] + counts[x];
        int cur[kExperts];
        std::memcpy(cur, offs, sizeof(int) * kExperts);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < kTopK; ++s) {
                const int ex = tids[t * kTopK + s];
                w.pair_orig[cur[ex]++] = t * kTopK + s;
            }
        int tiles = 0;
        const bool packed_ok = L.e_gate_wp && L.e_gate_wp[0] && L.e_up_wp && L.e_up_wp[0] &&
                               L.e_down_wp && L.e_down_wp[0];
        if (packed_ok) {
            int b_off[3] = {0, 0, 0}, b_cnt[3] = {0, 0, 0};
            for (int b = 0; b < 3; ++b) {
                b_off[b] = tiles;
                if (b != 2) continue;
                for (int x = 0; x < kExperts; ++x) {
                    const int c = counts[x];
                    if (c <= 0 || tiles >= e->max_tiles) continue;
                    w.tile_expert[tiles] = x;
                    w.tile_pos0[tiles] = offs[x];
                    w.tile_nvalid[tiles] = c;
                    ++tiles;
                }
                b_cnt[b] = tiles - b_off[b];
            }
            auto run_gu = [&](auto tag_cap, int b) {
                constexpr int CAP = decltype(tag_cap)::value;
                if (!b_cnt[b]) return;
                dim3 gg(kI / 128, b_cnt[b]);
                const int off = b_off[b];
                q35_moe_gemm_expert_dyn_kernel<false, 512, 128, CAP><<<gg, 512, 0, st>>>(
                    w.qx_a, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                    w.tile_nvalid + off, L.e_gate_wp, L.e_gate_s, w.xs_a, nullptr,
                    w.gate_pair, kI, kHidden);
                q35_moe_gemm_expert_dyn_kernel<false, 512, 128, CAP><<<gg, 512, 0, st>>>(
                    w.qx_a, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                    w.tile_nvalid + off, L.e_up_wp, L.e_up_s, w.xs_a, nullptr,
                    w.up_pair, kI, kHidden);
            };
            auto run_dn = [&](auto tag_cap, int b) {
                constexpr int CAP = decltype(tag_cap)::value;
                if (!b_cnt[b]) return;
                dim3 gd(kHidden / 128, b_cnt[b]);
                const int off = b_off[b];
                q35_moe_gemm_expert_dyn_kernel<true, 512, 128, CAP><<<gd, 512, 0, st>>>(
                    w.inter_q, w.pair_orig, w.tile_expert + off, w.tile_pos0 + off,
                    w.tile_nvalid + off, L.e_down_wp, L.e_down_s, w.inter_s, w.topk_w,
                    w.down_pair, kHidden, kI);
            };
            struct TC32 { enum { value = 32 }; };
            struct TC64 { enum { value = 64 }; };
            struct TC128 { enum { value = 128 }; };
            run_gu(TC32{}, 0);
            run_gu(TC64{}, 1);
            run_gu(TC128{}, 2);
            q35_silu_mul_quant_kernel<<<P, 256, 0, st>>>(w.gate_pair, w.up_pair, w.inter_q, w.inter_s, P, kI);
            run_dn(TC32{}, 0);
            run_dn(TC64{}, 1);
            run_dn(TC128{}, 2);
        } else {
            const int moe_bm = MOE_BM;
            for (int x = 0; x < kExperts; ++x) {
                const int c = counts[x], base = offs[x];
                for (int j = 0; j < c; j += moe_bm) {
                    if (tiles >= e->max_tiles) break;
                    w.tile_expert[tiles] = x;
                    w.tile_pos0[tiles] = base + j;
                    int nv = c - j;
                    if (nv > moe_bm) nv = moe_bm;
                    w.tile_nvalid[tiles] = nv;
                    ++tiles;
                }
            }
            dim3 grp_g(2, tiles);
            dim3 grp_d(8, tiles);
            q35_moe_gemm_group_kernel64<false><<<grp_g, 512, 0, st>>>(
                w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_gate_w,
                L.e_gate_s, w.xs_a, nullptr, w.gate_pair, kI, kHidden);
            q35_moe_gemm_group_kernel64<false><<<grp_g, 512, 0, st>>>(
                w.qx_a, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_up_w,
                L.e_up_s, w.xs_a, nullptr, w.up_pair, kI, kHidden);
            q35_silu_mul_quant_kernel<<<P, 256, 0, st>>>(w.gate_pair, w.up_pair, w.inter_q, w.inter_s, P, kI);
            q35_moe_gemm_group_kernel64<true><<<grp_d, 512, 0, st>>>(
                w.inter_q, w.pair_orig, w.tile_expert, w.tile_pos0, w.tile_nvalid, L.e_down_w,
                L.e_down_s, w.inter_s, w.topk_w, w.down_pair, kHidden, kI);
        }
        q35_moe_combine_kernel<<<T, 256, 0, st>>>(w.down_pair, w.routed, T, kHidden, kTopK);
    }
    q35_combine_shared_norm_kernel<false><<<T, 256, 0, st>>>(w.h, w.routed, w.shared_out, w.sgate,
        mt.norm, w.h, w.xn, w.qx_a, w.xs_a, T, kHidden, kEps);
}

// Run pre_fc + fc + one draft layer on T rows at draft positions pos_offset..;
// ids_dev/hid_rows must stay valid on device for the duration of this call.
// Returns the argmax token predicted from the last row; also stores its final
// normalized hidden state in mt.hidden_slots[slot].
static int mtp_draft_extend(Qwen35* e, int slot, const int* ids_dev, const u16* hid_rows,
                            int T, int pos_offset) {
    MtpState& mt = e->mtp;
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    q35_embed_kernel<<<T, 256, 0, st>>>(e->embed, ids_dev, w.h, T, kHidden);
    q35_mtp_prefc_norm_kernel<<<T, 256, 0, st>>>(w.h, hid_rows, mt.pre_fc_norm_emb,
                                                 mt.pre_fc_norm_hid, w.qkv, T);
    quant_rows(e, w.qkv, w.qx_a, w.xs_a, T, 4096);
    if (T == 1) gemv_i8(e, w.qx_a, w.xs_a, mt.fc.w, mt.fc.s, w.h, kHidden, 4096);
    else gemm_qx(e, w.qx_a, w.xs_a, mt.fc.w, mt.fc.s, w.h, T, kHidden, 4096, mt.fc.wp);
    mtp_layer_forward(e, T, pos_offset, slot);
    run_lm_head(e, w.xn + (long long)(T - 1) * kHidden, w.gen_ids);
    hipMemcpyAsync(slot_u16(mt.hidden_slots, (size_t)kHidden * 2, slot),
                   w.xn + (long long)(T - 1) * kHidden, (size_t)kHidden * 2,
                   hipMemcpyDeviceToDevice, st);
    if (hipStreamSynchronize(st) != hipSuccess) return -1;
    return w.gen_ids[0];
}

static int mtp_draft_step(Qwen35* e, int slot, int token, int pos) {
    MtpState& mt = e->mtp;
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    w.ids_buf[0] = token;
    u16* hprev = slot_u16(mt.hidden_slots, (size_t)kHidden * 2, slot);
    q35_embed_kernel<<<1, 256, 0, st>>>(e->embed, w.ids_buf, w.h, 1, kHidden);
    q35_mtp_prefc_norm_kernel<<<1, 256, 0, st>>>(w.h, hprev, mt.pre_fc_norm_emb,
                                                 mt.pre_fc_norm_hid, w.qkv, 1);
    quant_rows(e, w.qkv, w.qx_a, w.xs_a, 1, 4096);
    gemv_i8(e, w.qx_a, w.xs_a, mt.fc.w, mt.fc.s, w.h, kHidden, 4096);
    mtp_layer_forward(e, 1, pos, slot);
    run_lm_head(e, w.xn, w.gen_ids);
    hipMemcpyAsync(hprev, w.xn, (size_t)kHidden * 2, hipMemcpyDeviceToDevice, st);
    if (hipStreamSynchronize(st) != hipSuccess) return -1;
    return w.gen_ids[0];
}

static void mtp_snapshot_gdn(Qwen35* e, int slot) {
    MtpState& mt = e->mtp;
    hipStream_t st = cur_st(e);
    char* conv_slot = reinterpret_cast<char*>(e->conv_base) + (size_t)slot * e->conv_bytes;
    char* gdn_slot = reinterpret_cast<char*>(e->gdn_base) + (size_t)slot * e->gdn_bytes;
    hipMemcpyAsync(mt.backup_conv, conv_slot, e->conv_bytes, hipMemcpyDeviceToDevice, st);
    hipMemcpyAsync(mt.backup_gdn, gdn_slot, e->gdn_bytes, hipMemcpyDeviceToDevice, st);
}

// Restore conv/GDN state to after the first j verify rows using the pre-conv
// projection rows saved during verify (partial-accept rollback).
static void mtp_rollback_gdn(Qwen35* e, int slot, int j) {
    MtpState& mt = e->mtp;
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    char* conv_slot = reinterpret_cast<char*>(e->conv_base) + (size_t)slot * e->conv_bytes;
    char* gdn_slot = reinterpret_cast<char*>(e->gdn_base) + (size_t)slot * e->gdn_bytes;
    hipMemcpyAsync(conv_slot, mt.backup_conv, e->conv_bytes, hipMemcpyDeviceToDevice, st);
    hipMemcpyAsync(gdn_slot, mt.backup_gdn, e->gdn_bytes, hipMemcpyDeviceToDevice, st);
    for (int li = 0; li < kLayers; ++li) {
        Layer& L = e->layers[li];
        if (L.is_attn) continue;
        const int gi = li - li / 4;
        const u16* sq = mt.gdn_save_qkv + (size_t)gi * 16 * 8192;
        const u16* sa = mt.gdn_save_a + (size_t)gi * 16 * 32;
        const u16* sb = mt.gdn_save_b + (size_t)gi * 16 * 32;
        u16* cs = slot_u16(L.conv_state, e->conv_bytes, slot);
        q35_conv1d_kernel<<<32, 256, 0, st>>>(sq, L.conv_w, cs, w.mix, j, 8192);
        q35_gdn_prep_kernel<<<j, 256, 0, st>>>(w.mix, L.a_log, L.dt_bias, sa, sb,
                                               w.qn, w.kn, w.g_arr, w.beta_arr, j, kGdnScale);
        float* gs = slot_f32(L.gdn_state, e->gdn_bytes, slot);
        q35_gdn_recur_kernel<<<256, 128, 0, st>>>(w.qn, w.kn, w.mix, w.g_arr, w.beta_arr, gs,
                                                  w.b4096_1, j);
    }
    hipStreamSynchronize(st);
}

extern "C" {

void* tandem_qwen35_create(const char* model_dir, int max_seq, char* err, int errlen) {
    if (err && errlen > 0) err[0] = 0;
    auto report = [&](const std::string& m) {
        if (err && errlen > 0) { std::snprintf(err, (size_t)errlen, "%s", m.c_str()); }
    };
    if (!model_dir || max_seq < 16) { report("bad args"); return nullptr; }
    if (const char* dd = std::getenv("TANDEM_Q35_DUMP_DIR")) g_dump_dir = dd; else g_dump_dir.clear();
    g_prof_on = std::getenv("TANDEM_Q35_PROFILE") != nullptr;
    Qwen35* e = new Qwen35();
    e->max_seq = max_seq;
    e->max_pairs = max_seq * 8;
    Workspace& w0 = e->ws[0];
    if (hipStreamCreate(&w0.stream) != hipSuccess ||
        hipEventCreate(&w0.ev0) != hipSuccess || hipEventCreate(&w0.ev1) != hipSuccess) {
        report("hip stream/event create failed");
        if (w0.ev0) hipEventDestroy(w0.ev0);
        if (w0.ev1) hipEventDestroy(w0.ev1);
        if (w0.stream) hipStreamDestroy(w0.stream);
        delete e;
        return nullptr;
    }
    if (!load_shards(e, model_dir) || !load_packed(e) || !load_lmhead_q(e) || !alloc_workspace(e) || !build_layers(e)) {
        report(e->err.empty() ? "init failed" : e->err);
        for (void* p : e->pinned_owned) hipHostFree(p);
        for (auto& sh : e->shards) {
            if (sh.registered) hipHostUnregister(sh.map);
            if (sh.map) munmap(sh.map, sh.size);
            if (sh.fd >= 0) close(sh.fd);
        }
        if (e->packed_registered) hipHostUnregister(e->packed_map);
        if (e->packed_map) munmap(e->packed_map, e->packed_size);
        if (e->packed_fd >= 0) close(e->packed_fd);
        if (e->lmhead_registered) hipHostUnregister(e->lmhead_map);
        if (e->lmhead_map) munmap(e->lmhead_map, e->lmhead_size);
        if (e->lmhead_fd >= 0) close(e->lmhead_fd);
        if (e->mtp.pk.registered) hipHostUnregister(e->mtp.pk.map);
        if (e->mtp.pk.map) munmap(e->mtp.pk.map, e->mtp.pk.size);
        if (e->mtp.pk.fd >= 0) close(e->mtp.pk.fd);
        if (w0.ev0) hipEventDestroy(w0.ev0);
        if (w0.ev1) hipEventDestroy(w0.ev1);
        if (w0.stream) hipStreamDestroy(w0.stream);
        delete e;
        return nullptr;
    }
    build_mtp(e);
    q35_npu_init(e);
    return e;
}

int tandem_qwen35_bind_workspace(void* handle, int ws_idx) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || ws_idx < 0 || ws_idx >= 2) return -1;
    if (ws_idx == 1 && !ensure_ws_secondary(e)) return -2;
    g_tl_ws = ws_idx;
    return 0;
}

void tandem_qwen35_destroy(void* handle) {
    Qwen35* e = (Qwen35*)handle;
    if (!e) return;
    for (int i = 0; i < 2; ++i) {
        Workspace& w = e->ws[i];
        if (w.stream) hipStreamSynchronize(w.stream);
        for (int bi = 1; bi <= 16; ++bi) {
            if (w.graph_exec[bi]) { hipGraphExecDestroy(w.graph_exec[bi]); w.graph_exec[bi] = nullptr; }
        }
    }
    q35_npu_free_state(e);
    for (void* p : e->pinned_owned) hipHostFree(p);
    for (auto& sh : e->shards) {
        if (sh.registered) hipHostUnregister(sh.map);
        if (sh.map) munmap(sh.map, sh.size);
        if (sh.fd >= 0) close(sh.fd);
    }
    if (e->packed_registered) hipHostUnregister(e->packed_map);
    if (e->packed_map) munmap(e->packed_map, e->packed_size);
    if (e->packed_fd >= 0) close(e->packed_fd);
    if (e->lmhead_registered) hipHostUnregister(e->lmhead_map);
    if (e->lmhead_map) munmap(e->lmhead_map, e->lmhead_size);
    if (e->lmhead_fd >= 0) close(e->lmhead_fd);
    if (e->mtp.pk.registered) hipHostUnregister(e->mtp.pk.map);
    if (e->mtp.pk.map) munmap(e->mtp.pk.map, e->mtp.pk.size);
    if (e->mtp.pk.fd >= 0) close(e->mtp.pk.fd);
    for (int i = 0; i < 2; ++i) {
        Workspace& w = e->ws[i];
        if (w.ev0) hipEventDestroy(w.ev0);
        if (w.ev1) hipEventDestroy(w.ev1);
        if (w.stream) hipStreamDestroy(w.stream);
    }
    delete e;
}

int tandem_qwen35_generate(void* handle, const int* ids, int n_in, int n_new, int* out_ids, double* metrics) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !ids || !out_ids || n_in < 1 || n_new < 1 || n_in + n_new > e->max_seq) return -1;
    Workspace& w = cur_ws(e);
    std::memcpy(w.ids_buf, ids, (size_t)n_in * 4);
    hipMemsetAsync(e->conv_base, 0, e->conv_bytes, cur_st(e));
    hipMemsetAsync(e->gdn_base, 0, e->gdn_bytes, cur_st(e));
    hipEventRecord(w.ev0, cur_st(e));
    prof_begin(e, PC_EMBED);
    q35_embed_kernel<<<n_in, 256, 0, cur_st(e)>>>(e->embed, w.ids_buf, w.h, n_in, kHidden);
    prof_end(e, PC_EMBED);
    forward_layers(e, n_in, 0);
    prof_begin(e, PC_LMHEAD);
    run_lm_head(e, w.xn + (long long)(n_in - 1) * kHidden, w.gen_ids, !g_dump_dir.empty());
    prof_end(e, PC_LMHEAD);
    if (!g_dump_dir.empty()) {
        dump_buf(e, "90_final_xn", w.xn + (long long)(n_in - 1) * kHidden, (size_t)kHidden * 2);
        dump_buf(e, "91_logits", w.lm_logits, (size_t)kVocab * 2);
    }
    hipEventRecord(w.ev1, cur_st(e));
    if (hipEventSynchronize(w.ev1) != hipSuccess) return -2;
    float pre_ms = 0.0f;
    hipEventElapsedTime(&pre_ms, w.ev0, w.ev1);
    prof_report(e, "prefill");
    float dec_ms = 0.0f;
    if (n_new > 1) {
        hipEventRecord(w.ev0, cur_st(e));
        for (int step = 1; step < n_new; ++step) {
            const int pos = n_in + step - 1;
            prof_begin(e, PC_EMBED);
            q35_embed_kernel<<<1, 256, 0, cur_st(e)>>>(e->embed, w.gen_ids + (step - 1),
                                                       w.h, 1, kHidden);
            prof_end(e, PC_EMBED);
            forward_layers(e, 1, pos);
            prof_begin(e, PC_LMHEAD);
            run_lm_head(e, w.xn, w.gen_ids + step);
            prof_end(e, PC_LMHEAD);
        }
        hipEventRecord(w.ev1, cur_st(e));
        if (hipEventSynchronize(w.ev1) != hipSuccess) return -3;
        hipEventElapsedTime(&dec_ms, w.ev0, w.ev1);
        prof_report(e, "decode");
    }
    std::memcpy(out_ids, w.gen_ids, (size_t)n_new * 4);
    if (metrics) {
        metrics[0] = (double)pre_ms;
        metrics[1] = (double)dec_ms;
        metrics[2] = (double)(n_new - 1);
    }
    return 0;
}

int tandem_qwen35_batch_add(void* handle, const int* ids, int n_in, int n_new, int* out_token) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !ids || !out_token || n_in < 1 || n_new < 1 || n_in + n_new > e->max_seq) return -1;
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int s = 0; s < e->batch_max; ++s) if (!e->reqs[s].active) { slot = s; break; }
        if (slot < 0) return -1;
        Qwen35::ReqSlot& q = e->reqs[slot];
        q.active = true;
        q.gen = -1;  // reserved: prefill in progress
        q.pos = 0;
        q.max_new = n_new;
        q.last = 0;
        q.mtp = false;
    }
    Workspace& w = cur_ws(e);
    hipMemsetAsync(reinterpret_cast<char*>(e->conv_base) + (size_t)slot * e->conv_bytes, 0, e->conv_bytes, cur_st(e));
    hipMemsetAsync(reinterpret_cast<char*>(e->gdn_base) + (size_t)slot * e->gdn_bytes, 0, e->gdn_bytes, cur_st(e));
    std::memcpy(w.ids_buf, ids, (size_t)n_in * 4);
    q35_embed_kernel<<<n_in, 256, 0, cur_st(e)>>>(e->embed, w.ids_buf, w.h, n_in, kHidden);
    forward_layers(e, n_in, 0, slot, 0, nullptr, nullptr);
    run_lm_head(e, w.xn + (long long)(n_in - 1) * kHidden, w.gen_ids);
    if (hipStreamSynchronize(cur_st(e)) != hipSuccess) {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        e->reqs[slot] = Qwen35::ReqSlot();
        return -2;
    }
    const int tok = w.gen_ids[0];
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[slot];
        q.active = (n_new > 1);
        q.pos = n_in;
        q.max_new = n_new;
        q.gen = 1;
        q.last = tok;
    }
    *out_token = tok;
    prof_report(e, "batch_add");
    return slot;
}

int tandem_qwen35_batch_prefill_start(void* handle, int max_new) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || max_new < 1) return -1;
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int s = 0; s < e->batch_max; ++s) if (!e->reqs[s].active) { slot = s; break; }
        if (slot < 0) return -1;
        Qwen35::ReqSlot& q = e->reqs[slot];
        q.active = true;
        q.pos = 0;
        q.max_new = max_new;
        q.gen = 0;  // 0 == prefill in progress, not eligible for batch_step
        q.last = 0;
        q.mtp = false;
    }
    hipMemsetAsync(reinterpret_cast<char*>(e->conv_base) + (size_t)slot * e->conv_bytes, 0, e->conv_bytes, cur_st(e));
    hipMemsetAsync(reinterpret_cast<char*>(e->gdn_base) + (size_t)slot * e->gdn_bytes, 0, e->gdn_bytes, cur_st(e));
    return slot;
}

int tandem_qwen35_batch_prefill_chunk(void* handle, int slot, const int* ids, int n_chunk, int is_last,
                                      int* out_token) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !ids || slot < 0 || slot >= e->batch_max || n_chunk < 1 || n_chunk > 8192) return -1;
    int pos0 = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[slot];
        if (!q.active || q.gen != 0) return -1;
        pos0 = q.pos;
        if (pos0 + n_chunk > e->max_seq) return -1;
    }
    Workspace& w = cur_ws(e);
    std::memcpy(w.ids_buf, ids, (size_t)n_chunk * 4);
    q35_embed_kernel<<<n_chunk, 256, 0, cur_st(e)>>>(e->embed, w.ids_buf, w.h, n_chunk, kHidden);
    forward_layers(e, n_chunk, pos0, slot, 0, nullptr, nullptr, true);
    if (is_last) {
        run_lm_head(e, w.xn + (long long)(n_chunk - 1) * kHidden, w.gen_ids);
        if (hipStreamSynchronize(cur_st(e)) != hipSuccess) return -2;
        const int tok = w.gen_ids[0];
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[slot];
        q.pos = pos0 + n_chunk;
        q.last = tok;
        q.gen = 1;
        if (q.max_new <= 1) q.active = false;
        if (out_token) *out_token = tok;
    } else {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        e->reqs[slot].pos = pos0 + n_chunk;
    }
    return 0;
}

// Batched short-prompt prefill: run n_reqs independent prompts (each from pos 0)
// in ONE forward pass (shared dense/router/MoE GEMMs over concatenated tokens;
// per-segment GDN/attention state), then batched lm_head for each first token.
// Returns n_reqs on success; slots/tokens returned for subsequent batch_step.
int tandem_qwen35_batch_prefill_many(void* handle, const int* lens, const int* ids_concat, int n_reqs,
                                     const int* max_news, int* out_slots, int* out_tokens) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !lens || !ids_concat || !max_news || !out_slots || !out_tokens) return -1;
    if (n_reqs < 1 || n_reqs > 16) return -1;
    int total = 0, offs[16], sl[16];
    for (int i = 0; i < n_reqs; ++i) {
        if (lens[i] < 1 || max_news[i] < 1) return -1;
        offs[i] = total;
        total += lens[i];
        if (total > e->max_seq) return -1;
    }
    std::lock_guard<std::mutex> step_lk(e->step_mtx);
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        int n = 0;
        for (int s = 0; s < e->batch_max && n < n_reqs; ++s)
            if (!e->reqs[s].active) sl[n++] = s;
        if (n < n_reqs) return -1;
        for (int i = 0; i < n_reqs; ++i) {
            Qwen35::ReqSlot& q = e->reqs[sl[i]];
            q.active = true;
            q.pos = 0;
            q.max_new = max_news[i];
            q.gen = 0;
            q.last = 0;
            q.mtp = false;
        }
    }
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    for (int i = 0; i < n_reqs; ++i) {
        hipMemsetAsync(reinterpret_cast<char*>(e->conv_base) + (size_t)sl[i] * e->conv_bytes, 0, e->conv_bytes, st);
        hipMemsetAsync(reinterpret_cast<char*>(e->gdn_base) + (size_t)sl[i] * e->gdn_bytes, 0, e->gdn_bytes, st);
    }
    std::memcpy(w.ids_buf, ids_concat, (size_t)total * 4);
    q35_embed_kernel<<<total, 256, 0, st>>>(e->embed, w.ids_buf, w.h, total, kHidden);
    forward_layers(e, total, 0, 0, 0, nullptr, nullptr, false, 0, -1, 0, false,
                   n_reqs, sl, offs, lens);
    const int nb = (kVocab + 7) / 8;
    if (n_reqs == 1) {
        run_lm_head(e, w.xn + (long long)(offs[0] + lens[0] - 1) * kHidden, w.gen_ids);
    } else {
        for (int i = 0; i < n_reqs; ++i)
            quant_rows(e, w.xn + (long long)(offs[i] + lens[i] - 1) * kHidden,
                       w.qx_a + (long long)i * kHidden, w.xs_a + i, 1, kHidden);
        if (e->lm_head_q && kHidden == 2048) {
            #define Q35_BPM_LMH(MM) q35_lm_head_i8_batch_tmpl_kernel<MM><<<nb, 256, 0, st>>>( \
                w.qx_a, w.xs_a, e->lm_head_q, e->lm_head_qs, kVocab, kHidden, w.part_max, w.part_arg)
            switch (n_reqs) {
                case 2: Q35_BPM_LMH(2); break;
                case 3: Q35_BPM_LMH(3); break;
                case 4: Q35_BPM_LMH(4); break;
                case 5: Q35_BPM_LMH(5); break;
                case 6: Q35_BPM_LMH(6); break;
                case 7: Q35_BPM_LMH(7); break;
                case 8: Q35_BPM_LMH(8); break;
                case 9: Q35_BPM_LMH(9); break;
                case 10: Q35_BPM_LMH(10); break;
                case 11: Q35_BPM_LMH(11); break;
                case 12: Q35_BPM_LMH(12); break;
                case 13: Q35_BPM_LMH(13); break;
                case 14: Q35_BPM_LMH(14); break;
                case 15: Q35_BPM_LMH(15); break;
                case 16: Q35_BPM_LMH(16); break;
                default: break;
            }
            #undef Q35_BPM_LMH
            for (int t = 0; t < n_reqs; ++t)
                q35_argmax_reduce_kernel<<<1, 256, 0, st>>>(w.part_max + (long long)t * nb,
                    w.part_arg + (long long)t * nb, nb, w.gen_ids + t);
        } else {
            for (int i = 0; i < n_reqs; ++i)
                run_lm_head(e, w.xn + (long long)(offs[i] + lens[i] - 1) * kHidden, w.gen_ids + i);
        }
    }
    if (hipStreamSynchronize(st) != hipSuccess) {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int i = 0; i < n_reqs; ++i) e->reqs[sl[i]] = Qwen35::ReqSlot();
        return -2;
    }
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int i = 0; i < n_reqs; ++i) {
            Qwen35::ReqSlot& q = e->reqs[sl[i]];
            const int tok = w.gen_ids[i];
            q.pos = lens[i];
            q.last = tok;
            q.gen = 1;
            if (q.max_new <= 1) q.active = false;
            out_slots[i] = sl[i];
            out_tokens[i] = tok;
        }
    }
    return n_reqs;
}

int tandem_qwen35_batch_step(void* handle, int* out_req_ids, int* out_tokens, int* out_done, int max_out) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !out_req_ids || !out_tokens || !out_done) return -1;
    std::lock_guard<std::mutex> step_lk(e->step_mtx);
    int slots[16], positions[16], last[16];
    int count = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int s = 0; s < e->batch_max; ++s) {
            if (!e->reqs[s].active || e->reqs[s].gen <= 0 || e->reqs[s].mtp) continue;
            if (count >= max_out || count >= 16) break;
            slots[count] = s;
            positions[count] = e->reqs[s].pos;
            last[count] = e->reqs[s].last;
            ++count;
        }
    }
    if (count == 0) return 0;
    Workspace& w = cur_ws(e);
    for (int i = 0; i < count; ++i) {
        w.batch_slots[i] = slots[i];
        w.batch_pos[i] = positions[i];
        w.ids_buf[i] = last[i];
    }
    auto launch_body = [&]() {
        if (count == 1) {
            q35_embed_kernel<<<1, 256, 0, cur_st(e)>>>(e->embed, w.ids_buf, w.h, 1, kHidden);
            forward_layers(e, 1, positions[0], slots[0], 0, nullptr, nullptr);
            run_lm_head(e, w.xn, w.gen_ids);
            return;
        }
        q35_embed_kernel<<<count, 256, 0, cur_st(e)>>>(e->embed, w.ids_buf, w.h, count, kHidden);
        forward_layers(e, count, 0, 0, count, nullptr, nullptr);
        quant_rows(e, w.xn, w.qx_a, w.xs_a, count, kHidden);
        const int nb = (kVocab + 7) / 8;
        if (e->lm_head_q && kHidden == 2048 && count <= 16) {
            #define Q35_LMH_LAUNCH(MM) q35_lm_head_i8_batch_tmpl_kernel<MM><<<nb, 256, 0, cur_st(e)>>>( \
                w.qx_a, w.xs_a, e->lm_head_q, e->lm_head_qs, kVocab, kHidden, w.part_max, w.part_arg)
            switch (count) {
                case 2: Q35_LMH_LAUNCH(2); break;
                case 3: Q35_LMH_LAUNCH(3); break;
                case 4: Q35_LMH_LAUNCH(4); break;
                case 5: Q35_LMH_LAUNCH(5); break;
                case 6: Q35_LMH_LAUNCH(6); break;
                case 7: Q35_LMH_LAUNCH(7); break;
                case 8: Q35_LMH_LAUNCH(8); break;
                case 9: Q35_LMH_LAUNCH(9); break;
                case 10: Q35_LMH_LAUNCH(10); break;
                case 11: Q35_LMH_LAUNCH(11); break;
                case 12: Q35_LMH_LAUNCH(12); break;
                case 13: Q35_LMH_LAUNCH(13); break;
                case 14: Q35_LMH_LAUNCH(14); break;
                case 15: Q35_LMH_LAUNCH(15); break;
                case 16: Q35_LMH_LAUNCH(16); break;
                default: break;
            }
            #undef Q35_LMH_LAUNCH
        } else {
            for (int t = 0; t < count; ++t)
                run_lm_head(e, w.xn + (long long)t * kHidden, w.gen_ids + t);
        }
        if (e->lm_head_q && kHidden == 2048 && count <= 16) {
            for (int t = 0; t < count; ++t)
                q35_argmax_reduce_kernel<<<1, 256, 0, cur_st(e)>>>(w.part_max + (long long)t * nb,
                    w.part_arg + (long long)t * nb, nb, w.gen_ids + t);
        }
    };
    auto launch_body_pinned = [&]() {
        const bool prev = g_dec_pinned_ok;
        g_dec_pinned_ok = true;
        launch_body();
        g_dec_pinned_ok = prev;
    };
    bool used_graph = false;
    if (!g_prof_on && g_dump_dir.empty() && !g_tl_stream_override) {
        if (!w.graph_exec[count]) {
            if (hipStreamSynchronize(cur_st(e)) != hipSuccess) return -2;
            hipGraph_t graph = nullptr;
            hipError_t brc = hipStreamBeginCapture(cur_st(e), hipStreamCaptureModeThreadLocal);
            if (brc == hipSuccess) {
                launch_body_pinned();
                hipError_t erc = hipStreamEndCapture(cur_st(e), &graph);
                if (erc == hipSuccess && graph) {
                    hipGraphExec_t exec = nullptr;
                    hipError_t irc = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    hipGraphDestroy(graph);
                    if (irc == hipSuccess && exec) {
                        w.graph_exec[count] = exec;
                        std::fprintf(stderr, "[q35-graph] captured batch_step B=%d\n", count);
                    } else {
                        std::fprintf(stderr, "[q35-graph] instantiate failed B=%d rc=%d\n", count, (int)irc);
                        hipStreamSynchronize(cur_st(e));
                    }
                } else {
                    std::fprintf(stderr, "[q35-graph] end capture failed B=%d rc=%d\n", count, (int)erc);
                    hipStreamSynchronize(cur_st(e));
                }
            } else {
                static bool warned = false;
                if (!warned) { warned = true; std::fprintf(stderr, "[q35-graph] begin capture failed rc=%d\n", (int)brc); }
            }
        }
        if (w.graph_exec[count]) {
            hipError_t lrc = hipGraphLaunch(w.graph_exec[count], cur_st(e));
            if (lrc == hipSuccess) used_graph = true;
            else {
                static bool lwarned = false;
                if (!lwarned) { lwarned = true; std::fprintf(stderr, "[q35-graph] launch failed B=%d rc=%d\n", count, (int)lrc); }
            }
        }
    }
    if (!used_graph) launch_body_pinned();
    if (hipStreamSynchronize(cur_st(e)) != hipSuccess) return -2;
    prof_report(e, "batch_step");
    std::lock_guard<std::mutex> lk(e->req_mtx);
    for (int i = 0; i < count; ++i) {
        const int s = slots[i];
        Qwen35::ReqSlot& q = e->reqs[s];
        const int tok = w.gen_ids[i];
        q.last = tok;
        q.pos += 1;
        q.gen += 1;
        out_req_ids[i] = s;
        out_tokens[i] = tok;
        const bool done = (q.gen >= q.max_new);
        out_done[i] = done ? 1 : 0;
        if (done) q.active = false;
    }
    return count;
}

int tandem_qwen35_batch_step_mixed(void* handle, int chunk_slot, const int* chunk_ids, int n_chunk,
                                   int is_last, int* out_req_ids, int* out_tokens, int* out_done,
                                   int max_out, int* out_chunk_token) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !chunk_ids || !out_req_ids || !out_tokens || !out_done) return -1;
    if (chunk_slot < 0 || chunk_slot >= e->batch_max || n_chunk < 1) return -1;
    std::lock_guard<std::mutex> step_lk(e->step_mtx);
    int chunk_pos = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& cq = e->reqs[chunk_slot];
        if (!cq.active || cq.gen != 0) return -1;
        if (cq.pos + n_chunk > e->max_seq) return -1;
        chunk_pos = cq.pos;
    }
    int slots[16], positions[16], last[16];
    int B = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int s = 0; s < e->batch_max; ++s) {
            if (s == chunk_slot || !e->reqs[s].active || e->reqs[s].gen <= 0 || e->reqs[s].mtp) continue;
            if (B >= max_out || B >= 16) break;
            slots[B] = s;
            positions[B] = e->reqs[s].pos;
            last[B] = e->reqs[s].last;
            ++B;
        }
    }
    if (B == 0) return 0;
    Workspace& w = cur_ws(e);
    std::memcpy(w.ids_buf, last, (size_t)B * 4);
    std::memcpy(w.ids_buf + B, chunk_ids, (size_t)n_chunk * 4);
    const int T = B + n_chunk;
    q35_embed_kernel<<<T, 256, 0, cur_st(e)>>>(e->embed, w.ids_buf, w.h, T, kHidden);
    forward_layers(e, T, 0, 0, B, slots, positions, false, n_chunk, chunk_slot, chunk_pos);
    const int want_chunk = is_last ? 1 : 0;
    const int M = B + want_chunk;
    for (int i = 0; i < B; ++i)
        quant_rows(e, w.xn + (long long)i * kHidden, w.qx_a + (long long)i * kHidden, w.xs_a + i, 1, kHidden);
    if (want_chunk)
        quant_rows(e, w.xn + (long long)(T - 1) * kHidden, w.qx_a + (long long)B * kHidden,
                   w.xs_a + B, 1, kHidden);
    if (M == 1) {
        run_lm_head(e, w.xn, w.gen_ids);
    } else if (e->lm_head_q && kHidden == 2048 && M <= 16) {
        const int nb = (kVocab + 7) / 8;
        #define Q35_LMH_LAUNCH(MM) q35_lm_head_i8_batch_tmpl_kernel<MM><<<nb, 256, 0, cur_st(e)>>>( \
            w.qx_a, w.xs_a, e->lm_head_q, e->lm_head_qs, kVocab, kHidden, w.part_max, w.part_arg)
        switch (M) {
            case 2: Q35_LMH_LAUNCH(2); break;
            case 3: Q35_LMH_LAUNCH(3); break;
            case 4: Q35_LMH_LAUNCH(4); break;
            case 5: Q35_LMH_LAUNCH(5); break;
            case 6: Q35_LMH_LAUNCH(6); break;
            case 7: Q35_LMH_LAUNCH(7); break;
            case 8: Q35_LMH_LAUNCH(8); break;
            case 9: Q35_LMH_LAUNCH(9); break;
            case 10: Q35_LMH_LAUNCH(10); break;
            case 11: Q35_LMH_LAUNCH(11); break;
            case 12: Q35_LMH_LAUNCH(12); break;
            case 13: Q35_LMH_LAUNCH(13); break;
            case 14: Q35_LMH_LAUNCH(14); break;
            case 15: Q35_LMH_LAUNCH(15); break;
            case 16: Q35_LMH_LAUNCH(16); break;
            default: break;
        }
        #undef Q35_LMH_LAUNCH
        for (int t = 0; t < M; ++t)
            q35_argmax_reduce_kernel<<<1, 256, 0, cur_st(e)>>>(w.part_max + (long long)t * nb,
                w.part_arg + (long long)t * nb, nb, w.gen_ids + t);
    } else {
        for (int t = 0; t < M; ++t) run_lm_head(e, w.xn + (long long)t * kHidden, w.gen_ids + t);
    }
    if (hipStreamSynchronize(cur_st(e)) != hipSuccess) return -2;
    prof_report(e, "batch_mixed");
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int i = 0; i < B; ++i) {
            const int s = slots[i];
            Qwen35::ReqSlot& q = e->reqs[s];
            const int tok = w.gen_ids[i];
            q.last = tok; q.pos += 1; q.gen += 1;
            out_req_ids[i] = s; out_tokens[i] = tok;
            const bool done = (q.gen >= q.max_new);
            out_done[i] = done ? 1 : 0;
            if (done) q.active = false;
        }
        Qwen35::ReqSlot& cq = e->reqs[chunk_slot];
        cq.pos = chunk_pos + n_chunk;
        if (is_last) {
            const int tok = w.gen_ids[B];
            cq.last = tok; cq.gen = 1;
            if (cq.max_new <= 1) cq.active = false;
            if (out_chunk_token) *out_chunk_token = tok;
        } else if (out_chunk_token) *out_chunk_token = -1;
    }
    return B;
}

int tandem_qwen35_mtp_available(void* handle) {
    Qwen35* e = (Qwen35*)handle;
    return (e && e->mtp.ready) ? 1 : 0;
}

// Speculative decode with the model's 1-layer MTP draft + main-model multi-token
// verify. Output tokens are identical to greedy generate() (main-model argmax).
// metrics[0..5] = [prefill_ms (incl draft-extend), decode_ms, rounds,
//                  drafts_proposed, drafts_accepted, tokens_emitted_after_first]
int tandem_qwen35_generate_mtp(void* handle, const int* ids, int n_in, int n_new, int n_draft,
                               int* out_ids, double* metrics) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !ids || !out_ids || n_in < 1 || n_new < 1 || n_in + n_new > e->max_seq) return -1;
    if (!e->mtp.ready) return -3;
    std::lock_guard<std::mutex> mtlk(e->mtp.mtx);
    const bool adaptive = (n_draft <= 0);
    int K = adaptive ? 8 : n_draft;
    if (K < 1) K = 8;
    if (K > 16) K = 16;
    if (K > e->max_seq) K = e->max_seq;
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    MtpState& mt = e->mtp;
    const int slot = 0;
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    // ---- main prefill + initial draft-extend ----
    auto t0 = now();
    std::memcpy(w.ids_buf, ids, (size_t)n_in * 4);
    hipMemsetAsync(reinterpret_cast<char*>(e->conv_base) + (size_t)slot * e->conv_bytes, 0,
                   e->conv_bytes, st);
    hipMemsetAsync(reinterpret_cast<char*>(e->gdn_base) + (size_t)slot * e->gdn_bytes, 0,
                   e->gdn_bytes, st);
    q35_embed_kernel<<<n_in, 256, 0, st>>>(e->embed, w.ids_buf, w.h, n_in, kHidden);
    forward_layers(e, n_in, 0, slot, 0, nullptr, nullptr);
    run_lm_head(e, w.xn + (long long)(n_in - 1) * kHidden, w.gen_ids);
    if (hipStreamSynchronize(st) != hipSuccess) return -2;
    const int pending0 = w.gen_ids[0];
    hipMemcpyAsync(mt.hidden_save, w.xn, (size_t)n_in * kHidden * 2, hipMemcpyDeviceToDevice, st);
    for (int i = 0; i + 1 < n_in; ++i) w.ids_buf[i] = ids[i + 1];
    w.ids_buf[n_in - 1] = pending0;
    int d1 = mtp_draft_extend(e, slot, w.ids_buf, mt.hidden_save, n_in, 0);
    if (d1 < 0) return -4;
    auto t1 = now();
    double prefill_ms = ms(t0, t1);

    // ---- speculative decode loop ----
    auto t2 = now();
    int out_n = 0;
    out_ids[out_n++] = pending0;
    int pending = pending0;
    int N = n_in;
    long long rounds = 0, drafts_proposed = 0, drafts_accepted = 0;
    int bad_rounds = 0;
    const int nb = (kVocab + 7) / 8;
    while (out_n < n_new) {
        int k_eff = K;
        if (N + k_eff > e->max_seq) k_eff = e->max_seq - N;
        if (k_eff < 1) break;
        auto round_t0 = now();
        int drafts[16];
        drafts[0] = d1;
        for (int i = 1; i < k_eff; ++i) {
            drafts[i] = mtp_draft_step(e, slot, drafts[i - 1], N + (i - 1));
            if (drafts[i] < 0) return -5;
        }
        drafts_proposed += k_eff;
        int vtok[16];
        vtok[0] = pending;
        for (int i = 1; i < k_eff; ++i) vtok[i] = drafts[i - 1];
        std::memcpy(w.ids_buf, vtok, (size_t)k_eff * 4);
        mtp_snapshot_gdn(e, slot);
        q35_embed_kernel<<<k_eff, 256, 0, st>>>(e->embed, w.ids_buf, w.h, k_eff, kHidden);
        forward_layers(e, k_eff, N, slot, 0, nullptr, nullptr, true, 0, -1, 0, true);
        quant_rows(e, w.xn, w.qx_a, w.xs_a, k_eff, kHidden);
        if (k_eff == 1) {
            run_lm_head(e, w.xn, w.gen_ids);
        } else if (e->lm_head_q && kHidden == 2048 && k_eff <= 16) {
            #define Q35_MTP_LMH(MM) q35_lm_head_i8_batch_tmpl_kernel<MM><<<nb, 256, 0, st>>>( \
                w.qx_a, w.xs_a, e->lm_head_q, e->lm_head_qs, kVocab, kHidden, w.part_max, w.part_arg)
            switch (k_eff) {
                case 2: Q35_MTP_LMH(2); break;
                case 3: Q35_MTP_LMH(3); break;
                case 4: Q35_MTP_LMH(4); break;
                case 5: Q35_MTP_LMH(5); break;
                case 6: Q35_MTP_LMH(6); break;
                case 7: Q35_MTP_LMH(7); break;
                case 8: Q35_MTP_LMH(8); break;
                case 9: Q35_MTP_LMH(9); break;
                case 10: Q35_MTP_LMH(10); break;
                case 11: Q35_MTP_LMH(11); break;
                case 12: Q35_MTP_LMH(12); break;
                case 13: Q35_MTP_LMH(13); break;
                case 14: Q35_MTP_LMH(14); break;
                case 15: Q35_MTP_LMH(15); break;
                case 16: Q35_MTP_LMH(16); break;
                default: break;
            }
            #undef Q35_MTP_LMH
            for (int t = 0; t < k_eff; ++t)
                q35_argmax_reduce_kernel<<<1, 256, 0, st>>>(w.part_max + (long long)t * nb,
                    w.part_arg + (long long)t * nb, nb, w.gen_ids + t);
        } else {
            for (int t = 0; t < k_eff; ++t)
                run_lm_head(e, w.xn + (long long)t * kHidden, w.gen_ids + t);
        }
        if (hipStreamSynchronize(st) != hipSuccess) return -3;
        int preds[16];
        for (int t = 0; t < k_eff; ++t) preds[t] = w.gen_ids[t];
        int m = 0;
        while (m < k_eff && preds[m] == drafts[m]) ++m;
        int j = (m == k_eff) ? k_eff : (m + 1);
        drafts_accepted += m;
        rounds++;
        if (adaptive) {
            const double round_ms = ms(round_t0, now());
            if (round_ms > (double)j * 24.0) bad_rounds++;
            else bad_rounds = 0;
        }
        hipMemcpyAsync(mt.hidden_save, w.xn, (size_t)j * kHidden * 2, hipMemcpyDeviceToDevice, st);
        int emitted[16];
        for (int i = 0; i < j; ++i) emitted[i] = (i < m) ? drafts[i] : preds[i];
        for (int i = 0; i < j && out_n < n_new; ++i) out_ids[out_n++] = emitted[i];
        pending = emitted[j - 1];
        if (j < k_eff) mtp_rollback_gdn(e, slot, j);
        N += j;
        if (out_n >= n_new) break;
        if (adaptive && bad_rounds >= 2) {
            // Acceptance/efficiency too low: finish with plain greedy decode.
            while (out_n < n_new && N < e->max_seq) {
                w.ids_buf[0] = pending;
                q35_embed_kernel<<<1, 256, 0, st>>>(e->embed, w.ids_buf, w.h, 1, kHidden);
                forward_layers(e, 1, N, slot, 0, nullptr, nullptr);
                run_lm_head(e, w.xn, w.gen_ids);
                if (hipStreamSynchronize(st) != hipSuccess) break;
                pending = w.gen_ids[0];
                out_ids[out_n++] = pending;
                N += 1;
            }
            break;
        }
        for (int i = 0; i < j; ++i) w.ids_buf[i] = emitted[i];
        d1 = mtp_draft_extend(e, slot, w.ids_buf, mt.hidden_save, j, N - j);
        if (d1 < 0) return -4;
    }
    auto t3 = now();
    double decode_ms = ms(t2, t3);
    if (metrics) {
        metrics[0] = prefill_ms;
        metrics[1] = decode_ms;
        metrics[2] = (double)rounds;
        metrics[3] = (double)drafts_proposed;
        metrics[4] = (double)drafts_accepted;
        metrics[5] = (double)(out_n - 1);
    }
    return 0;
}

// Layer-interleaved dual-request forward: A = single prefill chunk (may use
// NPU), B = one decode step of another active request. Both advance one layer
// per iteration on a single HIP stream; B's layer executes while A's NPU GEMM
// is in flight, hiding NPU compute without cross-stream contention.
int tandem_qwen35_interleaved_chunk_decode(void* handle, int a_slot, const int* a_ids, int a_n,
                                           int a_is_last, int* a_out_token, int b_slot,
                                           int* b_out_token, int* b_done) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !a_ids || !a_out_token || !b_out_token || !b_done) return -1;
    if (a_slot < 0 || a_slot >= e->batch_max || b_slot < 0 || b_slot >= e->batch_max ||
        a_slot == b_slot || a_n < 1 || a_n > 8192) return -1;
    int a_pos0 = 0, b_pos = 0, b_last = 0, b_gen = 0, b_max_new = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& qa = e->reqs[a_slot];
        Qwen35::ReqSlot& qb = e->reqs[b_slot];
        if (!qa.active || qa.gen != 0) return -1;
        if (!qb.active || qb.gen <= 0 || qb.mtp) return -1;
        a_pos0 = qa.pos;
        if (a_pos0 + a_n > e->max_seq) return -1;
        b_pos = qb.pos;
        b_last = qb.last;
        b_gen = qb.gen;
        b_max_new = qb.max_new;
    }
    std::lock_guard<std::mutex> step_lk(e->step_mtx);
    if (!ensure_ws_secondary(e)) return -2;
    hipStream_t single = e->ws[0].stream;
    hipStream_t prev_override = g_tl_stream_override;
    g_tl_stream_override = single;
    // embeddings
    g_tl_ws = 0;
    Workspace& wa = cur_ws(e);
    std::memcpy(wa.ids_buf, a_ids, (size_t)a_n * 4);
    q35_embed_kernel<<<a_n, 256, 0, single>>>(e->embed, wa.ids_buf, wa.h, a_n, kHidden);
    g_tl_ws = 1;
    Workspace& wb = cur_ws(e);
    wb.ids_buf[0] = b_last;
    q35_embed_kernel<<<1, 256, 0, single>>>(e->embed, wb.ids_buf, wb.h, 1, kHidden);

    FwdCtx ca;
    ca.T = a_n; ca.pos_offset = a_pos0; ca.state_slot = a_slot;
    ca.chunk_mode = true; ca.dec = (a_n == 1); ca.ws = 0; ca.allow_npu = true;
    FwdCtx cb;
    cb.T = 1; cb.pos_offset = b_pos; cb.state_slot = b_slot;
    cb.chunk_mode = false; cb.dec = true; cb.ws = 1; cb.allow_npu = false;

    fwd_ctx_begin(e, ca);
    fwd_ctx_begin(e, cb);
    for (int li = 0; li < kLayers; ++li) {
        fwd_ctx_one_layer(e, ca);
        fwd_ctx_one_layer(e, cb);
        if (ca.suspended) fwd_ctx_one_layer(e, ca);
    }
    // lm_head
    g_tl_ws = 0;
    if (a_is_last) run_lm_head(e, wa.xn + (long long)(a_n - 1) * kHidden, wa.gen_ids);
    g_tl_ws = 1;
    run_lm_head(e, wb.xn, wb.gen_ids);
    g_tl_ws = 0;
    if (hipStreamSynchronize(single) != hipSuccess) {
        g_tl_stream_override = prev_override;
        return -3;
    }
    g_tl_stream_override = prev_override;
    const int tok_a = a_is_last ? wa.gen_ids[0] : -1;
    const int tok_b = wb.gen_ids[0];
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& qa = e->reqs[a_slot];
        qa.pos = a_pos0 + a_n;
        if (a_is_last) {
            qa.last = tok_a;
            qa.gen = 1;
            if (qa.max_new <= 1) qa.active = false;
            *a_out_token = tok_a;
        }
        Qwen35::ReqSlot& qb = e->reqs[b_slot];
        qb.last = tok_b;
        qb.pos += 1;
        qb.gen += 1;
        *b_out_token = tok_b;
        const bool done = (qb.gen >= qb.max_new);
        *b_done = done ? 1 : 0;
        if (done) qb.active = false;
    }
    (void)b_gen; (void)b_max_new;
    return 0;
}

int tandem_qwen35_mtp_prefill_start(void* handle, int max_new, int n_draft) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || max_new < 1 || !e->mtp.ready) return -1;
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int s = 0; s < e->batch_max; ++s) if (!e->reqs[s].active) { slot = s; break; }
        if (slot < 0) return -1;
        Qwen35::ReqSlot& q = e->reqs[slot];
        q.active = true;
        q.pos = 0;
        q.max_new = max_new;
        q.gen = 0;
        q.last = 0;
        q.mtp = true;
        MtpState::MtpSlot& ms = e->mtp.slots[slot];
        ms = MtpState::MtpSlot();
        ms.active = true;
        ms.prefilled = false;
        ms.adaptive = (n_draft <= 0);
        int K = n_draft;
        if (K <= 0) K = 8;
        if (K > 16) K = 16;
        if (K > e->max_seq) K = e->max_seq;
        ms.n_draft = K;
        ms.max_new = max_new;
        ms.gen = 0;
    }
    hipStream_t st = cur_st(e);
    hipMemsetAsync(reinterpret_cast<char*>(e->conv_base) + (size_t)slot * e->conv_bytes, 0,
                   e->conv_bytes, st);
    hipMemsetAsync(reinterpret_cast<char*>(e->gdn_base) + (size_t)slot * e->gdn_bytes, 0,
                   e->gdn_bytes, st);
    return slot;
}

int tandem_qwen35_mtp_prefill_chunk(void* handle, int slot, const int* ids, int n_chunk, int is_last,
                                    int* out_token) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !ids || slot < 0 || slot >= e->batch_max || n_chunk < 1 || n_chunk > 8192) return -1;
    if (!e->mtp.ready) return -1;
    int pos0 = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[slot];
        if (!q.active || q.gen != 0 || !q.mtp) return -1;
        pos0 = q.pos;
        if (pos0 + n_chunk > e->max_seq) return -1;
    }
    std::lock_guard<std::mutex> mtlk(e->mtp.mtx);
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    MtpState& mt = e->mtp;
    std::memcpy(w.ids_buf, ids, (size_t)n_chunk * 4);
    std::memcpy(mt.slot_ids + (size_t)slot * e->max_seq + pos0, ids, (size_t)n_chunk * 4);
    q35_embed_kernel<<<n_chunk, 256, 0, st>>>(e->embed, w.ids_buf, w.h, n_chunk, kHidden);
    forward_layers(e, n_chunk, pos0, slot, 0, nullptr, nullptr, true);
    u16* shidden = mt.slot_hidden + (size_t)slot * e->max_seq * kHidden;
    hipMemcpyAsync(shidden + (size_t)pos0 * kHidden, w.xn, (size_t)n_chunk * kHidden * 2,
                   hipMemcpyDeviceToDevice, st);
    const int total = pos0 + n_chunk;
    if (is_last) {
        run_lm_head(e, shidden + (long long)(total - 1) * kHidden, w.gen_ids);
        if (hipStreamSynchronize(st) != hipSuccess) return -2;
        const int pending0 = w.gen_ids[0];
        const int* sids = mt.slot_ids + (size_t)slot * e->max_seq;
        for (int i = 0; i + 1 < total; ++i) w.ids_buf[i] = sids[i + 1];
        w.ids_buf[total - 1] = pending0;
        int d1 = mtp_draft_extend(e, slot, w.ids_buf, shidden, total, 0);
        if (d1 < 0) return -4;
        {
            std::lock_guard<std::mutex> lk(e->req_mtx);
            Qwen35::ReqSlot& q = e->reqs[slot];
            q.pos = total;
            q.gen = 1;
            q.last = pending0;
            MtpState::MtpSlot& ms = mt.slots[slot];
            ms.N = total;
            ms.pending = pending0;
            ms.d1 = d1;
            ms.gen = 1;
            ms.prefilled = true;
            if (q.max_new <= 1) {
                q.active = false;
                ms.active = false;
            }
        }
        if (out_token) *out_token = pending0;
        return 0;
    } else {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        e->reqs[slot].pos = total;
        if (out_token) *out_token = -1;
        return 0;
    }
}

// Mixed step: normal active decode rows + one MTP chunked-prefill chunk in a
// single forward pass. Keeps normal decode latency bounded while an MTP request
// prefills concurrently (weight reads shared; no separate chunk pass).
// Returns number of normal decode rows advanced (0 => caller should use pure chunk).
int tandem_qwen35_mtp_prefill_chunk_mixed(void* handle, int chunk_slot, const int* ids, int n_chunk,
                                          int is_last, int* out_req_ids, int* out_tokens,
                                          int* out_done, int max_out, int* out_chunk_token) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !ids || !out_req_ids || !out_tokens || !out_done) return -1;
    if (!e->mtp.ready) return -1;
    if (chunk_slot < 0 || chunk_slot >= e->batch_max || n_chunk < 1 || n_chunk > 8192) return -1;
    std::lock_guard<std::mutex> step_lk(e->step_mtx);
    std::lock_guard<std::mutex> mtlk(e->mtp.mtx);
    int chunk_pos = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& cq = e->reqs[chunk_slot];
        if (!cq.active || cq.gen != 0 || !cq.mtp) return -1;
        if (cq.pos + n_chunk > e->max_seq) return -1;
        chunk_pos = cq.pos;
    }
    int slots[16], positions[16], last[16];
    int B = 0;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int s = 0; s < e->batch_max; ++s) {
            if (s == chunk_slot || !e->reqs[s].active || e->reqs[s].gen <= 0 || e->reqs[s].mtp) continue;
            if (B >= max_out || B >= 16) break;
            slots[B] = s;
            positions[B] = e->reqs[s].pos;
            last[B] = e->reqs[s].last;
            ++B;
        }
    }
    if (B == 0) {
        if (out_chunk_token) *out_chunk_token = -1;
        return 0;
    }
    if (B + n_chunk > e->max_seq) return -1;
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    MtpState& mt = e->mtp;
    std::memcpy(w.ids_buf, last, (size_t)B * 4);
    std::memcpy(w.ids_buf + B, ids, (size_t)n_chunk * 4);
    std::memcpy(mt.slot_ids + (size_t)chunk_slot * e->max_seq + chunk_pos, ids, (size_t)n_chunk * 4);
    const int T = B + n_chunk;
    q35_embed_kernel<<<T, 256, 0, st>>>(e->embed, w.ids_buf, w.h, T, kHidden);
    forward_layers(e, T, 0, 0, B, slots, positions, false, n_chunk, chunk_slot, chunk_pos);
    u16* shidden = mt.slot_hidden + (size_t)chunk_slot * e->max_seq * kHidden;
    hipMemcpyAsync(shidden + (size_t)chunk_pos * kHidden, w.xn + (long long)B * kHidden,
                   (size_t)n_chunk * kHidden * 2, hipMemcpyDeviceToDevice, st);
    const int want_chunk = is_last ? 1 : 0;
    const int M = B + want_chunk;
    for (int i = 0; i < B; ++i)
        quant_rows(e, w.xn + (long long)i * kHidden, w.qx_a + (long long)i * kHidden,
                   w.xs_a + i, 1, kHidden);
    if (want_chunk)
        quant_rows(e, w.xn + (long long)(T - 1) * kHidden, w.qx_a + (long long)B * kHidden,
                   w.xs_a + B, 1, kHidden);
    if (M == 1) {
        run_lm_head(e, w.xn, w.gen_ids);
    } else if (e->lm_head_q && kHidden == 2048 && M <= 16) {
        const int nb = (kVocab + 7) / 8;
        #define Q35_MPCM_LMH(MM) q35_lm_head_i8_batch_tmpl_kernel<MM><<<nb, 256, 0, st>>>( \
            w.qx_a, w.xs_a, e->lm_head_q, e->lm_head_qs, kVocab, kHidden, w.part_max, w.part_arg)
        switch (M) {
            case 2: Q35_MPCM_LMH(2); break;
            case 3: Q35_MPCM_LMH(3); break;
            case 4: Q35_MPCM_LMH(4); break;
            case 5: Q35_MPCM_LMH(5); break;
            case 6: Q35_MPCM_LMH(6); break;
            case 7: Q35_MPCM_LMH(7); break;
            case 8: Q35_MPCM_LMH(8); break;
            case 9: Q35_MPCM_LMH(9); break;
            case 10: Q35_MPCM_LMH(10); break;
            case 11: Q35_MPCM_LMH(11); break;
            case 12: Q35_MPCM_LMH(12); break;
            case 13: Q35_MPCM_LMH(13); break;
            case 14: Q35_MPCM_LMH(14); break;
            case 15: Q35_MPCM_LMH(15); break;
            case 16: Q35_MPCM_LMH(16); break;
            default: break;
        }
        #undef Q35_MPCM_LMH
        for (int t = 0; t < M; ++t)
            q35_argmax_reduce_kernel<<<1, 256, 0, st>>>(w.part_max + (long long)t * nb,
                w.part_arg + (long long)t * nb, nb, w.gen_ids + t);
    } else {
        for (int t = 0; t < M; ++t)
            run_lm_head(e, w.xn + (long long)t * kHidden, w.gen_ids + t);
    }
    if (hipStreamSynchronize(st) != hipSuccess) return -2;
    const int total = chunk_pos + n_chunk;
    const int pending0 = want_chunk ? w.gen_ids[B] : -1;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        for (int i = 0; i < B; ++i) {
            const int s = slots[i];
            Qwen35::ReqSlot& q = e->reqs[s];
            const int tok = w.gen_ids[i];
            q.last = tok;
            q.pos += 1;
            q.gen += 1;
            out_req_ids[i] = s;
            out_tokens[i] = tok;
            const bool done = (q.gen >= q.max_new);
            out_done[i] = done ? 1 : 0;
            if (done) q.active = false;
        }
    }
    if (!is_last) {
        {
            std::lock_guard<std::mutex> lk(e->req_mtx);
            e->reqs[chunk_slot].pos = total;
        }
        if (out_chunk_token) *out_chunk_token = -1;
        return B;
    }
    const int* sids = mt.slot_ids + (size_t)chunk_slot * e->max_seq;
    for (int i = 0; i + 1 < total; ++i) w.ids_buf[i] = sids[i + 1];
    w.ids_buf[total - 1] = pending0;
    int d1 = mtp_draft_extend(e, chunk_slot, w.ids_buf, shidden, total, 0);
    if (d1 < 0) return -4;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[chunk_slot];
        q.pos = total;
        q.gen = 1;
        q.last = pending0;
        MtpState::MtpSlot& ms = mt.slots[chunk_slot];
        ms.N = total;
        ms.pending = pending0;
        ms.d1 = d1;
        ms.gen = 1;
        ms.prefilled = true;
        if (q.max_new <= 1) {
            q.active = false;
            ms.active = false;
        }
    }
    if (out_chunk_token) *out_chunk_token = pending0;
    return B;
}

int tandem_qwen35_mtp_slot_metrics(void* handle, int slot, double* out, int max_out) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || !e->mtp.ready || !out || slot < 0 || slot >= e->batch_max || max_out < 8) return -1;
    std::lock_guard<std::mutex> lk(e->req_mtx);
    MtpState::MtpSlot& ms = e->mtp.slots[slot];
    out[0] = (double)ms.rounds;
    out[1] = (double)ms.proposed;
    out[2] = (double)ms.accepted;
    out[3] = (double)ms.gen;
    out[4] = ms.adaptive ? 1.0 : 0.0;
    out[5] = ms.fallback ? 1.0 : 0.0;
    out[6] = (double)ms.fallback_steps;
    out[7] = (double)ms.n_draft;
    return 0;
}

int tandem_qwen35_mtp_step(void* handle, int slot, int* out_tokens, int max_out, int* out_n,
                          int* out_done) {
    Qwen35* e = (Qwen35*)handle;
    if (!e || slot < 0 || slot >= e->batch_max || !out_tokens || !out_n || !out_done || max_out < 16)
        return -1;
    if (!e->mtp.ready) return -1;
    MtpState& mt = e->mtp;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[slot];
        if (!q.active || !q.mtp || q.gen <= 0) return -1;
        if (!mt.slots[slot].active || !mt.slots[slot].prefilled) return -1;
    }
    std::lock_guard<std::mutex> mtlk(mt.mtx);
    Workspace& w = cur_ws(e);
    hipStream_t st = cur_st(e);
    MtpState::MtpSlot& ms = mt.slots[slot];
    // Adaptive low-acceptance fallback: plain greedy decode, one token per call.
    if (ms.fallback) {
        if (ms.N >= e->max_seq) {
            *out_n = 0; *out_done = 1;
            std::lock_guard<std::mutex> lk(e->req_mtx);
            e->reqs[slot].active = false;
            ms.active = false;
            return 0;
        }
        w.ids_buf[0] = ms.pending;
        q35_embed_kernel<<<1, 256, 0, st>>>(e->embed, w.ids_buf, w.h, 1, kHidden);
        forward_layers(e, 1, ms.N, slot, 0, nullptr, nullptr);
        run_lm_head(e, w.xn, w.gen_ids);
        if (hipStreamSynchronize(st) != hipSuccess) return -2;
        const int tok = w.gen_ids[0];
        ms.fallback_steps++;
        ms.N += 1;
        ms.gen += 1;
        ms.pending = tok;
        out_tokens[0] = tok;
        *out_n = 1;
        const bool done = (ms.gen >= ms.max_new) || (ms.N >= e->max_seq);
        {
            std::lock_guard<std::mutex> lk(e->req_mtx);
            Qwen35::ReqSlot& q = e->reqs[slot];
            q.gen = ms.gen;
            q.last = tok;
            q.pos = ms.N;
            if (done) {
                q.active = false;
                ms.active = false;
            }
        }
        *out_done = done ? 1 : 0;
        return 0;
    }
    auto round_t0 = std::chrono::steady_clock::now();
    int k_eff = ms.n_draft;
    if (ms.N + k_eff > e->max_seq) k_eff = e->max_seq - ms.N;
    if (k_eff < 1) {
        *out_n = 0; *out_done = 1;
        std::lock_guard<std::mutex> lk(e->req_mtx);
        e->reqs[slot].active = false;
        ms.active = false;
        return 0;
    }
    int drafts[16];
    drafts[0] = ms.d1;
    for (int i = 1; i < k_eff; ++i) {
        drafts[i] = mtp_draft_step(e, slot, drafts[i - 1], ms.N + (i - 1));
        if (drafts[i] < 0) return -5;
    }
    int vtok[16];
    vtok[0] = ms.pending;
    for (int i = 1; i < k_eff; ++i) vtok[i] = drafts[i - 1];
    std::memcpy(w.ids_buf, vtok, (size_t)k_eff * 4);
    mtp_snapshot_gdn(e, slot);
    q35_embed_kernel<<<k_eff, 256, 0, st>>>(e->embed, w.ids_buf, w.h, k_eff, kHidden);
    forward_layers(e, k_eff, ms.N, slot, 0, nullptr, nullptr, true, 0, -1, 0, true);
    quant_rows(e, w.xn, w.qx_a, w.xs_a, k_eff, kHidden);
    const int nb = (kVocab + 7) / 8;
    if (k_eff == 1) {
        run_lm_head(e, w.xn, w.gen_ids);
    } else if (e->lm_head_q && kHidden == 2048 && k_eff <= 16) {
        #define Q35_MS_LMH(MM) q35_lm_head_i8_batch_tmpl_kernel<MM><<<nb, 256, 0, st>>>( \
            w.qx_a, w.xs_a, e->lm_head_q, e->lm_head_qs, kVocab, kHidden, w.part_max, w.part_arg)
        switch (k_eff) {
            case 2: Q35_MS_LMH(2); break;
            case 3: Q35_MS_LMH(3); break;
            case 4: Q35_MS_LMH(4); break;
            case 5: Q35_MS_LMH(5); break;
            case 6: Q35_MS_LMH(6); break;
            case 7: Q35_MS_LMH(7); break;
            case 8: Q35_MS_LMH(8); break;
            case 9: Q35_MS_LMH(9); break;
            case 10: Q35_MS_LMH(10); break;
            case 11: Q35_MS_LMH(11); break;
            case 12: Q35_MS_LMH(12); break;
            case 13: Q35_MS_LMH(13); break;
            case 14: Q35_MS_LMH(14); break;
            case 15: Q35_MS_LMH(15); break;
            case 16: Q35_MS_LMH(16); break;
            default: break;
        }
        #undef Q35_MS_LMH
        for (int t = 0; t < k_eff; ++t)
            q35_argmax_reduce_kernel<<<1, 256, 0, st>>>(w.part_max + (long long)t * nb,
                w.part_arg + (long long)t * nb, nb, w.gen_ids + t);
    } else {
        for (int t = 0; t < k_eff; ++t)
            run_lm_head(e, w.xn + (long long)t * kHidden, w.gen_ids + t);
    }
    if (hipStreamSynchronize(st) != hipSuccess) return -2;
    int preds[16];
    for (int t = 0; t < k_eff; ++t) preds[t] = w.gen_ids[t];
    int m = 0;
    while (m < k_eff && preds[m] == drafts[m]) ++m;
    int j = (m == k_eff) ? k_eff : (m + 1);
    ms.rounds++;
    ms.proposed += k_eff;
    ms.accepted += m;
    if (ms.adaptive) {
        const double round_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - round_t0).count();
        const bool bad = round_ms > (double)j * 24.0;
        if (bad) ms.bad_rounds += (j <= 2) ? 2 : 1;
        else ms.bad_rounds = 0;
    }
    int emitted[16];
    for (int i = 0; i < j; ++i) emitted[i] = (i < m) ? drafts[i] : preds[i];
    const int remaining = ms.max_new - ms.gen;
    const int n_emit = std::min(j, remaining);
    for (int i = 0; i < n_emit; ++i) out_tokens[i] = emitted[i];
    *out_n = n_emit;
    if (remaining <= j) {
        ms.gen += n_emit;
        ms.active = false;
        {
            std::lock_guard<std::mutex> lk(e->req_mtx);
            Qwen35::ReqSlot& q = e->reqs[slot];
            q.gen += n_emit;
            q.last = emitted[n_emit - 1];
            q.active = false;
        }
        *out_done = 1;
        return 0;
    }
    ms.gen += j;
    const int pending = emitted[j - 1];
    const int newN = ms.N + j;
    if (j < k_eff) mtp_rollback_gdn(e, slot, j);
    if (ms.adaptive && ms.bad_rounds >= 2) {
        // Acceptance/efficiency too low: switch this slot to plain greedy decode.
        ms.fallback = true;
        ms.N = newN;
        ms.pending = pending;
        {
            std::lock_guard<std::mutex> lk(e->req_mtx);
            Qwen35::ReqSlot& q = e->reqs[slot];
            q.gen = ms.gen;
            q.last = pending;
            q.pos = newN;
        }
        *out_done = 0;
        return 0;
    }
    u16* shidden = mt.slot_hidden + (size_t)slot * e->max_seq * kHidden;
    hipMemcpyAsync(shidden, w.xn, (size_t)j * kHidden * 2, hipMemcpyDeviceToDevice, st);
    for (int i = 0; i < j; ++i) w.ids_buf[i] = emitted[i];
    int d1 = mtp_draft_extend(e, slot, w.ids_buf, shidden, j, newN - j);
    if (d1 < 0) return -4;
    ms.N = newN;
    ms.pending = pending;
    ms.d1 = d1;
    {
        std::lock_guard<std::mutex> lk(e->req_mtx);
        Qwen35::ReqSlot& q = e->reqs[slot];
        q.gen = ms.gen;
        q.last = pending;
        q.pos = newN;
    }
    *out_done = 0;
    return 0;
}

const char* tandem_qwen35_backend() { return "tandem-qwen35-gfx1151-hip"; }

}  // extern "C"
