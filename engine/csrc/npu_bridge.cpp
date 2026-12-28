// Stable C ABI for the XDNA2 / AIE2P NPU backend.
// Owns XRT device/xclbin/hw_context/kernel and HIP host-pinned buffers wrapped
// in XRT userptr BOs (shared access) so the iGPU and NPU see the same physical
// pages. Kernel ABI of the IRON/MLIR_AIE GEMM xclbin:
//   arg0 = opcode(3), arg1 = insts BO, arg2 = insts bytes, arg3..5 = A/B/C BOs.
#include <hip/hip_runtime.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_uuid.h>
#include <xrt/experimental/xrt_ext.h>
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
namespace {
thread_local std::string g_last_error;
void set_error(const std::string& msg) { g_last_error = msg; std::fprintf(stderr, "[h3_npu] %s\n", msg.c_str()); }
struct Insts {
    xrt::bo bo;
    int bytes = 0;
    Insts(xrt::bo&& b, int n) : bo(std::move(b)), bytes(n) {}
};
struct Ctx {
    xrt::device dev;
    xrt::xclbin xclbin;
    std::unique_ptr<xrt::hw_context> hwctx;
    std::unique_ptr<xrt::kernel> kernel;
    std::unordered_map<void*, xrt::bo> buf_bos;
    std::unordered_map<void*, bool> owned;  // true: allocated here (must free)
    std::unordered_map<void*, std::unique_ptr<Insts>> insts;
    std::recursive_mutex mtx;  // guards buf_bos/owned/insts (alloc is parallel)
    std::unique_ptr<xrt::run> pending;
    std::chrono::steady_clock::time_point t_submit;
    void* pending_c = nullptr;
    int pending_sync = 0;
};
int register_userptr(Ctx* ctx, void* p, size_t nbytes, bool owned) {
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    try {
        using AM = xrt::ext::bo::access_mode;
        xrt::ext::bo ebo(ctx->dev, p, nbytes, AM::read_write | AM::shared);
        ctx->buf_bos.emplace(p, xrt::bo(ebo));
        ctx->owned[p] = owned;
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("xrt userptr BO failed: ") + e.what());
        return -2; } }
int alloc_common(void* handle, size_t nbytes, void** out_ptr, bool zero, const char* who) {
    if (!handle || !out_ptr) return -1;
    if (nbytes == 0) { set_error(std::string(who) + ": zero-sized buffer"); return -1; }
    auto* ctx = static_cast<Ctx*>(handle);
    void* p = nullptr;
    hipError_t e = hipHostMalloc(&p, nbytes, hipHostMallocDefault);
    if (e != hipSuccess) { set_error(std::string("hipHostMalloc failed: ") + hipGetErrorString(e)); return -(int)e; }
    if (zero) std::memset(p, 0, nbytes);
    if (int rc = register_userptr(ctx, p, nbytes, true)) { (void)hipHostFree(p); return rc; }
    *out_ptr = p;
    return 0; }
struct GemmArgs {
    Insts* insts;
    xrt::bo *boA, *boB, *boC;
    int sync_bo;
};
bool resolve_gemm(void* handle, void* insts_handle, void* A, void* B, void* C, size_t a_bytes, size_t b_bytes,
                  size_t c_bytes, GemmArgs* out, const char* who) {
    const auto fail = [&](const char* msg) { set_error(std::string(who) + ": " + msg); return false; };
    if (!handle || !insts_handle || !A || !B || !C) return fail("null argument");
    auto* ctx = static_cast<Ctx*>(handle);
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    auto it_insts = ctx->insts.find(insts_handle);
    auto it_a = ctx->buf_bos.find(A), it_b = ctx->buf_bos.find(B), it_c = ctx->buf_bos.find(C);
    if (it_insts == ctx->insts.end()) return fail("unknown insts handle");
    if (it_a == ctx->buf_bos.end() || it_b == ctx->buf_bos.end() || it_c == ctx->buf_bos.end())
        return fail("buffer was not allocated/wrapped by this context");
    if (a_bytes == 0 || b_bytes == 0 || c_bytes == 0) return fail("zero-sized buffer");
    out->insts = it_insts->second.get();
    out->boA = &it_a->second;
    out->boB = &it_b->second;
    out->boC = &it_c->second;
    return true; }
}  // namespace
extern "C" {
const char* h3_npu_last_error(void) { return g_last_error.c_str(); }
void* h3_npu_create(const char* xclbin_path, const char* kernel_name, char* err, size_t err_len) {
    if (err && err_len) err[0] = '\0';
    try {
        auto* ctx = new Ctx();
        ctx->dev = xrt::device(0);
        ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
        ctx->dev.register_xclbin(ctx->xclbin);
        ctx->hwctx = std::make_unique<xrt::hw_context>(ctx->dev, ctx->xclbin.get_uuid());
        ctx->kernel = std::make_unique<xrt::kernel>(*ctx->hwctx, kernel_name);
        return ctx;
    } catch (const std::exception& e) {
        std::string msg = std::string("h3_npu_create(") + xclbin_path + "): " + e.what();
        set_error(msg);
        if (err && err_len) std::snprintf(err, err_len, "%s", msg.c_str());
        return nullptr; } }
void h3_npu_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<Ctx*>(handle);
    ctx->insts.clear();
    ctx->buf_bos.clear();
    delete ctx; }
int h3_npu_alloc(void* handle, size_t nbytes, void** out_ptr) { return alloc_common(handle, nbytes, out_ptr, true, "h3_npu_alloc"); }
int h3_npu_alloc_raw(void* handle, size_t nbytes, void** out_ptr) { return alloc_common(handle, nbytes, out_ptr, false, "h3_npu_alloc_raw"); }
// Registers an existing hipHostMalloc buffer (e.g. an iGPU pinned buffer) as a
// userptr BO; the caller keeps ownership (h3_npu_free only drops the BO).
int h3_npu_wrap(void* handle, void* ptr, size_t nbytes) {
    if (!handle || !ptr) return -1;
    if (nbytes == 0) { set_error("h3_npu_wrap: zero-sized buffer"); return -1; }
    auto* ctx = static_cast<Ctx*>(handle);
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    if (ctx->buf_bos.count(ptr)) return 0;
    return register_userptr(ctx, ptr, nbytes, false); }
int h3_npu_free(void* handle, void* ptr) {
    if (!handle || !ptr) return 0;
    auto* ctx = static_cast<Ctx*>(handle);
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    bool owned = false;
    if (auto it = ctx->owned.find(ptr); it != ctx->owned.end()) { owned = it->second; ctx->owned.erase(it); }
    ctx->buf_bos.erase(ptr);
    if (!owned) return 0;
    hipError_t e = hipHostFree(ptr);
    if (e != hipSuccess) { set_error(std::string("hipHostFree failed: ") + hipGetErrorString(e)); return -(int)e; }
    return 0; }
int h3_npu_insts_load(void* handle, const void* data, size_t bytes, void** out) {
    if (!handle || !data || !out || bytes == 0) return -1;
    auto* ctx = static_cast<Ctx*>(handle);
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    try {
        xrt::bo bo(ctx->dev, bytes, xrt::bo::flags::cacheable, ctx->kernel->group_id(1));
        std::memcpy(bo.map<void*>(), data, bytes);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto insts = std::make_unique<Insts>(std::move(bo), (int)bytes);
        void* key = insts.get();
        ctx->insts.emplace(key, std::move(insts));
        *out = key;
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("h3_npu_insts_load: ") + e.what());
        return -2; } }
int h3_npu_insts_free(void* handle, void* insts_handle) {
    if (handle && insts_handle) {
        auto* ctx = static_cast<Ctx*>(handle);
        std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
        ctx->insts.erase(insts_handle); }
    return 0; }
int h3_npu_gemm(void* handle, void* insts_handle, void* A, size_t a_bytes, void* B, size_t b_bytes, void* C,
                size_t c_bytes, int sync_bo, double* out_ms) {
    auto* ctx = static_cast<Ctx*>(handle);
    GemmArgs ga;
    if (!resolve_gemm(handle, insts_handle, A, B, C, a_bytes, b_bytes, c_bytes, &ga, "h3_npu_gemm")) return -1;
    try {
        if (sync_bo) { ga.boA->sync(XCL_BO_SYNC_BO_TO_DEVICE); ga.boB->sync(XCL_BO_SYNC_BO_TO_DEVICE); }
        auto t0 = std::chrono::steady_clock::now();
        auto run = (*ctx->kernel)(3, ga.insts->bo, ga.insts->bytes, *ga.boA, *ga.boB, *ga.boC);
        auto state = run.wait();
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (state != ERT_CMD_STATE_COMPLETED) {
            set_error("h3_npu_gemm: kernel state " + std::to_string((int)state));
            return -1000 - (int)state; }
        if (sync_bo) ga.boC->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("h3_npu_gemm: ") + e.what());
        return -2000; } }
int h3_npu_gemm_submit(void* handle, void* insts_handle, void* A, size_t a_bytes, void* B, size_t b_bytes, void* C,
                       size_t c_bytes, int sync_bo) {
    auto* ctx = static_cast<Ctx*>(handle);
    if (ctx->pending) { set_error("h3_npu_gemm_submit: a GEMM is already in flight"); return -5; }
    GemmArgs ga;
    if (!resolve_gemm(handle, insts_handle, A, B, C, a_bytes, b_bytes, c_bytes, &ga, "h3_npu_gemm_submit")) return -1;
    try {
        if (sync_bo) { ga.boA->sync(XCL_BO_SYNC_BO_TO_DEVICE); ga.boB->sync(XCL_BO_SYNC_BO_TO_DEVICE); }
        ctx->t_submit = std::chrono::steady_clock::now();
        ctx->pending = std::make_unique<xrt::run>((*ctx->kernel)(3, ga.insts->bo, ga.insts->bytes, *ga.boA, *ga.boB, *ga.boC));
        ctx->pending_c = C;
        ctx->pending_sync = sync_bo;
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("h3_npu_gemm_submit: ") + e.what());
        return -2000; } }
int h3_npu_gemm_wait(void* handle, double* out_ms) {
    auto* ctx = static_cast<Ctx*>(handle);
    if (!ctx || !ctx->pending) { set_error("h3_npu_gemm_wait: nothing in flight"); return -1; }
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    try {
        auto state = ctx->pending->wait();
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ctx->t_submit).count();
        int rc = 0;
        if (state != ERT_CMD_STATE_COMPLETED) {
            set_error("h3_npu_gemm_wait: kernel state " + std::to_string((int)state));
            rc = -1000 - (int)state;
        } else if (ctx->pending_sync) {
            if (auto it_c = ctx->buf_bos.find(ctx->pending_c); it_c != ctx->buf_bos.end())
                it_c->second.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }
        ctx->pending.reset();
        ctx->pending_c = nullptr;
        return rc;
    } catch (const std::exception& e) {
        ctx->pending.reset();
        set_error(std::string("h3_npu_gemm_wait: ") + e.what());
        return -2000; } }
int h3_npu_sync_bo(void* handle, void* ptr, int from_device) {
    if (!handle || !ptr) return -1;
    auto* ctx = static_cast<Ctx*>(handle);
    std::lock_guard<std::recursive_mutex> lk(ctx->mtx);
    auto it = ctx->buf_bos.find(ptr);
    if (it == ctx->buf_bos.end()) { set_error("h3_npu_sync_bo: unknown buffer"); return -2; }
    try {
        it->second.sync(from_device ? XCL_BO_SYNC_BO_FROM_DEVICE : XCL_BO_SYNC_BO_TO_DEVICE);
        return 0;
    } catch (const std::exception& e) {
        set_error(std::string("h3_npu_sync_bo: ") + e.what());
        return -3; } }
void h3_npu_clflush(void* ptr, size_t nbytes) {
    if (!ptr) return;
    char* p = static_cast<char*>(ptr);
    for (size_t i = 0; i < nbytes; i += 64) _mm_clflush(p + i);
    _mm_mfence(); }
}  // extern "C"
