// BFI Vulkan implicit layer: Game -> Black -> Game -> Black
//
// Wayland-safe, timer-driven half-refresh BFI with a SHARED per-device clock.
//
// ~3 s periodic flicker fix: the black-commit safety clamp used to fire EVERY cycle because
// blackCommit is always ~0.17 ms after blackTarget (submit/present latency). That fed a
// constant +0.17 ms/cycle drift into the clock (interval mean 33.5 vs 33.33), overriding the
// PLL, until the phase crossed a vblank boundary every ~16.67/0.17 ~= 98 cycles (~3.3 s) ->
// a dropped/merged frame -> flicker. The clamp now fires only for a genuinely late black
// (>0.3*refresh); sub-ms latency never feeds back, so the PLL governs phase and there is no
// drift / boundary crossing.
//
// Also: async logging (no I/O on present thread), phase-preserving catch-up by whole periods,
// shared per-device clock (phase-continuous handoffs), recency sticky primary election,
// background swapchain retirement, stop-responsive 16 ms-slice latch watcher + gentle PLL,
// black-path SUBOPTIMAL swallowed. Black = render-pass clear (COLOR_ATTACHMENT only) on a
// borrowed image of the same swapchain.
//
// SPDX-License-Identifier: MIT
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <stdarg.h>

#define VK_LAYER_EXPORT __attribute__((visibility("default")))

// ---------------- env / log ----------------
static bool env_flag(const char* n) {
    const char* e = getenv(n);
    return e && strcmp(e, "1") == 0;
}
static bool log_on()    { static bool v = env_flag("VK_BFI_LOG");       return v; }
static bool keep_mode() { static bool v = env_flag("VK_BFI_KEEP_MODE"); return v; }
static bool pll_on()    { const char* e = getenv("VK_BFI_PLL");     return !e || strcmp(e, "0") != 0; }
static bool primary_on(){ const char* e = getenv("VK_BFI_PRIMARY"); return !e || strcmp(e, "0") != 0; }
static double env_hz() {
    static double v = [] { const char* e = getenv("VK_BFI_REFRESH_HZ"); return e ? atof(e) : 0.0; }();
    return v;
}
static long env_spin_us() {
    static long v = [] {
        const char* e = getenv("VK_BFI_SPIN_US");
        long x = e ? atol(e) : 750;
        return std::max(0L, std::min(3000L, x));
    }();
    return v;
}

// Async logger: the present/render thread must NEVER block on stderr I/O.
struct LogState {
    std::mutex m;
    std::condition_variable cv;
    std::vector<std::string> q;
    bool started = false;
};
static LogState& log_state() { static LogState* s = new LogState(); return *s; }
static void log_thread() {
    LogState& s = log_state();
    for (;;) {
        std::vector<std::string> batch;
        {
            std::unique_lock<std::mutex> lk(s.m);
            s.cv.wait(lk, [&] { return !s.q.empty(); });
            batch.swap(s.q);
        }
        for (auto& l : batch) fputs(l.c_str(), stderr);
        fflush(stderr);
    }
}
static void blog(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void blog(const char* fmt, ...) {
    if (!log_on()) return;
    char buf[1024];
    va_list ap; va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    LogState& s = log_state();
    std::string line = std::string("[BFI] ") + buf + "\n";
    {
        std::lock_guard<std::mutex> lk(s.m);
        if (!s.started) { s.started = true; std::thread(log_thread).detach(); }
        if (s.q.size() < 4096) s.q.push_back(std::move(line));
    }
    s.cv.notify_one();
}

// ---------------- dispatch scaffolding ----------------
static inline void* dkey(const void* obj) { return *reinterpret_cast<void* const*>(obj); }

struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkEnumeratePhysicalDeviceGroups EnumeratePhysicalDeviceGroups = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR GetPhysicalDeviceSurfaceSupportKHR = nullptr;
};

struct DeviceData {
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    void* instanceKey = nullptr;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    bool presentWait = false;
    std::vector<VkQueueFamilyProperties> queueFamilies;

    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdBeginRenderPass CmdBeginRenderPass = nullptr;
    PFN_vkCmdEndRenderPass CmdEndRenderPass = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateRenderPass CreateRenderPass = nullptr;
    PFN_vkDestroyRenderPass DestroyRenderPass = nullptr;
    PFN_vkCreateFramebuffer CreateFramebuffer = nullptr;
    PFN_vkDestroyFramebuffer DestroyFramebuffer = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkWaitForPresentKHR WaitForPresentKHR = nullptr;
};

struct PdEntry { VkInstance instance; void* key; };

static std::mutex g_lock;
static std::unordered_map<void*, std::shared_ptr<InstanceData>> g_instances;
static std::unordered_map<void*, std::shared_ptr<DeviceData>>   g_devices;
static std::unordered_map<VkPhysicalDevice, PdEntry>            g_physical;
static std::unordered_map<VkQueue, uint32_t>                    g_queueFamily;

static std::shared_ptr<InstanceData> get_inst(const void* o) {
    std::lock_guard<std::mutex> g(g_lock);
    auto it = g_instances.find(dkey(o));
    return it == g_instances.end() ? nullptr : it->second;
}
static std::shared_ptr<InstanceData> get_inst_key(void* k) {
    std::lock_guard<std::mutex> g(g_lock);
    auto it = g_instances.find(k);
    return it == g_instances.end() ? nullptr : it->second;
}
static std::shared_ptr<DeviceData> get_dev(const void* o) {
    std::lock_guard<std::mutex> g(g_lock);
    auto it = g_devices.find(dkey(o));
    return it == g_devices.end() ? nullptr : it->second;
}

// ---------------- shared per-device BFI clock ----------------
using Clock = std::chrono::steady_clock;

struct BfiClock {
    double refreshMs = 16.667;
    Clock::time_point nextGameTime{};
    Clock::time_point gameTarget{};
    Clock::time_point gameCommit{};
    Clock::time_point prevGameCommit{};
    std::atomic<int64_t> latchNs{0};

    uint64_t gameCount = 0, blackCount = 0, acquireSkips = 0;
    uint64_t stalls = 0; double stallMax = 0.0;
    double intSum = 0.0, intSq = 0.0, intMax = 0.0; uint64_t intN = 0;
    uint64_t pllSteps = 0;
    Clock::time_point statsLast = Clock::now();

    std::mutex mtx;
};

struct BlackImg {
    VkImage         image = VK_NULL_HANDLE;
    VkImageView     view  = VK_NULL_HANDLE;
    VkFramebuffer   fbo   = VK_NULL_HANDLE;
    VkCommandBuffer cb    = VK_NULL_HANDLE;
    VkSemaphore     sem   = VK_NULL_HANDLE;
};

struct BfiSwapchain {
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    uint32_t imageCount = 0;
    BfiClock* clock = nullptr;

    bool enabled = true;
    bool havePW = false;

    bool     primary = false;
    bool     matchesExtent = false;
    uint64_t area = 0;
    uint64_t presentsTotal = 0;
    uint64_t seq = 0;
    Clock::time_point lastPresent{};

    uint32_t queueFamily = UINT32_MAX;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFence acqFence = VK_NULL_HANDLE;
    bool fencePending = false;
    std::vector<BlackImg> imgs;

    uint64_t presentId = 0;
    uint64_t gamePresentId = 0;
    uint64_t lastBlackId = 0;
    bool     appUsesIds = false;

    std::thread watcher;
    std::mutex wMtx;
    std::condition_variable wCv;
    uint64_t wReqId = 0;
    bool     wStop = false;

    std::mutex mtx;
};

static std::mutex g_scLock;
static std::unordered_map<VkSwapchainKHR, std::unique_ptr<BfiSwapchain>> g_swapchains;
static std::unordered_map<VkDevice, std::unique_ptr<BfiClock>> g_clocks;   // under g_scLock
static uint64_t g_seqCounter = 0;                                          // under g_scLock

static std::mutex g_rMtx;
static std::condition_variable g_rCv;
static std::unordered_map<VkDevice, int> g_rPending;                       // under g_rMtx

static BfiClock* get_clock_locked(VkDevice dev) {
    auto it = g_clocks.find(dev);
    if (it != g_clocks.end()) return it->second.get();
    auto c = std::make_unique<BfiClock>();
    c->refreshMs = env_hz() > 0 ? 1000.0 / env_hz() : 16.667;
    BfiClock* p = c.get();
    g_clocks[dev] = std::move(c);
    return p;
}

static Clock::duration ms_dur(double ms) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
}
static double ms_until(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(t - Clock::now()).count();
}
static void sleep_until(Clock::time_point t) {
    const long spin = env_spin_us();
    for (;;) {
        auto now = Clock::now();
        if (now >= t) return;
        auto rem = t - now;
        long remUs = std::chrono::duration_cast<std::chrono::microseconds>(rem).count();
        if (remUs > spin + 200) {
            std::this_thread::sleep_for(rem - std::chrono::microseconds(spin));
        } else {
            while (Clock::now() < t) { /* spin */ }
            return;
        }
    }
}

// ---------------- recency-based sticky election (g_scLock held) ----------------
static void elect_primary_locked(VkDevice device) {
    if (!primary_on()) return;
    BfiSwapchain* cur = nullptr;
    BfiSwapchain* best = nullptr;
    for (auto& kv : g_swapchains) {
        auto* s = kv.second.get();
        if (s->device != device || !s->enabled) continue;
        if (s->primary) cur = s;
        if (!s->lastPresent.time_since_epoch().count() || s->presentsTotal < 1) continue;
        if (!best) { best = s; continue; }
        if (s->lastPresent > best->lastPresent) best = s;
        else if (s->lastPresent == best->lastPresent &&
                 (s->area > best->area || (s->area == best->area && s->seq > best->seq))) best = s;
    }
    if (cur && best && cur != best && cur->lastPresent.time_since_epoch().count()) {
        double gap = std::chrono::duration<double, std::milli>(best->lastPresent - cur->lastPresent).count();
        if (gap < 20.0) best = cur;
    }
    for (auto& kv : g_swapchains) {
        auto* s = kv.second.get();
        if (s->device != device) continue;
        bool p = (s == best);
        if (p != s->primary)
            blog("swapchain %p: %s (extent=%ux%u presents=%llu seq=%llu)",
                 (void*)s->handle, p ? "PRIMARY (BFI on)" : "auxiliary (BFI off)",
                 s->extent.width, s->extent.height,
                 (unsigned long long)s->presentsTotal, (unsigned long long)s->seq);
        s->primary = p;
    }
}
static void note_present_locked(BfiSwapchain* s, Clock::time_point now) {
    s->lastPresent = now;
    s->presentsTotal++;
}

// ---------------- async latch watcher (stop-responsive, 16 ms slices) ----------------
static void watcher_loop(BfiSwapchain* s, DeviceData* d) {
    for (;;) {
        uint64_t id = 0;
        {
            std::unique_lock<std::mutex> lk(s->wMtx);
            s->wCv.wait(lk, [&] { return s->wStop || s->wReqId != 0; });
            if (s->wStop) return;
            id = s->wReqId; s->wReqId = 0;
        }
        if (!id || !d->WaitForPresentKHR) continue;
        auto deadline = Clock::now() + ms_dur(250.0);
        for (;;) {
            { std::lock_guard<std::mutex> lk(s->wMtx); if (s->wStop) return; }
            VkResult r = d->WaitForPresentKHR(s->device, s->handle, id, 16000000ull);
            if (r == VK_SUCCESS) {
                if (s->clock)
                    s->clock->latchNs.store(Clock::now().time_since_epoch().count(), std::memory_order_relaxed);
                break;
            }
            if (r != VK_TIMEOUT) break;
            if (Clock::now() >= deadline) break;
        }
    }
}
static void stop_watcher(BfiSwapchain& s) {
    { std::lock_guard<std::mutex> lk(s.wMtx); s.wStop = true; }
    s.wCv.notify_all();
    if (s.watcher.joinable()) s.watcher.join();
}

// ---------------- helpers ----------------
static VkResult acquire_black(BfiSwapchain& s, DeviceData& d, uint64_t timeoutNs, uint32_t& idx) {
    idx = UINT32_MAX;
    VkResult r = d.ResetFences(s.device, 1, &s.acqFence);
    if (r != VK_SUCCESS) return r;
    r = d.AcquireNextImageKHR(s.device, s.handle, timeoutNs, VK_NULL_HANDLE, s.acqFence, &idx);
    if (r == VK_TIMEOUT || r == VK_NOT_READY) { idx = UINT32_MAX; return r; }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) { idx = UINT32_MAX; return r; }
    VkResult w = d.WaitForFences(s.device, 1, &s.acqFence, VK_TRUE,
                                 timeoutNs == UINT64_MAX ? UINT64_MAX : 1000000000ull);
    if (w != VK_SUCCESS) blog("acq fence wait=%d after owning acquire of image %u (kept)", (int)w, idx);
    return r;
}
static bool queue_has_graphics(DeviceData& d, VkQueue q) {
    uint32_t fam = UINT32_MAX;
    { std::lock_guard<std::mutex> g(g_lock);
      auto it = g_queueFamily.find(q); if (it != g_queueFamily.end()) fam = it->second; }
    return fam < d.queueFamilies.size() &&
           (d.queueFamilies[fam].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
}
static const VkPresentIdKHR* find_present_id(const void* pNext) {
    for (auto* p = (const VkBaseInStructure*)pNext; p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR)
            return (const VkPresentIdKHR*)p;
    return nullptr;
}

// ---------------- black frame ----------------
static VkResult commit_black(BfiSwapchain& s, DeviceData& d, VkQueue appQueue, uint32_t idx) {
    if (s.fencePending) {
        VkResult w = d.WaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_MAX);
        if (w != VK_SUCCESS) { s.enabled = false; return w; }
        s.fencePending = false;
    }
    VkResult rr = d.ResetFences(s.device, 1, &s.fence);
    if (rr != VK_SUCCESS) { s.enabled = false; return rr; }

    VkQueue q = queue_has_graphics(d, appQueue) ? appQueue : s.queue;
    BlackImg& bi = s.imgs[idx];

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &bi.cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &bi.sem;
    VkResult r = d.QueueSubmit(q, 1, &si, s.fence);
    if (r != VK_SUCCESS) { s.enabled = false; return r; }
    s.fencePending = true;

    uint64_t id = 0;
    VkPresentIdKHR pid{};
    bool tag = s.havePW && !s.appUsesIds;
    if (tag) {
        id = ++s.presentId;
        pid.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
        pid.swapchainCount = 1;
        pid.pPresentIds = &id;
    }

    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.pNext = tag ? &pid : nullptr;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &bi.sem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &s.handle;
    pi.pImageIndices = &idx;

    r = d.QueuePresentKHR(q, &pi);
    if (r < 0) return r;
    if (tag) s.lastBlackId = id;
    s.clock->blackCount++;
    return r;
}

static VkResult do_black(BfiSwapchain& s, DeviceData& d, VkQueue appQueue) {
    BfiClock& c = *s.clock;
    const double r = c.refreshMs;
    Clock::time_point blackTarget = c.gameTarget + ms_dur(r);

    uint32_t idx = UINT32_MAX;
    double acqBudget = std::max(0.0, ms_until(blackTarget)) + r;
    VkResult ar = acquire_black(s, d, (uint64_t)(acqBudget * 1e6), idx);
    if (ar == VK_TIMEOUT || ar == VK_NOT_READY) {
        c.acquireSkips++;
        c.nextGameTime = c.gameTarget + ms_dur(2.0 * r);
        return VK_TIMEOUT;
    }
    if (ar < 0) {
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) { s.enabled = false; return ar; }
        blog("swapchain %p: BFI disabled by acquire error %d", (void*)s.handle, (int)ar);
        s.enabled = false;
        return ar;
    }

    sleep_until(blackTarget);

    VkResult cr = commit_black(s, d, appQueue, idx);
    if (cr == VK_ERROR_OUT_OF_DATE_KHR) { s.enabled = false; return cr; }
    if (cr < 0) return cr;
    auto blackCommit = Clock::now();

    Clock::time_point next = c.gameTarget + ms_dur(2.0 * r);
    if (pll_on() && s.havePW) {
        int64_t ns = c.latchNs.load(std::memory_order_relaxed);
        if (ns) {
            Clock::time_point tG{Clock::duration(ns)};
            double age = std::chrono::duration<double, std::milli>(Clock::now() - tG).count();
            if (age < 200.0) {
                double phase = std::fmod(std::chrono::duration<double, std::milli>(blackTarget - tG).count(), r);
                if (phase < 0) phase += r;
                double err = phase - 0.15 * r;
                if (err >  r / 2) err -= r;
                if (err < -r / 2) err += r;
                double step = std::max(-1.0, std::min(1.0, -0.15 * err));
                next += ms_dur(step);
                c.pllSteps++;
            }
        }
    }
    // Safety clamp ONLY for a genuinely late black (>0.3*refresh). Sub-ms submit/present
    // latency must NOT feed back into the clock every cycle: that caused a constant phase
    // drift -> periodic vblank-boundary crossing -> the ~3 s flicker. The PLL governs phase.
    if (blackCommit > blackTarget + ms_dur(0.3 * r)) {
        Clock::time_point afterBlack = blackCommit + ms_dur(r);
        if (afterBlack > next) next = afterBlack;
    }
    c.nextGameTime = next;

    if (c.prevGameCommit.time_since_epoch().count()) {
        double dms = std::chrono::duration<double, std::milli>(c.gameCommit - c.prevGameCommit).count();
        if (dms > 100.0) { c.stalls++; c.stallMax = std::max(c.stallMax, dms); }
        else { c.intSum += dms; c.intSq += dms * dms; c.intMax = std::max(c.intMax, dms); c.intN++; }
    }
    c.prevGameCommit = c.gameCommit;

    auto now = Clock::now();
    double ms = std::chrono::duration<double, std::milli>(now - c.statsLast).count();
    if (ms >= 4000.0) {
        double mean = c.intN ? c.intSum / c.intN : 0.0;
        double var  = c.intN ? std::max(0.0, c.intSq / c.intN - mean * mean) : 0.0;
        blog("device %p: game %.1f fps, black %.1f fps (ratio %.3f), interval mean %.2f stdev %.2f max %.2f ms, "
             "stalls=%llu(%.0fms) skips=%llu pll=%llu refresh %.2f ms",
             (void*)s.device,
             c.gameCount * 1000.0 / ms, c.blackCount * 1000.0 / ms,
             c.blackCount ? (double)c.gameCount / (double)c.blackCount : 0.0,
             mean, std::sqrt(var), c.intMax,
             (unsigned long long)c.stalls, c.stallMax, (unsigned long long)c.acquireSkips,
             (unsigned long long)c.pllSteps, c.refreshMs);
        c.gameCount = 0; c.blackCount = 0; c.acquireSkips = 0;
        c.stalls = 0; c.stallMax = 0.0;
        c.intSum = 0.0; c.intSq = 0.0; c.intMax = 0.0; c.intN = 0; c.pllSteps = 0;
        c.statsLast = now;
    }
    return VK_SUCCESS;   // black-path SUBOPTIMAL swallowed
}

// ---------------- resource teardown ----------------
static void destroy_resources(BfiSwapchain& s, DeviceData& d) {
    if (s.fencePending) d.WaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_MAX);
    for (auto& bi : s.imgs) {
        if (bi.fbo)  d.DestroyFramebuffer(s.device, bi.fbo, nullptr);
        if (bi.view) d.DestroyImageView(s.device, bi.view, nullptr);
        if (bi.sem)  d.DestroySemaphore(s.device, bi.sem, nullptr);
    }
    if (s.rp)       d.DestroyRenderPass(s.device, s.rp, nullptr);
    if (s.pool)     d.DestroyCommandPool(s.device, s.pool, nullptr);
    if (s.fence)    d.DestroyFence(s.device, s.fence, nullptr);
    if (s.acqFence) d.DestroyFence(s.device, s.acqFence, nullptr);
}
static void drain_present(BfiSwapchain& s, DeviceData& d) {
    if (s.lastBlackId && d.WaitForPresentKHR)
        d.WaitForPresentKHR(s.device, s.handle, s.lastBlackId, 200000000ull);
    else if (s.queue) {
        d.QueueWaitIdle(s.queue);
        double rms = s.clock ? s.clock->refreshMs : 16.667;
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(2.0 * rms));
    }
}
static void cleanup_swapchain(BfiSwapchain& s, DeviceData& d) {
    stop_watcher(s);
    drain_present(s, d);
    destroy_resources(s, d);
}
static void retire_swapchain(std::unique_ptr<BfiSwapchain> s, std::shared_ptr<DeviceData> d) {
    if (!s) return;
    VkDevice dev = s->device;
    { std::lock_guard<std::mutex> lk(g_rMtx); g_rPending[dev]++; }
    std::thread([s2 = std::move(s), d]() mutable {
        BfiSwapchain* s = s2.get();
        DeviceData* dp = d.get();
        stop_watcher(*s);
        drain_present(*s, *dp);
        destroy_resources(*s, *dp);
        { std::lock_guard<std::mutex> lk(g_rMtx);
          auto it = g_rPending.find(s->device);
          if (it != g_rPending.end() && --it->second <= 0) g_rPending.erase(it); }
        g_rCv.notify_all();
    }).detach();
}

// ---------------- swapchain init ----------------
static bool init_swapchain(BfiSwapchain& s, DeviceData& d, InstanceData& id,
                           VkPhysicalDevice pd, VkFormat fmt) {
    s.format = fmt;
    s.havePW = d.presentWait && d.WaitForPresentKHR;
    s.area = (uint64_t)s.extent.width * s.extent.height;

    uint32_t n = 0;
    d.GetSwapchainImagesKHR(s.device, s.handle, &n, nullptr);
    s.imageCount = n;
    if (n < 2) return false;

    for (uint32_t i = 0; i < (uint32_t)d.queueFamilies.size(); i++) {
        if (!(d.queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        VkBool32 sup = VK_FALSE;
        id.GetPhysicalDeviceSurfaceSupportKHR(pd, i, s.surface, &sup);
        if (sup) { s.queueFamily = i; break; }
    }
    if (s.queueFamily == UINT32_MAX) return false;
    d.GetDeviceQueue(s.device, s.queueFamily, 0, &s.queue);
    if (!s.queue) return false;
    { std::lock_guard<std::mutex> g(g_lock); g_queueFamily[s.queue] = s.queueFamily; }

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pci.queueFamilyIndex = s.queueFamily;
    if (d.CreateCommandPool(s.device, &pci, nullptr, &s.pool) != VK_SUCCESS) return false;

    VkAttachmentDescription att{};
    att.format = fmt;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference ref{};
    ref.attachment = 0;
    ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    if (d.CreateRenderPass(s.device, &rpci, nullptr, &s.rp) != VK_SUCCESS) return false;

    std::vector<VkImage> images(n);
    d.GetSwapchainImagesKHR(s.device, s.handle, &n, images.data());
    s.imgs.resize(n);

    VkFenceCreateInfo fci{}; fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (d.CreateFence(s.device, &fci, nullptr, &s.fence) != VK_SUCCESS) return false;
    if (d.CreateFence(s.device, &fci, nullptr, &s.acqFence) != VK_SUCCESS) return false;

    for (uint32_t i = 0; i < n; i++) {
        BlackImg& bi = s.imgs[i];
        bi.image = images[i];

        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = bi.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (d.CreateImageView(s.device, &vci, nullptr, &bi.view) != VK_SUCCESS) return false;

        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = s.rp;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &bi.view;
        fbi.width = s.extent.width;
        fbi.height = s.extent.height;
        fbi.layers = 1;
        if (d.CreateFramebuffer(s.device, &fbi, nullptr, &bi.fbo) != VK_SUCCESS) return false;

        VkSemaphoreCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (d.CreateSemaphore(s.device, &sci, nullptr, &bi.sem) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = s.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (d.AllocateCommandBuffers(s.device, &ai, &bi.cb) != VK_SUCCESS) return false;

        VkCommandBufferBeginInfo bi_begin{}; bi_begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        d.BeginCommandBuffer(bi.cb, &bi_begin);

        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b1.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b1.srcQueueFamilyIndex = b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b1.image = bi.image;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b1.srcAccessMask = 0;
        b1.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        d.CmdPipelineBarrier(bi.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b1);

        VkClearValue cv{}; cv.color.float32[0] = cv.color.float32[1] = cv.color.float32[2] = 0.0f;
        cv.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo rpbi{};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = s.rp;
        rpbi.framebuffer = bi.fbo;
        rpbi.renderArea.offset = {0, 0};
        rpbi.renderArea.extent = s.extent;
        rpbi.clearValueCount = 1;
        rpbi.pClearValues = &cv;
        d.CmdBeginRenderPass(bi.cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        d.CmdEndRenderPass(bi.cb);

        VkImageMemoryBarrier b2 = b1;
        b2.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b2.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b2.dstAccessMask = 0;
        d.CmdPipelineBarrier(bi.cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b2);

        d.EndCommandBuffer(bi.cb);
    }

    if (s.havePW && pll_on()) {
        auto dd = get_dev(s.device);
        if (dd) {
            BfiSwapchain* ps = &s;
            s.watcher = std::thread([ps, dd] { watcher_loop(ps, dd.get()); });
        }
    }
    return true;
}

// ---------------- chain-info helpers ----------------
static VkLayerInstanceCreateInfo* get_inst_chain(const VkInstanceCreateInfo* ci, VkLayerFunction f) {
    for (auto* p = (const VkBaseInStructure*)ci->pNext; p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO) {
            auto* l = (VkLayerInstanceCreateInfo*)p;
            if (l->function == f) return l;
        }
    return nullptr;
}
static VkLayerDeviceCreateInfo* get_dev_chain(const VkDeviceCreateInfo* ci, VkLayerFunction f) {
    for (auto* p = (const VkBaseInStructure*)ci->pNext; p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) {
            auto* l = (VkLayerDeviceCreateInfo*)p;
            if (l->function == f) return l;
        }
    return nullptr;
}

// ---------------- hooks: instance ----------------
static VkResult VKAPI_CALL BFI_CreateInstance(
        const VkInstanceCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkInstance* pInstance) {
    auto* chain = get_inst_chain(pCreateInfo, VK_LAYER_LINK_INFO);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr nextGIPA = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto nextCreate = (PFN_vkCreateInstance)nextGIPA(VK_NULL_HANDLE, "vkCreateInstance");
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    VkResult r = nextCreate(pCreateInfo, pAllocator, pInstance);
    if (r != VK_SUCCESS) return r;

    auto d = std::make_shared<InstanceData>();
    d->instance = *pInstance;
    d->gipa = nextGIPA;
#define LOAD_I(n) d->n = (PFN_vk##n)nextGIPA(*pInstance, "vk"#n)
    LOAD_I(DestroyInstance); LOAD_I(EnumeratePhysicalDevices); LOAD_I(EnumeratePhysicalDeviceGroups);
    LOAD_I(EnumerateDeviceExtensionProperties); LOAD_I(GetPhysicalDeviceFeatures2);
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties); LOAD_I(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    LOAD_I(GetPhysicalDeviceSurfaceSupportKHR);
#undef LOAD_I
    { std::lock_guard<std::mutex> g(g_lock); g_instances[dkey(*pInstance)] = d; }
    blog("layer active (VK_BFI=1)");
    return VK_SUCCESS;
}

static void VKAPI_CALL BFI_DestroyInstance(VkInstance instance, const VkAllocationCallbacks* a) {
    auto d = get_inst(instance);
    {
        std::lock_guard<std::mutex> g(g_lock);
        for (auto it = g_physical.begin(); it != g_physical.end();)
            it = (it->second.instance == instance) ? g_physical.erase(it) : std::next(it);
        g_instances.erase(dkey(instance));
    }
    if (d) d->DestroyInstance(instance, a);
}

static VkResult VKAPI_CALL BFI_EnumeratePhysicalDevices(
        VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevices) {
    auto d = get_inst(instance);
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = d->EnumeratePhysicalDevices(instance, pCount, pDevices);
    if (r == VK_SUCCESS && pDevices) {
        std::lock_guard<std::mutex> g(g_lock);
        for (uint32_t i = 0; i < *pCount; i++) g_physical[pDevices[i]] = {instance, dkey(instance)};
    }
    return r;
}

static VkResult VKAPI_CALL BFI_EnumeratePhysicalDeviceGroups(
        VkInstance instance, uint32_t* pCount, VkPhysicalDeviceGroupProperties* pGroups) {
    auto d = get_inst(instance);
    if (!d || !d->EnumeratePhysicalDeviceGroups) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = d->EnumeratePhysicalDeviceGroups(instance, pCount, pGroups);
    if (r == VK_SUCCESS && pGroups) {
        std::lock_guard<std::mutex> g(g_lock);
        for (uint32_t i = 0; i < *pCount; i++)
            for (uint32_t j = 0; j < pGroups[i].physicalDeviceCount; j++)
                g_physical[pGroups[i].physicalDevices[j]] = {instance, dkey(instance)};
    }
    return r;
}
static VkResult VKAPI_CALL BFI_EnumeratePhysicalDeviceGroupsKHR(
        VkInstance i, uint32_t* c, VkPhysicalDeviceGroupProperties* g) {
    return BFI_EnumeratePhysicalDeviceGroups(i, c, g);
}

// ---------------- hooks: device ----------------
static VkResult VKAPI_CALL BFI_CreateDevice(
        VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator, VkDevice* pDevice) {
    auto* chain = get_dev_chain(pCreateInfo, VK_LAYER_LINK_INFO);
    if (!chain || !chain->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr nextGIPA = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr   nextGDPA = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

    VkInstance inst = VK_NULL_HANDLE; void* ikey = nullptr;
    { std::lock_guard<std::mutex> g(g_lock);
      auto it = g_physical.find(physicalDevice);
      if (it != g_physical.end()) { inst = it->second.instance; ikey = it->second.key; } }
    auto id = ikey ? get_inst_key(ikey) : nullptr;
    auto nextCreate = (PFN_vkCreateDevice)nextGIPA(inst, "vkCreateDevice");

    std::vector<VkQueueFamilyProperties> qfp;
    std::vector<const char*> extNames;
    std::vector<VkDeviceQueueCreateInfo> qci;
    std::vector<float> prio;
    VkPhysicalDevicePresentIdFeaturesKHR   pidF{}; pidF.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR;
    VkPhysicalDevicePresentWaitFeaturesKHR pwF{};  pwF.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR;
    bool enablePW = false;
    VkDeviceCreateInfo mod = *pCreateInfo;

    if (id) {
        uint32_t nf = 0;
        id->GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &nf, nullptr);
        qfp.resize(nf);
        id->GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &nf, qfp.data());

        uint32_t ne = 0;
        id->EnumerateDeviceExtensionProperties(physicalDevice, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        id->EnumerateDeviceExtensionProperties(physicalDevice, nullptr, &ne, exts.data());
        bool hasPid = false, hasPw = false;
        for (auto& e : exts) {
            if (!strcmp(e.extensionName, VK_KHR_PRESENT_ID_EXTENSION_NAME))   hasPid = true;
            if (!strcmp(e.extensionName, VK_KHR_PRESENT_WAIT_EXTENSION_NAME)) hasPw  = true;
        }
        if (hasPid && hasPw && id->GetPhysicalDeviceFeatures2) {
            pidF.pNext = &pwF;
            VkPhysicalDeviceFeatures2 f2{}; f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; f2.pNext = &pidF;
            id->GetPhysicalDeviceFeatures2(physicalDevice, &f2);
            enablePW = pidF.presentId && pwF.presentWait;
        }

        if (mod.enabledExtensionCount && mod.ppEnabledExtensionNames)
            extNames.assign(mod.ppEnabledExtensionNames, mod.ppEnabledExtensionNames + mod.enabledExtensionCount);

        if (enablePW) {
            auto has = [&](const char* n) {
                return std::any_of(extNames.begin(), extNames.end(),
                                   [&](const char* s) { return !strcmp(s, n); });
            };
            if (!has(VK_KHR_PRESENT_ID_EXTENSION_NAME))   extNames.push_back(VK_KHR_PRESENT_ID_EXTENSION_NAME);
            if (!has(VK_KHR_PRESENT_WAIT_EXTENSION_NAME)) extNames.push_back(VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
            mod.enabledExtensionCount = (uint32_t)extNames.size();
            mod.ppEnabledExtensionNames = extNames.data();

            bool foundPid = false, foundPw = false;
            for (auto* p = (VkBaseInStructure*)mod.pNext; p; p = (VkBaseInStructure*)p->pNext) {
                if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR) {
                    ((VkPhysicalDevicePresentIdFeaturesKHR*)p)->presentId = VK_TRUE; foundPid = true;
                }
                if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR) {
                    ((VkPhysicalDevicePresentWaitFeaturesKHR*)p)->presentWait = VK_TRUE; foundPw = true;
                }
            }
            pidF.pNext = nullptr; pwF.pNext = nullptr;
            const void* head = mod.pNext;
            if (!foundPw)  { pwF.pNext  = (void*)head; head = &pwF;  }
            if (!foundPid) { pidF.pNext = (void*)head; head = &pidF; }
            mod.pNext = head;
        }

        if (mod.queueCreateInfoCount && mod.pQueueCreateInfos)
            qci.assign(mod.pQueueCreateInfos, mod.pQueueCreateInfos + mod.queueCreateInfoCount);
        prio.reserve(nf);
        std::vector<bool> covered(nf, false);
        for (auto& q : qci) covered[q.queueFamilyIndex] = true;
        for (uint32_t i = 0; i < nf; i++) {
            if ((qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && !covered[i]) {
                prio.push_back(0.5f);
                VkDeviceQueueCreateInfo q{};
                q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
                q.queueFamilyIndex = i; q.queueCount = 1; q.pQueuePriorities = &prio.back();
                qci.push_back(q);
            }
        }
        mod.queueCreateInfoCount = (uint32_t)qci.size();
        mod.pQueueCreateInfos = qci.data();
    }

    VkResult r = nextCreate(physicalDevice, id ? &mod : pCreateInfo, pAllocator, pDevice);
    if (r != VK_SUCCESS) return r;

    auto dd = std::make_shared<DeviceData>();
    dd->gdpa = nextGDPA; dd->instance = inst; dd->instanceKey = ikey;
    dd->physical = physicalDevice; dd->presentWait = enablePW; dd->queueFamilies = qfp;
#define LOAD_D(n) dd->n = (PFN_vk##n)nextGDPA(*pDevice, "vk"#n)
    LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(GetDeviceQueue2);
    LOAD_D(CreateSwapchainKHR); LOAD_D(DestroySwapchainKHR); LOAD_D(GetSwapchainImagesKHR);
    LOAD_D(AcquireNextImageKHR); LOAD_D(QueuePresentKHR);
    LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(AllocateCommandBuffers);
    LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer); LOAD_D(CmdPipelineBarrier);
    LOAD_D(CmdBeginRenderPass); LOAD_D(CmdEndRenderPass);
    LOAD_D(CreateImageView); LOAD_D(DestroyImageView);
    LOAD_D(CreateRenderPass); LOAD_D(DestroyRenderPass);
    LOAD_D(CreateFramebuffer); LOAD_D(DestroyFramebuffer);
    LOAD_D(CreateSemaphore); LOAD_D(DestroySemaphore);
    LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(WaitForFences); LOAD_D(ResetFences);
    LOAD_D(QueueSubmit); LOAD_D(QueueWaitIdle);
#undef LOAD_D
    if (enablePW) dd->WaitForPresentKHR = (PFN_vkWaitForPresentKHR)nextGDPA(*pDevice, "vkWaitForPresentKHR");
    { std::lock_guard<std::mutex> g(g_lock); g_devices[dkey(*pDevice)] = dd; }
    blog("device created: present_id/present_wait=%d (drift-free PLL, shared clock)", (int)enablePW);
    return VK_SUCCESS;
}

static void VKAPI_CALL BFI_DestroyDevice(VkDevice device, const VkAllocationCallbacks* a) {
    auto d = get_dev(device);
    if (d) {
        std::lock_guard<std::mutex> g(g_scLock);
        for (auto it = g_swapchains.begin(); it != g_swapchains.end();) {
            if (it->second->device == device) {
                cleanup_swapchain(*it->second, *d);
                it = g_swapchains.erase(it);
            } else ++it;
        }
        g_clocks.erase(device);
    }
    {
        std::unique_lock<std::mutex> lk(g_rMtx);
        g_rCv.wait(lk, [&] {
            auto it = g_rPending.find(device);
            return it == g_rPending.end() || it->second <= 0;
        });
    }
    { std::lock_guard<std::mutex> g(g_lock); g_devices.erase(dkey(device)); }
    if (d) d->DestroyDevice(device, a);
}

static void VKAPI_CALL BFI_GetDeviceQueue(VkDevice device, uint32_t fam, uint32_t idx, VkQueue* q) {
    auto d = get_dev(device);
    if (!d) return;
    d->GetDeviceQueue(device, fam, idx, q);
    if (q && *q) { std::lock_guard<std::mutex> g(g_lock); g_queueFamily[*q] = fam; }
}
static void VKAPI_CALL BFI_GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* q) {
    auto d = get_dev(device);
    if (!d) return;
    d->GetDeviceQueue2(device, info, q);
    if (q && *q) { std::lock_guard<std::mutex> g(g_lock); g_queueFamily[*q] = info->queueFamilyIndex; }
}

// ---------------- hooks: swapchain ----------------
static VkResult VKAPI_CALL BFI_CreateSwapchainKHR(
        VkDevice device, const VkSwapchainCreateInfoKHR* pInfo,
        const VkAllocationCallbacks* a, VkSwapchainKHR* pSwapchain) {
    auto d = get_dev(device);
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    auto id = get_inst_key(d->instanceKey);

    VkSurfaceCapabilitiesKHR caps{};
    bool haveCaps = id && id->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physical, pInfo->surface, &caps) == VK_SUCCESS;

    VkSwapchainCreateInfoKHR mod = *pInfo;
    if (id) {
        if (haveCaps) {
            uint32_t base = std::max(pInfo->minImageCount, caps.minImageCount);
            uint32_t want = base + 1;
            if (caps.maxImageCount > 0) want = std::min(want, caps.maxImageCount);
            mod.minImageCount = want;
        }
        if (!keep_mode()) mod.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        mod.imageUsage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }

    VkResult r = d->CreateSwapchainKHR(device, &mod, a, pSwapchain);
    if (r != VK_SUCCESS && id) {
        blog("swapchain create with BFI mods failed (%d) - retrying original", (int)r);
        r = d->CreateSwapchainKHR(device, pInfo, a, pSwapchain);
    }
    if (r != VK_SUCCESS) return r;

    if (id) {
        auto s = std::make_unique<BfiSwapchain>();
        s->device = device; s->handle = *pSwapchain; s->surface = pInfo->surface;
        s->extent = pInfo->imageExtent;
        { std::lock_guard<std::mutex> g(g_scLock); s->clock = get_clock_locked(device); }
        if (haveCaps && caps.currentExtent.width != 0xFFFFFFFFu)
            s->matchesExtent = (pInfo->imageExtent.width == caps.currentExtent.width &&
                                pInfo->imageExtent.height == caps.currentExtent.height);
        if (init_swapchain(*s, *d, *id, d->physical, pInfo->imageFormat)) {
            std::lock_guard<std::mutex> g(g_scLock);
            s->seq = ++g_seqCounter;
            blog("swapchain %p: %ux%u images=%u FIFO=%d pw=%d refresh=%.2f ms (created)",
                 (void*)*pSwapchain, s->extent.width, s->extent.height, s->imageCount,
                 (int)(mod.presentMode == VK_PRESENT_MODE_FIFO_KHR), (int)s->havePW, s->clock->refreshMs);
            g_swapchains[*pSwapchain] = std::move(s);
            elect_primary_locked(device);
        } else {
            blog("swapchain %p: BFI init failed, passthrough", (void*)*pSwapchain);
            cleanup_swapchain(*s, *d);
        }
    }

    if (pInfo->oldSwapchain) {
        std::unique_ptr<BfiSwapchain> old;
        {
            std::lock_guard<std::mutex> g(g_scLock);
            auto it = g_swapchains.find(pInfo->oldSwapchain);
            if (it != g_swapchains.end()) {
                old = std::move(it->second);
                g_swapchains.erase(it);
                elect_primary_locked(device);
            }
        }
        if (old) retire_swapchain(std::move(old), d);
    }
    return r;
}

static void VKAPI_CALL BFI_DestroySwapchainKHR(
        VkDevice device, VkSwapchainKHR sc, const VkAllocationCallbacks* a) {
    auto d = get_dev(device);
    if (!d) { return; }
    std::unique_ptr<BfiSwapchain> old;
    {
        std::lock_guard<std::mutex> g(g_scLock);
        auto it = g_swapchains.find(sc);
        if (it != g_swapchains.end()) {
            old = std::move(it->second);
            g_swapchains.erase(it);
            elect_primary_locked(device);
        }
    }
    if (old) stop_watcher(*old);
    d->DestroySwapchainKHR(device, sc, a);
    if (old) destroy_resources(*old, *d);
}

static VkResult VKAPI_CALL BFI_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pInfo) {
    auto d = get_dev(queue);
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;

    std::vector<BfiSwapchain*> targets;
    VkDevice dev = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> g(g_scLock);
        auto now = Clock::now();
        for (uint32_t i = 0; i < pInfo->swapchainCount; i++) {
            auto it = g_swapchains.find(pInfo->pSwapchains[i]);
            if (it == g_swapchains.end()) continue;
            note_present_locked(it->second.get(), now);
            dev = it->second->device;
        }
        if (dev) elect_primary_locked(dev);
        for (uint32_t i = 0; i < pInfo->swapchainCount; i++) {
            auto it = g_swapchains.find(pInfo->pSwapchains[i]);
            if (it != g_swapchains.end() && it->second->enabled && it->second->primary)
                targets.push_back(it->second.get());
        }
    }
    if (targets.empty()) return d->QueuePresentKHR(queue, pInfo);

    std::sort(targets.begin(), targets.end(),
              [](BfiSwapchain* a, BfiSwapchain* b) { return a->handle < b->handle; });
    BfiClock* c = targets[0]->clock;
    std::unique_lock<std::mutex> clockLock(c->mtx);

    auto find_target = [&](VkSwapchainKHR h) -> BfiSwapchain* {
        for (auto* t : targets) if (t->handle == h) return t;
        return nullptr;
    };

    const VkPresentIdKHR* appPid = find_present_id(pInfo->pNext);
    std::vector<uint64_t> ids;
    VkPresentIdKHR inj{};
    VkPresentInfoKHR mod = *pInfo;
    if (appPid) {
        for (uint32_t i = 0; i < pInfo->swapchainCount && appPid->pPresentIds &&
                            i < appPid->swapchainCount; i++) {
            BfiSwapchain* s = find_target(pInfo->pSwapchains[i]);
            if (!s) continue;
            s->appUsesIds = true;
            uint64_t aid = appPid->pPresentIds[i];
            s->gamePresentId = aid;
            s->presentId = std::max(s->presentId, aid);
        }
    } else if (d->presentWait && targets.size() == pInfo->swapchainCount &&
               !std::any_of(targets.begin(), targets.end(),
                            [](BfiSwapchain* t) { return t->appUsesIds; })) {
        ids.resize(pInfo->swapchainCount, 0);
        for (uint32_t i = 0; i < pInfo->swapchainCount; i++) {
            BfiSwapchain* s = find_target(pInfo->pSwapchains[i]);
            if (!s) continue;
            ids[i] = ++s->presentId;
            s->gamePresentId = ids[i];
        }
        inj.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
        inj.pNext = mod.pNext;
        inj.swapchainCount = pInfo->swapchainCount;
        inj.pPresentIds = ids.data();
        mod.pNext = &inj;
    }

    // Phase-preserving throttle: catch up by WHOLE 2*refresh periods, never snap to "now".
    {
        auto now = Clock::now();
        double period = 2.0 * c->refreshMs;
        if (!c->nextGameTime.time_since_epoch().count()) {
            c->nextGameTime = now;
        } else if (now > c->nextGameTime) {
            double miss = std::chrono::duration<double, std::milli>(now - c->nextGameTime).count();
            double steps = std::ceil(miss / period);
            c->nextGameTime += ms_dur(steps * period);
        }
        sleep_until(c->nextGameTime);
        c->gameTarget = c->nextGameTime;
        c->gameCommit = Clock::now();
    }

    VkResult appR = d->QueuePresentKHR(queue, appPid ? pInfo : &mod);
    if (appR < 0) return appR;

    for (auto* s : targets) {
        if (s->havePW && pll_on() && s->gamePresentId) {
            { std::lock_guard<std::mutex> lk(s->wMtx); s->wReqId = s->gamePresentId; }
            s->wCv.notify_one();
        }
    }

    VkResult combined = appR;
    for (uint32_t i = 0; i < pInfo->swapchainCount; i++) {
        BfiSwapchain* s = find_target(pInfo->pSwapchains[i]);
        if (!s) continue;
        VkResult ri = pInfo->pResults ? pInfo->pResults[i] : appR;
        if (ri < 0) { if (ri == VK_ERROR_OUT_OF_DATE_KHR) combined = ri; continue; }
        c->gameCount++;
        VkResult br = do_black(*s, *d, queue);
        if (br == VK_ERROR_OUT_OF_DATE_KHR) combined = VK_ERROR_OUT_OF_DATE_KHR;
        else if (br < 0) combined = br;
    }
    return combined;
}

// ---------------- exports / negotiation ----------------
static PFN_vkVoidFunction device_hook(const char* n) {
    if (!strcmp(n, "vkQueuePresentKHR"))        return (PFN_vkVoidFunction)BFI_QueuePresentKHR;
    if (!strcmp(n, "vkCreateSwapchainKHR"))     return (PFN_vkVoidFunction)BFI_CreateSwapchainKHR;
    if (!strcmp(n, "vkDestroySwapchainKHR"))    return (PFN_vkVoidFunction)BFI_DestroySwapchainKHR;
    if (!strcmp(n, "vkDestroyDevice"))          return (PFN_vkVoidFunction)BFI_DestroyDevice;
    if (!strcmp(n, "vkGetDeviceQueue"))         return (PFN_vkVoidFunction)BFI_GetDeviceQueue;
    if (!strcmp(n, "vkGetDeviceQueue2"))        return (PFN_vkVoidFunction)BFI_GetDeviceQueue2;
    return nullptr;
}

extern "C" {

VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!strcmp(pName, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
    if (!strcmp(pName, "vkCreateInstance"))      return (PFN_vkVoidFunction)BFI_CreateInstance;
    if (!strcmp(pName, "vkDestroyInstance"))     return (PFN_vkVoidFunction)BFI_DestroyInstance;
    if (!strcmp(pName, "vkEnumeratePhysicalDevices"))        return (PFN_vkVoidFunction)BFI_EnumeratePhysicalDevices;
    if (!strcmp(pName, "vkEnumeratePhysicalDeviceGroups"))   return (PFN_vkVoidFunction)BFI_EnumeratePhysicalDeviceGroups;
    if (!strcmp(pName, "vkEnumeratePhysicalDeviceGroupsKHR"))return (PFN_vkVoidFunction)BFI_EnumeratePhysicalDeviceGroupsKHR;
    if (!strcmp(pName, "vkCreateDevice"))        return (PFN_vkVoidFunction)BFI_CreateDevice;
    if (!strcmp(pName, "vkGetDeviceProcAddr"))   return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    if (auto h = device_hook(pName)) return h;
    if (instance) { auto d = get_inst(instance); if (d) return d->gipa(instance, pName); }
    return nullptr;
}

VK_LAYER_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    auto d = get_dev(device);
    if (d) { if (auto h = device_hook(pName)) return h; return d->gdpa(device, pName); }
    return nullptr;
}

VK_LAYER_EXPORT VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
        pVersionStruct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
        pVersionStruct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
        pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

} // extern "C"