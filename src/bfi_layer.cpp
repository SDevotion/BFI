// BFI Vulkan implicit layer: Game -> Black -> Game -> Black
//
// Ordering/pacing is CLOSED LOOP: the black commit is gated on vkWaitForPresentKHR()
// of the *game* frame's own present id (injected by the layer into the forwarded
// app present), and the app is released only after the black frame's present id is
// reported. Both transitions are verified by the presentation engine.
//
// The black image is kept as a *reserved* image, but its availability is used for
// OWNERSHIP ONLY, never as a pacing signal: wl_buffer.release is not a presentation
// event (the compositor releases a buffer as soon as it is superseded, including a
// commit it merged away and never scanned out), so an availability-based gate can
// silently disarm itself and the alternation never recovers.
// SPDX-License-Identifier: MIT
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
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
// A/B switches for the ordering gate (diagnostics): VK_BFI_GATE=0 restores the old
// availability-based pacing, VK_BFI_RESYNC=0 disables the compensating black.
static bool gate_on()   { const char* e = getenv("VK_BFI_GATE");  return !e || strcmp(e, "0") != 0; }
static bool resync_on() { const char* e = getenv("VK_BFI_RESYNC"); return !e || strcmp(e, "0") != 0; }
static double env_hz() {
    static double v = [] { const char* e = getenv("VK_BFI_REFRESH_HZ"); return e ? atof(e) : 0.0; }();
    return v;
}
static void blog(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void blog(const char* fmt, ...) {
    if (!log_on()) return;
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "[BFI] "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap);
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
    PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdClearColorImage CmdClearColorImage = nullptr;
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

// ---------------- per-swapchain state ----------------
using Clock = std::chrono::steady_clock;

struct BfiSwapchain {
    VkDevice device = VK_NULL_HANDLE;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkExtent2D extent{};
    uint32_t imageCount = 0;

    uint32_t blackIndex = UINT32_MAX;
    bool     blackHeld = false;   // OWNERSHIP only: "we hold the black image". Never pacing.

    bool enabled = true;
    bool havePW = false;

    uint32_t queueFamily = UINT32_MAX;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkSemaphore sem = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFence acqFence = VK_NULL_HANDLE;
    bool fencePending = false;

    std::vector<uint32_t> appPool;
    uint64_t presentId = 0;      // layer-owned monotonic present-id counter for this swapchain
    uint64_t gamePresentId = 0;  // id carried by the app's last (game) present, 0 = unknown
    uint64_t lastBlackId = 0;
    bool     appUsesIds = false; // app carries VkPresentIdKHR itself -> injection is illegal
    bool     resyncBlack = false;// PE swallowed our last black -> insert a compensating black
    bool     suboptimalSeen = false;
    uint64_t gameCount = 0;
    uint64_t blackCount = 0;
    uint64_t blackLatchTimeouts = 0;
    uint64_t gameGateTimeouts = 0;
    uint64_t blackRetryOk = 0;    // blacks recovered by the inline retry
    uint64_t acquireSkips = 0;
    uint64_t poolWarned = 0;

    double refreshMs = 16.667;      // only used for wait budgets; re-estimated from latches
    Clock::time_point lastCycleEnd{};
    Clock::time_point statsLast = Clock::now();

    Clock::time_point lastGameLatch{};
    Clock::time_point lastBlackLatch{};
    double intSum = 0.0, intMax = 0.0;
    uint64_t intN = 0;

    std::mutex mtx;
};

static std::mutex g_scLock;
static std::unordered_map<VkSwapchainKHR, std::unique_ptr<BfiSwapchain>> g_swapchains;

// Acquire one image. Contract: VK_SUCCESS / VK_SUBOPTIMAL_KHR => *idx holds an image the
// caller now OWNS and must park or present; any other result => *idx == UINT32_MAX and
// nothing was taken. (The old code dropped the index when the fence wait timed out, which
// leaked a swapchain buffer on every such event: the app permanently lost one image, the
// FIFO depth silently changed and the black/image rotation stopped matching the PE.)
static VkResult acquire_internal(DeviceData& d, BfiSwapchain& s, uint64_t timeoutNs, uint32_t& idx) {
    idx = UINT32_MAX;
    VkResult r = d.ResetFences(s.device, 1, &s.acqFence);
    if (r != VK_SUCCESS) return r;
    r = d.AcquireNextImageKHR(s.device, s.handle, timeoutNs, VK_NULL_HANDLE, s.acqFence, &idx);
    if (r == VK_TIMEOUT || r == VK_NOT_READY) { idx = UINT32_MAX; return r; }  // nothing acquired
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) { idx = UINT32_MAX; return r; }
    // The acquire succeeded, so the image is ours; the fence wait must not change that.
    VkResult w = d.WaitForFences(s.device, 1, &s.acqFence, VK_TRUE,
                                 timeoutNs == UINT64_MAX ? UINT64_MAX : 1000000000ull);
    if (w != VK_SUCCESS) blog("acq fence wait=%d after owning acquire of image %u (kept)", (int)w, idx);
    return r;
}

// One bounded wait on the presentation engine. vkWaitForPresentKHR completes when the
// swapchain's presented-id counter reaches `id`, i.e. when that image (or a later one)
// actually reached the screen. Returns true only on a reported presentation.
static bool wait_latch(DeviceData& d, BfiSwapchain& s, uint64_t id, double budgetMs, double* waitedMs) {
    if (!s.havePW || !id) return false;
    auto t0 = Clock::now();
    VkResult r = d.WaitForPresentKHR(s.device, s.handle, id, (uint64_t)(budgetMs * 1e6));
    if (waitedMs) *waitedMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (r != VK_SUCCESS && r != VK_TIMEOUT) blog("wait_latch id=%llu -> %d", (unsigned long long)id, (int)r);
    return r == VK_SUCCESS;
}

static void signal_app_sync(DeviceData& d, BfiSwapchain& s, VkSemaphore sem, VkFence fence) {
    if (!sem && !fence) return;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.signalSemaphoreCount = sem ? 1u : 0u;
    si.pSignalSemaphores = sem ? &sem : nullptr;
    d.QueueSubmit(s.queue, 1, &si, fence);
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
//
// Why the old gate was wrong
// -------------------------
// The old code treated "the reserved black image became acquirable again" as proof that
// the game frame of this cycle had been latched by the compositor. On Wayland that signal
// is wl_buffer.release, which is NOT a presentation event:
//   * a commit that the compositor merges away (latest-commit-wins) is released without
//     ever being scanned out;
//   * when the surface is not on a KMS overlay plane (windowed, animating, OSD/"inactive
//     overlay", VRR fallback, texture-copy compositing) the buffer is released right after
//     upload, one or more refreshes before it is on screen.
// Either way the black commit is then emitted back-to-back with the game commit inside the
// same compositor frame -> the PE keeps only one of them -> a game is displayed for two
// refreshes. Worse, from that moment on the release we rely on no longer corresponds to any
// latch, so every following cycle is un-gated: the sequence degrades and never self-heals.
// The black image is therefore used for OWNERSHIP only here; pacing uses present ids.
//
// Additionally `blackHeld` could be set by three paths that then let do_black() commit
// black with zero waiting: (1) init_swapchain reserves the image, so the *first* black is
// never gated at all; (2) BFI_AcquireNextImageKHR stealing the black index during the app's
// acquire; (3) a failed black present. All three are plain merge-bait.

// Take ownership of the reserved black image. Bounded: a lost/never-released image must not
// hang the app forever, it must be reported and counted instead.
static VkResult hold_black(BfiSwapchain& s, DeviceData& d, double budgetMs) {
    if (s.blackHeld) return VK_SUCCESS;
    auto deadline = Clock::now() + std::chrono::duration<double, std::milli>(budgetMs);
    for (;;) {
        auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - Clock::now()).count();
        uint64_t t = left > 0 ? (uint64_t)left : 1000000ull;
        uint32_t idx = UINT32_MAX;
        VkResult r = acquire_internal(d, s, t, idx);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            if (idx == s.blackIndex) { s.blackHeld = true; return VK_SUCCESS; }
            if (idx != UINT32_MAX) {
                s.appPool.push_back(idx);
                if (s.appPool.size() > 1 && s.poolWarned < 3) {
                    s.poolWarned++;
                    blog("swapchain %p: PE released %zu game buffers while black was pending - "
                         "app is %zu frames ahead of the BFI cadence",
                         (void*)s.handle, s.appPool.size(), s.appPool.size());
                }
            }
            if (Clock::now() >= deadline) return VK_TIMEOUT;
            continue;
        }
        if (r == VK_TIMEOUT) {
            if (Clock::now() >= deadline) return VK_TIMEOUT;
            continue;
        }
        return r;
    }
}

// Clear the reserved image and commit it. Does NOT wait for anything that would order it
// against the game frame - the caller must have gated already.
static VkResult commit_black(BfiSwapchain& s, DeviceData& d, VkQueue appQueue) {
    if (s.fencePending) {
        VkResult w = d.WaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_MAX);
        if (w != VK_SUCCESS) { s.enabled = false; return w; }
        s.fencePending = false;
    }
    VkResult rr = d.ResetFences(s.device, 1, &s.fence);
    if (rr != VK_SUCCESS) { s.enabled = false; return rr; }

    VkQueue q = queue_has_graphics(d, appQueue) ? appQueue : s.queue;

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &s.cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &s.sem;
    VkResult r = d.QueueSubmit(q, 1, &si, s.fence);
    if (r != VK_SUCCESS) { s.enabled = false; return r; }
    s.fencePending = true;

    uint64_t id = ++s.presentId;
    VkPresentIdKHR pid{};
    pid.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
    pid.swapchainCount = 1;
    pid.pPresentIds = &id;

    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.pNext = s.havePW ? &pid : nullptr;   // ids must stay monotonic: they are (single counter)
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &s.sem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &s.handle;
    pi.pImageIndices = &s.blackIndex;

    r = d.QueuePresentKHR(q, &pi);
    if (r < 0) { s.blackHeld = true; return r; }   // still ours, retried next cycle
    s.blackHeld = false;
    s.lastBlackId = id;
    s.blackCount++;
    return r;
}

static VkResult do_black(BfiSwapchain& s, DeviceData& d, VkQueue appQueue) {
    // ---- 1. GATE: the game frame must be *reported presented* before the black commit.
    bool gated = false;
    if (gate_on() && s.havePW && s.gamePresentId) {
        double waited = 0.0;
        gated = wait_latch(d, s, s.gamePresentId, s.refreshMs * 2.0 + 6.0, &waited);
        if (gated) {
            auto now = Clock::now();
            s.lastGameLatch = now;
            // one latch ~ one refresh: use it to calibrate the wait budgets
            if (waited > 0.5 && waited < 4.0 * s.refreshMs)
                s.refreshMs = 0.85 * s.refreshMs + 0.15 * waited;
        } else {
            s.gameGateTimeouts++;
        }
    }
    if (!gated) {
        // No verifiable latch for this frame (present ids unavailable/disabled, or the PE
        // never reported it): open-loop minimum separation. Keeps the black out of the same
        // compositor frame as the game, but it is a degraded mode - it is logged and counted.
        auto since = s.lastCycleEnd.time_since_epoch().count()
                       ? std::chrono::duration<double, std::milli>(Clock::now() - s.lastCycleEnd).count() : 1e9;
        if (since < s.refreshMs)
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(s.refreshMs - since));
        if (s.gameGateTimeouts && !(s.gameGateTimeouts % 60))
            blog("swapchain %p: game latch unverifiable x%llu (present_wait=%d) - BFI pacing is degraded",
                 (void*)s.handle, (unsigned long long)s.gameGateTimeouts, (int)s.havePW);
    }

    // ---- 2. ownership of the black image (bookkeeping, never a pacing signal) ----
    VkResult hr = hold_black(s, d, s.refreshMs * 8.0 + 200.0);
    if (hr == VK_TIMEOUT) {
        blog("swapchain %p: black image never released by the PE - skipping this black, "
             "compensating next cycle", (void*)s.handle);
        s.resyncBlack = true;
        s.lastCycleEnd = Clock::now();
        return VK_TIMEOUT;
    }
    if (hr < 0) {
        blog("swapchain %p: BFI disabled by acquire error %d (black image)", (void*)s.handle, (int)hr);
        s.enabled = false;
        s.lastCycleEnd = Clock::now();
        return hr;
    }

    // ---- 3. commit ----
    VkResult r = commit_black(s, d, appQueue);
    if (r < 0) return r;

    // ---- 4. VERIFY the black reached the screen, then release the app ----
    if (s.havePW) {
        if (!wait_latch(d, s, s.lastBlackId, s.refreshMs * 2.0 + 6.0, nullptr)) {
            // The PE merged/swallowed our black commit -> this cycle would show game twice.
            // Re-take the image and commit it again, once, right here: because the game
            // latch is already verified, the retry cannot be coalesced with the game commit.
            s.blackLatchTimeouts++;
            if (resync_on() && hold_black(s, d, s.refreshMs * 4.0 + 100.0) >= 0 &&
                commit_black(s, d, appQueue) >= 0 &&
                wait_latch(d, s, s.lastBlackId, s.refreshMs * 2.0 + 6.0, nullptr)) {
                s.blackRetryOk++;
            } else {
                // still lost: insert the black before the app's NEXT game commit instead
                s.resyncBlack = true;
            }
        }
    } else {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(s.refreshMs));
    }

    auto now = Clock::now();
    if (s.lastBlackLatch.time_since_epoch().count() != 0) {
        double dms = std::chrono::duration<double, std::milli>(now - s.lastBlackLatch).count();
        s.intSum += dms; s.intMax = std::max(s.intMax, dms); s.intN++;
    }
    s.lastBlackLatch = now;
    s.lastCycleEnd = now;

    double ms = std::chrono::duration<double, std::milli>(now - s.statsLast).count();
    if (ms >= 4000.0) {
        blog("swapchain %p: game %.1f fps, black %.1f fps (ratio %.3f), interval mean %.2f max %.2f ms, "
             "pw=%d gate_to=%llu black_lost=%llu black_recovered=%llu resync=%d pool=%zu refresh~%.2f ms",
             (void*)s.handle,
             s.gameCount * 1000.0 / ms, s.blackCount * 1000.0 / ms,
             s.blackCount ? (double)s.gameCount / (double)s.blackCount : 0.0,
             s.intN ? s.intSum / s.intN : 0.0, s.intMax,
             (int)s.havePW, (unsigned long long)s.gameGateTimeouts,
             (unsigned long long)s.blackLatchTimeouts, (unsigned long long)s.blackRetryOk,
             (int)s.resyncBlack,
             s.appPool.size(), s.refreshMs);
        s.gameCount = 0; s.blackCount = 0;
        s.intSum = 0.0; s.intMax = 0.0; s.intN = 0;
        s.statsLast = now;
    }
    return r;
}

// ---------------- swapchain init / cleanup ----------------
static void cleanup_swapchain(BfiSwapchain& s, DeviceData& d) {
    if (s.fencePending) d.WaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_MAX);
    if (!s.blackHeld && s.lastBlackId) {
        if (d.WaitForPresentKHR)
            d.WaitForPresentKHR(s.device, s.handle, s.lastBlackId, 200000000ull);
        else {
            d.QueueWaitIdle(s.queue);
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(2.0 * s.refreshMs));
        }
    }
    if (s.pool)     d.DestroyCommandPool(s.device, s.pool, nullptr);
    if (s.sem)      d.DestroySemaphore(s.device, s.sem, nullptr);
    if (s.fence)    d.DestroyFence(s.device, s.fence, nullptr);
    if (s.acqFence) d.DestroyFence(s.device, s.acqFence, nullptr);
}

static bool init_swapchain(BfiSwapchain& s, DeviceData& d, InstanceData& id,
                           VkPhysicalDevice pd, VkFormat fmt) {
    (void)fmt;
    s.havePW = d.presentWait && d.WaitForPresentKHR;
    if (env_hz() > 0) s.refreshMs = 1000.0 / env_hz();

    uint32_t n = 0;
    d.GetSwapchainImagesKHR(s.device, s.handle, &n, nullptr);
    s.imageCount = n;
    if (n < 2) return false;
    if (n < 3)
        blog("swapchain %p: only %u images total -> the app gets %u after the black reservation:"
             " no render/present overlap, BFI will stutter", (void*)s.handle, n, n - 1);
    if (!s.havePW)
        blog("WARNING: present_id/present_wait not usable on this device/surface -> BFI pacing is"
             " OPEN LOOP (timer only). Wayland commit merging cannot be prevented reliably; the"
             " game/black sequence may drift. Check VK_KHR_present_wait support.");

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

    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = s.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (d.AllocateCommandBuffers(s.device, &ai, &s.cb) != VK_SUCCESS) return false;

    VkSemaphoreCreateInfo sci{}; sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci{};       fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (d.CreateSemaphore(s.device, &sci, nullptr, &s.sem) != VK_SUCCESS) return false;
    if (d.CreateFence(s.device, &fci, nullptr, &s.fence) != VK_SUCCESS) return false;
    if (d.CreateFence(s.device, &fci, nullptr, &s.acqFence) != VK_SUCCESS) return false;

    uint32_t idx = 0;
    VkResult ar = acquire_internal(d, s, 1000000000ull, idx);
    if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) return false;
    s.blackIndex = idx;
    s.blackHeld = true;

    std::vector<VkImage> images(n);
    d.GetSwapchainImagesKHR(s.device, s.handle, &n, images.data());

    VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    d.BeginCommandBuffer(s.cb, &bi);

    VkImageMemoryBarrier b1{};
    b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.srcQueueFamilyIndex = b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.image = images[idx];
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b1.srcAccessMask = 0;
    b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    d.CmdPipelineBarrier(s.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b1);

    VkClearColorValue black{};
    black.float32[0] = black.float32[1] = black.float32[2] = 0.0f;
    black.float32[3] = 1.0f;
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    d.CmdClearColorImage(s.cb, images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);

    VkImageMemoryBarrier b2 = b1;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = 0;
    d.CmdPipelineBarrier(s.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b2);

    d.EndCommandBuffer(s.cb);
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
                return std::any_of(extNames.begin(), extNames.end(), [&](const char* s){ return !strcmp(s, n); });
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
    LOAD_D(AcquireNextImageKHR); LOAD_D(AcquireNextImage2KHR); LOAD_D(QueuePresentKHR);
    LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(AllocateCommandBuffers);
    LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer); LOAD_D(CmdPipelineBarrier);
    LOAD_D(CmdClearColorImage); LOAD_D(CreateSemaphore); LOAD_D(DestroySemaphore);
    LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(WaitForFences); LOAD_D(ResetFences);
    LOAD_D(QueueSubmit); LOAD_D(QueueWaitIdle);
#undef LOAD_D
    if (enablePW) dd->WaitForPresentKHR = (PFN_vkWaitForPresentKHR)nextGDPA(*pDevice, "vkWaitForPresentKHR");
    { std::lock_guard<std::mutex> g(g_lock); g_devices[dkey(*pDevice)] = dd; }
    blog("device created: present_id/present_wait=%d (BFI gate is %s)",
         (int)enablePW, enablePW ? "closed loop / verified" : "OPEN LOOP, timer only");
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
    bool spare = false;
    VkSwapchainCreateInfoKHR mod = *pInfo;
    if (id && id->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physical, pInfo->surface, &caps) == VK_SUCCESS) {
        uint32_t base = std::max(pInfo->minImageCount, caps.minImageCount);
        uint32_t want = base + 1;
        if (caps.maxImageCount > 0) want = std::min(want, caps.maxImageCount);
        spare = (want > base);
        mod.minImageCount = want;
        if (!keep_mode()) mod.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
            mod.imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        else
            spare = false;
    }

    VkResult r = d->CreateSwapchainKHR(device, &mod, a, pSwapchain);
    if (r != VK_SUCCESS) return r;

    if (!spare || !id)
        blog("swapchain %p: NOT instrumented (spare=%d id=%d) -> no black frames on this surface",
             (void*)*pSwapchain, (int)spare, (int)(id != nullptr));

    if (spare && id) {
        auto s = std::make_unique<BfiSwapchain>();
        s->device = device; s->handle = *pSwapchain; s->surface = pInfo->surface; s->extent = pInfo->imageExtent;
        if (init_swapchain(*s, *d, *id, d->physical, pInfo->imageFormat)) {
            blog("swapchain %p: %ux%u images=%u black=%u FIFO=%d present_wait=%d",
                 (void*)*pSwapchain, s->extent.width, s->extent.height, s->imageCount,
                 s->blackIndex, (int)(mod.presentMode == VK_PRESENT_MODE_FIFO_KHR), (int)s->havePW);
            std::lock_guard<std::mutex> g(g_scLock);
            g_swapchains[*pSwapchain] = std::move(s);
        } else {
            blog("swapchain %p: BFI init failed, passthrough", (void*)*pSwapchain);
            cleanup_swapchain(*s, *d);
        }
    }

    if (pInfo->oldSwapchain) {
        std::lock_guard<std::mutex> g(g_scLock);
        auto it = g_swapchains.find(pInfo->oldSwapchain);
        if (it != g_swapchains.end()) { cleanup_swapchain(*it->second, *d); g_swapchains.erase(it); }
    }
    return r;
}

static void VKAPI_CALL BFI_DestroySwapchainKHR(
        VkDevice device, VkSwapchainKHR sc, const VkAllocationCallbacks* a) {
    auto d = get_dev(device);
    if (!d) return;
    {
        std::lock_guard<std::mutex> g(g_scLock);
        auto it = g_swapchains.find(sc);
        if (it != g_swapchains.end()) { cleanup_swapchain(*it->second, *d); g_swapchains.erase(it); }
    }
    d->DestroySwapchainKHR(device, sc, a);
}

static VkResult VKAPI_CALL BFI_AcquireNextImageKHR(
        VkDevice device, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t* pIdx) {
    auto d = get_dev(device);
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    BfiSwapchain* s = nullptr;
    { std::lock_guard<std::mutex> g(g_scLock);
      auto it = g_swapchains.find(sc);
      if (it != g_swapchains.end() && it->second->enabled) s = it->second.get(); }
    if (!s) return d->AcquireNextImageKHR(device, sc, timeout, sem, fence, pIdx);

    std::lock_guard<std::mutex> lk(s->mtx);
    if (!s->appPool.empty()) {
        *pIdx = s->appPool.back(); s->appPool.pop_back();
        signal_app_sync(*d, *s, sem, fence);
        // Do not swallow SUBOPTIMAL forever: the app must still get told to recreate the
        // swapchain, otherwise BFI keeps running on a stale-extent swapchain.
        return s->suboptimalSeen ? VK_SUBOPTIMAL_KHR : VK_SUCCESS;
    }
    uint64_t t = timeout;
    for (;;) {
        uint32_t idx = UINT32_MAX;
        VkResult r = acquire_internal(*d, *s, t, idx);
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            if (r == VK_SUBOPTIMAL_KHR) s->suboptimalSeen = true;
            if (idx == s->blackIndex) {
                s->blackHeld = true;   // ownership only - not a license to skip the gate
                t = (timeout == UINT64_MAX) ? UINT64_MAX : std::min<uint64_t>(t, 500000000ull);
                continue;
            }
            signal_app_sync(*d, *s, sem, fence);
            *pIdx = idx;
            return r;
        }
        if (r == VK_TIMEOUT) s->acquireSkips++;
        return r;
    }
}

static VkResult VKAPI_CALL BFI_AcquireNextImage2KHR(
        VkDevice device, const VkAcquireNextImageInfoKHR* pInfo, uint32_t* pIdx) {
    auto d = get_dev(device);
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    if (__builtin_popcount(pInfo->deviceMask) > 1)
        return d->AcquireNextImage2KHR(device, pInfo, pIdx);
    return BFI_AcquireNextImageKHR(device, pInfo->swapchain, pInfo->timeout,
                                   pInfo->semaphore, pInfo->fence, pIdx);
}

static VkResult VKAPI_CALL BFI_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pInfo) {
    auto d = get_dev(queue);
    if (!d) return VK_ERROR_INITIALIZATION_FAILED;
    std::vector<BfiSwapchain*> targets;
    {
        std::lock_guard<std::mutex> g(g_scLock);
        for (uint32_t i = 0; i < pInfo->swapchainCount; i++) {
            auto it = g_swapchains.find(pInfo->pSwapchains[i]);
            if (it != g_swapchains.end() && it->second->enabled) targets.push_back(it->second.get());
        }
    }
    if (targets.empty()) return d->QueuePresentKHR(queue, pInfo);

    std::sort(targets.begin(), targets.end(),
              [](BfiSwapchain* a, BfiSwapchain* b){ return a->handle < b->handle; });
    std::vector<std::unique_lock<std::mutex>> locks;
    for (auto* s : targets) locks.emplace_back(s->mtx);

    auto find_target = [&](VkSwapchainKHR h) -> BfiSwapchain* {
        for (auto* t : targets) if (t->handle == h) return t;
        return nullptr;
    };

    // ---- the game present must carry a present id, or the layer can never learn when the
    // game frame was latched and the black commit has no verifiable gate. Apps normally do
    // not tag presents, so the layer owns the id space and injects ids into the forwarded
    // present; if the app does use ids, they are adopted (never replaced - only one
    // VkPresentIdKHR may be in the chain and ids must stay strictly increasing).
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
            s->gamePresentId = appPid->pPresentIds[i];
            s->presentId = std::max(s->presentId, appPid->pPresentIds[i]);  // black ids stay above
        }
    } else if (d->presentWait && gate_on() && targets.size() == pInfo->swapchainCount &&
               !std::any_of(targets.begin(), targets.end(), [](BfiSwapchain* t){ return t->appUsesIds; })) {
        // Once the app has been seen using ids we never inject: two id writers on one
        // swapchain cannot keep the per-swapchain sequence strictly increasing.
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

    // ---- recovery: if the PE swallowed the previous black (its present id never reported),
    // put one on screen BEFORE this game commit so the visible run alternates again instead
    // of staying out of phase forever.
    if (resync_on()) {
        for (auto* s : targets) {
            if (!s->resyncBlack) continue;
            s->resyncBlack = false;
            blog("swapchain %p: resync, compensating black before the next game commit", (void*)s->handle);
            if (hold_black(*s, *d, s->refreshMs * 4.0 + 100.0) >= 0) commit_black(*s, *d, queue);
        }
    }

    VkResult appR = d->QueuePresentKHR(queue, appPid ? pInfo : &mod);
    if (appR < 0) return appR;

    VkResult combined = appR;
    for (uint32_t i = 0; i < pInfo->swapchainCount; i++) {
        BfiSwapchain* s = nullptr;
        for (auto* t : targets) if (t->handle == pInfo->pSwapchains[i]) { s = t; break; }
        if (!s) continue;
        VkResult ri = pInfo->pResults ? pInfo->pResults[i] : appR;
        if (ri < 0) { if (ri == VK_ERROR_OUT_OF_DATE_KHR) combined = ri; continue; }
        s->gameCount++;
        VkResult br = do_black(*s, *d, queue);
        if (br == VK_ERROR_OUT_OF_DATE_KHR) combined = VK_ERROR_OUT_OF_DATE_KHR;
        else if (br == VK_SUBOPTIMAL_KHR && combined == VK_SUCCESS) combined = VK_SUBOPTIMAL_KHR;
        else if (br < 0) combined = br;
    }
    return combined;
}

// ---------------- exports / negotiation ----------------
static PFN_vkVoidFunction device_hook(const char* n) {
    if (!strcmp(n, "vkQueuePresentKHR"))        return (PFN_vkVoidFunction)BFI_QueuePresentKHR;
    if (!strcmp(n, "vkAcquireNextImageKHR"))    return (PFN_vkVoidFunction)BFI_AcquireNextImageKHR;
    if (!strcmp(n, "vkAcquireNextImage2KHR"))   return (PFN_vkVoidFunction)BFI_AcquireNextImage2KHR;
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
