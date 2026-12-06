#pragma once
// Multi-frame burst dataset capture (NR_BURST_DIR): captures N consecutive frames (default 8)
// of (colour, motion) on the engine temporal path into a host-cached Vulkan staging buffer
// inside the caller's command buffer (no fence, no wait — safe on DX12/VKD3D-Proton queues).
//
// Environment variables:
//   NR_BURST_DIR          Output directory (unset or empty = disabled, zero overhead).
//                         Under Wine/Proton, use a Wine path such as Z:/home/user/nr_bursts.
//   NR_BURST_FRAMES       Consecutive frames per burst (default 8, range 2..16).
//   NR_BURST_EVERY        Auto-trigger interval in recordings (0 = manual only, default 0).
//   NR_BURST_MAX          Maximum bursts to capture per session (default 250).
//   NR_BURST_TRIGGER      Trigger file path (default Z:/tmp/nr_burst_go on _WIN32,
//                         /tmp/nr_burst_go on Linux). Touch the file to arm one burst;
//                         it is removed automatically once armed. On _WIN32, F9 also triggers.
//   NR_BURST_PASSTHROUGH  1 = skip neural network inference and copy colour -> target directly
//                         so 4K capture via gamescope stays smooth on 8060S.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "nr_input_check.hpp"
#include "nr_log.hpp"
#include "nr_path_u8.hpp"
#include "nr_runtime.hpp"
#include "nrvk.hpp"

#ifdef _WIN32
extern "C" __declspec(dllimport) short __stdcall GetAsyncKeyState(int vKey);
#endif

namespace nr {
namespace burst {

inline std::atomic<uint32_t> g_serial{0};

inline uint32_t scan_max_serial(const std::string& dir) {
    uint32_t hi = 0;
    std::error_code ec;
    const auto base = nr::u8::path(dir);
    if (!std::filesystem::exists(base, ec)) return 0;
    for (const auto& e : std::filesystem::directory_iterator(base, ec)) {
        if (ec) break;
        const std::string name = nr::u8::text(e.path().filename());
        if (name.size() > 6 && name.compare(0, 6, "burst_") == 0) {
            char* end = nullptr;
            unsigned long v = std::strtoul(name.c_str() + 6, &end, 10);
            if (end && *end == '\0' && v > hi && v < 100000000ul) hi = uint32_t(v);
        }
    }
    return hi;
}

struct Config {
    bool enabled = false;
    bool passthrough = false;
    std::string dir;
    std::string trigger_file;
    uint32_t frames = 8;
    uint64_t every = 0;
    uint32_t max_bursts = 250;

    static const Config& get() {
        static const Config cfg = [] {
            Config c;
            const char* d = std::getenv("NR_BURST_DIR");
            if (!d || !d[0]) return c;
            c.enabled = true;
            c.dir = d;
            if (const char* f = std::getenv("NR_BURST_FRAMES")) {
                int v = std::atoi(f);
                if (v >= 2 && v <= 16) c.frames = uint32_t(v);
            }
            if (const char* e = std::getenv("NR_BURST_EVERY")) {
                long long v = std::atoll(e);
                if (v > 0) c.every = uint64_t(v);
            }
            if (const char* m = std::getenv("NR_BURST_MAX")) {
                int v = std::atoi(m);
                if (v > 0) c.max_bursts = uint32_t(v);
            }
            if (const char* p = std::getenv("NR_BURST_PASSTHROUGH"))
                c.passthrough = std::atoi(p) != 0;
            if (const char* t = std::getenv("NR_BURST_TRIGGER"); t && t[0])
                c.trigger_file = t;
            else
#ifdef _WIN32
                c.trigger_file = "Z:/tmp/nr_burst_go";
#else
                c.trigger_file = "/tmp/nr_burst_go";
#endif
            const uint32_t existing = scan_max_serial(c.dir);
            uint32_t cur = g_serial.load();
            while (cur < existing && !g_serial.compare_exchange_weak(cur, existing)) {}
            nr::logf("[nr] burst capture enabled: dir=%s frames=%u every=%llu max=%u passthrough=%d trigger=%s next=%04u",
                     c.dir.c_str(), c.frames, (unsigned long long)c.every, c.max_bursts,
                     int(c.passthrough), c.trigger_file.c_str(), g_serial.load() + 1);
            return c;
        }();
        return cfg;
    }
};

struct FrameMeta {
    bool reset = false;
    float sx = 1.0f, sy = 1.0f;
    uint32_t mx = 0, my = 0;
    uint64_t recording = 0;
};

struct Job {
    std::string dir;
    uint32_t serial = 0;
    uint32_t W = 0, H = 0;
    VkFormat cfmt = VK_FORMAT_UNDEFINED;
    uint32_t mvw = 0, mvh = 0;
    VkFormat mvfmt = VK_FORMAT_UNDEFINED;
    uint32_t cbpp = 0, mbpp = 0;
    uint32_t nframes = 0;
    bool depth_inverted = false;
    uint64_t feature = 0;
    std::vector<FrameMeta> meta;
    const uint8_t* mapped = nullptr;
    VkDeviceSize cstride = 0, mstride = 0, mv_base = 0;
};

inline void write_job(const Job& j) {
    char sub[64];
    std::snprintf(sub, sizeof sub, "burst_%04u", j.serial);
    const std::filesystem::path root = nr::u8::path(j.dir) / sub;
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec) {
        nr::logf("[nr] burst: failed to create %s (%s)", root.string().c_str(), ec.message().c_str());
        return;
    }
    const size_t raw_c = size_t(j.W) * j.H * j.cbpp;
    const size_t raw_m = size_t(j.mvw) * j.mvh * j.mbpp;
    for (uint32_t i = 0; i < j.nframes; ++i) {
        char name[32];
        std::snprintf(name, sizeof name, "f%u_color.bin", i);
        if (FILE* f = nr::u8::fopen((root / name).string().c_str(), "wb")) {
            std::fwrite(j.mapped + i * j.cstride, 1, raw_c, f);
            std::fclose(f);
        }
        std::snprintf(name, sizeof name, "f%u_mv.bin", i);
        if (FILE* f = nr::u8::fopen((root / name).string().c_str(), "wb")) {
            std::fwrite(j.mapped + j.mv_base + i * j.mstride, 1, raw_m, f);
            std::fclose(f);
        }
    }
    if (FILE* f = nr::u8::fopen((root / "meta.json").string().c_str(), "wb")) {
        std::fprintf(f,
                     "{\n"
                     "  \"serial\": %u,\n"
                     "  \"frames\": %u,\n"
                     "  \"width\": %u,\n"
                     "  \"height\": %u,\n"
                     "  \"color_format\": %d,\n"
                     "  \"color_bpp\": %u,\n"
                     "  \"mv_width\": %u,\n"
                     "  \"mv_height\": %u,\n"
                     "  \"mv_format\": %d,\n"
                     "  \"mv_bpp\": %u,\n"
                     "  \"depth_inverted\": %s,\n"
                     "  \"feature\": %llu,\n"
                     "  \"per_frame\": [\n",
                     j.serial, j.nframes, j.W, j.H, int(j.cfmt), j.cbpp, j.mvw, j.mvh, int(j.mvfmt), j.mbpp,
                     j.depth_inverted ? "true" : "false", (unsigned long long)j.feature);
        for (uint32_t i = 0; i < j.nframes; ++i) {
            const auto& m = j.meta[i];
            std::fprintf(f,
                         "    {\"index\": %u, \"recording\": %llu, \"reset\": %s, "
                         "\"motion_scale_x\": %.9g, \"motion_scale_y\": %.9g, "
                         "\"motion_x\": %u, \"motion_y\": %u}%s\n",
                         i, (unsigned long long)m.recording, m.reset ? "true" : "false",
                         double(m.sx), double(m.sy), m.mx, m.my, i + 1 < j.nframes ? "," : "");
        }
        std::fprintf(f, "  ]\n}\n");
        std::fclose(f);
    }
    nr::logf("[nr] burst %04u written (%ux%u, %u frames -> %s)", j.serial, j.W, j.H, j.nframes, root.string().c_str());
}

struct State {
    nrvk::Buffer buf{};
    bool coherent = false;
    uint32_t W = 0, H = 0, mvw = 0, mvh = 0, cbpp = 0, mbpp = 0, nframes = 0;
    VkFormat cfmt = VK_FORMAT_UNDEFINED, mvfmt = VK_FORMAT_UNDEFINED;
    VkDeviceSize cstride = 0, mstride = 0, mv_base = 0, mark_at = 0, bytes = 0;

    enum Phase { Idle, Capturing, Waiting } phase = Idle;
    uint32_t captured = 0;
    uint64_t feature = 0;
    uint32_t between = 0;
    uint64_t last_at = 0;
    uint64_t next_auto = 180;
    uint32_t seq = 0;
    uint32_t taken = 0;
    std::unique_ptr<Job> pending;
    std::shared_ptr<std::atomic<bool>> busy = std::make_shared<std::atomic<bool>>(false);
    std::thread writer;

    static constexpr uint64_t kGiveUp = 600;

    ~State() {
        if (writer.joinable()) writer.join();
    }

    bool enabled() const { return Config::get().enabled; }
    bool passthrough_enabled() const { const auto& c = Config::get(); return c.enabled && c.passthrough; }

    void destroy(nrvk::Context& ctx) {
        if (writer.joinable()) writer.join();
        if (buf.handle) ctx.destroy(buf);
    }

    static VkDeviceSize up(VkDeviceSize v) { return (v + 255) & ~VkDeviceSize(255); }

    bool allocate(nrvk::Context& ctx, VkDeviceSize n) {
        if (buf.handle && buf.bytes >= n) return true;
        if (writer.joinable()) writer.join();
        if (buf.handle) ctx.destroy(buf);
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = n;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(ctx.device, &info, nullptr, &buf.handle) != VK_SUCCESS) { buf = {}; return false; }
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(ctx.device, buf.handle, &req);
        const VkMemoryPropertyFlags prefs[3] = {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
        uint32_t type = ~0u;
        for (VkMemoryPropertyFlags want : prefs) {
            for (uint32_t i = 0; i < ctx.mem.memoryTypeCount && type == ~0u; ++i)
                if ((req.memoryTypeBits & (1u << i)) && (ctx.mem.memoryTypes[i].propertyFlags & want) == want)
                    type = i;
            if (type != ~0u) break;
        }
        if (type == ~0u) { vkDestroyBuffer(ctx.device, buf.handle, nullptr); buf = {}; return false; }
        coherent = (ctx.mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = type;
        if (vkAllocateMemory(ctx.device, &alloc, nullptr, &buf.memory) != VK_SUCCESS ||
            vkBindBufferMemory(ctx.device, buf.handle, buf.memory, 0) != VK_SUCCESS ||
            vkMapMemory(ctx.device, buf.memory, 0, VK_WHOLE_SIZE, 0, &buf.mapped) != VK_SUCCESS) {
            if (buf.memory) vkFreeMemory(ctx.device, buf.memory, nullptr);
            vkDestroyBuffer(ctx.device, buf.handle, nullptr);
            buf = {};
            return false;
        }
        buf.bytes = n;
        return true;
    }

    void invalidate(nrvk::Context& ctx) {
        if (coherent || !buf.memory) return;
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = buf.memory; r.offset = 0; r.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(ctx.device, 1, &r);
    }

    void copy_img(VkCommandBuffer cmd, VkImage image, VkImageLayout layout, uint32_t w, uint32_t h,
                  VkDeviceSize at, uint32_t ox = 0, uint32_t oy = 0) {
        const bool in_place = layout == VK_IMAGE_LAYOUT_GENERAL || layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        const VkImageLayout use = in_place ? layout : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        auto bar = [&](VkImageLayout from, VkImageLayout to, VkPipelineStageFlags ss, VkAccessFlags sa,
                       VkPipelineStageFlags ds, VkAccessFlags da) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.srcAccessMask = sa; b.dstAccessMask = da;
            b.oldLayout = from; b.newLayout = to;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = image; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
        };
        bar(layout, use, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy c{};
        c.bufferOffset = at;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageOffset = {int32_t(ox), int32_t(oy), 0};
        c.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, image, use, buf.handle, 1, &c);
        bar(use, layout, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    }

    bool poll_trigger(uint64_t recording) {
        const auto& cfg = Config::get();
        if (cfg.every > 0 && recording >= next_auto) {
            next_auto = recording + cfg.every;
            return true;
        }
#ifdef _WIN32
        if (GetAsyncKeyState(0x78 /* VK_F9 */) & 1) return true;
#endif
        if ((recording & 7u) == 0 && !cfg.trigger_file.empty()) {
            std::error_code ec;
            const auto tp = nr::u8::path(cfg.trigger_file);
            if (std::filesystem::exists(tp, ec)) {
                std::filesystem::remove(tp, ec);
                return true;
            }
        }
        return false;
    }

    void poll_done(nrvk::Context& ctx, uint64_t recording) {
        if (phase != Waiting || !buf.mapped) return;
        invalidate(ctx);
        const uint8_t* m = static_cast<const uint8_t*>(buf.mapped);
        uint32_t mark = 0;
        std::memcpy(&mark, m + mark_at, 4);
        if (mark != seq) {
            if (recording > last_at + kGiveUp) {
                nr::logf("[nr] burst: GPU copy did not land after %llu recordings; aborting",
                         (unsigned long long)(recording - last_at));
                phase = Idle;
                pending.reset();
            }
            return;
        }
        auto j = std::move(pending);
        j->mapped = m;
        j->cstride = cstride;
        j->mstride = mstride;
        j->mv_base = mv_base;
        j->serial = ++g_serial;
        ++taken;
        phase = Idle;
        if (writer.joinable()) writer.join();
        busy->store(true, std::memory_order_release);
        auto flag = busy;
        writer = std::thread([flag, owned = std::move(j)]() mutable {
            try { write_job(*owned); } catch (...) { nr::logf("[nr] burst: writer thread threw"); }
            flag->store(false, std::memory_order_release);
        });
    }

    // Call right before the neural pass (or before passthrough copy) with both colour and motion
    // in their `before` layouts. Leaves both images in their `before` layouts.
    void record(nrvk::Context& ctx, VkCommandBuffer cmd, const ColourFrame& frame,
                const EngineFrame& engine, uint64_t feature_id, uint64_t recording) {
        const auto& cfg = Config::get();
        if (!cfg.enabled) return;
        poll_done(ctx, recording);
        if (phase == Waiting || busy->load(std::memory_order_acquire) || taken >= cfg.max_bursts) return;

        const uint32_t cb = incheck::colour_bpp(frame.format);
        const uint32_t mb = incheck::motion_bpp(engine.motion.format);
        auto readable = [](VkImageUsageFlags u) { return !u || (u & VK_IMAGE_USAGE_TRANSFER_SRC_BIT); };
        if (!cb || !mb || !engine.motion.image || !readable(frame.usage) || !readable(engine.motion.usage)) return;

        if (phase == Idle) {
            if (!poll_trigger(recording)) return;
            W = frame.width; H = frame.height; cfmt = frame.format; cbpp = cb;
            mvw = engine.motion.width; mvh = engine.motion.height; mvfmt = engine.motion.format; mbpp = mb;
            nframes = cfg.frames;
            cstride = up(VkDeviceSize(W) * H * cbpp);
            mstride = up(VkDeviceSize(mvw) * mvh * mbpp);
            mv_base = cstride * nframes;
            mark_at = mv_base + mstride * nframes;
            bytes = mark_at + 256;
            if (!allocate(ctx, bytes)) {
                nr::logf("[nr] burst: failed to allocate %llu-byte host-visible buffer", (unsigned long long)bytes);
                return;
            }
            pending = std::make_unique<Job>();
            pending->dir = cfg.dir;
            pending->W = W; pending->H = H; pending->cfmt = cfmt; pending->cbpp = cbpp;
            pending->mvw = mvw; pending->mvh = mvh; pending->mvfmt = mvfmt; pending->mbpp = mbpp;
            pending->nframes = nframes;
            pending->depth_inverted = engine.depth_inverted;
            pending->feature = feature_id;
            pending->meta.resize(nframes);
            feature = feature_id;
            captured = 0;
            between = 0;
            phase = Capturing;
        }

        if (phase == Capturing) {
            if (feature_id != feature) {
                if (++between > 16) { phase = Idle; pending.reset(); }
                return;
            }
            if (frame.width != W || frame.height != H || frame.format != cfmt ||
                engine.motion.width != mvw || engine.motion.height != mvh || engine.motion.format != mvfmt) {
                phase = Idle;
                pending.reset();
                return;
            }
            const uint32_t k = captured;
            copy_img(cmd, frame.image, frame.before, W, H, k * cstride);
            copy_img(cmd, engine.motion.image, engine.motion.before, mvw, mvh,
                     mv_base + k * mstride, engine.motion_x, engine.motion_y);
            pending->meta[k] = {engine.reset, engine.motion_scale_x, engine.motion_scale_y,
                                engine.motion_x, engine.motion_y, recording};
            ++captured;
            last_at = recording;
            if (captured >= nframes) {
                VkMemoryBarrier mb_bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb_bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb_bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &mb_bar, 0, nullptr, 0, nullptr);
                ++seq;
                vkCmdFillBuffer(cmd, buf.handle, mark_at, 4, seq);
                mb_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 1, &mb_bar, 0, nullptr, 0, nullptr);
                phase = Waiting;
            }
        }
    }
};

}  // namespace burst
}  // namespace nr
