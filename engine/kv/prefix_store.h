// SPDX-License-Identifier: Apache-2.0
// ModuQB2 3-Tier (GDDR6 <-> DDR5 <-> NVMe *.pfx) Compressed Prefix Cache & 0.0 s Pointer-Swap FastSlotBuf.
#pragma once

#include "kv_fp4.h"

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace moduqb2 {

static constexpr uint32_t kPfxMagic   = 0x31584650u; // "PFX1" little-endian
static constexpr uint32_t kPfxVersion = 1u;

// -----------------------------------------------------------------------------
// FNV-1a 64-bit hashing for model/layout fingerprints, token prefixes, and payload checksums
// -----------------------------------------------------------------------------
static inline uint64_t fnv1a_64_update(uint64_t h, const void *data, size_t len) noexcept {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

static inline uint64_t fnv1a_64(const void *data, size_t len) noexcept {
    return fnv1a_64_update(14695981039346656037ull, data, len);
}

static inline uint64_t compute_model_layout_fingerprint(const std::string &model_tag,
                                                        uint32_t n_layers,
                                                        uint32_t head_dim,
                                                        uint32_t idx_dim,
                                                        uint32_t window_len,
                                                        uint32_t kv_format_id = 2u) noexcept {
    uint64_t h = fnv1a_64(model_tag.data(), model_tag.size());
    const uint32_t meta[5] = {n_layers, head_dim, idx_dim, window_len, kv_format_id};
    return fnv1a_64_update(h, meta, sizeof(meta));
}

static inline uint64_t compute_token_prefix_hash(const int32_t *tokens, size_t n_tokens) noexcept {
    return fnv1a_64(tokens, n_tokens * sizeof(int32_t));
}

// -----------------------------------------------------------------------------
// On-disk *.pfx Header (80 B, explicit size/alignment checks)
// -----------------------------------------------------------------------------
struct alignas(8) PfxFileHeader {
    uint32_t magic;              // kPfxMagic (0x31584650 "PFX1")
    uint32_t version;            // kPfxVersion (1)
    uint64_t model_fingerprint;  // FNV-1a model/layout fingerprint
    uint64_t token_hash;         // FNV-1a hash of tokens[0..n_tokens-1]
    uint64_t payload_bytes;      // Exact byte length of payload following this header
    uint64_t payload_checksum;   // FNV-1a checksum of payload bytes
    uint32_t n_tokens;
    uint32_t n_layers;
    uint32_t window_len;
    uint32_t head_dim;
    uint32_t idx_dim;
    uint32_t dspark_blocks;
    uint32_t dspark_seeded_len;
    uint32_t flags;
    uint64_t reserved;
};
static_assert(sizeof(PfxFileHeader) == 80u, "PfxFileHeader must be 80 bytes");
static_assert(alignof(PfxFileHeader) == 8u, "PfxFileHeader must be 8-byte aligned");

// -----------------------------------------------------------------------------
// CompressedKvBlob: Compact FP4/FP4p + BF16 Sliding Window KV Prefix Snapshot
//   - ckv_fp4[l] : kKvFp4  (288 B/row, exact Blackhole M10b format)
//   - ik_fp4p[l] : kKvFp4p ( 80 B/row, exact Blackhole M9a/M10c format)
// -----------------------------------------------------------------------------
struct CompressedKvBlob {
    uint64_t model_fingerprint = 0ull;
    uint32_t n_layers          = 0u;
    uint32_t window_len        = kWindow;
    uint32_t head_dim          = kHeadDim;
    uint32_t idx_dim           = kIdxDim;
    uint32_t dspark_blocks     = kDsparkBlocks;
    uint32_t dspark_seeded_len = 0u;

    std::vector<int32_t>               tokens;
    std::vector<std::vector<uint16_t>> win_ring;    // [n_layers][window_len * head_dim or 0] (BF16)
    std::vector<std::vector<uint8_t>>  ckv_fp4;     // [n_layers][rows_l * 288] (kKvFp4)
    std::vector<std::vector<uint8_t>>  ik_fp4p;     // [n_layers][rows_l * 80]  (kKvFp4p)
    std::vector<std::vector<float>>    cmp_state;   // [n_layers][4 * head_dim or 0] (FP32)
    std::vector<std::vector<uint16_t>> dspark_ring; // [dspark_blocks][window_len * head_dim or 0] (BF16)

    size_t memory_bytes() const noexcept {
        size_t bytes = tokens.size() * sizeof(int32_t);
        for (const auto &v : win_ring)    bytes += v.size() * sizeof(uint16_t);
        for (const auto &v : ckv_fp4)     bytes += v.size();
        for (const auto &v : ik_fp4p)     bytes += v.size();
        for (const auto &v : cmp_state)   bytes += v.size() * sizeof(float);
        for (const auto &v : dspark_ring) bytes += v.size() * sizeof(uint16_t);
        return bytes;
    }

    bool valid_row_strides() const noexcept {
        if (win_ring.size() != n_layers || ckv_fp4.size() != n_layers ||
            ik_fp4p.size() != n_layers || cmp_state.size() != n_layers) {
            return false;
        }
        if (dspark_ring.size() != dspark_blocks) return false;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            if ((ckv_fp4[l].size() % kKvFp4RowBytes) != 0u) return false;
            if ((ik_fp4p[l].size() % kKvFp4pRowBytes) != 0u) return false;
        }
        return true;
    }

    bool operator==(const CompressedKvBlob &o) const noexcept {
        if (model_fingerprint != o.model_fingerprint ||
            n_layers != o.n_layers ||
            window_len != o.window_len ||
            head_dim != o.head_dim ||
            idx_dim != o.idx_dim ||
            dspark_blocks != o.dspark_blocks ||
            dspark_seeded_len != o.dspark_seeded_len ||
            tokens != o.tokens ||
            win_ring != o.win_ring ||
            ckv_fp4 != o.ckv_fp4 ||
            ik_fp4p != o.ik_fp4p ||
            dspark_ring != o.dspark_ring ||
            cmp_state.size() != o.cmp_state.size()) {
            return false;
        }
        for (size_t l = 0u; l < cmp_state.size(); ++l) {
            if (cmp_state[l].size() != o.cmp_state[l].size()) return false;
            if (!cmp_state[l].empty() &&
                std::memcmp(cmp_state[l].data(), o.cmp_state[l].data(),
                            cmp_state[l].size() * sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// FastSlotBuf: True 0.0 s Pointer-Swap Active KV Slot Handle (Copy-on-Write)
// -----------------------------------------------------------------------------
class FastSlotBuf {
public:
    FastSlotBuf() = default;

    // O(1) zero-copy pointer-swap restore (0.0 s latency regardless of context length).
    void swap_in(std::shared_ptr<CompressedKvBlob> blob) noexcept {
        active_ = std::move(blob);
        ++generation_;
    }

    void reset() noexcept {
        active_.reset();
        ++generation_;
    }

    const std::shared_ptr<CompressedKvBlob> &active() const noexcept { return active_; }
    uint64_t generation() const noexcept { return generation_; }
    bool empty() const noexcept { return !active_; }

    // Obtain mutable access without mutating shared cached snapshots (CoW only if shared).
    std::shared_ptr<CompressedKvBlob> detach_for_write() {
        if (!active_) {
            active_ = std::make_shared<CompressedKvBlob>();
        } else if (active_.use_count() > 1) {
            active_ = std::make_shared<CompressedKvBlob>(*active_);
        }
        return active_;
    }

private:
    std::shared_ptr<CompressedKvBlob> active_;
    uint64_t generation_ = 0ull;
};

struct PrefixStoreConfig {
    size_t      max_ram_slots          = 16u;
    size_t      max_ram_bytes          = 0u;   // 0 = bounded only by max_ram_slots
    std::string nvme_dir;                      // Empty = RAM-only; non-empty = content-addressed *.pfx tier
    uint64_t    model_fingerprint      = 0ull; // Verified on NVMe reads (0 = accept any)
    bool        spill_evicted_to_nvme  = true;
    bool        enable_fadvise_dontneed = true;
};

struct PrefixStoreStats {
    uint64_t ram_hits    = 0ull;
    uint64_t nvme_hits   = 0ull;
    uint64_t misses      = 0ull;
    uint64_t evictions   = 0ull;
    uint64_t nvme_spills = 0ull;
};

// -----------------------------------------------------------------------------
// PrefixStore: 3-Tier RAM LRU (shared_ptr pointer-swap) + Content-Addressed NVMe *.pfx Tier
// -----------------------------------------------------------------------------
class PrefixStore {
public:
    explicit PrefixStore(PrefixStoreConfig cfg = {}) : cfg_(std::move(cfg)) {
        if (!cfg_.nvme_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(cfg_.nvme_dir, ec);
            scan_nvme_index_locked();
        }
    }

    // Insert or refresh a CompressedKvBlob in RAM LRU (optionally persist to NVMe immediately).
    // Returns the 64-bit FNV-1a token prefix hash key.
    uint64_t put(std::shared_ptr<CompressedKvBlob> blob, bool persist_nvme = false) {
        if (!blob || blob->tokens.empty()) return 0ull;
        if (blob->model_fingerprint == 0ull && cfg_.model_fingerprint != 0ull) {
            blob->model_fingerprint = cfg_.model_fingerprint;
        }
        const uint64_t tok_hash = compute_token_prefix_hash(blob->tokens.data(), blob->tokens.size());
        const Key key{tok_hash, uint32_t(blob->tokens.size())};

        std::lock_guard<std::mutex> lk(mu_);
        if (persist_nvme && !cfg_.nvme_dir.empty()) {
            persist_to_nvme_locked(*blob, tok_hash);
        }

        if (cfg_.max_ram_slots == 0u) return tok_hash;

        auto it = ram_map_.find(key);
        if (it != ram_map_.end()) {
            ram_bytes_ -= it->second->bytes;
            it->second->blob = std::move(blob);
            it->second->bytes = it->second->blob->memory_bytes();
            ram_bytes_ += it->second->bytes;
            lru_.splice(lru_.begin(), lru_, it->second);
        } else {
            const size_t b = blob->memory_bytes();
            lru_.push_front(RamEntry{key, std::move(blob), b});
            ram_map_[key] = lru_.begin();
            ram_bytes_ += b;
        }
        evict_if_needed_locked();
        return tok_hash;
    }

    // Find longest exact token prefix in RAM LRU (0.0 s shared_ptr swap!) or NVMe *.pfx tier.
    // When strict_prefix=true, requires matched prefix length < prompt.size() (leaves >= 1 token to evaluate).
    std::shared_ptr<CompressedKvBlob> find_longest_prefix(const std::vector<int32_t> &prompt,
                                                          uint32_t min_len = 32u,
                                                          bool strict_prefix = true) {
        if (prompt.empty()) return nullptr;
        const size_t max_len = strict_prefix ? (prompt.size() - 1u) : prompt.size();
        if (max_len < min_len) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.misses;
            return nullptr;
        }

        std::lock_guard<std::mutex> lk(mu_);

        // 1. Search RAM LRU for longest exact token match (O(slots) pointer scan, zero copies).
        auto best_ram = lru_.end();
        uint32_t best_ram_len = 0u;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            const auto &st = it->blob->tokens;
            if (st.size() < min_len || st.size() > max_len || st.size() <= best_ram_len) continue;
            if (std::memcmp(st.data(), prompt.data(), st.size() * sizeof(int32_t)) == 0) {
                best_ram = it;
                best_ram_len = uint32_t(st.size());
            }
        }

        // 2. Check if NVMe has a strictly longer candidate prefix before returning RAM hit.
        if (!cfg_.nvme_dir.empty() && !nvme_index_.empty()) {
            for (auto r_it = nvme_index_.rbegin(); r_it != nvme_index_.rend(); ++r_it) {
                const uint32_t cand_len = r_it->first;
                if (cand_len > max_len) continue;
                if (cand_len < min_len || cand_len <= best_ram_len) break;
                const uint64_t h = compute_token_prefix_hash(prompt.data(), cand_len);
                const auto p_it = r_it->second.find(h);
                if (p_it == r_it->second.end()) continue;
                auto loaded = load_session_file(p_it->second, cfg_.model_fingerprint, cfg_.enable_fadvise_dontneed);
                if (!loaded || loaded->tokens.size() != cand_len) continue;
                if (std::memcmp(loaded->tokens.data(), prompt.data(), size_t(cand_len) * sizeof(int32_t)) != 0) {
                    continue; // Hash collision guard
                }
                ++stats_.nvme_hits;
                // Promote into RAM LRU
                if (cfg_.max_ram_slots > 0u) {
                    const Key key{h, cand_len};
                    const size_t b = loaded->memory_bytes();
                    auto exist = ram_map_.find(key);
                    if (exist != ram_map_.end()) {
                        ram_bytes_ -= exist->second->bytes;
                        exist->second->blob = loaded;
                        exist->second->bytes = b;
                        ram_bytes_ += b;
                        lru_.splice(lru_.begin(), lru_, exist->second);
                    } else {
                        lru_.push_front(RamEntry{key, loaded, b});
                        ram_map_[key] = lru_.begin();
                        ram_bytes_ += b;
                        evict_if_needed_locked();
                    }
                }
                return loaded;
            }
        }

        if (best_ram != lru_.end()) {
            lru_.splice(lru_.begin(), lru_, best_ram); // Touch LRU -> MRU
            ++stats_.ram_hits;
            return best_ram->blob; // 0.0 s shared_ptr copy (zero KV data copied!)
        }

        ++stats_.misses;
        return nullptr;
    }

    // Convenience: restore longest prefix directly into a FastSlotBuf via 0.0 s pointer swap.
    uint32_t restore_into_slot(const std::vector<int32_t> &prompt, FastSlotBuf &slot,
                               uint32_t min_len = 32u, bool strict_prefix = true) {
        auto hit = find_longest_prefix(prompt, min_len, strict_prefix);
        if (!hit) return 0u;
        const uint32_t len = uint32_t(hit->tokens.size());
        slot.swap_in(std::move(hit));
        return len;
    }

    // Member SAVE/RESTORE using store's fingerprint and fadvise policy.
    bool save_session_file(const std::string &path, const CompressedKvBlob &blob) const {
        return save_session_file(path, blob, cfg_.enable_fadvise_dontneed);
    }

    std::shared_ptr<CompressedKvBlob> load_session_file(const std::string &path) const {
        return load_session_file(path, cfg_.model_fingerprint, cfg_.enable_fadvise_dontneed);
    }

    // Static standalone SAVE/RESTORE for explicit session *.pfx files (atomic write + POSIX_FADV_DONTNEED).
    static bool save_session_file(const std::string &path,
                                  const CompressedKvBlob &blob,
                                  bool fadvise_dontneed) {
        if (!blob.valid_row_strides()) return false;

        // Serialize payload into contiguous buffer for single-pass FNV-1a checksum & linear write.
        std::vector<uint8_t> payload;
        serialize_payload(blob, payload);

        PfxFileHeader hdr{};
        hdr.magic             = kPfxMagic;
        hdr.version           = kPfxVersion;
        hdr.model_fingerprint = blob.model_fingerprint;
        hdr.token_hash        = compute_token_prefix_hash(blob.tokens.data(), blob.tokens.size());
        hdr.payload_bytes     = uint64_t(payload.size());
        hdr.payload_checksum  = fnv1a_64(payload.data(), payload.size());
        hdr.n_tokens          = uint32_t(blob.tokens.size());
        hdr.n_layers          = blob.n_layers;
        hdr.window_len        = blob.window_len;
        hdr.head_dim          = blob.head_dim;
        hdr.idx_dim           = blob.idx_dim;
        hdr.dspark_blocks     = blob.dspark_blocks;
        hdr.dspark_seeded_len = blob.dspark_seeded_len;
        hdr.flags             = 0u;
        hdr.reserved          = 0ull;

        const std::string tmp_path = path + ".tmp." + std::to_string(::getpid());
        const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;

        bool ok = write_all_fd(fd, &hdr, sizeof(hdr));
        if (ok && !payload.empty()) ok = write_all_fd(fd, payload.data(), payload.size());
        if (ok) {
            (void)::fdatasync(fd);
            if (fadvise_dontneed) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
        }
        ::close(fd);

        if (!ok) {
            ::unlink(tmp_path.c_str());
            return false;
        }
        if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }
        return true;
    }

    static std::shared_ptr<CompressedKvBlob> load_session_file(const std::string &path,
                                                               uint64_t expected_model_fp,
                                                               bool fadvise_dontneed) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return nullptr;

        auto finish_close = [&]() noexcept {
            if (fadvise_dontneed) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            ::close(fd);
        };

        PfxFileHeader hdr{};
        if (!read_all_fd(fd, &hdr, sizeof(hdr))) {
            finish_close();
            return nullptr;
        }
        if (hdr.magic != kPfxMagic || hdr.version != kPfxVersion) {
            finish_close();
            return nullptr;
        }
        if (expected_model_fp != 0ull && hdr.model_fingerprint != expected_model_fp) {
            finish_close();
            return nullptr;
        }

        std::vector<uint8_t> payload(size_t(hdr.payload_bytes));
        if (hdr.payload_bytes > 0ull && !read_all_fd(fd, payload.data(), payload.size())) {
            finish_close();
            return nullptr;
        }
        finish_close();

        if (fnv1a_64(payload.data(), payload.size()) != hdr.payload_checksum) {
            return nullptr;
        }

        auto blob = std::make_shared<CompressedKvBlob>();
        if (!deserialize_payload(hdr, payload, *blob)) {
            return nullptr;
        }
        if (compute_token_prefix_hash(blob->tokens.data(), blob->tokens.size()) != hdr.token_hash) {
            return nullptr;
        }
        if (!blob->valid_row_strides()) {
            return nullptr;
        }
        return blob;
    }

    size_t ram_slots() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    size_t ram_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return ram_bytes_;
    }

    size_t nvme_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t total = 0u;
        for (const auto &kv : nvme_index_) total += kv.second.size();
        return total;
    }

    PrefixStoreStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    struct Key {
        uint64_t tok_hash;
        uint32_t n_tokens;
        bool operator==(const Key &o) const noexcept {
            return tok_hash == o.tok_hash && n_tokens == o.n_tokens;
        }
    };

    struct KeyHash {
        size_t operator()(const Key &k) const noexcept {
            return size_t(k.tok_hash ^ (uint64_t(k.n_tokens) * 0x9E3779B97F4A7C15ull));
        }
    };

    struct RamEntry {
        Key key;
        std::shared_ptr<CompressedKvBlob> blob;
        size_t bytes = 0u;
    };

    static bool write_all_fd(int fd, const void *buf, size_t n) noexcept {
        const auto *p = static_cast<const uint8_t *>(buf);
        size_t off = 0u;
        while (off < n) {
            const ssize_t w = ::write(fd, p + off, n - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            off += size_t(w);
        }
        return true;
    }

    static bool read_all_fd(int fd, void *buf, size_t n) noexcept {
        auto *p = static_cast<uint8_t *>(buf);
        size_t off = 0u;
        while (off < n) {
            const ssize_t r = ::read(fd, p + off, n - off);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            off += size_t(r);
        }
        return true;
    }

    static void append_bytes(std::vector<uint8_t> &dst, const void *src, size_t n) {
        if (n == 0u) return;
        const size_t old = dst.size();
        dst.resize(old + n);
        std::memcpy(dst.data() + old, src, n);
    }

    static void append_u64(std::vector<uint8_t> &dst, uint64_t v) {
        append_bytes(dst, &v, sizeof(v));
    }

    static void serialize_payload(const CompressedKvBlob &blob, std::vector<uint8_t> &out) {
        const size_t est = blob.memory_bytes() + (size_t(blob.n_layers) * 4u + blob.dspark_blocks + 2u) * 8u;
        out.clear();
        out.reserve(est);
        append_bytes(out, blob.tokens.data(), blob.tokens.size() * sizeof(int32_t));
        for (uint32_t l = 0u; l < blob.n_layers; ++l) {
            const uint64_t wb = uint64_t(blob.win_ring[l].size()) * sizeof(uint16_t);
            append_u64(out, wb);
            append_bytes(out, blob.win_ring[l].data(), size_t(wb));

            const uint64_t cb = uint64_t(blob.ckv_fp4[l].size());
            append_u64(out, cb);
            append_bytes(out, blob.ckv_fp4[l].data(), size_t(cb));

            const uint64_t ib = uint64_t(blob.ik_fp4p[l].size());
            append_u64(out, ib);
            append_bytes(out, blob.ik_fp4p[l].data(), size_t(ib));

            const uint64_t sb = uint64_t(blob.cmp_state[l].size()) * sizeof(float);
            append_u64(out, sb);
            append_bytes(out, blob.cmp_state[l].data(), size_t(sb));
        }
        for (uint32_t b = 0u; b < blob.dspark_blocks; ++b) {
            const uint64_t db = uint64_t(blob.dspark_ring[b].size()) * sizeof(uint16_t);
            append_u64(out, db);
            append_bytes(out, blob.dspark_ring[b].data(), size_t(db));
        }
    }

    static bool deserialize_payload(const PfxFileHeader &hdr,
                                    const std::vector<uint8_t> &in,
                                    CompressedKvBlob &blob) {
        size_t off = 0u;
        auto read_raw = [&](void *dst, size_t n) noexcept -> bool {
            if (n > in.size() - off) return false;
            if (n > 0u) std::memcpy(dst, in.data() + off, n);
            off += n;
            return true;
        };
        auto read_u64 = [&](uint64_t &v) noexcept -> bool {
            return read_raw(&v, sizeof(v));
        };

        blob.model_fingerprint = hdr.model_fingerprint;
        blob.n_layers          = hdr.n_layers;
        blob.window_len        = hdr.window_len;
        blob.head_dim          = hdr.head_dim;
        blob.idx_dim           = hdr.idx_dim;
        blob.dspark_blocks     = hdr.dspark_blocks;
        blob.dspark_seeded_len = hdr.dspark_seeded_len;

        blob.tokens.resize(hdr.n_tokens);
        if (!read_raw(blob.tokens.data(), size_t(hdr.n_tokens) * sizeof(int32_t))) return false;

        blob.win_ring.resize(hdr.n_layers);
        blob.ckv_fp4.resize(hdr.n_layers);
        blob.ik_fp4p.resize(hdr.n_layers);
        blob.cmp_state.resize(hdr.n_layers);
        for (uint32_t l = 0u; l < hdr.n_layers; ++l) {
            uint64_t wb = 0ull, cb = 0ull, ib = 0ull, sb = 0ull;
            if (!read_u64(wb) || (wb % sizeof(uint16_t)) != 0u) return false;
            blob.win_ring[l].resize(size_t(wb / sizeof(uint16_t)));
            if (!read_raw(blob.win_ring[l].data(), size_t(wb))) return false;

            if (!read_u64(cb) || (cb % kKvFp4RowBytes) != 0u) return false;
            blob.ckv_fp4[l].resize(size_t(cb));
            if (!read_raw(blob.ckv_fp4[l].data(), size_t(cb))) return false;

            if (!read_u64(ib) || (ib % kKvFp4pRowBytes) != 0u) return false;
            blob.ik_fp4p[l].resize(size_t(ib));
            if (!read_raw(blob.ik_fp4p[l].data(), size_t(ib))) return false;

            if (!read_u64(sb) || (sb % sizeof(float)) != 0u) return false;
            blob.cmp_state[l].resize(size_t(sb / sizeof(float)));
            if (!read_raw(blob.cmp_state[l].data(), size_t(sb))) return false;
        }

        blob.dspark_ring.resize(hdr.dspark_blocks);
        for (uint32_t b = 0u; b < hdr.dspark_blocks; ++b) {
            uint64_t db = 0ull;
            if (!read_u64(db) || (db % sizeof(uint16_t)) != 0u) return false;
            blob.dspark_ring[b].resize(size_t(db / sizeof(uint16_t)));
            if (!read_raw(blob.dspark_ring[b].data(), size_t(db))) return false;
        }
        return off == in.size();
    }

    std::string make_nvme_path(uint64_t model_fp, uint64_t tok_hash, uint32_t n_tokens) const {
        char name[96];
        std::snprintf(name, sizeof(name), "%016llx_%016llx_%u.pfx",
                      static_cast<unsigned long long>(model_fp),
                      static_cast<unsigned long long>(tok_hash),
                      n_tokens);
        return (std::filesystem::path(cfg_.nvme_dir) / name).string();
    }

    void persist_to_nvme_locked(const CompressedKvBlob &blob, uint64_t tok_hash) {
        const uint32_t len = uint32_t(blob.tokens.size());
        const std::string path = make_nvme_path(blob.model_fingerprint, tok_hash, len);
        if (save_session_file(path, blob, cfg_.enable_fadvise_dontneed)) {
            nvme_index_[len][tok_hash] = path;
        }
    }

    void evict_if_needed_locked() {
        while (!lru_.empty() &&
               (lru_.size() > cfg_.max_ram_slots ||
                (cfg_.max_ram_bytes > 0u && ram_bytes_ > cfg_.max_ram_bytes && lru_.size() > 1u))) {
            const RamEntry victim = std::move(lru_.back());
            lru_.pop_back();
            ram_map_.erase(victim.key);
            ram_bytes_ -= victim.bytes;
            ++stats_.evictions;
            if (cfg_.spill_evicted_to_nvme && !cfg_.nvme_dir.empty() && victim.blob) {
                persist_to_nvme_locked(*victim.blob, victim.key.tok_hash);
                ++stats_.nvme_spills;
            }
        }
    }

    void scan_nvme_index_locked() {
        nvme_index_.clear();
        std::error_code ec;
        if (!std::filesystem::exists(cfg_.nvme_dir, ec)) return;
        for (const auto &entry : std::filesystem::directory_iterator(cfg_.nvme_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() != ".pfx") continue;
            const std::string path = entry.path().string();
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            PfxFileHeader hdr{};
            const bool ok = read_all_fd(fd, &hdr, sizeof(hdr));
            if (cfg_.enable_fadvise_dontneed) {
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            ::close(fd);
            if (!ok || hdr.magic != kPfxMagic || hdr.version != kPfxVersion) continue;
            if (cfg_.model_fingerprint != 0ull && hdr.model_fingerprint != cfg_.model_fingerprint) continue;
            nvme_index_[hdr.n_tokens][hdr.token_hash] = path;
        }
    }

    PrefixStoreConfig cfg_;
    mutable std::mutex mu_;
    std::list<RamEntry> lru_;
    std::unordered_map<Key, std::list<RamEntry>::iterator, KeyHash> ram_map_;
    size_t ram_bytes_ = 0u;
    std::map<uint32_t, std::unordered_map<uint64_t, std::string>> nvme_index_;
    PrefixStoreStats stats_;
};

} // namespace moduqb2
