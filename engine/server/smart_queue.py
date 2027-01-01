#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ModuQB2 M6 Production Multi-Tenant SmartQueue (4-Lane Continuous Batching B=1..16)
and Live 5-Tier QuietBox 2 Telemetry Collector & Embedded Dashboard.
"""
from __future__ import annotations

import collections
import enum
import hashlib
import os
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence


class QueueLane(enum.IntEnum):
    INTERACTIVE   = 0  # Short low-latency interactive requests (highest priority)
    SPEC_BATCH    = 1  # Continuous batching B=1..16 with shared prefix grouping
    LONG_PREFILL  = 2  # Long-context prompts (> long_prompt_thresh) with chunked interleaving
    PREFIX_WARMUP = 3  # Background NVMe *.pfx / RAM prefix cache warm-up


@dataclass
class SlotLease:
    req_id: str
    lane: QueueLane
    slot_id: int
    prompt_len: int
    prefix_hash: str
    enqueued_at: float
    acquired_at: float
    prefix_hit: bool = False
    completed_tokens: int = 0
    prefill_ms: float = 0.0
    decode_tps: float = 0.0


@dataclass
class _Waiter:
    req_id: str
    lane: QueueLane
    prompt_len: int
    prefix_hash: str
    enqueued_at: float
    seq: int
    event: threading.Event = field(default_factory=threading.Event)
    slot_id: int = -1
    cancelled: bool = False


class SmartQueue:
    """4-Lane Priority Scheduler & Continuous Batching (B=1..16) Slot Manager.

    Guarantees:
      - Priority ordering across INTERACTIVE -> SPEC_BATCH -> LONG_PREFILL -> PREFIX_WARMUP
      - Anti-starvation aging (aged waiting requests automatically promote)
      - Slot-aliased KV prefix affinity tracking (records shared prefix hits across tenants)
      - Strict zero-leak slot reclamation via context-managed `acquire(...)`
    """

    def __init__(
        self,
        *,
        max_batch_slots: int = 16,
        long_prompt_thresh: int = 2048,
        aging_boost_per_sec: float = 0.35,
    ) -> None:
        self.max_batch_slots = max(1, min(int(max_batch_slots), 16))
        self.long_prompt_thresh = max(64, int(long_prompt_thresh))
        self.aging_boost_per_sec = max(0.0, float(aging_boost_per_sec))

        self._cv = threading.Condition()
        self._free_slots: list[int] = list(range(self.max_batch_slots))
        self._active: dict[int, SlotLease] = {}
        self._waiters: list[_Waiter] = []
        self._seq = 0

        # Prefix affinity LRU (tracks known warmed/active prompt prefix hashes)
        self._known_prefixes: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._max_prefix_entries = 256

        # Live telemetry counters
        self._completed_total = 0
        self._prefix_hits = 0
        self._lane_completed = {lane.name: 0 for lane in QueueLane}
        self._recent_ttft_ms: collections.deque[float] = collections.deque(maxlen=128)
        self._recent_tps: collections.deque[float] = collections.deque(maxlen=128)
        self._started_at = time.time()

    @staticmethod
    def prefix_fingerprint(prompt_ids: Sequence[int], window: int = 128) -> str:
        n = min(len(prompt_ids), window)
        h = hashlib.blake2b(digest_size=8)
        for tid in prompt_ids[:n]:
            h.update(int(tid).to_bytes(4, "little", signed=True))
        return h.hexdigest()

    def classify_lane(self, prompt_len: int, *, lane_hint: str | None = None, is_warmup: bool = False) -> QueueLane:
        if is_warmup or (lane_hint and lane_hint.lower() in ("warmup", "prefix_warmup")):
            return QueueLane.PREFIX_WARMUP
        if lane_hint:
            lh = lane_hint.lower()
            if lh == "interactive":
                return QueueLane.INTERACTIVE
            if lh in ("batch", "spec_batch"):
                return QueueLane.SPEC_BATCH
            if lh in ("long", "long_prefill"):
                return QueueLane.LONG_PREFILL
        if prompt_len > self.long_prompt_thresh:
            return QueueLane.LONG_PREFILL
        with self._cv:
            if len(self._active) >= 2:
                return QueueLane.SPEC_BATCH
        return QueueLane.INTERACTIVE

    def _effective_score(self, w: _Waiter, now: float) -> tuple[float, int]:
        # Lower score is dispatched first; aging reduces effective lane rank to prevent starvation.
        age_s = max(0.0, now - w.enqueued_at)
        prefix_bonus = 0.25 if w.prefix_hash in self._known_prefixes else 0.0
        eff = float(int(w.lane)) - age_s * self.aging_boost_per_sec - prefix_bonus
        return (eff, w.seq)

    def _dispatch_locked(self) -> None:
        now = time.monotonic()
        while self._free_slots and self._waiters:
            self._waiters.sort(key=lambda w: self._effective_score(w, now))
            w = self._waiters.pop(0)
            if w.cancelled:
                continue
            slot_id = self._free_slots.pop(0)
            w.slot_id = slot_id
            hit = w.prefix_hash in self._known_prefixes
            if hit:
                self._known_prefixes.move_to_end(w.prefix_hash)
                self._prefix_hits += 1
            else:
                self._known_prefixes[w.prefix_hash] = w.prompt_len
                if len(self._known_prefixes) > self._max_prefix_entries:
                    self._known_prefixes.popitem(last=False)
            self._active[slot_id] = SlotLease(
                req_id=w.req_id,
                lane=w.lane,
                slot_id=slot_id,
                prompt_len=w.prompt_len,
                prefix_hash=w.prefix_hash,
                enqueued_at=w.enqueued_at,
                acquired_at=now,
                prefix_hit=hit,
            )
            w.event.set()

    @contextmanager
    def acquire(
        self,
        req_id: str,
        prompt_ids: Sequence[int],
        *,
        lane_hint: str | None = None,
        is_warmup: bool = False,
        timeout_s: float = 120.0,
    ) -> Iterator[SlotLease]:
        lane = self.classify_lane(len(prompt_ids), lane_hint=lane_hint, is_warmup=is_warmup)
        pfx_hash = self.prefix_fingerprint(prompt_ids)
        now = time.monotonic()

        with self._cv:
            self._seq += 1
            w = _Waiter(
                req_id=req_id,
                lane=lane,
                prompt_len=len(prompt_ids),
                prefix_hash=pfx_hash,
                enqueued_at=now,
                seq=self._seq,
            )
            self._waiters.append(w)
            self._dispatch_locked()

        if not w.event.wait(timeout=timeout_s):
            with self._cv:
                w.cancelled = True
                if w in self._waiters:
                    self._waiters.remove(w)
                if w.slot_id >= 0:
                    self._active.pop(w.slot_id, None)
                    self._free_slots.append(w.slot_id)
                    self._free_slots.sort()
                    self._dispatch_locked()
            raise TimeoutError(f"SmartQueue slot timeout after {timeout_s:.1f}s (lane={lane.name})")

        with self._cv:
            lease = self._active[w.slot_id]

        try:
            yield lease
        finally:
            with self._cv:
                done_lease = self._active.pop(lease.slot_id, lease)
                self._completed_total += 1
                self._lane_completed[done_lease.lane.name] = self._lane_completed.get(done_lease.lane.name, 0) + 1
                if done_lease.prefill_ms > 0.0:
                    self._recent_ttft_ms.append(done_lease.prefill_ms)
                if done_lease.decode_tps > 0.0:
                    self._recent_tps.append(done_lease.decode_tps)
                self._free_slots.append(lease.slot_id)
                self._free_slots.sort()
                self._dispatch_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._cv:
            lane_waiting = {lane.name: 0 for lane in QueueLane}
            for w in self._waiters:
                if not w.cancelled:
                    lane_waiting[w.lane.name] += 1
            ttfts = sorted(self._recent_ttft_ms)
            tps_list = list(self._recent_tps)
            p50_ttft = ttfts[len(ttfts) // 2] if ttfts else 0.0
            p99_ttft = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.99))] if ttfts else 0.0
            avg_tps = (sum(tps_list) / len(tps_list)) if tps_list else 0.0
            peak_tps = max(tps_list) if tps_list else 0.0
            total_served = self._completed_total + len(self._active)
            return {
                "max_batch_slots": self.max_batch_slots,
                "active_slots": len(self._active),
                "free_slots": len(self._free_slots),
                "waiting_total": sum(lane_waiting.values()),
                "lane_waiting": lane_waiting,
                "lane_completed": dict(self._lane_completed),
                "completed_total": self._completed_total,
                "prefix_cache_entries": len(self._known_prefixes),
                "prefix_hits": self._prefix_hits,
                "prefix_hit_rate": round(self._prefix_hits / max(total_served, 1), 4),
                "ttft_p50_ms": round(p50_ttft, 2),
                "ttft_p99_ms": round(p99_ttft, 2),
                "decode_avg_tps": round(avg_tps, 2),
                "decode_peak_tps": round(peak_tps, 2),
                "uptime_s": round(time.time() - self._started_at, 1),
            }


def _read_ddr5_meminfo() -> dict[str, float]:
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fp:
            for line in fp:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1])  # KiB
    except OSError:
        return {"total_gib": 0.0, "available_gib": 0.0, "used_gib": 0.0, "cached_gib": 0.0}
    k = 1024.0 * 1024.0
    tot = info.get("MemTotal", 0) / k
    avail = info.get("MemAvailable", 0) / k
    cached = info.get("Cached", 0) / k
    return {
        "total_gib": round(tot, 2),
        "available_gib": round(avail, 2),
        "used_gib": round(max(0.0, tot - avail), 2),
        "cached_gib": round(cached, 2),
    }


def _read_nvme_usage(path: str = "/") -> dict[str, float]:
    try:
        du = shutil.disk_usage(path)
        g = 1024.0 ** 3
        return {
            "total_gib": round(du.total / g, 1),
            "used_gib": round(du.used / g, 1),
            "free_gib": round(du.free / g, 1),
        }
    except OSError:
        return {"total_gib": 0.0, "used_gib": 0.0, "free_gib": 0.0}


def collect_5tier_telemetry(
    thermal_sample: dict[str, Any],
    smart_queue: SmartQueue | None = None,
    *,
    model_name: str = "ModuQB2",
    max_ctx: int = 65536,
    nvme_path: str = "/",
) -> dict[str, Any]:
    """Assemble live 5-tier QuietBox 2 telemetry (backwards-compatible with top-level `chips`)."""
    load1, load5, load15 = (0.0, 0.0, 0.0)
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        pass
    chips_raw = thermal_sample.get("chips", [])
    chips_list = list(chips_raw.values()) if isinstance(chips_raw, dict) else list(chips_raw)
    max_asic_c = max((float(c.get("temp_c") or 0.0) for c in chips_list), default=0.0)
    tot_power_w = sum((float(c.get("power_w") or 0.0) for c in chips_list), 0.0)
    l2cpu_enabled = os.environ.get("MODUQB2_L2CPU_ENABLE", "0") == "1"

    out = dict(thermal_sample)
    out["model"] = model_name
    out["max_ctx"] = max_ctx
    out["tiers"] = {
        "tier0_blackhole": {
            "num_chips": len(chips_list),
            "max_temp_c": round(max_asic_c, 2),
            "total_power_w": round(tot_power_w, 1),
            "gddr6_total_gib": round(len(chips_list) * 31.875, 2),
            "erisc_ring_gb_s": 72.6 if len(chips_list) >= 4 else 0.0,
        },
        "tier1_x280": {
            "total_cores": len(chips_list) * 4,
            "policy": "ON_DEMAND" if l2cpu_enabled else "CLOCK_GATED",
            "vlen_bits": 512,
        },
        "tier2_zen5_cpu": {
            "tctl_c": thermal_sample.get("cpu_tctl_c"),
            "cpus": os.cpu_count() or 0,
            "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        },
        "tier3_host_ddr5": _read_ddr5_meminfo(),
        "tier4_nvme_ssd": _read_nvme_usage(nvme_path),
    }
    if smart_queue is not None:
        out["smart_queue"] = smart_queue.snapshot()
    return out


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ModuQB2 — Live 5-Tier QuietBox 2 Telemetry</title>
<style>
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0d1117; color: #e6edf3; margin: 24px; }
  h1 { color: #58a6ff; margin-bottom: 4px; }
  .sub { color: #8b949e; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: #79c0ff; text-transform: uppercase; }
  .kv { display: flex; justify-content: space-between; padding: 3px 0; font-size: 13px; border-bottom: 1px solid #21262d; }
  .val { color: #3fb950; font-weight: bold; }
  .warn { color: #d29922; }
  .hot { color: #f85149; }
</style>
</head>
<body>
<h1>ModuQB2 — 5-Tier QuietBox 2 Telemetry Dashboard</h1>
<div class="sub" id="hdr">Polling /v1/telemetry ...</div>
<div class="grid" id="cards"></div>
<script>
async function refresh() {
  try {
    const r = await fetch('/v1/telemetry');
    const d = await r.json();
    const t = d.tiers || {};
    const q = d.smart_queue || {};
    document.getElementById('hdr').textContent =
      `Model: ${d.model || 'ModuQB2'} | Max Ctx: ${d.max_ctx || 0} | Updated: ${new Date().toLocaleTimeString()}`;
    const chipArr = Array.isArray(d.chips) ? d.chips : Object.entries(d.chips || {}).map(([id, c]) => ({chip: id, ...c}));
    const chipRows = chipArr.map((c, idx) => {
      const id = c.chip ?? c.id ?? idx;
      const cls = (c.temp_c || 0) >= 80 ? 'hot' : ((c.temp_c || 0) >= 70 ? 'warn' : 'val');
      return `<div class="kv"><span>ASIC ${id}</span><span class="${cls}">${(c.temp_c||0).toFixed(1)} C | ${c.aiclk_mhz||0} MHz | ${(c.power_w||0).toFixed(1)} W</span></div>`;
    }).join('');
    document.getElementById('cards').innerHTML = `
      <div class="card"><h2>Tier 0 · 4× Blackhole Tensix &amp; 400G Ring</h2>
        ${chipRows}
        <div class="kv"><span>Total Power</span><span class="val">${(t.tier0_blackhole||{}).total_power_w || 0} W</span></div>
        <div class="kv"><span>ERISC1 Ring</span><span class="val">${(t.tier0_blackhole||{}).erisc_ring_gb_s || 0} GB/s</span></div>
      </div>
      <div class="card"><h2>Tier 1 &amp; 2 · 16× X280 RVV &amp; Zen 5 CPU</h2>
        <div class="kv"><span>X280 Cores</span><span class="val">${(t.tier1_x280||{}).total_cores || 0} (${(t.tier1_x280||{}).policy || 'OFF'})</span></div>
        <div class="kv"><span>Zen 5 Tctl</span><span class="val">${(t.tier2_zen5_cpu||{}).tctl_c ?? 'n/a'} C</span></div>
        <div class="kv"><span>Load Avg</span><span class="val">${((t.tier2_zen5_cpu||{}).load_avg || []).join(' / ')}</span></div>
      </div>
      <div class="card"><h2>Tier 3 &amp; 4 · Host DDR5 &amp; NVMe SSD</h2>
        <div class="kv"><span>DDR5 Used / Total</span><span class="val">${(t.tier3_host_ddr5||{}).used_gib || 0} / ${(t.tier3_host_ddr5||{}).total_gib || 0} GiB</span></div>
        <div class="kv"><span>DDR5 Cached</span><span class="val">${(t.tier3_host_ddr5||{}).cached_gib || 0} GiB</span></div>
        <div class="kv"><span>NVMe Free / Total</span><span class="val">${(t.tier4_nvme_ssd||{}).free_gib || 0} / ${(t.tier4_nvme_ssd||{}).total_gib || 0} GiB</span></div>
      </div>
      <div class="card"><h2>SmartQueue · 4-Lane Continuous Batching</h2>
        <div class="kv"><span>Active / Max Slots</span><span class="val">${q.active_slots || 0} / ${q.max_batch_slots || 16}</span></div>
        <div class="kv"><span>Completed / Prefix Hit</span><span class="val">${q.completed_total || 0} (${((q.prefix_hit_rate||0)*100).toFixed(1)}%)</span></div>
        <div class="kv"><span>Decode Avg / Peak</span><span class="val">${q.decode_avg_tps || 0} / ${q.decode_peak_tps || 0} tok/s</span></div>
        <div class="kv"><span>TTFT p50 / p99</span><span class="val">${q.ttft_p50_ms || 0} / ${q.ttft_p99_ms || 0} ms</span></div>
      </div>`;
  } catch (e) {
    document.getElementById('hdr').textContent = 'Telemetry poll error: ' + e;
  }
}
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""
