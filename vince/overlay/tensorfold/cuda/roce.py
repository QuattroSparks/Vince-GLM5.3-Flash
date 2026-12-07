"""One-shot RoCE all-gather for two DGX Sparks: b12x's "RoCEnante" transport (https://github.com/local-inference-lab/b12x,
Apache License 2.0; the C proxy is theirs, roce_proxy.c; the GPU side is roce.cu, rewritten from their CuTe kernel).

A decode round's all-gathers are small (a verify window's partials: rows x 4,096 fp32) and NCCL spends most of each
in fixed latency (~30-50 us). Here the GB10 GPU writes its shard into pinned host memory the ConnectX-7 RDMA-writes
to the peer, and reads the peer's shard from its own pinned memory in place: one kernel, no NCCL proxy handoff.
``RoceComm`` sends gathers of up to ``max_bytes`` a rank this way and the rest through NCCL, with the same output
layout (rank order), the same bits, and a device-side epoch so CUDA graphs replay it.

TF_ROCE_RING=1 (four Sparks cabled as a ring in rank order, each to its two neighbours only; scripts/nodes.sh sets
it): each rank writes its shard to its neighbours, and the neighbours' proxies relay it to the rank across the ring,
half its stripes each way (roce_proxy.c's roce_set_ring); the GPU side and the bits are unchanged.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
from functools import lru_cache
from pathlib import Path

import torch

_SOURCE = Path(__file__).with_name("roce_proxy.c")
_LOCK = threading.Lock()
SLOT_ALIGN = 4096
PACK = 16
THREADS = 512
BLOCKS = 8                               # the largest grid; smaller shards launch fewer (power-of-two) blocks
SPIN_LIMIT = 20_000_000                  # flag polls (~1 us each) before a wait poisons the runtime: ~20 s


def dec_bf16_wire() -> bool:
    """TF_GLM_DEC_PARTIALS=bf16 (default): send bf16 partials over decode RoCE (2x smaller wire payloads, matching
    prefill TF_GLM_PROMPT_PARTIALS=bf16); fp32 keeps v2.9 exact fp32 wire partials."""
    return (os.environ.get("TF_GLM_DEC_PARTIALS", "bf16") or "bf16").strip().lower() == "bf16"

def spin_limit() -> int:
    """TF_ROCE_WAIT_S: how long a GPU wait for the peer's shard may take before it poisons the runtime (default 20 s;
    graphs keep the value they were captured with)."""

    value = os.environ.get("TF_ROCE_WAIT_S", "").strip()
    if not value:
        return SPIN_LIMIT
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if not 1 <= seconds <= 3600:
        raise ValueError(f"TF_ROCE_WAIT_S: 1 to 3600 seconds, not {value!r}")
    return int(seconds * 1_000_000)


def _cache_dir() -> Path:
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "tensorfold")
    return Path(root) / "roce"


@lru_cache(maxsize=1)
def proxy_library() -> ctypes.CDLL:
    """Build roce_proxy.c with the host C compiler and libibverbs once per source hash, and bind it."""

    with _LOCK:
        source = _SOURCE.read_bytes()
        target = _cache_dir() / f"roce_proxy-{hashlib.sha256(source).hexdigest()[:16]}.so"
        if not target.exists():
            cc = next((c for c in (os.environ.get("CC"), "gcc", "cc", "clang") if c and shutil.which(c)), None)
            if cc is None:
                raise RuntimeError("the RoCE all-gather needs a C compiler and libibverbs headers")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.{os.getpid()}")
            cmd = [cc, "-O3", "-std=gnu11", "-shared", "-fPIC", "-o", str(tmp), str(_SOURCE), "-libverbs", "-lpthread"]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError("building the RoCE proxy failed: " + " ".join(cmd) + "\n" + done.stderr)
            os.replace(tmp, target)
        lib = ctypes.CDLL(str(target), use_errno=True)
    u64, p, i = ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int
    for name, res, args in (
            ("roce_abi_version", i, []), ("roce_layout", i, [i, u64, ctypes.POINTER(u64)]),
            ("roce_blob_bytes", u64, []),
            ("roce_create", p, [i, i, ctypes.POINTER(ctypes.c_char_p), i, ctypes.POINTER(i), i, p, u64, u64,
                                ctypes.c_char_p, u64]),
            ("roce_set_routes", i, [p, i, i, ctypes.POINTER(i), ctypes.POINTER(i), i]), ("roce_set_ring", i, [p]),
            ("roce_local_blob", i, [p, p, u64]), ("roce_connect", i, [p, p, u64]), ("roce_start", i, [p]),
            ("roce_stop", None, [p]), ("roce_failed", i, [p]), ("roce_error", ctypes.c_char_p, [p]),
            ("roce_stat", u64, [p, i]), ("roce_hca_stat", u64, [p, i, i]), ("roce_destroy", None, [p])):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    if lib.roce_abi_version() != 7:
        raise RuntimeError("unexpected RoCE proxy ABI version")
    return lib


@lru_cache(maxsize=1)
def _ext():
    from tensorfold.cuda.build import load

    here = Path(__file__).parent
    return load(name="tensorfold_roce_v3", sources=[str(here / "roce.cpp"), str(here / "roce.cu")],
                extra_cuda_cflags=["-O3"], verbose=False)


MAX_HCAS = 4                             # roce_proxy.c's ROCE_MAX_HCAS
_SYS = Path("/sys/class/infiniband")


def _hcas(world: int = 2) -> list[str]:
    """The HCAs the transport uses: TF_ROCE_HCA (or NCCL_IB_HCA), else every ACTIVE one; two ranks take the first
    two (their one cable's rails), more ranks up to four (a triangle's two rails a peer)."""

    raw = os.environ.get("TF_ROCE_HCA") or os.environ.get("NCCL_IB_HCA") or ""
    names = [x.strip().lstrip("=^").split(":")[0] for x in raw.split(",") if x.strip()]
    if not names:
        names = [d.name for d in sorted(_SYS.glob("*")) if "ACTIVE" in (d / "ports/1/state").read_text()]
    return names[:2] if world == 2 else names[:MAX_HCAS]


def _ipv4_gid(hca: str) -> tuple[int, int, int] | None:
    """(GID index, IPv4 as an int, prefix length) of ``hca``'s first RoCE v2 IPv4 GID (sysfs and ``ip``), or None."""

    import ipaddress

    port = _SYS / hca / "ports" / "1"
    entries = []
    for path in (port / "gids").glob("*"):
        try:
            gid = path.read_text().strip()
            kind = (port / "gid_attrs" / "types" / path.name).read_text().strip()
        except OSError:
            continue
        if "v2" not in kind.lower() or not gid.replace(":", "").lower().startswith("0" * 20 + "ffff"):
            continue
        raw = bytes.fromhex(gid.replace(":", ""))
        if raw == bytes(16):
            continue
        entries.append((int(path.name), int(ipaddress.IPv4Address(raw[12:])), path))
    if not entries:
        return None
    index, ip, path = min(entries)
    prefix = 24
    try:
        dev = (port / "gid_attrs" / "ndevs" / path.name).read_text().strip()
        out = subprocess.run(["ip", "-o", "-4", "addr", "show", "dev", dev], capture_output=True, text=True).stdout
        for word in out.split():
            if "/" in word and word.split("/")[0] == str(ipaddress.IPv4Address(ip)):
                prefix = int(word.split("/")[1])
    except (OSError, ValueError):
        pass
    return index, ip, prefix


def plan_routes(addrs: list[list[tuple[int, int] | None]], ring: bool = False) -> tuple[dict, int]:
    """Every rank's (IPv4, prefix) a listed HCA (None: unknown) -> ({(rank, peer): [(local HCA, peer HCA), ...]},
    stripes a peer). HCAs pair when they share a subnet, each HCA once a peer, in name order on both sides (so the
    two ends of a pair list the same pairs mirrored); every pair of ranks gets the fewest stripes any pair has,
    which must be at least one. ``ring`` (four ranks cabled in rank order): the ranks across the ring (rank and
    rank + 2) need no path; every neighbour does, and the routes leave the across pairs out."""

    world = len(addrs)
    across = (lambda r, p: ring and world == 4 and (p - r) % world == 2)

    def net(a):
        return None if a is None else (a[0] >> (32 - a[1]) if a[1] else 0, a[1])

    pairs: dict = {}
    for r in range(world):
        for p in range(world):
            if p == r:
                continue
            used, got = set(), []
            for h, a in enumerate(addrs[r]):
                for rh, b in enumerate(addrs[p]):
                    if rh not in used and net(a) is not None and net(a) == net(b):
                        used.add(rh)
                        got.append((h, rh))
                        break
            pairs[(r, p)] = got
    if world < 2:
        return pairs, 0
    if ring and world != 4:
        raise RuntimeError(f"RoCE: TF_ROCE_RING needs four ranks, not {world}")
    pairs = {k: v for k, v in pairs.items() if not across(*k)}
    least = min(len(v) for v in pairs.values())
    if least == 0:
        missing = ", ".join(f"{r}-{p}" for (r, p), v in sorted(pairs.items()) if not v and r < p)
        raise RuntimeError(f"RoCE: no HCA of rank(s) {missing} shares a subnet with the peer's: every pair of ranks "
                           "needs a direct path (a cable or a switch), or with TF_ROCE_RING=1 every neighbour of a "
                           "ring of four in rank order")
    return {k: v[:least] for k, v in pairs.items()}, least



class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int), ("location", _CUmemLocation),
                ("win32HandleMetaData", ctypes.c_void_p), ("allocFlags", _CUmemAllocFlags)]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


class HostNumaRegion:
    """Host-NUMA pinned virtual-memory region (cuMemCreate HOST_NUMA) accessible by CPU, GPU (236 vs 178 GB/s on GB10),
    and ConnectX-7 RDMA (ibv_reg_mr). Falls back to torch.zeros(..., pin_memory=True) if disabled or unavailable."""

    def __init__(self, nbytes: int, *, numa_id: int = 0) -> None:
        self._nbytes = int(nbytes)
        self._fallback = None
        self._libcuda = None
        self._va = 0
        self._hdl = 0
        self._alloc_size = 0
        self.is_host_numa = False

        use_numa = os.environ.get("TF_ROCE_HOST_NUMA", "1").strip() != "0"
        if use_numa:
            try:
                torch.cuda.init()
                dev = torch.cuda.current_device()
                lib = ctypes.CDLL("libcuda.so.1")
                prop = _CUmemAllocationProp()
                prop.type = 1                    # CU_MEM_ALLOCATION_TYPE_PINNED
                prop.location.type = 3           # CU_MEM_LOCATION_TYPE_HOST_NUMA
                prop.location.id = int(numa_id)
                gran = ctypes.c_size_t(0)
                rc = lib.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), ctypes.c_int(0))
                if rc != 0 or gran.value == 0:
                    raise RuntimeError(f"cuMemGetAllocationGranularity rc={rc}")
                sz = -(-self._nbytes // gran.value) * gran.value
                hdl = ctypes.c_uint64(0)
                rc = lib.cuMemCreate(ctypes.byref(hdl), ctypes.c_size_t(sz), ctypes.byref(prop), ctypes.c_uint64(0))
                if rc != 0:
                    raise RuntimeError(f"cuMemCreate rc={rc}")
                va = ctypes.c_uint64(0)
                rc = lib.cuMemAddressReserve(ctypes.byref(va), ctypes.c_size_t(sz), ctypes.c_size_t(0),
                                             ctypes.c_uint64(0), ctypes.c_uint64(0))
                if rc != 0:
                    lib.cuMemRelease(hdl)
                    raise RuntimeError(f"cuMemAddressReserve rc={rc}")
                rc = lib.cuMemMap(va, ctypes.c_size_t(sz), ctypes.c_size_t(0), hdl, ctypes.c_uint64(0))
                if rc != 0:
                    lib.cuMemAddressFree(va, ctypes.c_size_t(sz))
                    lib.cuMemRelease(hdl)
                    raise RuntimeError(f"cuMemMap rc={rc}")
                acc = (_CUmemAccessDesc * 2)()
                acc[0].location.type = 1         # CU_MEM_LOCATION_TYPE_DEVICE
                acc[0].location.id = int(dev)
                acc[0].flags = 3                 # CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                acc[1].location.type = 3         # CU_MEM_LOCATION_TYPE_HOST_NUMA
                acc[1].location.id = int(numa_id)
                acc[1].flags = 3
                rc = lib.cuMemSetAccess(va, ctypes.c_size_t(sz), acc, ctypes.c_size_t(2))
                if rc != 0:
                    lib.cuMemUnmap(va, ctypes.c_size_t(sz))
                    lib.cuMemAddressFree(va, ctypes.c_size_t(sz))
                    lib.cuMemRelease(hdl)
                    raise RuntimeError(f"cuMemSetAccess rc={rc}")
                ctypes.memset(ctypes.c_void_p(va.value), 0, sz)
                self._libcuda = lib
                self._va = int(va.value)
                self._hdl = int(hdl.value)
                self._alloc_size = int(sz)
                self.is_host_numa = True
                return
            except Exception as exc:
                print(f"[tensorfold] HostNumaRegion fallback to pin_memory ({self._nbytes} B): {exc}", flush=True)
        self._fallback = torch.zeros(self._nbytes, dtype=torch.uint8, pin_memory=True)

    def data_ptr(self) -> int:
        return self._va if self.is_host_numa else int(self._fallback.data_ptr())

    def numel(self) -> int:
        return self._nbytes

    def int32_view(self, byte_off: int, count: int):
        if self.is_host_numa:
            import numpy as np
            return np.ctypeslib.as_array((ctypes.c_int32 * count).from_address(self._va + byte_off))
        return self._fallback[byte_off:byte_off + 4 * count].view(torch.int32).numpy()

    def close(self) -> None:
        if self._libcuda is not None and self._va:
            lib = self._libcuda
            va, hdl, sz = ctypes.c_uint64(self._va), ctypes.c_uint64(self._hdl), ctypes.c_size_t(self._alloc_size)
            self._va = 0
            self._hdl = 0
            self._libcuda = None
            try:
                lib.cuMemUnmap(va, sz)
                lib.cuMemRelease(hdl)
                lib.cuMemAddressFree(va, sz)
            except Exception:
                pass
        self._fallback = None

    def __del__(self) -> None:
        try:
            if sys is not None and not sys.is_finalizing():
                self.close()
        except Exception:
            pass


class RoceGather:
    """One rank's side of the exchange: the pinned region, the proxy thread and the gather launches."""

    def __init__(self, comm, rank: int, world: int, max_bytes: int = 256 << 10) -> None:
        """Two ranks: every listed HCA to the peer's of the same index (b12x's striping), GID index TF_ROCE_GID_INDEX
        (or NCCL_IB_GID_INDEX, 3). More ranks: each HCA's own RoCE v2 IPv4 GID (unless TF_ROCE_GID_INDEX) and routes
        by subnet (``plan_routes``), so a triangle of direct cables reaches each peer over that pair's rails."""
        lib = proxy_library()
        self.lib, self.rank, self.world, self.max_bytes = lib, rank, world, int(max_bytes)
        self.ring = os.environ.get("TF_ROCE_RING", "0").strip() == "1"
        if self.ring and world != 4:
            raise ValueError(f"TF_ROCE_RING=1: a ring of four ranks, not {world}")
        self.slot_bytes = -(-self.max_bytes // SLOT_ALIGN) * SLOT_ALIGN
        out = (ctypes.c_uint64 * 7)()
        if lib.roce_layout(world, self.slot_bytes, out) != 0:
            raise ValueError(f"RoCE layout refused world {world}, slot {self.slot_bytes}")
        recv_off, flag_off, send_off, ctrl_off, total, self.flag_stride, self.slots = (int(v) for v in out)
        self.region = HostNumaRegion(total)   # flags and ctrl start at 0
        base = self.region.data_ptr()
        self.recv, self.flag, self.send, self.ctrl = base + recv_off, base + flag_off, base + send_off, base + ctrl_off
        self.ctrl_words = self.region.int32_view(ctrl_off, 8)
        self.classes = BLOCKS.bit_length()
        # epoch, stage arrivals and tail arrivals by power-of-two grid, poison, ready (poison + 1)
        self.counters = torch.zeros(3 + 2 * self.classes, dtype=torch.int32, device="cuda")
        self.hcas = _hcas(world)
        fixed = os.environ.get("TF_ROCE_GID_INDEX") or os.environ.get("NCCL_IB_GID_INDEX")
        found = [None] * len(self.hcas) if world == 2 else [_ipv4_gid(h) for h in self.hcas]
        if world == 2 or fixed:
            gids = [int(fixed or 3)] * len(self.hcas)
        else:
            gids = [f[0] if f is not None else 3 for f in found]
        self.addrs = [None if f is None else (f[1], f[2]) for f in found]
        tc = int(os.environ.get("NCCL_IB_TC", "0"), 0)
        names = (ctypes.c_char_p * len(self.hcas))(*[n.encode() for n in self.hcas])
        err = ctypes.create_string_buffer(512)
        self.ctx = lib.roce_create(world, rank, names, len(self.hcas), (ctypes.c_int * len(gids))(*gids), tc,
                                   ctypes.c_void_p(base), total, self.slot_bytes, err, len(err))
        failed = 0 if self.ctx else 1
        blob_len = int(lib.roce_blob_bytes())
        blob = ctypes.create_string_buffer(blob_len)
        if not failed and lib.roce_local_blob(self.ctx, blob, blob_len) != 0:
            failed = 1
        # every rank's verdict, geometry and connection blob through the existing communicator (more than two ranks:
        # each HCA's IPv4 and prefix too, for the routes)
        words = -(-blob_len // 4)
        extra = 0 if world == 2 else 2 * MAX_HCAS
        mine = torch.zeros(4 + extra + words, dtype=torch.int32)
        n_hca = len(self.hcas) if world == 2 else 0
        mine[:4] = torch.tensor([failed, n_hca, self.slot_bytes >> 12, self.flag_stride])
        if extra:                                        # (IPv4 as int32 bits, prefix) a slot; prefix -1: none
            mine[4:4 + extra] = torch.tensor([0, -1] * MAX_HCAS, dtype=torch.int32)
            for h, a in enumerate(self.addrs):
                if a is not None:
                    mine[4 + 2 * h] = a[0] - (1 << 32) if a[0] >= 1 << 31 else a[0]
                    mine[5 + 2 * h] = a[1]
        raw = torch.frombuffer(bytearray(blob.raw.ljust(words * 4, b"\0")), dtype=torch.int32)
        mine[4 + extra:] = raw
        got = torch.empty(world * mine.numel(), dtype=torch.int32, device="cuda")
        comm.all_gather(mine.cuda(), got)
        rows = got.view(world, -1).cpu()
        if int(rows[:, 0].sum()) or len(set(tuple(r[1:4].tolist()) for r in rows)) != 1:
            why = err.value.decode(errors="replace") if not self.ctx else "the ranks' RoCE geometry differs"
            self.close()
            raise RuntimeError(f"RoCE all-gather setup failed on some rank: {why}")
        self.n_flag = len(self.hcas)                     # stripes a peer: every HCA at two ranks
        if extra:
            addrs = [[None if int(r[5 + 2 * h]) < 0 else (int(r[4 + 2 * h]) & 0xFFFFFFFF, int(r[5 + 2 * h]))
                      for h in range(MAX_HCAS)] for r in rows]
            try:
                routes, self.n_flag = plan_routes(addrs, self.ring)
            except RuntimeError:
                self.close()
                raise
            for p in range(world):
                if p == rank or (rank, p) not in routes:
                    continue
                local, remote = zip(*routes[(rank, p)])
                n = len(local)
                if lib.roce_set_routes(self.ctx, p, n, (ctypes.c_int * n)(*local), (ctypes.c_int * n)(*remote),
                                       self.n_flag) != 0:
                    why = lib.roce_error(self.ctx).decode(errors="replace")
                    self.close()
                    raise RuntimeError(f"RoCE routes: {why}")
            if self.ring and lib.roce_set_ring(self.ctx) != 0:
                why = lib.roce_error(self.ctx).decode(errors="replace")
                self.close()
                raise RuntimeError(f"RoCE ring: {why}")
            self.routes = {p: routes[(rank, p)] for p in range(world) if (rank, p) in routes}
            self.across = [p for p in range(world) if p != rank and (rank, p) not in routes]
        blobs = b"".join(bytes(r[4 + extra:].numpy().tobytes())[:blob_len] for r in rows)
        self.spin = spin_limit()
        _ext()                      # its first build (tens of seconds) here, before the verdict all-gather below
        ok = lib.roce_connect(self.ctx, blobs, len(blobs)) == 0 and lib.roce_start(self.ctx) == 0
        verdict = torch.tensor([0 if ok else 1], dtype=torch.int32, device="cuda")
        both = torch.empty(world, dtype=torch.int32, device="cuda")
        comm.all_gather(verdict, both)
        if int(both.sum()):
            why = lib.roce_error(self.ctx).decode(errors="replace") if self.ctx else ""
            self.close()
            raise RuntimeError(f"RoCE all-gather could not connect: {why}")

    def fits(self, send: torch.Tensor) -> bool:
        n = send.numel() * send.element_size()
        return self.fits_bytes(n) and send.data_ptr() % PACK == 0 and send.is_contiguous()

    def fits_bytes(self, n: int) -> bool:
        """Whether a gather of ``n`` bytes a rank goes over RoCE (the same answer on every rank)."""
        return 0 < n <= self.max_bytes and n % PACK == 0

    def all_gather(self, send: torch.Tensor, recv: torch.Tensor) -> None:
        nbytes = send.numel() * send.element_size()
        packs = nbytes // PACK
        need = max(1, -(-packs // (2 * THREADS)))
        grid = min(1 << (need - 1).bit_length(), BLOCKS)
        klass = grid.bit_length() - 1
        c = self.counters.data_ptr()
        _ext().gather(send, recv, packs, nbytes, packs, self.recv, self.flag, self.send, self.ctrl, self.slot_bytes,
                      c, c + 4 * (1 + klass), c + 4 * (1 + self.classes + klass), c + 4 * (1 + 2 * self.classes),
                      self.spin, self.world, self.rank, self.slots, self.flag_stride, self.n_flag, grid, THREADS)
        if not torch.cuda.is_current_stream_capturing():
            self.check()

    def all_gather_hc_post(self, send: torch.Tensor, x: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> None:
        nbytes = send.numel() * send.element_size()
        use_bf16 = dec_bf16_wire() and send.shape[1] % 8 == 0 and x.data_ptr() % 16 == 0 and (nbytes // 2) % PACK == 0
        if use_bf16:
            wbytes = nbytes // 2
            wpacks = wbytes // PACK
            d_wp = send.shape[1] // 8
            need = max(1, -(-wpacks // (2 * THREADS)))
            grid = min(1 << (need - 1).bit_length(), BLOCKS)
            klass = grid.bit_length() - 1
            c = self.counters.data_ptr()
            _ext().gather_hc_post_bf16(send, x, post, comb, wpacks, wbytes, d_wp, self.recv, self.flag, self.send,
                                       self.ctrl, self.slot_bytes, c, c + 4 * (1 + klass),
                                       c + 4 * (1 + self.classes + klass), c + 4 * (1 + 2 * self.classes), self.spin,
                                       self.world, self.rank, self.slots, self.flag_stride, self.n_flag, grid, THREADS)
        else:
            packs = nbytes // PACK
            d_packs = send.shape[1] // 4
            need = max(1, -(-packs // (2 * THREADS)))
            grid = min(1 << (need - 1).bit_length(), BLOCKS)
            klass = grid.bit_length() - 1
            c = self.counters.data_ptr()
            _ext().gather_hc_post(send, x, post, comb, packs, nbytes, d_packs, self.recv, self.flag, self.send, self.ctrl,
                                  self.slot_bytes, c, c + 4 * (1 + klass), c + 4 * (1 + self.classes + klass),
                                  c + 4 * (1 + 2 * self.classes), self.spin, self.world, self.rank, self.slots,
                                  self.flag_stride, self.n_flag, grid, THREADS)
        if not torch.cuda.is_current_stream_capturing():
            self.check()

    def all_gather_sum_bf16(self, send: torch.Tensor, out: torch.Tensor) -> None:
        nbytes = send.numel() * send.element_size()
        use_bf16 = dec_bf16_wire() and out.data_ptr() % 16 == 0 and (nbytes // 2) % PACK == 0
        if use_bf16:
            wbytes = nbytes // 2
            wpacks = wbytes // PACK
            need = max(1, -(-wpacks // (2 * THREADS)))
            grid = min(1 << (need - 1).bit_length(), BLOCKS)
            klass = grid.bit_length() - 1
            c = self.counters.data_ptr()
            _ext().gather_sum_bf16_in16(send, out, wpacks, wbytes, self.recv, self.flag, self.send, self.ctrl,
                                        self.slot_bytes, c, c + 4 * (1 + klass), c + 4 * (1 + self.classes + klass),
                                        c + 4 * (1 + 2 * self.classes), self.spin, self.world, self.rank, self.slots,
                                        self.flag_stride, self.n_flag, grid, THREADS)
        else:
            packs = nbytes // PACK
            need = max(1, -(-packs // (2 * THREADS)))
            grid = min(1 << (need - 1).bit_length(), BLOCKS)
            klass = grid.bit_length() - 1
            c = self.counters.data_ptr()
            _ext().gather_sum_bf16(send, out, packs, nbytes, self.recv, self.flag, self.send, self.ctrl, self.slot_bytes,
                                   c, c + 4 * (1 + klass), c + 4 * (1 + self.classes + klass),
                                   c + 4 * (1 + 2 * self.classes), self.spin, self.world, self.rank, self.slots,
                                   self.flag_stride, self.n_flag, grid, THREADS)
        if not torch.cuda.is_current_stream_capturing():
            self.check()

    def check(self) -> None:
        """Raise if a wait timed out on the GPU or the proxy thread failed."""

        if self.ctrl_words[2] != 0 or (self.ctx and self.lib.roce_failed(self.ctx)):
            peer, hca = int(self.ctrl_words[3]), int(self.ctrl_words[7])
            why = self.lib.roce_error(self.ctx).decode(errors="replace") if self.ctx else ""
            raise RuntimeError(f"RoCE all-gather failed (sequence {int(self.ctrl_words[2])}, peer {peer}, hca {hca})"
                               f"{': ' + why if why else ''} [{self.stats()}]")

    def stats(self) -> str:
        """The proxy's counters, for a failure report: the doorbell against what was posted and completed."""

        if not self.ctx:
            return "no proxy"
        lib, c = self.lib, self.ctx
        hcas = " ".join(f"hca{h} completed {lib.roce_hca_stat(c, h, 0)} bytes {lib.roce_hca_stat(c, h, 1)}"
                        for h in range(len(self.hcas)))
        relayed = f", relayed {lib.roce_stat(c, 3)}" if self.ring else ""
        return (f"doorbell {int(self.ctrl_words[0])}, posted {lib.roce_stat(c, 0)}, completed {lib.roce_stat(c, 1)}, "
                f"last {lib.roce_stat(c, 2)}{relayed}; {hcas}; wait limit {self.spin / 1e6:g} s (TF_ROCE_WAIT_S)")

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.roce_stop(self.ctx)
            self.lib.roce_destroy(self.ctx)
            self.ctx = None
        if getattr(self, "region", None) is not None:
            self.region.close()
            self.region = None


class RoceComm:
    """NCCL with small all-gathers over RoCE: the same call, output layout and bits."""

    def __init__(self, nccl, rank: int, world: int, max_bytes: int | None = None) -> None:
        self.nccl, self.rank, self.world = nccl, rank, world
        limit = int(os.environ.get("TF_ROCE_MAX_KB", "256")) << 10 if max_bytes is None else max_bytes
        self.roce = RoceGather(nccl, rank, world, limit)
        self.small = self.large = 0
        self.settled = False

    def settle(self) -> None:
        """Startup is over on this rank (its engine is built). Until then each eager RoCE gather waits for the peer in
        an NCCL barrier first: the ranks build their CUDA extensions on their own and can drift tens of seconds apart
        on a first start, past what a RoCE wait allows; NCCL waits without that limit. Captured gathers never do."""

        self.settled = True

    def all_gather(self, send: torch.Tensor, recv: torch.Tensor) -> None:
        """RoCE for a gather whose size fits, NCCL otherwise: decided by the byte count alone, which every rank's
        matching call shares. A send or receive buffer that is not 16-byte aligned or contiguous goes through an
        aligned copy: choosing by the buffers' addresses let two ranks pick different transports for the same gather
        (one waiting in RoCE, the other in NCCL, forever)."""

        n = send.numel() * send.element_size()
        if self.roce.fits_bytes(n):
            self.small += 1
            s = send if send.is_contiguous() and send.data_ptr() % PACK == 0 else send.contiguous().clone()
            r = recv if recv.is_contiguous() and recv.data_ptr() % PACK == 0 else torch.empty_like(recv,
                                                                                               memory_format=torch.contiguous_format)
            if not self.settled and not torch.cuda.is_current_stream_capturing():
                self.nccl.barrier()
            self.roce.all_gather(s, r)
            if r is not recv:
                recv.copy_(r)
        else:
            self.large += 1
            self.nccl.all_gather(send, recv)

    def all_gather_hc_post(self, send: torch.Tensor, x: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> bool:
        """Fused RoCE all-gather + rank-ordered fp32 sum + 4-stream hc_post in-place on x; False falls back."""

        if (send.dtype != torch.float32 or x.dtype != torch.bfloat16 or send.dim() != 2 or send.shape[1] % 4 != 0 or
                x.shape[1] != 4 * send.shape[1]):
            return False
        n = send.numel() * send.element_size()
        if not self.roce.fits_bytes(n):
            return False
        if not (send.is_contiguous() and x.is_contiguous() and post.is_contiguous() and comb.is_contiguous()):
            return False
        if send.data_ptr() % PACK != 0 or x.data_ptr() % 8 != 0:
            return False
        self.small += 1
        if not self.settled and not torch.cuda.is_current_stream_capturing():
            self.nccl.barrier()
        self.roce.all_gather_hc_post(send, x, post, comb)
        return True

    def all_gather_sum_bf16(self, send: torch.Tensor, out: torch.Tensor) -> bool:
        """Fused RoCE all-gather + rank-ordered fp32 sum -> bf16; False falls back."""

        if send.dtype != torch.float32 or out.dtype != torch.bfloat16 or send.numel() != out.numel():
            return False
        n = send.numel() * send.element_size()
        if not self.roce.fits_bytes(n):
            return False
        if not (send.is_contiguous() and out.is_contiguous()):
            return False
        if send.data_ptr() % PACK != 0 or out.data_ptr() % 8 != 0:
            return False
        self.small += 1
        if not self.settled and not torch.cuda.is_current_stream_capturing():
            self.nccl.barrier()
        self.roce.all_gather_sum_bf16(send, out)
        return True

    def barrier(self) -> None:
        self.nccl.barrier()

    def check(self) -> None:
        self.roce.check()

    def __getattr__(self, name):
        return getattr(self.nccl, name)
