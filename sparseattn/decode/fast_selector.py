"""Python/ctypes wrapper and exactness gate for `fast_paged_topk.cu` (`sparseattn/decode/fast_selector.py`)."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import torch

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CU_SOURCE = THIS_DIR / "fast_paged_topk.cu"


def canonical_position_topk(scores: torch.Tensor, k: int, active_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Reference IEEE-754 exact Top-K with canonical smallest-index tie-breaking, sorted ascending."""
    orig_shape = scores.shape
    n = orig_shape[-1]
    assert n < (1 << 19), f"n={n} exceeds 19-bit tie-pack field"
    flat = scores.reshape(-1, n).float().clone()
    if active_lengths is not None:
        # Broadcast per-batch active lengths across `groups = rows // B`.
        b = active_lengths.numel()
        groups = flat.shape[0] // b
        lim = active_lengths.view(b, 1, 1).expand(b, groups, 1).reshape(-1, 1)
        cols = torch.arange(n, device=scores.device, dtype=torch.int64)[None, :]
        flat = flat.masked_fill(cols >= lim, -float("inf"))
    flat = torch.where(flat == 0.0, torch.zeros_like(flat), flat)
    bits = flat.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where((bits & 0x80000000) != 0, (~bits) & 0xFFFFFFFF, bits ^ 0x80000000)
    idx = torch.arange(n, device=scores.device, dtype=torch.int64)[None, :]
    packed = (ordered << 19) | ((524287 - idx) & 0x7FFFF)
    top_idx = packed.topk(k, dim=-1, largest=True, sorted=False).indices
    return top_idx.sort(dim=-1).values.reshape(*orig_shape[:-1], k).contiguous()


def compute_subtile_max_i16_ref(scores: torch.Tensor, active_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Reference 8-token subtile v6.1 zoomed-exponent 2048-bin max bucket (`int16` in `0..2046`)."""
    orig_shape = scores.shape
    stride = orig_shape[-1]
    assert stride % 8 == 0, f"stride={stride} must be divisible by 8"
    flat = scores.reshape(-1, stride).float().clone()
    if active_lengths is not None:
        b = active_lengths.numel()
        groups = flat.shape[0] // b
        lim = active_lengths.view(b, 1, 1).expand(b, groups, 1).reshape(-1, 1)
        cols = torch.arange(stride, device=scores.device, dtype=torch.int64)[None, :]
        flat = flat.masked_fill(cols >= lim, -float("inf"))
    sub_max = flat.view(-1, stride // 8, 8).max(dim=-1).values
    sub_max = torch.where(sub_max == 0.0, torch.zeros_like(sub_max), sub_max)
    bits = sub_max.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where((bits & 0x80000000) != 0, (~bits) & 0xFFFFFFFF, bits ^ 0x80000000)
    q = (ordered >> 18) & 0x3FFF
    zb = torch.where(
        ordered == 0x80000000,
        torch.full_like(q, 1024),
        torch.where(
            (q >= 11776) & (q < 12768),
            1026 + (q - 11776),
            torch.where(
                (q >= 3616) & (q < 4608),
                31 + (q - 3616),
                torch.where(
                    q < 3616,
                    q >> 7,
                    torch.where(
                        q < 8192,
                        torch.full_like(q, 1023),
                        torch.where(q < 11776, torch.full_like(q, 1025), 2018 + ((q - 12768) >> 7)),
                    ),
                ),
            ),
        ),
    ).to(torch.int16)
    return zb.reshape(*orig_shape[:-1], stride // 8).contiguous()


def _default_safe_cuda_build_dir() -> Path:
    env_dir = os.environ.get("SPARSE_BUILD_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if Path("/tmp/pdw").is_dir():
        return Path("/tmp/pdw/build")
    try:
        if Path("/tmp").stat().st_dev != Path("/").stat().st_dev:
            return Path("/tmp/pdw/build")
    except OSError:
        pass
    return Path("/dev/shm/sparseattn_cuda_build")


class FastPagedSelector:
    """Hopper sm_90a Fast Paged Top-K selector for Flat (`16K..128K -> 1024`), Coarse (`-> 4096`), and Hier Fine (`4096 -> 1024`)."""

    def __init__(
        self,
        build_dir: Optional[Path | str] = None,
        *,
        source_path: Path = DEFAULT_CU_SOURCE,
        prebuilt_so: Optional[Path] = None,
        cluster_blocks_b1: int = 16,
        cluster_blocks_b6: int = 8,
    ) -> None:
        self.build_dir = Path(build_dir) if build_dir is not None else _default_safe_cuda_build_dir()
        self.source_path = Path(source_path)
        self.cluster_blocks_b1 = int(cluster_blocks_b1)
        self.cluster_blocks_b6 = int(cluster_blocks_b6)

        for rt in (
            "/usr/local/cuda-12.8/lib64/libcudart.so.12",
            "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcudart.so.12",
        ):
            if Path(rt).exists():
                ctypes.CDLL(rt, mode=ctypes.RTLD_GLOBAL)
                break

        if prebuilt_so is not None and Path(prebuilt_so).exists():
            self.so_path = Path(prebuilt_so)
        else:
            self.so_path = self._compile()
        self.lib_path = self.so_path

        self.lib = ctypes.CDLL(str(self.so_path))
        self.lib.fast_paged_topk_init.argtypes = []
        self.lib.fast_paged_topk_init.restype = ctypes.c_int
        try:
            caps_fn = self.lib.fast_paged_topk_caps
            caps_fn.argtypes = []
            caps_fn.restype = ctypes.c_int
            caps = int(caps_fn())
        except AttributeError:  # builds before 11-14
            caps = 0
        # Largest k the subtile kernel can write straight into paged int32 indices.
        self.paged_max_k = 4096 if caps & 1 else 1024
        self.flat_paged_max_k = 4096 if caps & 2 else 1024
        # sr3 sample-filtered cluster kernel (same sets and order as the flat kernel, any k), builds from 11-14 on (bit 3;
        # bit 2 was the v7 smem-resident kernel with a different signature, removed).
        self.has_sr = bool(caps & 8)
        self.has_sr_sample = bool(caps & 16)
        self.has_sr_bf16 = bool(caps & 32)  # fast_paged_sr_dtype_launch: sr3 on bf16 scores (11-17)
        if self.has_sr:
            self.lib.fast_paged_sr_launch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # scores, positions, paged, ids
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,              # rows, groups, score_stride, default_n
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,              # k, kv_capacity, cluster_blocks, threads
                ctypes.c_int, ctypes.c_void_p,                                       # cap, stream
            ]
            self.lib.fast_paged_sr_launch.restype = ctypes.c_int
        if self.has_sr_sample:
            self.lib.fast_paged_sr_sample_launch.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,                   # scores, sample_scores, positions
                ctypes.c_void_p, ctypes.c_void_p,                                    # paged, ids
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # rows, groups, score_stride, sample_stride, default_n
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,              # k, kv_capacity, cluster_blocks, threads
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,                         # cap, pdl, stream
            ]
            self.lib.fast_paged_sr_sample_launch.restype = ctypes.c_int
        if self.has_sr_bf16:
            self.lib.fast_paged_sr_dtype_launch.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,     # scores, score_bf16, sample_scores, positions
                ctypes.c_void_p, ctypes.c_void_p,                                    # paged, ids
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # rows, groups, score_stride, sample_stride, default_n
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,              # k, kv_capacity, cluster_blocks, threads
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,                         # cap, pdl, stream
            ]
            self.lib.fast_paged_sr_dtype_launch.restype = ctypes.c_int
        self._load_topk_policy()

        self.lib.fast_paged_flat_launch.argtypes = [
            ctypes.c_void_p,  # scores
            ctypes.c_void_p,  # positions (nullable)
            ctypes.c_void_p,  # paged_indices_out (nullable)
            ctypes.c_void_p,  # ids_i64_out (nullable)
            ctypes.c_int,     # rows
            ctypes.c_int,     # groups
            ctypes.c_int,     # score_stride
            ctypes.c_int,     # default_n
            ctypes.c_int,     # k
            ctypes.c_int,     # kv_capacity
            ctypes.c_int,     # cluster_blocks
            ctypes.c_void_p,  # stream
        ]
        self.lib.fast_paged_flat_launch.restype = ctypes.c_int

        self.lib.fast_paged_subtile_flat_launch.argtypes = [
            ctypes.c_void_p,  # scores
            ctypes.c_void_p,  # subtile_max (`int16`/`uint16`)
            ctypes.c_void_p,  # positions (nullable)
            ctypes.c_void_p,  # paged_indices_out (nullable)
            ctypes.c_void_p,  # ids_i64_out (nullable)
            ctypes.c_int,     # rows
            ctypes.c_int,     # groups
            ctypes.c_int,     # score_stride
            ctypes.c_int,     # subtile_stride
            ctypes.c_int,     # default_n
            ctypes.c_int,     # k
            ctypes.c_int,     # kv_capacity
            ctypes.c_int,     # cluster_blocks
            ctypes.c_void_p,  # stream
        ]
        self.lib.fast_paged_subtile_flat_launch.restype = ctypes.c_int

        self.lib.fast_paged_hier_fine_launch.argtypes = [
            ctypes.c_void_p,  # scores
            ctypes.c_void_p,  # candidates
            ctypes.c_void_p,  # paged_indices_out (nullable)
            ctypes.c_void_p,  # ids_i64_out (nullable)
            ctypes.c_int,     # rows
            ctypes.c_int,     # groups
            ctypes.c_int,     # m_cands
            ctypes.c_int,     # k_out
            ctypes.c_int,     # kv_capacity
            ctypes.c_void_p,  # stream
        ]
        self.lib.fast_paged_hier_fine_launch.restype = ctypes.c_int

        rc = self.lib.fast_paged_topk_init()
        if rc != 0:
            raise RuntimeError(f"fast_paged_topk_init failed with cudaError={rc}")
        self._autotune_cluster_blocks()

    @torch.inference_mode()
    def _autotune_cluster_blocks(self) -> None:
        self._cb_table: Dict[int, int] = {}
        self._sub_cb_table_1024: Dict[int, int] = {}
        self._sub_cb_table_4096: Dict[int, int] = {}
        if not torch.cuda.is_available() or os.environ.get("SPARSE_SKIP_AUTOTUNE") == "1":
            return
        for rows_probe in (6, 8, 16, 24, 48, 56):
            scores = (
                torch.randn((rows_probe, 1, 131328), device="cuda", dtype=torch.float32).relu() * 0.4
                + torch.randn((rows_probe, 1, 131328), device="cuda", dtype=torch.float32).relu() * 0.4
            ).contiguous()
            scores[:, :, :4] = 1e4
            scores[:, :, 131072 - 124 : 131072] = 1e4
            scores[:, :, 131072:] = -float("inf")
            pos = torch.full((rows_probe,), 131071, device="cuda", dtype=torch.int64)
            smax = compute_subtile_max_i16_ref(scores, active_lengths=pos + 1)
            paged = torch.empty((rows_probe * 1024,), device="cuda", dtype=torch.int32)

            best_cb, best_ms = 8, float("inf")
            for cb in (1, 2, 4, 8, 16):
                for _ in range(3):
                    self.select_flat_to_paged(scores, pos, paged, k=1024, kv_capacity=131328, cluster_blocks=cb)
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                for _ in range(12):
                    self.select_flat_to_paged(scores, pos, paged, k=1024, kv_capacity=131328, cluster_blocks=cb)
                e_ev.record()
                e_ev.synchronize()
                ms = s_ev.elapsed_time(e_ev) / 12.0
                if ms < best_ms:
                    best_ms, best_cb = ms, cb
            self._cb_table[rows_probe] = best_cb

            best_scb, best_sms = 2, float("inf")
            for cb in (1, 2, 4, 8, 16):
                for _ in range(3):
                    self.select_subtile_flat_to_paged(scores, smax, pos, paged, k=1024, kv_capacity=131328, cluster_blocks=cb)
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                for _ in range(12):
                    self.select_subtile_flat_to_paged(scores, smax, pos, paged, k=1024, kv_capacity=131328, cluster_blocks=cb)
                e_ev.record()
                e_ev.synchronize()
                ms = s_ev.elapsed_time(e_ev) / 12.0
                if ms < best_sms:
                    best_sms, best_scb = ms, cb
            self._sub_cb_table_1024[rows_probe] = best_scb

        # 1..14: coarse/hier rows (groups=1); 16..56: flat 8-group arms at b_local 2..7 (rows = 8 * b_local).
        for rows_probe in (1, 2, 4, 6, 7, 8, 14, 16, 24, 32, 40, 48, 56):
            c_scores = (
                torch.randn((rows_probe, 131328), device="cuda", dtype=torch.float32).relu() * 0.5
            ).contiguous()
            c_scores[:, 131072:] = -float("inf")
            pos = torch.full((rows_probe,), 131071, device="cuda", dtype=torch.int64)
            smax = compute_subtile_max_i16_ref(c_scores, active_lengths=pos + 1)
            out_i64 = torch.empty((rows_probe, 4096), device="cuda", dtype=torch.int64)
            best_scb4, best_sms4 = 8, float("inf")
            for cb in (1, 2, 4, 8, 16):
                for _ in range(3):
                    self.select_subtile_positions_i64_into(c_scores, smax, out_i64, 4096, pos, cluster_blocks=cb)
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                for _ in range(12):
                    self.select_subtile_positions_i64_into(c_scores, smax, out_i64, 4096, pos, cluster_blocks=cb)
                e_ev.record()
                e_ev.synchronize()
                ms = s_ev.elapsed_time(e_ev) / 12.0
                if ms < best_sms4:
                    best_sms4, best_scb4 = ms, cb
            self._sub_cb_table_4096[rows_probe] = best_scb4

        self.cluster_blocks_b1 = self._cb_table.get(8, 16)
        self.cluster_blocks_b6 = self._cb_table.get(48, 4)

    def _compile(self) -> Path:
        self.build_dir.mkdir(parents=True, exist_ok=True)
        src_sha = hashlib.sha256(self.source_path.read_bytes()).hexdigest()[:12]
        so_path = self.build_dir / f"fast_paged_topk_{src_sha}_sm90a.so"
        if so_path.exists():
            return so_path
        nvcc = next(
            (
                p
                for p in (
                    shutil.which("nvcc"),
                    "/usr/local/cuda-12.8/bin/nvcc",
                    "/usr/local/cuda-12.9/bin/nvcc",
                    "/usr/local/cuda/bin/nvcc",
                )
                if p and Path(p).exists()
            ),
            "nvcc",
        )
        tmp_so = self.build_dir / f"fast_paged_topk_{src_sha}_sm90a.{os.getpid()}.tmp.so"
        cmd = [
            nvcc,
            "-t",
            "8",
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(self.source_path),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        tmp_so.replace(so_path)
        return so_path

    def _load_topk_policy(self) -> None:
        """Measured top-k path + cluster size per (rows, groups, k), tuned on dumped real indexer scores (11-14).

        The autotune above times synthetic relu(randn) scores; on real scores it picks a slower cluster size and never
        considers the flat kernel for k > 1024, which is faster there once it writes paged indices itself (caps bit 1).
        Both paths select the same sets, so a policy changes speed only. SPARSE_TOPK_POLICY = a JSON file or "off";
        default topk_policy_sm<major><minor>.json next to this file (scripts/bench_fast_topk.py --scores --real-b-locals).
        """
        self.topk_policy: List[dict] = []
        self.topk_policy_path: Optional[str] = None
        spec = os.environ.get("SPARSE_TOPK_POLICY", "")
        if spec == "off" or not torch.cuda.is_available():
            return
        if spec:
            path = Path(spec)
        else:
            major, minor = torch.cuda.get_device_capability()
            path = Path(__file__).with_name(f"topk_policy_sm{major}{minor}.json")
            if not path.exists():
                return
        doc = json.loads(path.read_text())
        self.topk_policy = list(doc["entries"])
        self.topk_policy_path = str(path)

    # Overlap policy: an sr3 CTA takes a whole SM (1024 threads x 64 registers) and so do cuBLAS's
    # decode GEMM CTAs (384 x 168), so a top-k running on a side stream next to the backbone takes SMs away from the
    # GEMMs instead of sharing them: in the 4-card dp_attn step (48 rows, k 4096) the 96-CTA config held 96 SMs for
    # ~37 us and the MLP down GEMM next to it took 21.5 us instead of 7.6. For overlapped units the overlap policy
    # takes, per entry, the config with the fewest CTAs among those within OVERLAP_SLOWDOWN of the fastest alone
    # (48 rows k 4096: 1 x 1024 x 12288, 48 CTAs, 38.6 vs 30.2 us alone); same sets, so speed only
    # (results/weekly-20261116/kernel-20261117, section 3.1).
    OVERLAP_SLOWDOWN = float(os.environ.get("SPARSE_TOPK_OVERLAP_SLOWDOWN", "1.3"))

    @staticmethod
    def overlap_entries(entries: List[dict], slowdown: float) -> List[dict]:
        out = []
        for e in entries:
            byc = e.get("us_by_config")
            if str(e.get("path")) != "sr" or not byc:
                out.append(e)
                continue
            fastest = min(byc.values())
            ok = [(int(c.split("_")[0][1:]), us, c) for c, us in byc.items() if us <= slowdown * fastest]
            cb, us, c = min(ok, key=lambda t: (t[0], t[1]))
            _, th, cap = (int(v) for v in c[1:].split("_"))
            out.append(dict(e, cb=cb, threads=th, cap=cap, us=us))
        return out

    def set_overlap_policy(self, on: bool) -> None:
        """Select top-k configs for a unit overlapped with the backbone (on) or alone (off); see overlap_entries."""
        if on and getattr(self, "_topk_policy_overlap_src", None) is not self.topk_policy:  # derived per policy list
            self._topk_policy_overlap = self.overlap_entries(self.topk_policy, self.OVERLAP_SLOWDOWN)
            self._topk_policy_overlap_src = self.topk_policy
        self._overlap_on = bool(on)

    def _active_policy(self) -> List[dict]:
        return self._topk_policy_overlap if getattr(self, "_overlap_on", False) else self.topk_policy

    def _policy_entry(self, rows: int, groups: int, k: int) -> Optional[dict]:
        pol = self._active_policy()
        cand = [e for e in pol if int(e["k"]) == int(k) and int(e.get("groups", 8)) == int(groups)]
        if not cand:
            cand = [e for e in pol if int(e["k"]) == int(k)]
        return min(cand, key=lambda e: abs(int(e["rows"]) - rows)) if cand else None

    def topk_choice(self, rows: int, groups: int, k: int) -> Optional[Tuple[str, int]]:
        """("sr" | "sub" | "flat", cluster_blocks) from the policy entry with this k and groups and the nearest rows, else None.

        For "sr" the entry's threads / cap are looked up again by select_sr_to_paged (sr_config)."""
        e = self._policy_entry(rows, groups, k)
        if e is None:
            return None
        path, cb = str(e["path"]), int(e["cb"])
        if path == "sr" and getattr(self, "has_sr", False):
            return path, cb
        if path == "flat" and k <= self.flat_paged_max_k:
            return path, cb
        if path == "sub" and k <= self.paged_max_k:
            return path, cb
        return None

    SR_DEFAULT = (8, 512, 3840)   # cluster_blocks, threads, cap: fastest at b_local 1-2 on real scores (11-14)

    def sr_config(self, rows: int, groups: int, k: int) -> Tuple[int, int, int]:
        """(cluster_blocks, threads, cap) for the sr3 kernel: nearest in rows for (k, groups), else nearest in rows for k."""
        pol = self._active_policy()
        cand = [e for e in pol if str(e["path"]) == "sr" and int(e["k"]) == int(k)
                and int(e.get("groups", 8)) == int(groups)]
        if not cand:
            cand = [e for e in pol if str(e["path"]) == "sr" and int(e["k"]) == int(k)]
        if not cand:
            return self.SR_DEFAULT
        e = min(cand, key=lambda e: abs(int(e["rows"]) - rows))
        return int(e["cb"]), int(e.get("threads", 512)), int(e.get("cap", 3840))

    def _pick_cluster_blocks(self, rows: int, override: Optional[int] = None) -> int:
        if override is not None:
            return int(override)
        if getattr(self, "_cb_table", None):
            nearest = min(self._cb_table.keys(), key=lambda r: abs(r - rows))
            return self._cb_table[nearest]
        return self.cluster_blocks_b1 if rows <= 16 else self.cluster_blocks_b6

    def _pick_subtile_cluster_blocks(self, rows: int, k: int = 1024, override: Optional[int] = None) -> int:
        if override is not None:
            return int(override)
        tbl = getattr(self, "_sub_cb_table_4096" if k > 1024 else "_sub_cb_table_1024", None)
        if tbl:
            nearest = min(tbl.keys(), key=lambda r: abs(r - rows))
            return tbl[nearest]
        return 8 if k > 1024 else (4 if rows <= 16 else 2)

    def select_flat_to_paged(
        self,
        scores: torch.Tensor,
        positions: Optional[torch.Tensor],
        paged_indices_buf: torch.Tensor,
        *,
        k: int = 1024,
        kv_capacity: int,
        debug_ids_out: Optional[torch.Tensor] = None,
        cluster_blocks: Optional[int] = None,
    ) -> None:
        """Select Top-K per `(b, g)` directly into FlashInfer `int32 paged_indices_buf`."""
        assert scores.is_cuda and scores.dtype == torch.float32 and scores.is_contiguous()
        b, groups, stride = scores.shape
        rows = b * groups
        assert paged_indices_buf.is_cuda and paged_indices_buf.dtype == torch.int32
        assert paged_indices_buf.numel() == rows * k
        pos_ptr = 0
        if positions is not None:
            assert positions.is_cuda and positions.dtype == torch.int64 and positions.numel() == b
            pos_ptr = positions.data_ptr()
        dbg_ptr = 0
        if debug_ids_out is not None:
            assert debug_ids_out.shape == (b, groups, k) and debug_ids_out.dtype == torch.int64 and debug_ids_out.is_contiguous()
            dbg_ptr = debug_ids_out.data_ptr()

        cblocks = self._pick_cluster_blocks(rows, cluster_blocks)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        rc = self.lib.fast_paged_flat_launch(
            scores.data_ptr(),
            pos_ptr,
            paged_indices_buf.data_ptr(),
            dbg_ptr,
            rows,
            groups,
            stride,
            stride,
            int(k),
            int(kv_capacity),
            cblocks,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_flat_launch failed with cudaError={rc}")

    def select_sr_to_paged(
        self,
        scores: torch.Tensor,
        positions: Optional[torch.Tensor],
        paged_indices_buf: torch.Tensor,
        *,
        k: int = 1024,
        kv_capacity: int,
        debug_ids_out: Optional[torch.Tensor] = None,
        cluster_blocks: Optional[int] = None,
        threads: Optional[int] = None,
        cap: Optional[int] = None,
        sample_scores: Optional[torch.Tensor] = None,
        pdl: int = 0,
    ) -> None:
        """Top-K per `(b, g)` into FlashInfer `int32 paged_indices_buf` with the sr3 sample-filtered cluster kernel.

        Selects the same ids in the same (ascending) order as select_flat_to_paged for rows with at least k active scores;
        rows with fewer active scores than k fill their first n slots and leave the rest unwritten. Unset launch
        parameters come from sr_config (policy entry nearest in rows). cluster_blocks 1/2/4/8/16, threads 256/512/1024,
        cap = candidate list capacity per CTA (>= 2048, multiple of 4); needs score_stride % 4 == 0 and 16-byte rows.
        scores may be bf16 (caps bit 5): the kernel widens each score to its exact fp32 value, so it selects exactly what
        the fp32 kernel selects on scores.float().
        """
        assert self.has_sr, "this build has no sr3 top-k (caps bit 3)"
        assert scores.is_cuda and scores.dtype in (torch.float32, torch.bfloat16) and scores.is_contiguous()
        bf16 = scores.dtype == torch.bfloat16
        assert not bf16 or self.has_sr_bf16, "this build has no bf16 sr3 (caps bit 5)"
        b, groups, stride = scores.shape
        rows = b * groups
        assert paged_indices_buf.is_cuda and paged_indices_buf.dtype == torch.int32
        assert paged_indices_buf.numel() == rows * k
        pos_ptr = 0
        if positions is not None:
            assert positions.is_cuda and positions.dtype == torch.int64 and positions.numel() == b
            pos_ptr = positions.data_ptr()
        dbg_ptr = 0
        if debug_ids_out is not None:
            assert debug_ids_out.shape == (b, groups, k) and debug_ids_out.dtype == torch.int64 and debug_ids_out.is_contiguous()
            dbg_ptr = debug_ids_out.data_ptr()
        nc0, th0, cap0 = self.sr_config(rows, groups, k)
        nc = int(cluster_blocks) if cluster_blocks else nc0
        th = int(threads) if threads else th0
        cp = int(cap) if cap else cap0
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        if bf16:
            s_ptr, s_stride = 0, 0
            if sample_scores is not None:
                assert sample_scores.is_cuda and sample_scores.dtype == torch.float32 and sample_scores.is_contiguous()
                s_ptr = sample_scores.data_ptr()
                s_stride = int(sample_scores.shape[-1])
            rc = self.lib.fast_paged_sr_dtype_launch(
                scores.data_ptr(), 1, s_ptr, pos_ptr, paged_indices_buf.data_ptr(), dbg_ptr,
                rows, groups, stride, s_stride, stride, int(k), int(kv_capacity), nc, th, cp, int(pdl), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"fast_paged_sr_dtype_launch failed with cudaError={rc}")
            return
        if (sample_scores is not None or pdl != 0) and getattr(self, "has_sr_sample", False):
            s_ptr, s_stride = 0, 0
            if sample_scores is not None:
                assert sample_scores.is_cuda and sample_scores.dtype == torch.float32 and sample_scores.is_contiguous()
                s_ptr = sample_scores.data_ptr()
                s_stride = int(sample_scores.shape[-1])
            rc = self.lib.fast_paged_sr_sample_launch(
                scores.data_ptr(), s_ptr, pos_ptr, paged_indices_buf.data_ptr(), dbg_ptr,
                rows, groups, stride, s_stride, stride, int(k), int(kv_capacity), nc, th, cp, int(pdl), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"fast_paged_sr_sample_launch failed with cudaError={rc}")
            return
        rc = self.lib.fast_paged_sr_launch(
            scores.data_ptr(), pos_ptr, paged_indices_buf.data_ptr(), dbg_ptr,
            rows, groups, stride, stride, int(k), int(kv_capacity), nc, th, cp, ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_sr_launch failed with cudaError={rc}")

    def select_sr_positions_i64(
        self,
        scores: torch.Tensor,
        positions: torch.Tensor,
        ids_i64_out: torch.Tensor,
        *,
        k: int,
    ) -> None:
        """Select exact Top-K logical token positions `[b, groups, k]` (`int64`) via Hopper `sr3` cluster kernel."""
        assert self.has_sr, "this build has no sr3 top-k (caps bit 3)"
        assert scores.is_cuda and scores.dtype == torch.float32 and scores.is_contiguous()
        b, groups, stride = scores.shape
        rows = b * groups
        assert positions.is_cuda and positions.dtype == torch.int64 and positions.is_contiguous() and positions.numel() == b
        assert ids_i64_out.is_cuda and ids_i64_out.dtype == torch.int64 and ids_i64_out.is_contiguous()
        assert ids_i64_out.shape == (b, groups, int(k))
        nc, th, cp = self.sr_config(rows, groups, int(k))
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        rc = self.lib.fast_paged_sr_launch(
            scores.data_ptr(),
            positions.data_ptr(),
            0,
            ids_i64_out.data_ptr(),
            rows,
            groups,
            stride,
            stride,
            int(k),
            stride,
            nc,
            th,
            cp,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_sr_launch (ids_i64_out) failed with cudaError={rc}")

    def select_subtile_flat_to_paged(
        self,
        scores: torch.Tensor,
        subtile_max: torch.Tensor,
        positions: Optional[torch.Tensor],
        paged_indices_buf: torch.Tensor,
        *,
        k: int = 1024,
        kv_capacity: int,
        debug_ids_out: Optional[torch.Tensor] = None,
        cluster_blocks: Optional[int] = None,
    ) -> None:
        """Hopper v5.0 Subtile-Max Exact Pruned Top-K directly into FlashInfer `int32 paged_indices_buf`."""
        assert scores.is_cuda and scores.dtype == torch.float32 and scores.is_contiguous()
        assert subtile_max.is_cuda and subtile_max.element_size() == 2 and subtile_max.is_contiguous()
        b, groups, stride = scores.shape
        rows = b * groups
        sub_stride = subtile_max.shape[-1]
        assert subtile_max.numel() == rows * sub_stride
        assert paged_indices_buf.is_cuda and paged_indices_buf.dtype == torch.int32
        assert paged_indices_buf.numel() == rows * k
        assert k <= self.paged_max_k, f"this build writes paged indices only for k <= {self.paged_max_k}"
        pos_ptr = 0
        if positions is not None:
            assert positions.is_cuda and positions.dtype == torch.int64 and positions.numel() == b
            pos_ptr = positions.data_ptr()
        dbg_ptr = 0
        if debug_ids_out is not None:
            assert debug_ids_out.shape == (b, groups, k) and debug_ids_out.dtype == torch.int64 and debug_ids_out.is_contiguous()
            dbg_ptr = debug_ids_out.data_ptr()

        cblocks = self._pick_subtile_cluster_blocks(rows, k, cluster_blocks)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        rc = self.lib.fast_paged_subtile_flat_launch(
            scores.data_ptr(),
            subtile_max.data_ptr(),
            pos_ptr,
            paged_indices_buf.data_ptr(),
            dbg_ptr,
            rows,
            groups,
            stride,
            sub_stride,
            stride,
            int(k),
            int(kv_capacity),
            cblocks,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_subtile_flat_launch failed with cudaError={rc}")

    def select_subtile_positions_i64_into(
        self,
        scores: torch.Tensor,
        subtile_max: torch.Tensor,
        out_i64: torch.Tensor,
        k: int,
        positions: Optional[torch.Tensor] = None,
        *,
        cluster_blocks: Optional[int] = None,
    ) -> None:
        """Zero-allocation v5.0 Subtile-Max Exact Pruned Top-K writing sorted `int64` candidates into `out_i64`."""
        assert scores.is_cuda and scores.dtype == torch.float32 and scores.is_contiguous()
        assert subtile_max.is_cuda and subtile_max.element_size() == 2 and subtile_max.is_contiguous()
        assert out_i64.is_cuda and out_i64.dtype == torch.int64 and out_i64.is_contiguous()
        orig_shape = scores.shape
        stride = orig_shape[-1]
        sub_stride = subtile_max.shape[-1]
        if scores.ndim == 2:
            b, groups = orig_shape[0], 1
        elif scores.ndim == 3:
            b, groups = orig_shape[0], orig_shape[1]
        else:
            raise ValueError(f"Expected 2D or 3D scores, got {orig_shape}")
        rows = b * groups
        assert out_i64.numel() == rows * k
        pos_ptr = 0
        if positions is not None:
            assert positions.is_cuda and positions.dtype == torch.int64 and positions.numel() == b
            pos_ptr = positions.data_ptr()
        cblocks = self._pick_subtile_cluster_blocks(rows, k, cluster_blocks)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        rc = self.lib.fast_paged_subtile_flat_launch(
            scores.data_ptr(),
            subtile_max.data_ptr(),
            pos_ptr,
            0,
            out_i64.data_ptr(),
            rows,
            groups,
            stride,
            sub_stride,
            stride,
            int(k),
            stride,
            cblocks,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_subtile_flat_launch (i64) failed with cudaError={rc}")

    def select_positions_i64(
        self,
        scores: torch.Tensor,
        k: int,
        positions: Optional[torch.Tensor] = None,
        *,
        cluster_blocks: Optional[int] = None,
    ) -> torch.Tensor:
        """Select sorted `int64` Top-K indices `[..., k]` (used for Hier Coarse `k=4096` or standalone)."""
        assert scores.is_cuda and scores.dtype == torch.float32 and scores.is_contiguous()
        orig_shape = scores.shape
        stride = orig_shape[-1]
        if scores.ndim == 2:
            b, groups = orig_shape[0], 1
        elif scores.ndim == 3:
            b, groups = orig_shape[0], orig_shape[1]
        else:
            raise ValueError(f"Expected 2D or 3D scores, got {orig_shape}")
        rows = b * groups
        out = torch.empty(orig_shape[:-1] + (k,), device=scores.device, dtype=torch.int64)
        pos_ptr = 0
        if positions is not None:
            assert positions.is_cuda and positions.dtype == torch.int64 and positions.numel() == b
            pos_ptr = positions.data_ptr()
        cblocks = self._pick_cluster_blocks(rows, cluster_blocks)
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        rc = self.lib.fast_paged_flat_launch(
            scores.data_ptr(),
            pos_ptr,
            0,
            out.data_ptr(),
            rows,
            groups,
            stride,
            stride,
            int(k),
            stride,
            cblocks,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_flat_launch (i64) failed with cudaError={rc}")
        return out

    def select_hier_fine_to_paged(
        self,
        scores: torch.Tensor,
        candidates: torch.Tensor,
        paged_indices_buf: torch.Tensor,
        *,
        kv_capacity: int,
        debug_ids_out: Optional[torch.Tensor] = None,
    ) -> None:
        """Select `4096 -> 1024` fine candidates directly into FlashInfer `int32 paged_indices_buf`."""
        assert scores.is_cuda and scores.dtype == torch.float32 and scores.is_contiguous()
        assert candidates.is_cuda and candidates.dtype == torch.int64 and candidates.is_contiguous()
        b, groups, m_cands = scores.shape
        assert m_cands == 4096 and candidates.shape == (b, 4096)
        rows = b * groups
        k_out = 1024
        assert paged_indices_buf.is_cuda and paged_indices_buf.dtype == torch.int32
        assert paged_indices_buf.numel() == rows * k_out
        dbg_ptr = 0
        if debug_ids_out is not None:
            assert debug_ids_out.shape == (b, groups, k_out) and debug_ids_out.dtype == torch.int64 and debug_ids_out.is_contiguous()
            dbg_ptr = debug_ids_out.data_ptr()
        stream = torch.cuda.current_stream(scores.device).cuda_stream
        rc = self.lib.fast_paged_hier_fine_launch(
            scores.data_ptr(),
            candidates.data_ptr(),
            paged_indices_buf.data_ptr(),
            dbg_ptr,
            rows,
            groups,
            m_cands,
            k_out,
            int(kv_capacity),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fast_paged_hier_fine_launch failed with cudaError={rc}")


@torch.inference_mode()
def preflight_gate(build_dir: Path) -> Dict[str, object]:
    """Exhaustive numerical parity gate + v4.0 vs v5.0 Subtile-Max microbenchmark on H200."""
    torch.manual_seed(20261111)
    sel = FastPagedSelector(build_dir)

    # 1. Flat 128K with realistic ReLU zeros, +1e30 floor, -inf future mask, and dynamic `positions < stride`
    b, groups, stride, kv_cap, k = 6, 8, 131328, 131328, 1024
    pos = torch.tensor([4095, 16384, 65535, 100000, 131071, 131199], device="cuda", dtype=torch.int64)
    raw = torch.randn((b, groups, stride), device="cuda", dtype=torch.float32).relu()
    cols = torch.arange(stride, device="cuda", dtype=torch.int64)[None, None, :]
    floor = (cols <= pos[:, None, None]) & ((cols < 4) | (cols > (pos[:, None, None] - 124)))
    scores = raw.masked_fill(floor, 1e30).masked_fill(cols > pos[:, None, None], -float("inf")).contiguous()
    smax = compute_subtile_max_i16_ref(scores, active_lengths=pos + 1)
    scores_dirty = scores.clone()
    scores_dirty.masked_fill_(cols > pos[:, None, None], 1e35)

    ref_ids = canonical_position_topk(scores, k, active_lengths=pos + 1)
    offset = torch.arange(b, device="cuda", dtype=torch.int64)[:, None, None] * kv_cap
    g_ids = torch.arange(groups, device="cuda", dtype=torch.int64)[None, :, None]
    ref_paged = (((ref_ids + offset) * groups + g_ids).flatten()).to(torch.int32)

    for cblocks in (1, 2, 4, 8, 16):
        paged_out = torch.empty_like(ref_paged)
        dbg_ids = torch.empty_like(ref_ids)
        sel.select_subtile_flat_to_paged(
            scores_dirty,
            smax,
            pos,
            paged_out,
            k=k,
            kv_capacity=kv_cap,
            debug_ids_out=dbg_ids,
            cluster_blocks=cblocks,
        )
        assert torch.equal(dbg_ids, ref_ids), f"v5.0 Subtile Flat debug_ids mismatch (cb={cblocks})"
        assert torch.equal(paged_out, ref_paged), f"v5.0 Subtile Flat paged_indices mismatch (cb={cblocks})"

    # 2a. Medium-ties test (`256 < total_cand <= 2048`, exercising Pass 1 + Pass 2 non-bypass path)
    med_ties = torch.full((2, 8, 131072), -1.0, device="cuda", dtype=torch.float32)
    med_ties[:, :, :700] = 2.5
    med_ties[:, :, 50000:50600] = 1.25  # 600 ties in the threshold bin!
    pos_med = torch.tensor([131071, 90000], device="cuda", dtype=torch.int64)
    smax_med = compute_subtile_max_i16_ref(med_ties, active_lengths=pos_med + 1)
    ref_med = canonical_position_topk(med_ties, k, active_lengths=pos_med + 1)
    for cblocks in (1, 2, 4, 8, 16):
        paged_med = torch.empty((2 * 8 * k,), device="cuda", dtype=torch.int32)
        dbg_med = torch.empty_like(ref_med)
        sel.select_subtile_flat_to_paged(
            med_ties,
            smax_med,
            pos_med,
            paged_med,
            k=k,
            kv_capacity=131328,
            debug_ids_out=dbg_med,
            cluster_blocks=cblocks,
        )
        assert torch.equal(dbg_med, ref_med), f"v5.1 Subtile medium-ties mismatch (cb={cblocks})"

    # 2b. Adversarial all-ties overflow test (>2048 identical 0.0f values AND >4096 active subtiles!)
    ties = torch.zeros((2, 8, 131072), device="cuda", dtype=torch.float32)
    ties[:, :, 17] = 5.0
    ties[:, :, 99999] = -0.0
    pos_ties = torch.tensor([131071, 65536], device="cuda", dtype=torch.int64)
    smax_ties = compute_subtile_max_i16_ref(ties, active_lengths=pos_ties + 1)
    ref_ties = canonical_position_topk(ties, k, active_lengths=pos_ties + 1)
    for cblocks in (1, 2, 4, 8, 16):
        paged_ties = torch.empty((2 * 8 * k,), device="cuda", dtype=torch.int32)
        dbg_ties = torch.empty_like(ref_ties)
        sel.select_subtile_flat_to_paged(
            ties,
            smax_ties,
            pos_ties,
            paged_ties,
            k=k,
            kv_capacity=131328,
            debug_ids_out=dbg_ties,
            cluster_blocks=cblocks,
        )
        assert torch.equal(dbg_ties, ref_ties), f"v5.0 Subtile all-ties fallback mismatch (cb={cblocks})"

    # 2c. Real-model sparse-ReLU `<K` positive (`b0 == 32u`) + `<K` positive subtiles (`b_lo_bin == 32u`, `b0 >= 33u`)
    sp_relu = (torch.randn((4, 8, 131328), device="cuda", dtype=torch.float32) - 2.65).relu().contiguous()
    sp_relu[0, :, 100:500] = 0.0  # ~400 positive elements (< 1024 -> b_lo_bin == 32u, b0 == 32u)
    sp_relu[1, :, 8000:11200] = 0.15  # 400 subtiles x 8 = 3200 positive (> 1024, but < 1024 positive subtiles -> b_lo_bin == 32u, b0 >= 34u!)
    sp_relu[2, :, 333] = 1e-42  # positive subnormal (`zb == 33u`, strictly > 0.0f!)
    sp_relu[:, :, :4] = 1e30
    sp_relu[:, :, 131072 - 124 : 131072] = 1e30
    sp_relu[:, :, 131072:] = -float("inf")
    pos_sp = torch.tensor([131071, 131071, 95000, 4095], device="cuda", dtype=torch.int64)
    smax_sp = compute_subtile_max_i16_ref(sp_relu, active_lengths=pos_sp + 1)
    ref_sp = canonical_position_topk(sp_relu, k, active_lengths=pos_sp + 1)
    for cblocks in (1, 2, 4, 8, 16):
        paged_sp = torch.empty((4 * 8 * k,), device="cuda", dtype=torch.int32)
        dbg_sp = torch.empty_like(ref_sp)
        sel.select_flat_to_paged(
            sp_relu, pos_sp, paged_sp, k=k, kv_capacity=131328, debug_ids_out=dbg_sp, cluster_blocks=cblocks
        )
        assert torch.equal(dbg_sp, ref_sp), f"v6.2 Flat sparse-ReLU mismatch (cb={cblocks})"
        dbg_sp.zero_()
        sel.select_subtile_flat_to_paged(
            sp_relu, smax_sp, pos_sp, paged_sp, k=k, kv_capacity=131328, debug_ids_out=dbg_sp, cluster_blocks=cblocks
        )
        assert torch.equal(dbg_sp, ref_sp), f"v6.2 Subtile sparse-ReLU mismatch (cb={cblocks})"

    sp_coarse = sp_relu[:, 0, :].contiguous()
    smax_spc = compute_subtile_max_i16_ref(sp_coarse, active_lengths=pos_sp + 1)
    ref_spc = canonical_position_topk(sp_coarse, 4096, active_lengths=pos_sp + 1)
    got_spc = torch.empty_like(ref_spc)
    for cblocks in (1, 2, 4, 8, 16):
        got_v4c = sel.select_positions_i64(sp_coarse, 4096, pos_sp, cluster_blocks=cblocks)
        assert torch.equal(got_v4c, ref_spc), f"v6.2 Coarse4096 v4 sparse-ReLU mismatch (cb={cblocks})"
        sel.select_subtile_positions_i64_into(sp_coarse, smax_spc, got_spc, 4096, pos_sp, cluster_blocks=cblocks)
        assert torch.equal(got_spc, ref_spc), f"v6.2 Coarse4096 subtile sparse-ReLU mismatch (cb={cblocks})"

    # 3. Coarse 128K -> 4096 (`int64` output) + Hier Fine 4096 -> 1024 (`int32 paged` output)
    coarse_scores = torch.randn((b, stride), device="cuda", dtype=torch.float32).relu()
    coarse_scores = coarse_scores.masked_fill(cols[:, 0, :] > pos[:, None], -float("inf")).contiguous()
    coarse_smax = compute_subtile_max_i16_ref(coarse_scores, active_lengths=pos + 1)
    ref_cands = canonical_position_topk(coarse_scores, 4096, active_lengths=pos + 1)
    got_cands = torch.empty_like(ref_cands)
    for cblocks in (1, 2, 4, 8, 16):
        sel.select_subtile_positions_i64_into(coarse_scores, coarse_smax, got_cands, 4096, pos, cluster_blocks=cblocks)
        assert torch.equal(got_cands, ref_cands), f"v5.0 Subtile Coarse 4096 mismatch (cb={cblocks})"

    fine_scores = torch.randn((b, groups, 4096), device="cuda", dtype=torch.float32).relu()
    fine_scores[:, :, 3900:] = -float("inf")
    ref_local = canonical_position_topk(fine_scores, 1024)
    ref_hier_ids = ref_cands[:, None, :].expand(-1, groups, -1).gather(-1, ref_local)
    ref_hier_paged = (((ref_hier_ids + offset) * groups + g_ids).flatten()).to(torch.int32)

    hier_paged = torch.empty_like(ref_hier_paged)
    hier_dbg = torch.empty_like(ref_hier_ids)
    sel.select_hier_fine_to_paged(
        fine_scores,
        got_cands,
        hier_paged,
        kv_capacity=kv_cap,
        debug_ids_out=hier_dbg,
    )
    assert torch.equal(hier_dbg, ref_hier_ids), "Hier fine 4096->1024 ids mismatch"
    assert torch.equal(hier_paged, ref_hier_paged), "Hier fine 4096->1024 paged_indices mismatch"

    # 4. 18-layer / 36-layer microbenchmark at `b_local=6` (`TP=2 B=12`) and `b_local=7` (`TP=2 B=14`)
    bench = {}
    for bl in (6, 7):
        s_flat = (
            torch.randn((bl, 8, 131328), device="cuda", dtype=torch.float32).relu() * 0.4
            + torch.randn((bl, 8, 131328), device="cuda", dtype=torch.float32).relu() * 0.4
        ).contiguous()
        s_flat[:, :, :4] = 1e30
        s_flat[:, :, 131072 - 124 : 131072] = 1e30
        s_flat[:, :, 131072:] = -float("inf")
        p_bl = torch.full((bl,), 131071, device="cuda", dtype=torch.int64)
        sm_flat = compute_subtile_max_i16_ref(s_flat, active_lengths=p_bl + 1)
        pg_flat = torch.empty((bl * 8 * 1024,), device="cuda", dtype=torch.int32)

        s_sp = (torch.randn((bl, 8, 131328), device="cuda", dtype=torch.float32) - 2.65).relu().contiguous()
        s_sp[:, :, :4] = 1e30
        s_sp[:, :, 131072 - 124 : 131072] = 1e30
        s_sp[:, :, 131072:] = -float("inf")
        sm_sp = compute_subtile_max_i16_ref(s_sp, active_lengths=p_bl + 1)

        # Signed-weight CleanGroupIndexer realistic mix (`w_0, w_1 in R`: ~25% groups all <= 0 on non-local tokens!)
        w0 = torch.tensor([0.8, -0.9, 0.6, -0.7, 0.5, 0.9, -1.2, 0.4], device="cuda", dtype=torch.float32)[None, :, None]
        w1 = torch.tensor([0.5, -1.1, -0.4, 0.8, -0.8, 0.3, -0.6, -0.2], device="cuda", dtype=torch.float32)[None, :, None]
        s_signed = (
            w0 * (torch.randn((bl, 8, 131328), device="cuda", dtype=torch.float32) + 0.5).relu()
            + w1 * (torch.randn((bl, 8, 131328), device="cuda", dtype=torch.float32) + 0.5).relu()
        ).contiguous()
        s_signed[0, 1, 777] = -1e-42  # negative subnormal (`zb == 1023u`, strictly < 0.0f!)
        s_signed[:, :, :8] = 1e30
        s_signed[:, :, 131072 - 120 : 131072] = 1e30
        s_signed[:, :, 131072:] = -float("inf")
        sm_signed = compute_subtile_max_i16_ref(s_signed, active_lengths=p_bl + 1)
        ref_signed = canonical_position_topk(s_signed, 1024, active_lengths=p_bl + 1)
        dbg_signed = torch.empty_like(ref_signed)
        for cb_s in (1, 2, 4, 8, 16):
            sel.select_flat_to_paged(s_signed, p_bl, pg_flat, k=1024, kv_capacity=131328, debug_ids_out=dbg_signed, cluster_blocks=cb_s)
            assert torch.equal(dbg_signed, ref_signed), f"v6.3 Flat signed-mix mismatch (cb={cb_s})"
            dbg_signed.zero_()
            sel.select_subtile_flat_to_paged(s_signed, sm_signed, p_bl, pg_flat, k=1024, kv_capacity=131328, debug_ids_out=dbg_signed, cluster_blocks=cb_s)
            assert torch.equal(dbg_signed, ref_signed), f"v6.3 Subtile signed-mix mismatch (cb={cb_s})"

        for _ in range(5):
            sel.select_flat_to_paged(s_flat, p_bl, pg_flat, k=1024, kv_capacity=131328)
            sel.select_subtile_flat_to_paged(s_flat, sm_flat, p_bl, pg_flat, k=1024, kv_capacity=131328)
            sel.select_subtile_flat_to_paged(s_sp, sm_sp, p_bl, pg_flat, k=1024, kv_capacity=131328)
            sel.select_subtile_flat_to_paged(s_signed, sm_signed, p_bl, pg_flat, k=1024, kv_capacity=131328)
        torch.cuda.synchronize()

        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(18):
            sel.select_flat_to_paged(s_flat, p_bl, pg_flat, k=1024, kv_capacity=131328)
        e_ev.record()
        e_ev.synchronize()
        v4_flat_18l_ms = float(s_ev.elapsed_time(e_ev))

        s_ev.record()
        for _ in range(18):
            sel.select_subtile_flat_to_paged(s_flat, sm_flat, p_bl, pg_flat, k=1024, kv_capacity=131328)
        e_ev.record()
        e_ev.synchronize()
        v5_flat_18l_ms = float(s_ev.elapsed_time(e_ev))

        s_ev.record()
        for _ in range(18):
            sel.select_subtile_flat_to_paged(s_sp, sm_sp, p_bl, pg_flat, k=1024, kv_capacity=131328)
        e_ev.record()
        e_ev.synchronize()
        v62_sparse_relu_18l_ms = float(s_ev.elapsed_time(e_ev))

        s_ev.record()
        for _ in range(18):
            sel.select_subtile_flat_to_paged(s_signed, sm_signed, p_bl, pg_flat, k=1024, kv_capacity=131328)
        e_ev.record()
        e_ev.synchronize()
        v63_signed_mix_18l_ms = float(s_ev.elapsed_time(e_ev))

        s_coarse = (torch.randn((bl, 131328), device="cuda", dtype=torch.float32) * 2.0 - 1.5).contiguous()
        s_coarse[:, :8] = 1e30
        s_coarse[:, 131072 - 120 : 131072] = 1e30
        s_coarse[:, 131072:] = -float("inf")
        sm_coarse = compute_subtile_max_i16_ref(s_coarse, active_lengths=p_bl + 1)
        c_out = torch.empty((bl, 4096), device="cuda", dtype=torch.int64)
        s_fine = torch.randn((bl, 8, 4096), device="cuda", dtype=torch.float32).contiguous()

        s_ev.record()
        for _ in range(18):
            c4 = sel.select_positions_i64(s_coarse, 4096, p_bl)
            sel.select_hier_fine_to_paged(s_fine, c4, pg_flat, kv_capacity=131328)
        e_ev.record()
        e_ev.synchronize()
        v4_hier_18l_ms = float(s_ev.elapsed_time(e_ev))

        s_ev.record()
        for _ in range(18):
            sel.select_subtile_positions_i64_into(s_coarse, sm_coarse, c_out, 4096, p_bl)
            sel.select_hier_fine_to_paged(s_fine, c_out, pg_flat, kv_capacity=131328)
        e_ev.record()
        e_ev.synchronize()
        v5_hier_18l_ms = float(s_ev.elapsed_time(e_ev))

        bench[f"bl{bl}"] = {
            "flat_18l_v4_ms": round(v4_flat_18l_ms, 3),
            "flat_18l_v5_ms": round(v5_flat_18l_ms, 3),
            "sparse_relu_18l_v62_ms": round(v62_sparse_relu_18l_ms, 3),
            "signed_mix_18l_v63_ms": round(v63_signed_mix_18l_ms, 3),
            "flat_speedup": round(v4_flat_18l_ms / max(v63_signed_mix_18l_ms, 1e-6), 2),
            "hier_18l_v4_ms": round(v4_hier_18l_ms, 3),
            "hier_18l_v5_ms": round(v5_hier_18l_ms, 3),
            "hier_speedup": round(v4_hier_18l_ms / max(v5_hier_18l_ms, 1e-6), 2),
        }

    return {
        "passed": True,
        "so_path": str(sel.so_path),
        "cb_table_v4": sel._cb_table,
        "sub_cb_table_1024": sel._sub_cb_table_1024,
        "sub_cb_table_4096": sel._sub_cb_table_4096,
        "bench_18layers": bench,
        "flat_128k_exact": True,
        "all_ties_overflow_exact": True,
        "coarse_4096_exact": True,
        "hier_fine_4096_to_1024_exact": True,
    }
