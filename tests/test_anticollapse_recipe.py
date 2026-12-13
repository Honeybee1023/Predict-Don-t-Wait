"""CPU unit tests for the principled anti-collapse recipe, suites, and health guard
in `scripts/train_track1a_v2_balancing.py`.

Runs with real PyTorch when available, AND runs cleanly in zero-torch CPU environments
(e.g. a Python without PyTorch) via a module-scoped pure-Python
PyTorch + reverse-mode autograd + Adam shim that is torn down after this module finishes
so sibling test modules never see a polluted `sys.modules`.
"""

from __future__ import annotations

from collections import namedtuple
import importlib.util
import math
from pathlib import Path
import pickle
import random as _py_random
import sys
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINER_PATH = REPO_ROOT / "scripts" / "train_track1a_v2_balancing.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_real_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# ==============================================================================
# Scoped pure-Python PyTorch + reverse-mode autograd + Adam shim (CPU fallback)
# ==============================================================================


class _ShimDType:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _ShimDevice:
    def __init__(self, spec: Any = "cpu") -> None:
        self.spec = str(spec)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ShimDevice) and self.spec == other.spec

    def __repr__(self) -> str:
        return f"device({self.spec!r})"


_FLOAT32 = _ShimDType("float32")
_FLOAT64 = _ShimDType("float64")
_BFLOAT16 = _ShimDType("bfloat16")
_INT64 = _ShimDType("int64")
_INT32 = _ShimDType("int32")
_UINT8 = _ShimDType("uint8")
_BOOL = _ShimDType("bool")

_GRAD_ENABLED = True
_IncompatibleKeys = namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"])


def _prod(shape: Sequence[int]) -> int:
    p = 1
    for s in shape:
        p *= int(s)
    return p


def _strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


def _unravel(idx: int, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    coords = [0] * len(shape)
    rem = idx
    for i in range(len(shape) - 1, -1, -1):
        coords[i] = rem % shape[i]
        rem //= shape[i]
    return tuple(coords)


def _ravel(coords: Sequence[int], strides: Tuple[int, ...]) -> int:
    out = 0
    for c, s in zip(coords, strides):
        out += c * s
    return out


def _broadcast_shapes(sa: Tuple[int, ...], sb: Tuple[int, ...]) -> Tuple[int, ...]:
    na, nb = len(sa), len(sb)
    n = max(na, nb)
    pa = (1,) * (n - na) + sa
    pb = (1,) * (n - nb) + sb
    res = []
    for a, b in zip(pa, pb):
        if a == b:
            res.append(a)
        elif a == 1:
            res.append(b)
        elif b == 1:
            res.append(a)
        else:
            raise ValueError(f"Cannot broadcast shapes {sa} and {sb}")
    return tuple(res)


def _broadcast_index_map(
    out_shape: Tuple[int, ...],
    in_shape: Tuple[int, ...],
) -> List[int]:
    n_out = len(out_shape)
    n_in = len(in_shape)
    pad = (1,) * (n_out - n_in) + in_shape
    in_st = _strides(in_shape)
    total = _prod(out_shape)
    mapping: List[int] = [0] * total
    for idx in range(total):
        coords = _unravel(idx, out_shape)
        in_coords = []
        for dim_i in range(n_in):
            o_dim = dim_i + (n_out - n_in)
            in_coords.append(0 if pad[o_dim] == 1 else coords[o_dim])
        mapping[idx] = _ravel(in_coords, in_st) if n_in > 0 else 0
    return mapping


def _infer_shape_and_flat(data: Any) -> Tuple[Tuple[int, ...], List[float]]:
    if isinstance(data, _ShimTensor):
        return data._shape, list(data._data)
    if isinstance(data, (int, float, bool)):
        return (), [float(data)]
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return (0,), []
        if isinstance(data[0], (list, tuple)):
            sub_shapes: List[Tuple[int, ...]] = []
            buf: List[float] = []
            for item in data:
                sh, sub_buf = _infer_shape_and_flat(item)
                sub_shapes.append(sh)
                buf.extend(sub_buf)
            return (len(data),) + sub_shapes[0], buf
        return (len(data),), [float(x) for x in data]
    raise TypeError(f"Unsupported tensor data type: {type(data)!r}")


def _to_nested(flat: Sequence[float], shape: Tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    stride = _prod(shape[1:])
    return [_to_nested(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _norm_dims(dim: Any, ndim: int) -> Tuple[int, ...]:
    if dim is None:
        return tuple(range(ndim))
    if isinstance(dim, int):
        d = dim if dim >= 0 else ndim + dim
        return (d,)
    return tuple(d if d >= 0 else ndim + d for d in dim)


def _as_tensor(x: Any, dtype: _ShimDType = _FLOAT32, device: Any = "cpu") -> "_ShimTensor":
    if isinstance(x, _ShimTensor):
        return x
    return _ShimTensor(x, dtype=dtype, device=device)


class _ShimGenerator:
    def __init__(self, device: Any = "cpu") -> None:
        self.device = device if isinstance(device, _ShimDevice) else _ShimDevice(device)
        self._rng = _py_random.Random(0)

    def manual_seed(self, seed: int) -> "_ShimGenerator":
        self._rng.seed(int(seed))
        return self

    def get_state(self) -> Any:
        return self._rng.getstate()

    def set_state(self, state: Any) -> None:
        self._rng.setstate(state)


class _ShimTensor:
    def __init__(
        self,
        data: Any,
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: _ShimDType = _FLOAT32,
        device: Any = "cpu",
        requires_grad: bool = False,
        _parents: Tuple["_ShimTensor", ...] = (),
        _backward_fn: Optional[Callable[[List[float]], None]] = None,
    ) -> None:
        if shape is not None and isinstance(data, list):
            self._shape = tuple(int(s) for s in shape)
            self._data = [float(v) for v in data]
        else:
            sh, buf = _infer_shape_and_flat(data)
            self._shape = sh if shape is None else tuple(int(s) for s in shape)
            self._data = buf
        self.dtype = dtype
        self.device = device if isinstance(device, _ShimDevice) else _ShimDevice(device)
        self.requires_grad = bool(requires_grad)
        self.grad: Optional[_ShimTensor] = None
        self._parents = _parents
        self._backward_fn = _backward_fn

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def numel(self) -> int:
        return _prod(self._shape)

    def item(self) -> float:
        assert len(self._data) == 1
        return float(self._data[0])

    def tolist(self) -> Any:
        return _to_nested(self._data, self._shape)

    def clone(self) -> "_ShimTensor":
        return _ShimTensor(list(self._data), shape=self._shape, dtype=self.dtype, device=self.device)

    def contiguous(self) -> "_ShimTensor":
        return self

    def detach(self) -> "_ShimTensor":
        return _ShimTensor(list(self._data), shape=self._shape, dtype=self.dtype, device=self.device, requires_grad=False)

    def cpu(self) -> "_ShimTensor":
        return _ShimTensor(list(self._data), shape=self._shape, dtype=self.dtype, device="cpu", requires_grad=self.requires_grad)

    def to(self, *args: Any, **kwargs: Any) -> "_ShimTensor":
        dtype = kwargs.get("dtype", self.dtype)
        device = kwargs.get("device", self.device)
        for a in args:
            if isinstance(a, _ShimDType):
                dtype = a
            elif isinstance(a, (_ShimDevice, str)):
                device = a
        data = [float(int(v != 0.0)) for v in self._data] if dtype is _UINT8 else list(self._data)
        req = _GRAD_ENABLED and self.requires_grad and dtype in (_FLOAT32, _FLOAT64, _BFLOAT16)
        out = _ShimTensor(data, shape=self._shape, dtype=dtype, device=device, requires_grad=req)
        if req:
            out._parents = (self,)
            out._backward_fn = lambda g: self._accum_grad(g)
        return out

    def float(self) -> "_ShimTensor":
        return self.to(dtype=_FLOAT32)

    def double(self) -> "_ShimTensor":
        return self.to(dtype=_FLOAT64)

    def copy_(self, other: "_ShimTensor") -> "_ShimTensor":
        assert self._shape == other._shape
        self._data = list(other._data)
        return self

    def zero_(self) -> "_ShimTensor":
        self._data = [0.0] * len(self._data)
        return self

    def _accum_grad(self, g: List[float]) -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = _ShimTensor(list(g), shape=self._shape, dtype=_FLOAT32, device=self.device)
        else:
            self.grad._data = [a + b for a, b in zip(self.grad._data, g)]

    def backward(self) -> None:
        topo: List[_ShimTensor] = []
        visited: set[int] = set()

        def _dfs(node: _ShimTensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for p in node._parents:
                _dfs(p)
            topo.append(node)

        _dfs(self)
        grads: Dict[int, List[float]] = {id(self): [1.0] * len(self._data)}
        for node in reversed(topo):
            g = grads.get(id(node))
            if g is None:
                continue
            if len(node._parents) == 0 and node.requires_grad:
                node._accum_grad(g)
            if node._backward_fn is not None:
                # Capture gradients deposited into parents during backward_fn
                before = {id(p): (list(p.grad._data) if p.grad is not None else None) for p in node._parents}
                node._backward_fn(g)
                for p in node._parents:
                    pid = id(p)
                    if p.grad is None:
                        continue
                    prev = before[pid]
                    delta = p.grad._data if prev is None else [a - b for a, b in zip(p.grad._data, prev)]
                    if len(p._parents) > 0:
                        # Non-leaf: route through topo map and restore p.grad
                        p.grad = None if prev is None else _ShimTensor(prev, shape=p._shape, dtype=_FLOAT32, device=p.device)
                        if pid in grads:
                            grads[pid] = [a + b for a, b in zip(grads[pid], delta)]
                        else:
                            grads[pid] = list(delta)

    # --- Indexing & shape manipulation ---
    def __getitem__(self, idx: Any) -> "_ShimTensor":
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._shape[0])
            row_sz = _prod(self._shape[1:])
            out_data: List[float] = []
            picked = list(range(start, stop, step))
            for r in picked:
                out_data.extend(self._data[r * row_sz : (r + 1) * row_sz])
            new_shape = (len(picked),) + self._shape[1:]
            req = _GRAD_ENABLED and self.requires_grad
            out = _ShimTensor(out_data, shape=new_shape, dtype=self.dtype, device=self.device, requires_grad=req)
            if req:
                def _bwd(g: List[float]) -> None:
                    gp = [0.0] * len(self._data)
                    for i, r in enumerate(picked):
                        for k in range(row_sz):
                            gp[r * row_sz + k] += g[i * row_sz + k]
                    self._accum_grad(gp)
                out._parents = (self,)
                out._backward_fn = _bwd
            return out
        if isinstance(idx, int):
            i = idx if idx >= 0 else self._shape[0] + idx
            row_sz = _prod(self._shape[1:])
            sub = self._data[i * row_sz : (i + 1) * row_sz]
            return _ShimTensor(sub, shape=self._shape[1:], dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"Unsupported indexing {idx!r}")

    def reshape(self, *shape: int) -> "_ShimTensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        total = self.numel()
        neg_idx = [i for i, s in enumerate(shape) if s == -1]
        new_sh = list(shape)
        if neg_idx:
            known = 1
            for s in shape:
                if s != -1:
                    known *= s
            new_sh[neg_idx[0]] = total // known
        req = _GRAD_ENABLED and self.requires_grad
        out = _ShimTensor(list(self._data), shape=tuple(new_sh), dtype=self.dtype, device=self.device, requires_grad=req)
        if req:
            out._parents = (self,)
            out._backward_fn = lambda g: self._accum_grad(g)
        return out

    def unsqueeze(self, dim: int) -> "_ShimTensor":
        d = dim if dim >= 0 else self.ndim + 1 + dim
        new_sh = self._shape[:d] + (1,) + self._shape[d:]
        return self.reshape(*new_sh)

    def permute(self, *dims: int) -> "_ShimTensor":
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        new_sh = tuple(self._shape[d] for d in dims)
        old_st = _strides(self._shape)
        total = _prod(new_sh)
        mapping = [0] * total
        out_data = [0.0] * total
        for idx in range(total):
            nc = _unravel(idx, new_sh)
            oc = [0] * self.ndim
            for i, d in enumerate(dims):
                oc[d] = nc[i]
            src = _ravel(oc, old_st)
            mapping[idx] = src
            out_data[idx] = self._data[src]
        req = _GRAD_ENABLED and self.requires_grad
        out = _ShimTensor(out_data, shape=new_sh, dtype=self.dtype, device=self.device, requires_grad=req)
        if req:
            def _bwd(g: List[float]) -> None:
                gp = [0.0] * len(self._data)
                for idx, src in enumerate(mapping):
                    gp[src] += g[idx]
                self._accum_grad(gp)
            out._parents = (self,)
            out._backward_fn = _bwd
        return out

    def transpose(self, dim0: int, dim1: int) -> "_ShimTensor":
        d0 = dim0 if dim0 >= 0 else self.ndim + dim0
        d1 = dim1 if dim1 >= 0 else self.ndim + dim1
        dims = list(range(self.ndim))
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return self.permute(*dims)

    # --- Elementwise arithmetic with broadcasting + autograd ---
    def _binary(
        self,
        other: Any,
        fwd: Callable[[float, float], float],
        bwd_a: Callable[[float, float, float], float],
        bwd_b: Callable[[float, float, float], float],
    ) -> "_ShimTensor":
        b = _as_tensor(other, dtype=self.dtype, device=self.device)
        out_sh = _broadcast_shapes(self._shape, b._shape)
        ma = _broadcast_index_map(out_sh, self._shape)
        mb = _broadcast_index_map(out_sh, b._shape)
        out_data = [fwd(self._data[ia], b._data[ib]) for ia, ib in zip(ma, mb)]
        req = _GRAD_ENABLED and (self.requires_grad or b.requires_grad)
        out = _ShimTensor(out_data, shape=out_sh, dtype=self.dtype, device=self.device, requires_grad=req)
        if req:
            parents = tuple(p for p in (self, b) if p.requires_grad)

            def _bwd(g: List[float]) -> None:
                if self.requires_grad:
                    ga = [0.0] * len(self._data)
                    for k, (ia, ib) in enumerate(zip(ma, mb)):
                        ga[ia] += bwd_a(self._data[ia], b._data[ib], g[k])
                    self._accum_grad(ga)
                if b.requires_grad:
                    gb = [0.0] * len(b._data)
                    for k, (ia, ib) in enumerate(zip(ma, mb)):
                        gb[ib] += bwd_b(self._data[ia], b._data[ib], g[k])
                    b._accum_grad(gb)

            out._parents = parents
            out._backward_fn = _bwd
        return out

    def __add__(self, other: Any) -> "_ShimTensor":
        return self._binary(other, lambda x, y: x + y, lambda x, y, g: g, lambda x, y, g: g)

    def __radd__(self, other: Any) -> "_ShimTensor":
        return _as_tensor(other, dtype=self.dtype, device=self.device).__add__(self)

    def __sub__(self, other: Any) -> "_ShimTensor":
        return self._binary(other, lambda x, y: x - y, lambda x, y, g: g, lambda x, y, g: -g)

    def __rsub__(self, other: Any) -> "_ShimTensor":
        return _as_tensor(other, dtype=self.dtype, device=self.device).__sub__(self)

    def __mul__(self, other: Any) -> "_ShimTensor":
        return self._binary(other, lambda x, y: x * y, lambda x, y, g: g * y, lambda x, y, g: g * x)

    def __rmul__(self, other: Any) -> "_ShimTensor":
        return _as_tensor(other, dtype=self.dtype, device=self.device).__mul__(self)

    def __truediv__(self, other: Any) -> "_ShimTensor":
        return self._binary(
            other,
            lambda x, y: x / y,
            lambda x, y, g: g / y,
            lambda x, y, g: -g * x / (y * y),
        )

    def __rtruediv__(self, other: Any) -> "_ShimTensor":
        return _as_tensor(other, dtype=self.dtype, device=self.device).__truediv__(self)

    def __neg__(self) -> "_ShimTensor":
        return self * -1.0

    def __gt__(self, other: Any) -> "_ShimTensor":
        b = _as_tensor(other, dtype=self.dtype, device=self.device)
        out_sh = _broadcast_shapes(self._shape, b._shape)
        ma = _broadcast_index_map(out_sh, self._shape)
        mb = _broadcast_index_map(out_sh, b._shape)
        return _ShimTensor(
            [1.0 if self._data[ia] > b._data[ib] else 0.0 for ia, ib in zip(ma, mb)],
            shape=out_sh,
            dtype=_BOOL,
            device=self.device,
        )

    def __ge__(self, other: Any) -> "_ShimTensor":
        b = _as_tensor(other, dtype=self.dtype, device=self.device)
        out_sh = _broadcast_shapes(self._shape, b._shape)
        ma = _broadcast_index_map(out_sh, self._shape)
        mb = _broadcast_index_map(out_sh, b._shape)
        return _ShimTensor(
            [1.0 if self._data[ia] >= b._data[ib] else 0.0 for ia, ib in zip(ma, mb)],
            shape=out_sh,
            dtype=_BOOL,
            device=self.device,
        )

    def __le__(self, other: Any) -> "_ShimTensor":
        b = _as_tensor(other, dtype=self.dtype, device=self.device)
        out_sh = _broadcast_shapes(self._shape, b._shape)
        ma = _broadcast_index_map(out_sh, self._shape)
        mb = _broadcast_index_map(out_sh, b._shape)
        return _ShimTensor(
            [1.0 if self._data[ia] <= b._data[ib] else 0.0 for ia, ib in zip(ma, mb)],
            shape=out_sh,
            dtype=_BOOL,
            device=self.device,
        )

    def __lt__(self, other: Any) -> "_ShimTensor":
        b = _as_tensor(other, dtype=self.dtype, device=self.device)
        out_sh = _broadcast_shapes(self._shape, b._shape)
        ma = _broadcast_index_map(out_sh, self._shape)
        mb = _broadcast_index_map(out_sh, b._shape)
        return _ShimTensor(
            [1.0 if self._data[ia] < b._data[ib] else 0.0 for ia, ib in zip(ma, mb)],
            shape=out_sh,
            dtype=_BOOL,
            device=self.device,
        )

    def _unary(self, fwd: Callable[[float], float], deriv: Callable[[float], float]) -> "_ShimTensor":
        out_data = [fwd(x) for x in self._data]
        req = _GRAD_ENABLED and self.requires_grad
        out = _ShimTensor(out_data, shape=self._shape, dtype=self.dtype, device=self.device, requires_grad=req)
        if req:
            out._parents = (self,)
            out._backward_fn = lambda g: self._accum_grad([gi * deriv(xi) for xi, gi in zip(self._data, g)])
        return out

    def square(self) -> "_ShimTensor":
        return self._unary(lambda x: x * x, lambda x: 2.0 * x)

    def sqrt(self) -> "_ShimTensor":
        return self._unary(lambda x: math.sqrt(max(x, 0.0)), lambda x: 0.5 / math.sqrt(max(x, 1e-18)))

    def log(self) -> "_ShimTensor":
        return self._unary(lambda x: math.log(max(x, 1e-30)), lambda x: 1.0 / max(x, 1e-30))

    def exp(self) -> "_ShimTensor":
        return self._unary(lambda x: math.exp(max(min(x, 80.0), -80.0)), lambda x: math.exp(max(min(x, 80.0), -80.0)))

    def abs(self) -> "_ShimTensor":
        return self._unary(lambda x: abs(x), lambda x: 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0))

    def clamp_min(self, lo: float) -> "_ShimTensor":
        v = float(lo)
        return self._unary(lambda x: x if x >= v else v, lambda x: 1.0 if x >= v else 0.0)

    def sigmoid(self) -> "_ShimTensor":
        def _sig(x: float) -> float:
            if x >= 0.0:
                return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
            ex = math.exp(max(x, -60.0))
            return ex / (1.0 + ex)
        return self._unary(_sig, lambda x: _sig(x) * (1.0 - _sig(x)))

    # --- Reductions ---
    def sum(self, dim: Any = None, keepdim: bool = False) -> "_ShimTensor":
        dims = set(_norm_dims(dim, self.ndim))
        if len(dims) == self.ndim and not keepdim:
            total = sum(self._data)
            req = _GRAD_ENABLED and self.requires_grad
            out = _ShimTensor([total], shape=(), dtype=self.dtype, device=self.device, requires_grad=req)
            if req:
                out._parents = (self,)
                out._backward_fn = lambda g: self._accum_grad([g[0]] * len(self._data))
            return out
        out_sh_keep = tuple(1 if i in dims else s for i, s in enumerate(self._shape))
        out_sh = out_sh_keep if keepdim else tuple(s for i, s in enumerate(self._shape) if i not in dims)
        out_st_keep = _strides(out_sh_keep)
        n_out = _prod(out_sh)
        out_data = [0.0] * n_out
        in_to_out = [0] * len(self._data)
        for idx, val in enumerate(self._data):
            c = _unravel(idx, self._shape)
            oc = tuple(0 if i in dims else c[i] for i in range(self.ndim))
            oi = _ravel(oc, out_st_keep)
            in_to_out[idx] = oi
            out_data[oi] += val
        req = _GRAD_ENABLED and self.requires_grad
        out = _ShimTensor(out_data, shape=out_sh, dtype=self.dtype, device=self.device, requires_grad=req)
        if req:
            out._parents = (self,)
            out._backward_fn = lambda g: self._accum_grad([g[in_to_out[i]] for i in range(len(self._data))])
        return out

    def mean(self, dim: Any = None, keepdim: bool = False) -> "_ShimTensor":
        dims = _norm_dims(dim, self.ndim)
        cnt = _prod([self._shape[d] for d in dims]) if dims else 1
        return self.sum(dim=dim, keepdim=keepdim) / float(max(cnt, 1))

    def min(self) -> "_ShimTensor":
        return _ShimTensor([min(self._data)], shape=(), dtype=self.dtype, device=self.device)

    def max(self) -> "_ShimTensor":
        return _ShimTensor([max(self._data)], shape=(), dtype=self.dtype, device=self.device)

    def argmax(self, dim: int, keepdim: bool = False) -> "_ShimTensor":
        d = dim if dim >= 0 else self.ndim + dim
        out_sh_keep = tuple(1 if i == d else s for i, s in enumerate(self._shape))
        out_sh = out_sh_keep if keepdim else tuple(s for i, s in enumerate(self._shape) if i != d)
        in_st = _strides(self._shape)
        n_out = _prod(out_sh)
        out_data = [0.0] * n_out
        for oi in range(n_out):
            c_keep = list(_unravel(oi, out_sh_keep))
            best_k = 0
            best_v = -float("inf")
            for k in range(self._shape[d]):
                c_keep[d] = k
                v = self._data[_ravel(c_keep, in_st)]
                if v > best_v:
                    best_v = v
                    best_k = k
            out_data[oi] = float(best_k)
        return _ShimTensor(out_data, shape=out_sh, dtype=_INT64, device=self.device)

    def scatter(self, dim: int, index: "_ShimTensor", src: Any) -> "_ShimTensor":
        d = dim if dim >= 0 else self.ndim + dim
        out_data = list(self._data)
        out_st = _strides(self._shape)
        for idx_flat, tgt_k_f in enumerate(index._data):
            coords = list(_unravel(idx_flat, index._shape))
            coords[d] = int(tgt_k_f)
            val = float(src._data[idx_flat]) if isinstance(src, _ShimTensor) else float(src)
            out_data[_ravel(coords, out_st)] = val
        return _ShimTensor(out_data, shape=self._shape, dtype=self.dtype, device=self.device)


def _shim_matmul(a: _ShimTensor, b: _ShimTensor) -> _ShimTensor:
    assert a.ndim >= 2 and b.ndim >= 2
    m, k = a._shape[-2], a._shape[-1]
    k2, n = b._shape[-2], b._shape[-1]
    assert k == k2, f"matmul inner dim mismatch: {a._shape} vs {b._shape}"
    batch_sh = _broadcast_shapes(a._shape[:-2], b._shape[:-2])
    out_sh = batch_sh + (m, n)
    n_batch = _prod(batch_sh) if batch_sh else 1
    ma = _broadcast_index_map(batch_sh, a._shape[:-2]) if batch_sh else [0]
    mb = _broadcast_index_map(batch_sh, b._shape[:-2]) if batch_sh else [0]
    out_data = [0.0] * (n_batch * m * n)
    for bi in range(n_batch):
        oa = ma[bi] * m * k
        ob = mb[bi] * k * n
        oo = bi * m * n
        for i in range(m):
            for j in range(n):
                s = 0.0
                for p in range(k):
                    s += a._data[oa + i * k + p] * b._data[ob + p * n + j]
                out_data[oo + i * n + j] = s
    req = _GRAD_ENABLED and (a.requires_grad or b.requires_grad)
    out = _ShimTensor(out_data, shape=out_sh, dtype=a.dtype, device=a.device, requires_grad=req)
    if req:
        parents = tuple(p for p in (a, b) if p.requires_grad)

        def _bwd(g: List[float]) -> None:
            if a.requires_grad:
                ga = [0.0] * len(a._data)
                for bi in range(n_batch):
                    oa = ma[bi] * m * k
                    ob = mb[bi] * k * n
                    oo = bi * m * n
                    for i in range(m):
                        for p in range(k):
                            s = 0.0
                            for j in range(n):
                                s += g[oo + i * n + j] * b._data[ob + p * n + j]
                            ga[oa + i * k + p] += s
                a._accum_grad(ga)
            if b.requires_grad:
                gb = [0.0] * len(b._data)
                for bi in range(n_batch):
                    oa = ma[bi] * m * k
                    ob = mb[bi] * k * n
                    oo = bi * m * n
                    for p in range(k):
                        for j in range(n):
                            s = 0.0
                            for i in range(m):
                                s += a._data[oa + i * k + p] * g[oo + i * n + j]
                            gb[ob + p * n + j] += s
                b._accum_grad(gb)

        out._parents = parents
        out._backward_fn = _bwd
    return out


class _ShimParameter(_ShimTensor):
    def __init__(self, data: _ShimTensor, requires_grad: bool = True) -> None:
        super().__init__(list(data._data), shape=data._shape, dtype=data.dtype, device=data.device, requires_grad=requires_grad)


class _ShimModule:
    def __init__(self) -> None:
        self._modules: Dict[str, Any] = {}
        self._parameters: Dict[str, Optional[_ShimParameter]] = {}
        self._buffers: Dict[str, Optional[_ShimTensor]] = {}
        self.training: bool = True

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_modules", "_parameters", "_buffers", "training"):
            object.__setattr__(self, name, value)
            return
        if isinstance(value, _ShimParameter):
            self._parameters[name] = value
        elif isinstance(value, _ShimModule):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, tensor: Optional[_ShimTensor]) -> None:
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def train(self, mode: bool = True) -> "_ShimModule":
        self.training = bool(mode)
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> "_ShimModule":
        return self.train(False)

    def state_dict(self, prefix: str = "") -> Dict[str, _ShimTensor]:
        out: Dict[str, _ShimTensor] = {}
        for k, p in self._parameters.items():
            if p is not None:
                out[prefix + k] = p.detach().clone()
        for k, b in self._buffers.items():
            if b is not None:
                out[prefix + k] = b.detach().clone()
        for k, m in self._modules.items():
            out.update(m.state_dict(prefix=f"{prefix}{k}."))
        return out

    def load_state_dict(self, state_dict: Dict[str, _ShimTensor], strict: bool = True) -> Any:
        expected = self.state_dict()
        missing = [k for k in expected if k not in state_dict]
        unexpected = [k for k in state_dict if k not in expected]
        if strict and (missing or unexpected):
            raise RuntimeError(f"load_state_dict mismatch: missing={missing}, unexpected={unexpected}")

        def _apply(mod: _ShimModule, prefix: str) -> None:
            for k, p in mod._parameters.items():
                fk = prefix + k
                if p is not None and fk in state_dict:
                    p.copy_(state_dict[fk])
            for k, b in mod._buffers.items():
                fk = prefix + k
                if b is not None and fk in state_dict:
                    b.copy_(state_dict[fk])
            for k, sub in mod._modules.items():
                _apply(sub, f"{prefix}{k}.")

        _apply(self, "")
        return _IncompatibleKeys(missing_keys=missing, unexpected_keys=unexpected)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)  # type: ignore[attr-defined]


class _ShimModuleList(_ShimModule):
    def __init__(self, modules: Sequence[_ShimModule] = ()) -> None:
        super().__init__()
        self._list: List[_ShimModule] = []
        for idx, m in enumerate(modules):
            self._list.append(m)
            self._modules[str(idx)] = m

    def __len__(self) -> int:
        return len(self._list)

    def __getitem__(self, idx: int) -> _ShimModule:
        return self._list[idx]

    def __iter__(self):
        return iter(self._list)


class _ShimLinear(_ShimModule):
    def __init__(self, in_f: int, out_f: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = _ShimParameter(_ShimTensor([0.0] * (out_f * in_f), shape=(out_f, in_f)))
        if bias:
            self.bias = _ShimParameter(_ShimTensor([0.0] * out_f, shape=(out_f,)))
        else:
            self.bias = None


class _ShimAdam:
    def __init__(
        self,
        params: Sequence[_ShimTensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.t = 0
        self.m = [[0.0] * len(p._data) for p in self.params]
        self.v = [[0.0] * len(p._data) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for pi, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad._data
            mp = self.m[pi]
            vp = self.v[pi]
            for i in range(len(p._data)):
                mp[i] = self.b1 * mp[i] + (1.0 - self.b1) * g[i]
                vp[i] = self.b2 * vp[i] + (1.0 - self.b2) * (g[i] * g[i])
                m_hat = mp[i] / bc1
                v_hat = vp[i] / bc2
                p._data[i] -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


class _GradCtx:
    def __init__(self, mode: bool) -> None:
        self.mode = mode
        self.prev = True

    def __enter__(self) -> None:
        global _GRAD_ENABLED
        self.prev = _GRAD_ENABLED
        _GRAD_ENABLED = self.mode

    def __exit__(self, *args: Any) -> None:
        global _GRAD_ENABLED
        _GRAD_ENABLED = self.prev


def _build_shim_modules() -> Dict[str, types.ModuleType]:
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    f_mod = types.ModuleType("torch.nn.functional")
    init_mod = types.ModuleType("torch.nn.init")
    dist_mod = types.ModuleType("torch.distributed")
    optim_mod = types.ModuleType("torch.optim")

    torch_mod.Tensor = _ShimTensor  # type: ignore[attr-defined]
    torch_mod.Generator = _ShimGenerator  # type: ignore[attr-defined]
    torch_mod.device = _ShimDevice  # type: ignore[attr-defined]
    torch_mod.float32 = _FLOAT32  # type: ignore[attr-defined]
    torch_mod.float64 = _FLOAT64  # type: ignore[attr-defined]
    torch_mod.bfloat16 = _BFLOAT16  # type: ignore[attr-defined]
    torch_mod.int64 = _INT64  # type: ignore[attr-defined]
    torch_mod.int32 = _INT32  # type: ignore[attr-defined]
    torch_mod.uint8 = _UINT8  # type: ignore[attr-defined]
    torch_mod.bool = _BOOL  # type: ignore[attr-defined]

    torch_mod.tensor = lambda data, dtype=_FLOAT32, device="cpu", requires_grad=False: _ShimTensor(  # type: ignore[attr-defined]
        data, dtype=dtype, device=device, requires_grad=requires_grad
    )
    torch_mod.zeros = lambda shape, dtype=_FLOAT32, device="cpu": _ShimTensor(  # type: ignore[attr-defined]
        [0.0] * _prod((shape,) if isinstance(shape, int) else shape),
        shape=(shape,) if isinstance(shape, int) else tuple(shape),
        dtype=dtype,
        device=device,
    )
    torch_mod.ones = lambda shape, dtype=_FLOAT32, device="cpu": _ShimTensor(  # type: ignore[attr-defined]
        [1.0] * _prod((shape,) if isinstance(shape, int) else shape),
        shape=(shape,) if isinstance(shape, int) else tuple(shape),
        dtype=dtype,
        device=device,
    )
    torch_mod.full = lambda shape, fill_value, dtype=_FLOAT32, device="cpu": _ShimTensor(  # type: ignore[attr-defined]
        [float(fill_value)] * _prod((shape,) if isinstance(shape, int) else shape),
        shape=(shape,) if isinstance(shape, int) else tuple(shape),
        dtype=dtype,
        device=device,
    )

    def _eye(n: int, device: Any = "cpu", dtype: _ShimDType = _FLOAT32) -> _ShimTensor:
        data = [1.0 if i == j else 0.0 for i in range(n) for j in range(n)]
        return _ShimTensor(data, shape=(n, n), dtype=dtype, device=device)

    _default_rng = _py_random.Random(12345)

    def _rand(shape: Sequence[int], device: Any = "cpu", dtype: _ShimDType = _FLOAT32, generator: Optional[_ShimGenerator] = None) -> _ShimTensor:
        sh = (shape,) if isinstance(shape, int) else tuple(shape)
        rng = generator._rng if generator is not None else _default_rng
        return _ShimTensor([rng.random() for _ in range(_prod(sh))], shape=sh, dtype=dtype, device=device)

    def _cat(tensors: Sequence[_ShimTensor], dim: int = 0) -> _ShimTensor:
        assert dim == 0
        out_data: List[float] = []
        tot0 = 0
        tail = tensors[0]._shape[1:]
        for t in tensors:
            tot0 += t._shape[0]
            out_data.extend(t._data)
        return _ShimTensor(out_data, shape=(tot0,) + tail, dtype=tensors[0].dtype, device=tensors[0].device)

    def _where(cond: _ShimTensor, x: _ShimTensor, y: _ShimTensor) -> _ShimTensor:
        return _ShimTensor(
            [xv if cv > 0.5 else yv for cv, xv, yv in zip(cond._data, x._data, y._data)],
            shape=x._shape,
            dtype=x.dtype,
            device=x.device,
        )

    def _quantile(x: _ShimTensor, q: float) -> _ShimTensor:
        vals = sorted(x._data)
        n = len(vals)
        pos = float(q) * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        w = pos - lo
        return _ShimTensor([vals[lo] * (1.0 - w) + vals[hi] * w], shape=(), dtype=_FLOAT32, device=x.device)

    def _round(x: _ShimTensor) -> _ShimTensor:
        return _ShimTensor([float(round(v)) for v in x._data], shape=x._shape, dtype=x.dtype, device=x.device)

    def _clamp(x: _ShimTensor, lo: float, hi: float) -> _ShimTensor:
        return _ShimTensor([min(max(v, lo), hi) for v in x._data], shape=x._shape, dtype=x.dtype, device=x.device)

    torch_mod.eye = _eye  # type: ignore[attr-defined]
    torch_mod.rand = _rand  # type: ignore[attr-defined]
    torch_mod.cat = _cat  # type: ignore[attr-defined]
    torch_mod.where = _where  # type: ignore[attr-defined]
    torch_mod.quantile = _quantile  # type: ignore[attr-defined]
    torch_mod.round = _round  # type: ignore[attr-defined]
    torch_mod.clamp = _clamp  # type: ignore[attr-defined]
    torch_mod.sqrt = lambda x: x.sqrt()  # type: ignore[attr-defined]
    torch_mod.log = lambda x: x.log()  # type: ignore[attr-defined]
    torch_mod.exp = lambda x: x.exp()  # type: ignore[attr-defined]
    torch_mod.sigmoid = lambda x: x.sigmoid()  # type: ignore[attr-defined]
    torch_mod.matmul = _shim_matmul  # type: ignore[attr-defined]
    torch_mod.no_grad = lambda: _GradCtx(False)  # type: ignore[attr-defined]
    torch_mod.enable_grad = lambda: _GradCtx(True)  # type: ignore[attr-defined]
    torch_mod.save = lambda obj, path: Path(path).write_bytes(pickle.dumps(obj))  # type: ignore[attr-defined]
    torch_mod.load = lambda path, map_location="cpu", weights_only=False: pickle.loads(Path(path).read_bytes())  # type: ignore[attr-defined]

    def _f_relu(x: _ShimTensor) -> _ShimTensor:
        return x._unary(lambda v: v if v > 0.0 else 0.0, lambda v: 1.0 if v > 0.0 else 0.0)

    def _f_leaky_relu(x: _ShimTensor, negative_slope: float = 0.01) -> _ShimTensor:
        s = float(negative_slope)
        return x._unary(lambda v: v if v > 0.0 else s * v, lambda v: 1.0 if v > 0.0 else s)

    def _f_normalize(x: _ShimTensor, p: float = 2.0, dim: int = -1, eps: float = 1e-12) -> _ShimTensor:
        norm = x.square().sum(dim=dim, keepdim=True).sqrt().clamp_min(eps)
        return x / norm

    f_mod.relu = _f_relu  # type: ignore[attr-defined]
    f_mod.leaky_relu = _f_leaky_relu  # type: ignore[attr-defined]
    f_mod.normalize = _f_normalize  # type: ignore[attr-defined]

    def _init_normal_(t: _ShimTensor, mean: float = 0.0, std: float = 1.0, generator: Optional[_ShimGenerator] = None) -> _ShimTensor:
        rng = generator._rng if generator is not None else _default_rng
        t._data = [rng.gauss(mean, std) for _ in range(len(t._data))]
        return t

    init_mod.normal_ = _init_normal_  # type: ignore[attr-defined]
    init_mod.zeros_ = lambda t: t.zero_()  # type: ignore[attr-defined]

    nn_mod.Module = _ShimModule  # type: ignore[attr-defined]
    nn_mod.ModuleList = _ShimModuleList  # type: ignore[attr-defined]
    nn_mod.Linear = _ShimLinear  # type: ignore[attr-defined]
    nn_mod.Parameter = _ShimParameter  # type: ignore[attr-defined]
    nn_mod.functional = f_mod  # type: ignore[attr-defined]
    nn_mod.init = init_mod  # type: ignore[attr-defined]

    optim_mod.Optimizer = object  # type: ignore[attr-defined]
    optim_mod.Adam = _ShimAdam  # type: ignore[attr-defined]

    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.distributed = dist_mod  # type: ignore[attr-defined]
    torch_mod.optim = optim_mod  # type: ignore[attr-defined]

    # Minimal stubs for non-tested trainer imports in zero-torch mode
    np_mod = types.ModuleType("numpy")
    tf_mod = types.ModuleType("transformers")
    tf_mod.AutoConfig = object  # type: ignore[attr-defined]
    tf_mod.AutoModelForCausalLM = object  # type: ignore[attr-defined]
    tf_mu = types.ModuleType("transformers.modeling_utils")
    tf_mu.ALL_ATTENTION_FUNCTIONS = {}  # type: ignore[attr-defined]

    sa_pkg = types.ModuleType("sparseattn")
    sa_dsa = types.ModuleType("sparseattn.dsa")
    sa_bb = types.ModuleType("sparseattn.dsa.backbone")
    sa_bb.install_fla_conv = lambda m: None  # type: ignore[attr-defined]
    sa_res = types.ModuleType("sparseattn.research")
    sa_ab = types.ModuleType("sparseattn.research.ablation_trainer")
    sa_ab.atomic_torch_save = lambda payload, path: Path(path).write_bytes(pickle.dumps(payload))  # type: ignore[attr-defined]
    sa_ev = types.ModuleType("sparseattn.research.eval_multi_ckpt")
    sa_ev._exact_teacher_probs_for_queries = lambda *a, **kw: None  # type: ignore[attr-defined]
    sa_fk = types.ModuleType("sparseattn.research.fused_rhead_kl")
    sa_fk.fused_rhead_stripe_kl = lambda *a, **kw: None  # type: ignore[attr-defined]
    sa_mu = types.ModuleType("sparseattn.research.muon_opt")
    sa_mu.HybridMuonAdamW = object  # type: ignore[attr-defined]
    sa_td = types.ModuleType("sparseattn.training_data")
    sa_tb = types.ModuleType("sparseattn.training_data.batches")
    sa_tb.PackedDataset = object  # type: ignore[attr-defined]

    sa_iv2 = types.ModuleType("sparseattn.research.indexer_v2")
    from dataclasses import asdict, dataclass as _dc

    @_dc(frozen=True)
    class _StubIndexerV2Config:
        hidden_size: int = 2560
        num_groups: int = 8
        heads_per_group: int = 16
        key_dim: int = 32
        rope_mode: str = "high_freq"
        rope_dim: int = 8
        rope_theta: float = 10_000_000.0
        rope_max_wavelength: float = 2048.0
        pose_target_len: int = 0
        pose_prob: float = 0.0
        activation: str = "lse"
        q_rms_norm: bool = True
        k_rms_norm: bool = True
        per_group_k: bool = True
        sink_tokens: int = 4
        local_window: int = 124
        page_size: int = 1
        layer_share_stride: int = 1
        w_bias_init: float = 0.0

        def validate(self) -> None:
            assert self.key_dim >= 8 and self.key_dim % 2 == 0
            assert self.heads_per_group >= 1

        def to_dict(self) -> Dict[str, object]:
            return asdict(self)

    class _StubIndexerLayer(_ShimModule):
        def __init__(self, cfg: _StubIndexerV2Config, seed: int = 41) -> None:
            super().__init__()
            h_tot = cfg.num_groups * cfg.heads_per_group
            self.wq = _ShimLinear(cfg.hidden_size, h_tot * cfg.key_dim, bias=False)
            self.wk = _ShimLinear(cfg.hidden_size, cfg.num_groups * cfg.key_dim, bias=False)
            self.weights_proj = _ShimLinear(cfg.hidden_size, h_tot, bias=False)
            if cfg.w_bias_init != 0.0:
                self.weights_bias = _ShimParameter(_ShimTensor([float(cfg.w_bias_init)] * h_tot, shape=(h_tot,)))
            g = _ShimGenerator().manual_seed(seed)
            for lin in (self.wq, self.wk, self.weights_proj):
                _init_normal_(lin.weight, 0.0, 0.02, generator=g)

    class _StubLayerSharedIndexerStack(_ShimModule):
        def __init__(self, num_layers: int, cfg: _StubIndexerV2Config, base_seed: int = 41) -> None:
            super().__init__()
            self.layers = _ShimModuleList([_StubIndexerLayer(cfg, seed=base_seed + i) for i in range(num_layers)])

        def for_layer(self, i: int) -> _StubIndexerLayer:
            return self.layers[i]  # type: ignore[return-value]

    sa_iv2.IndexerV2Config = _StubIndexerV2Config  # type: ignore[attr-defined]
    sa_iv2.LayerSharedIndexerStack = _StubLayerSharedIndexerStack  # type: ignore[attr-defined]

    return {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": f_mod,
        "torch.nn.init": init_mod,
        "torch.distributed": dist_mod,
        "torch.optim": optim_mod,
        "numpy": np_mod,
        "transformers": tf_mod,
        "transformers.modeling_utils": tf_mu,
        "sparseattn": sa_pkg,
        "sparseattn.dsa": sa_dsa,
        "sparseattn.dsa.backbone": sa_bb,
        "sparseattn.research": sa_res,
        "sparseattn.research.ablation_trainer": sa_ab,
        "sparseattn.research.eval_multi_ckpt": sa_ev,
        "sparseattn.research.fused_rhead_kl": sa_fk,
        "sparseattn.research.indexer_v2": sa_iv2,
        "sparseattn.research.muon_opt": sa_mu,
        "sparseattn.training_data": sa_td,
        "sparseattn.training_data.batches": sa_tb,
    }


@pytest.fixture(scope="module")
def trainer_env():
    use_real_torch = _has_real_torch()
    saved: Dict[str, Optional[types.ModuleType]] = {}
    if not use_real_torch:
        stubs = _build_shim_modules()
        for k, v in stubs.items():
            saved[k] = sys.modules.get(k)
            sys.modules[k] = v

    mod_name = "_train_track1a_v2_balancing_anticollapse_under_test"
    spec = importlib.util.spec_from_file_location(mod_name, TRAINER_PATH)
    assert spec is not None and spec.loader is not None
    tr_mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = tr_mod
    spec.loader.exec_module(tr_mod)
    import torch

    try:
        yield tr_mod, torch, use_real_torch
    finally:
        sys.modules.pop(mod_name, None)
        for k, orig in saved.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


# ==============================================================================
# Helpers
# ==============================================================================


def _eff_h_from_weights(w_vals: Sequence[float], *, activation: str) -> float:
    if activation == "relu":
        delta = 1e-3
        imps = [0.5 * (v + math.sqrt(v * v + delta * delta)) for v in w_vals]
    else:
        imps = [abs(v) for v in w_vals]
    tot = sum(imps) + 1e-12
    ps = [x / tot for x in imps]
    ent = -sum(p * math.log(max(p, 1e-12)) for p in ps)
    return math.exp(ent)


# ==============================================================================
# 1. Suite Definitions, Polish Warmstart & Zero-Inference-Overhead Export
# ==============================================================================


def test_wave6_anticollapse_suites_and_zero_overhead_export(trainer_env, tmp_path: Path) -> None:
    tr, torch, _ = trainer_env

    lab_specs = tr.build_wave6_anticollapse_lab_specs()
    polish_specs = tr.build_wave6_anticollapse_polish_specs()
    assert len(lab_specs) == 6
    assert len(polish_specs) == 6

    expected_order = [
        "ac_d32_r16_lse_qsw256_s1_int4",
        "ac_d32_r8_lse_qsw256_s1_int4",
        "ac_d32_r16_lse_lin_s1_int4",
        "ac_d32_r16_relu_qsw256_s1_int4",
        "ac_d32_r16_lse_qsw256_s3_int4",
        "ac_d16_r16_lse_qsw256_s1_int4",
    ]
    assert [s["name"] for s in lab_specs] == expected_order
    assert [s["name"] for s in polish_specs] == expected_order

    # Both suites must pass recipe-spec validation with ZERO warnings
    assert tr.validate_recipe_specs(lab_specs) == []
    assert tr.validate_recipe_specs(polish_specs) == []

    # Verify exact comparison axes in wave6_anticollapse_lab
    expected_axes = {
        "ac_d32_r16_lse_qsw256_s1_int4": (32, 16, "lse", 256, True, 1, 8),
        "ac_d32_r8_lse_qsw256_s1_int4": (32, 8, "lse", 256, True, 1, 8),
        "ac_d32_r16_lse_lin_s1_int4": (32, 16, "lse", 0, False, 1, 8),
        "ac_d32_r16_relu_qsw256_s1_int4": (32, 16, "relu", 256, True, 1, 8),
        "ac_d32_r16_lse_qsw256_s3_int4": (32, 16, "lse", 256, True, 3, 8),
        "ac_d16_r16_lse_qsw256_s1_int4": (16, 16, "lse", 256, True, 1, 4),
    }
    lab_by = {s["name"]: s for s in lab_specs}
    pol_by = {s["name"]: s for s in polish_specs}

    arch_keys = (
        "key_dim",
        "heads_per_group",
        "activation",
        "rope_mode",
        "rope_dim",
        "rope_max_wavelength",
        "w_bias_init",
        "input_shift",
        "k_quant_mode",
    )
    for name, (d, r, act, bn, qonly, shift, rdim) in expected_axes.items():
        sp = lab_by[name]
        pp = pol_by[name]
        assert sp["key_dim"] == d
        assert sp["heads_per_group"] == r
        assert sp["activation"] == act
        assert int(sp.get("mlp_bottleneck", 0)) == bn
        assert bool(sp.get("q_only_mlp", False)) is qonly
        assert sp["input_shift"] == shift
        assert sp["rope_dim"] == rdim
        assert sp["k_quant_mode"] == "int4_static_p995"
        assert float(sp["w_balance_reg"]) > 0.0
        assert float(sp["head_decorr_reg"]) > 0.0
        assert float(sp["head_dropout"]) > 0.0
        if act == "relu":
            assert int(sp["relu_leaky_steps"]) > 0
            assert float(sp["relu_dead_reg"]) > 0.0
        else:
            assert float(sp["lse_tau_start"]) > 1.0
            assert float(sp["lfb_gamma"]) > 0.0

        # Polish matches architecture identically, turns off warmup/dropout, keeps mild w_balance_reg
        for ak in arch_keys:
            assert pp[ak] == sp[ak], f"{name}: polish/lab mismatch on {ak}"
        assert int(pp.get("mlp_bottleneck", 0)) == bn
        assert bool(pp.get("q_only_mlp", False)) is qonly
        assert int(pp["relu_leaky_steps"]) == 0
        assert float(pp["head_dropout"]) == 0.0
        assert 0.0 < float(pp["w_balance_reg"]) < float(sp["w_balance_reg"])

    # CLI accepts both new suites
    ap = tr.build_arg_parser()
    assert ap.parse_args(["--out-dir", "/tmp/ac1", "--suite", "wave6_anticollapse_lab"]).suite == "wave6_anticollapse_lab"
    assert ap.parse_args(["--out-dir", "/tmp/ac2", "--suite", "wave6_anticollapse_polish"]).suite == "wave6_anticollapse_polish"

    # Existing suites must remain 100% opt-in unaffected (none set new regularizer fields)
    for builder in (
        tr.build_v2_specs,
        tr.build_d64_frontier_specs,
        tr.build_d64_mlp_gold_specs,
        tr.build_d64_breakthrough_l4_specs,
        tr.build_d64_fast_deploy_specs,
        tr.build_d64_narrow_r_l4_specs,
        tr.build_wave6_recipe_lowcost_128k_specs,
        tr.build_small_d_ladder_specs,
        tr.build_small_d_ladder_v2_specs,
        tr.build_wave6_int4_qat_polish_specs,
        tr.build_wave6_recipe_anticollapse_lab_specs,
    ):
        for sp in builder():
            assert float(sp.get("w_balance_reg", 0.0)) == 0.0
            assert float(sp.get("head_decorr_reg", 0.0)) == 0.0
            assert float(sp.get("relu_dead_reg", 0.0)) == 0.0
            assert float(sp.get("head_dropout", 0.0)) == 0.0
            assert int(sp.get("relu_leaky_steps", 0)) == 0

    # Zero-overhead checkpoint export + seamless `--init-from-dir` polish warmstart
    stage1_dir = tmp_path / "stage1_lab"
    for test_name in (
        "ac_d32_r16_lse_qsw256_s1_int4",
        "ac_d32_r16_lse_lin_s1_int4",
        "ac_d32_r16_relu_qsw256_s1_int4",
    ):
        sp_lab = lab_by[test_name]
        sp_pol = pol_by[test_name]
        icfg = tr.IndexerV2Config(
            hidden_size=32,
            num_groups=2,
            heads_per_group=int(sp_lab["heads_per_group"]),
            key_dim=int(sp_lab["key_dim"]),
            rope_mode=str(sp_lab["rope_mode"]),
            rope_dim=int(sp_lab["rope_dim"]),
            rope_max_wavelength=float(sp_lab["rope_max_wavelength"]),
            activation=str(sp_lab["activation"]),
            q_rms_norm=True,
            k_rms_norm=True,
            per_group_k=True,
            w_bias_init=float(sp_lab["w_bias_init"]),
        )
        w_lab = tr.BalancingStudentWrapper(
            2,
            icfg,
            w_proj_init_std=sp_lab.get("w_proj_init_std"),
            mlp_bottleneck=int(sp_lab.get("mlp_bottleneck", 0)),
            q_only_mlp=bool(sp_lab.get("q_only_mlp", False)),
            adapter_type=str(sp_lab.get("adapter_type", "silu")),
            k_quant_mode=str(sp_lab["k_quant_mode"]),
            seed=41,
        )
        # Simulate learned INT4 scales
        w_lab.train(True)
        for li in range(2):
            _ = w_lab.k_quantizers[li](torch.tensor([float(k - 20) * (0.1 * (li + 1)) for k in range(41)]))
        payload = tr.build_checkpoint_payload(
            w_lab, att_layers=[3, 7], num_attn=2, input_shift=int(sp_lab["input_shift"]), step=320, tokens=20_000_000
        )
        # Zero-inference-overhead check: only standard inference keys exist!
        allowed_keys = {
            "indexer_cfg", "attention_layers", "num_layers", "input_shift",
            "k_quant_mode", "stack", "step", "tokens", "k_quantizers", "k_int4_scale",
            "adapters", "mlp_bottleneck", "k_mlp_bottleneck", "separate_qk_mlp", "q_only_mlp", "adapter_type",
        }
        assert set(payload.keys()).issubset(allowed_keys)
        ckpt_file = stage1_dir / test_name / "weights-final.pt"
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, ckpt_file)

        # Load into polish wrapper with 0 missing and 0 unexpected keys
        w_pol = tr.BalancingStudentWrapper(
            2,
            icfg,
            mlp_bottleneck=int(sp_pol.get("mlp_bottleneck", 0)),
            q_only_mlp=bool(sp_pol.get("q_only_mlp", False)),
            adapter_type=str(sp_pol.get("adapter_type", "silu")),
            k_quant_mode=str(sp_pol["k_quant_mode"]),
            seed=99,
        )
        resolved = tr.resolve_warmstart_ckpt_path(stage1_dir, sp_pol)
        assert resolved == ckpt_file
        ws_info = tr.load_student_warmstart(w_pol, resolved)
        assert ws_info["missing_keys"] == []
        assert ws_info["unexpected_keys"] == []
        assert ws_info["loaded_count"] == ws_info["total_expected"]


# ==============================================================================
# 2. `w_balance_reg` & `head_decorr_reg` Toy Adam Optimization on CPU
# ==============================================================================


def test_w_balance_reg_lse_and_relu_revive_effh_in_20_adam_steps(trainer_env) -> None:
    tr, torch, _ = trainer_env

    # Uniform baseline gives ~0 KL loss
    w_unif = torch.tensor([[[0.25] * 16]], dtype=torch.float32)
    for act in ("lse", "relu"):
        kl_u = float(tr.compute_w_balance_kl_loss(w_unif, activation=act).item())
        assert math.isfinite(kl_u) and abs(kl_u) < 1e-5

    # (A) Collapsed LSE weights (R=16): 1 dominant head = 3.0, 15 collapsed heads = 0.015
    init_lse = [3.0] + [0.015] * 15
    eff_init_lse = _eff_h_from_weights(init_lse, activation="lse")
    assert eff_init_lse < 2.0, f"Expected collapsed initial effH < 2.0, got {eff_init_lse}"

    w_lse = torch.tensor([[init_lse]], dtype=torch.float32, requires_grad=True)  # [1, 1, 16]
    opt_lse = torch.optim.Adam([w_lse], lr=0.15)
    loss0_lse = None
    for step in range(20):
        opt_lse.zero_grad()
        loss = tr.compute_w_balance_kl_loss(w_lse, activation="lse")
        lval = float(loss.item())
        assert math.isfinite(lval)
        if step == 0:
            loss0_lse = lval
        loss.backward()
        assert w_lse.grad is not None
        gvals = w_lse.grad.tolist()[0][0]
        assert all(math.isfinite(g) for g in gvals)
        opt_lse.step()

    final_lse = w_lse.detach().tolist()[0][0]
    eff_final_lse = _eff_h_from_weights(final_lse, activation="lse")
    final_loss_lse = float(tr.compute_w_balance_kl_loss(w_lse.detach(), activation="lse").item())
    assert loss0_lse is not None and final_loss_lse < loss0_lse * 0.2
    assert eff_final_lse > 12.0, f"Expected LSE effH > 12/16 after 20 Adam steps, got {eff_final_lse:.2f}"

    # (B) Collapsed ReLU weights (R=16): 1 dominant head = 2.0, 7 near-zero = 0.005, 8 negative/dead = -0.25
    init_relu = [2.0] + [0.005] * 7 + [-0.25] * 8
    eff_init_relu = _eff_h_from_weights(init_relu, activation="relu")
    assert eff_init_relu < 2.0, f"Expected collapsed ReLU initial effH < 2.0, got {eff_init_relu}"

    w_relu = torch.tensor([[init_relu]], dtype=torch.float32, requires_grad=True)  # [1, 1, 16]
    opt_relu = torch.optim.Adam([w_relu], lr=0.15)
    for step in range(20):
        opt_relu.zero_grad()
        loss = tr.compute_w_balance_kl_loss(w_relu, activation="relu")
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert w_relu.grad is not None
        gvals = w_relu.grad.tolist()[0][0]
        assert all(math.isfinite(g) for g in gvals)
        # On step 0, dead negative heads MUST receive a strictly negative gradient (pushing w_r upward!)
        if step == 0:
            assert all(g < 0.0 for g in gvals[8:]), f"Expected negative grad to revive dead ReLU weights, got {gvals[8:]}"
        opt_relu.step()

    final_relu = w_relu.detach().tolist()[0][0]
    eff_final_relu = _eff_h_from_weights(final_relu, activation="relu")
    assert all(v > 0.0 for v in final_relu), f"Expected all dead ReLU weights revived > 0, got min={min(final_relu)}"
    assert eff_final_relu > 12.0, f"Expected ReLU effH > 12/16 after 20 Adam steps, got {eff_final_relu:.2f}"


def test_head_decorr_reg_and_relu_dead_reg(trainer_env) -> None:
    tr, torch, _ = trainer_env

    # Orthogonal queries -> exact ~0 decorr loss
    eye8 = [[1.0 if i == j else 0.0 for j in range(8)] for i in range(8)]
    q_orth = torch.tensor([[eye8]], dtype=torch.float32)  # [1, 1, 8, 8]
    assert abs(float(tr.compute_head_decorr_loss(q_orth).item())) < 1e-5

    # Cloned queries (R=8, D=8): all 8 heads nearly parallel to [1, 0, ..., 0]
    rng = _py_random.Random(7)
    cloned = [[1.0 + 0.05 * rng.gauss(0.0, 1.0) if d == 0 else 0.05 * rng.gauss(0.0, 1.0) for d in range(8)] for _ in range(8)]
    q_col = torch.tensor([[cloned]], dtype=torch.float32, requires_grad=True)  # [1, 1, 8, 8]
    loss0 = float(tr.compute_head_decorr_loss(q_col).item())
    assert loss0 > 0.90, f"Expected cloned heads cos^2 > 0.90, got {loss0}"

    opt = torch.optim.Adam([q_col], lr=0.20)
    for _ in range(20):
        opt.zero_grad()
        loss = tr.compute_head_decorr_loss(q_col)
        assert math.isfinite(float(loss.item()))
        loss.backward()
        assert q_col.grad is not None
        opt.step()

    loss_final = float(tr.compute_head_decorr_loss(q_col.detach()).item())
    assert loss_final < 0.15, f"Expected decorr loss to drop < 0.15 after 20 Adam steps, got {loss_final:.4f}"

    # Anti-dead-ReLU pre-activation regularizer (`relu_dead_reg`):
    # Dead head (q = [-3, 0, ...], k = [1, 0, ...] -> dot = -3.0, sigmoid(-3) ~ 0.047 < 0.15)
    q_dead = torch.tensor([[[[-3.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]]], dtype=torch.float32, requires_grad=True)  # [1,1,2,4]
    k_pos = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)  # [1,1,4]
    dead_l = tr.compute_relu_dead_reg_loss(q_dead, k_pos, target_pos_rate=0.15)
    assert float(dead_l.item()) > 0.0
    dead_l.backward()
    assert q_dead.grad is not None
    # Dead head 0 gets negative gradient on q[0] (pushing dot upward); healthy head 1 gets exact 0.0!
    assert q_dead.grad.tolist()[0][0][0][0] < 0.0
    assert abs(q_dead.grad.tolist()[0][0][1][0]) == 0.0

    # Healthy heads -> exact 0.0 loss
    q_ok = torch.tensor([[[[2.0, 0.0, 0.0, 0.0], [1.5, 0.0, 0.0, 0.0]]]], dtype=torch.float32)
    assert float(tr.compute_relu_dead_reg_loss(q_ok, k_pos, target_pos_rate=0.15).item()) == 0.0


# ==============================================================================
# 3. `relu_leaky_steps` Schedule & Negative-Init ReLU Head Revival
# ==============================================================================


def test_relu_leaky_steps_schedule_and_revival(trainer_env) -> None:
    tr, torch, _ = trainer_env

    s0 = tr.compute_relu_leaky_slope(0, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=True)
    s1 = tr.compute_relu_leaky_slope(1, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=True)
    s40 = tr.compute_relu_leaky_slope(40, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=True)
    s79 = tr.compute_relu_leaky_slope(79, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=True)
    s80 = tr.compute_relu_leaky_slope(80, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=True)
    s200 = tr.compute_relu_leaky_slope(200, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=True)

    assert math.isclose(s0, 0.05, rel_tol=1e-6)
    assert s0 > s1 > s40 > s79 > 0.0
    assert math.isclose(s40, 0.025, rel_tol=1e-6)
    assert s80 == 0.0, f"Expected exact 0.0 at step == relu_leaky_steps, got {s80}"
    assert s200 == 0.0

    # Eval mode MUST return exact 0.0 even at step 0!
    for stp in (0, 1, 20, 40, 80):
        assert tr.compute_relu_leaky_slope(stp, 320, relu_leaky_steps=80, relu_leaky_slope=0.05, training=False) == 0.0

    # Negative-init ReLU head: standard ReLU has 0 gradient; leaky warmup at step 0 revives it!
    neg_dots_std = torch.tensor([-2.0, -1.5, -0.5, -0.1], dtype=torch.float32, requires_grad=True)
    out_std = tr.apply_relu_activation(neg_dots_std, s80)
    assert out_std.detach().tolist() == [0.0, 0.0, 0.0, 0.0]
    out_std.sum().backward()
    assert neg_dots_std.grad is not None and all(g == 0.0 for g in neg_dots_std.grad.tolist())

    neg_dots_warm = torch.tensor([-2.0, -1.5, -0.5, -0.1], dtype=torch.float32, requires_grad=True)
    out_warm = tr.apply_relu_activation(neg_dots_warm, s0)
    assert all(math.isclose(a, b * 0.05, abs_tol=1e-6) for a, b in zip(out_warm.detach().tolist(), [-2.0, -1.5, -0.5, -0.1]))
    out_warm.sum().backward()
    assert neg_dots_warm.grad is not None
    assert all(math.isclose(g, 0.05, abs_tol=1e-6) for g in neg_dots_warm.grad.tolist())


# ==============================================================================
# 4. `head_dropout` (Training-Only, Exact Eval Identity, ReLU Rescaling)
# ==============================================================================


def test_head_dropout_train_only_and_eval_identity(trainer_env) -> None:
    tr, torch, _ = trainer_env

    # Schedule: active in early/mid training, 0.0 after anneal_frac, exact 0.0 in eval
    p1 = tr.compute_head_dropout_prob(1, 320, head_dropout=0.12, head_dropout_anneal_frac=0.70, training=True)
    p_mid = tr.compute_head_dropout_prob(112, 320, head_dropout=0.12, head_dropout_anneal_frac=0.70, training=True)
    p_late = tr.compute_head_dropout_prob(260, 320, head_dropout=0.12, head_dropout_anneal_frac=0.70, training=True)
    p_eval = tr.compute_head_dropout_prob(1, 320, head_dropout=0.12, head_dropout_anneal_frac=0.70, training=False)
    assert math.isclose(p1, 0.12, rel_tol=1e-5)
    assert 0.0 < p_mid < p1
    assert p_late == 0.0
    assert p_eval == 0.0

    # Eval mode: exact identity `(w, None)` for BOTH LSE and ReLU
    w = torch.tensor([[[1.0] * 16 for _ in range(16)] for _ in range(2)], dtype=torch.float32)  # [G=2, R=16, Q=16]
    for act in ("lse", "relu"):
        w_eval, mask_eval = tr.apply_head_dropout(w, 0.25, training=False, activation=act, r_dim=1)
        assert mask_eval is None
        assert w_eval.tolist() == w.tolist()

    # Train mode LSE: drops heads via keep_u8, always keeps >= 1 head per (g, q), leaves w unscaled
    gen_lse = torch.Generator(device="cpu").manual_seed(42)
    w_lse, mask_lse = tr.apply_head_dropout(w, 0.25, training=True, activation="lse", r_dim=1, generator=gen_lse)
    assert mask_lse is not None
    assert w_lse.tolist() == w.tolist()
    m_list = mask_lse.tolist()
    total_cells = 2 * 16 * 16
    kept_cells = sum(int(m_list[g][r][q] > 0.5) for g in range(2) for r in range(16) for q in range(16))
    assert 0.55 * total_cells < kept_cells < 0.95 * total_cells, f"Unexpected keep rate: {kept_cells}/{total_cells}"
    for g in range(2):
        for q in range(16):
            assert sum(int(m_list[g][r][q] > 0.5) for r in range(16)) >= 1

    # Train mode ReLU: zeroes dropped weights AND rescales kept weights so sum across R stays exact (16.0)
    gen_relu = torch.Generator(device="cpu").manual_seed(42)
    w_relu, mask_relu = tr.apply_head_dropout(w, 0.25, training=True, activation="relu", r_dim=1, generator=gen_relu)
    assert mask_relu is not None
    wr_list = w_relu.tolist()
    mr_list = mask_relu.tolist()
    dropped_any = False
    for g in range(2):
        for q in range(16):
            col_sum = sum(wr_list[g][r][q] for r in range(16))
            assert math.isclose(col_sum, 16.0, rel_tol=1e-5), f"ReLU rescaling broke unbiased sum: {col_sum}"
            for r in range(16):
                if mr_list[g][r][q] < 0.5:
                    dropped_any = True
                    assert wr_list[g][r][q] == 0.0
    assert dropped_any


# ==============================================================================
# 5. Automated `[RECIPE_GUARD_WARN]` & `deadH` Runtime Health Guard
# ==============================================================================


def test_recipe_guard_warn_triggers_on_collapse_and_stays_quiet_when_healthy(trainer_env) -> None:
    tr, torch, _ = trainer_env

    # Collapsed R=16 distribution: 2 heads take 85%, 10 heads are dead (< 0.25/16 = 0.015625)
    collapsed_row = [0.55, 0.30, 0.04, 0.03, 0.03, 0.02] + [0.003] * 10
    assert math.isclose(sum(collapsed_row), 1.0, abs_tol=1e-6)
    share_bad = torch.tensor([[collapsed_row, collapsed_row]], dtype=torch.float32)  # [L=1, G=2, R=16]

    # Step >= 40 training: MUST trigger [RECIPE_GUARD_WARN] and report deadH == 10
    h_bad = tr.evaluate_head_health(share_bad, student_name="bad_lse", step=40, is_eval=False)
    assert h_bad["recipe_guard_warn"] is True
    assert "[RECIPE_GUARD_WARN]" in str(h_bad["warn_msg"])
    assert "bad_lse" in str(h_bad["warn_msg"])
    assert h_bad["dead_h"] == 10
    assert float(h_bad["eff_h"]) < 0.60 * 16.0

    # Eval mode: triggers even at step=0!
    h_bad_eval = tr.evaluate_head_health(share_bad, student_name="bad_lse", step=0, is_eval=True)
    assert h_bad_eval["recipe_guard_warn"] is True
    assert "[RECIPE_GUARD_WARN]" in str(h_bad_eval["warn_msg"])
    assert h_bad_eval["dead_h"] == 10

    # Early training step < 40 (not eval): stays quiet during warmup
    h_early = tr.evaluate_head_health(share_bad, student_name="bad_lse", step=20, is_eval=False)
    assert h_early["recipe_guard_warn"] is False
    assert h_early["warn_msg"] == ""
    assert h_early["dead_h"] == 10  # deadH is still accurately measured

    # Healthy R=16 distribution (effH ~ 15.6 >= 9.6, 0 dead heads): MUST stay quiet!
    healthy_row = [0.075] * 8 + [0.050] * 8
    assert math.isclose(sum(healthy_row), 1.0, abs_tol=1e-6)
    share_ok = torch.tensor([[healthy_row, healthy_row]], dtype=torch.float32)
    for step, is_eval in ((40, False), (200, False), (80, True)):
        h_ok = tr.evaluate_head_health(share_ok, student_name="good_lse", step=step, is_eval=is_eval)
        assert h_ok["recipe_guard_warn"] is False
        assert h_ok["warn_msg"] == ""
        assert h_ok["dead_h"] == 0
        assert float(h_ok["eff_h"]) >= 0.60 * 16.0

    # Exact 0.60 * R boundary check on R=8 (threshold = 4.80):
    # 4 equal heads + 4 zero heads -> effH == 4.0 < 4.8 -> WARN, deadH == 4
    share_r8_bad = torch.tensor([0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    h_r8_bad = tr.evaluate_head_health(share_r8_bad, student_name="r8_bad", step=40, is_eval=False)
    assert h_r8_bad["recipe_guard_warn"] is True
    assert h_r8_bad["dead_h"] == 4
    assert math.isclose(float(h_r8_bad["eff_h"]), 4.0, rel_tol=1e-4)

    # 5 equal heads + 3 zero heads -> effH == 5.0 >= 4.8 -> QUIET, deadH == 3
    share_r8_ok = torch.tensor([0.20, 0.20, 0.20, 0.20, 0.20, 0.0, 0.0, 0.0], dtype=torch.float32)
    h_r8_ok = tr.evaluate_head_health(share_r8_ok, student_name="r8_ok", step=40, is_eval=False)
    assert h_r8_ok["recipe_guard_warn"] is False
    assert h_r8_ok["warn_msg"] == ""
    assert h_r8_ok["dead_h"] == 3
    assert math.isclose(float(h_r8_ok["eff_h"]), 5.0, rel_tol=1e-4)
