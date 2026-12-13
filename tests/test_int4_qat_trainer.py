"""Unit tests for Static INT4 STE QAT, warmstart, and `--suite wave6_int4_qat_polish`
in `scripts/train_track1a_v2_balancing.py`.

Runs with real PyTorch when available, AND runs cleanly in zero-torch CPU environments
(e.g. a Python without PyTorch) via a module-scoped
pure-Python PyTorch + reverse-mode autograd shim that is torn down after this module
finishes so sibling test modules never see a polluted `sys.modules`.
"""

from __future__ import annotations

import array
from collections import namedtuple
import importlib.util
import math
from pathlib import Path
import pickle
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
# Scoped pure-Python PyTorch + reverse-mode autograd shim (zero-torch fallback)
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
_QUANTILE_MAX_ELEMENTS = 1 << 24  # Exact PyTorch 2^24 (~16.77M) torch.quantile limit!
_IncompatibleKeys = namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"])


def _prod(shape: Tuple[int, ...]) -> int:
    p = 1
    for s in shape:
        p *= int(s)
    return p


def _infer_shape_and_flat(data: Any) -> Tuple[Tuple[int, ...], array.array]:
    if isinstance(data, _ShimTensor):
        return data._shape, array.array("f", data._data)
    if isinstance(data, array.array):
        return (len(data),), array.array("f", data)
    if isinstance(data, (int, float, bool)):
        return (), array.array("f", [float(data)])
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return (0,), array.array("f")
        if isinstance(data[0], (list, tuple)):
            sub_shapes: List[Tuple[int, ...]] = []
            buf = array.array("f")
            for item in data:
                sh, sub_buf = _infer_shape_and_flat(item)
                sub_shapes.append(sh)
                buf.extend(sub_buf)
            return (len(data),) + sub_shapes[0], buf
        return (len(data),), array.array("f", [float(x) for x in data])
    raise TypeError(f"Unsupported tensor input type: {type(data)!r}")


def _bcast_binary(
    a: _ShimTensor,
    b: _ShimTensor,
    op: Callable[[float, float], float],
) -> Tuple[Tuple[int, ...], array.array]:
    na = len(a._data)
    nb = len(b._data)
    if na == nb:
        shape = a._shape if len(a._shape) >= len(b._shape) else b._shape
        return shape, array.array("f", (op(x, y) for x, y in zip(a._data, b._data)))
    if nb == 1:
        bv = b._data[0]
        return a._shape, array.array("f", (op(x, bv) for x in a._data))
    if na == 1:
        av = a._data[0]
        return b._shape, array.array("f", (op(av, y) for y in b._data))
    raise ValueError(f"Incompatible shapes for shim broadcast: {a._shape} vs {b._shape}")


def _as_shim_tensor(x: Any, dtype: _ShimDType = _FLOAT32, device: Any = "cpu") -> _ShimTensor:
    if isinstance(x, _ShimTensor):
        return x
    return _ShimTensor(x, dtype=dtype, device=device)


class _ShimTensor:
    def __init__(
        self,
        data: Any,
        *,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: _ShimDType = _FLOAT32,
        device: Any = "cpu",
        requires_grad: bool = False,
        _parents: Tuple[_ShimTensor, ...] = (),
        _backward_fn: Optional[Callable[[array.array], None]] = None,
        _lazy_abs: bool = False,
    ) -> None:
        if shape is not None and isinstance(data, array.array):
            self._shape = tuple(int(s) for s in shape)
            self._data = data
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
        self._lazy_abs = bool(_lazy_abs)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def numel(self) -> int:
        return len(self._data)

    def data_ptr(self) -> int:
        return id(self._data)

    def _materialized_data(self) -> array.array:
        if not self._lazy_abs:
            return self._data
        return array.array("f", (abs(v) for v in self._data))

    def detach(self) -> _ShimTensor:
        return _ShimTensor(
            self._data,
            shape=self._shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=False,
            _lazy_abs=self._lazy_abs,
        )

    def clone(self) -> _ShimTensor:
        return _ShimTensor(
            array.array("f", self._materialized_data()),
            shape=self._shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=False,
        )

    def cpu(self) -> _ShimTensor:
        return self

    def contiguous(self) -> _ShimTensor:
        return self

    def to(self, *args: Any, **kwargs: Any) -> _ShimTensor:
        dt = kwargs.get("dtype", self.dtype)
        dev = kwargs.get("device", self.device)
        for a in args:
            if isinstance(a, _ShimDType):
                dt = a
            elif isinstance(a, (_ShimDevice, str)):
                dev = a
        req = _GRAD_ENABLED and self.requires_grad
        out = _ShimTensor(
            self._data,
            shape=self._shape,
            dtype=dt,
            device=dev,
            requires_grad=req,
            _parents=(self,) if req else (),
            _lazy_abs=self._lazy_abs,
        )
        if req:
            def _bw(g: array.array) -> None:
                self._accum_grad(g)
            out._backward_fn = _bw
        return out

    def float(self) -> _ShimTensor:
        return self.to(dtype=_FLOAT32)

    def double(self) -> _ShimTensor:
        return self.to(dtype=_FLOAT64)

    def abs(self) -> _ShimTensor:
        if len(self._data) > 500_000 and not self.requires_grad:
            # Lazy abs avoids scanning >16M elements in Python before strided subsampling.
            return _ShimTensor(
                self._data,
                shape=self._shape,
                dtype=self.dtype,
                device=self.device,
                requires_grad=False,
                _lazy_abs=True,
            )
        return _ShimTensor(
            array.array("f", (abs(v) for v in self._materialized_data())),
            shape=self._shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=False,
        )

    def reshape(self, *shape: Any) -> _ShimTensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target = list(shape[0])
        else:
            target = list(shape)
        n = len(self._data)
        neg = [i for i, v in enumerate(target) if v == -1]
        if len(neg) == 1:
            known = 1
            for i, v in enumerate(target):
                if i != neg[0]:
                    known *= int(v)
            target[neg[0]] = n // max(1, known)
        return _ShimTensor(
            self._data,
            shape=tuple(int(v) for v in target),
            dtype=self.dtype,
            device=self.device,
            requires_grad=False,
            _lazy_abs=self._lazy_abs,
        )

    def clamp_min(self, lo: float) -> _ShimTensor:
        lf = float(lo)
        return _ShimTensor(
            array.array("f", (v if v >= lf else lf for v in self._materialized_data())),
            shape=self._shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=False,
        )

    def copy_(self, src: _ShimTensor) -> _ShimTensor:
        src_d = src._materialized_data()
        if len(src_d) == 1 and len(self._data) > 1:
            self._data = array.array("f", [src_d[0]] * len(self._data))
        else:
            self._data = array.array("f", src_d)
        self._lazy_abs = False
        return self

    def item(self) -> float:
        assert len(self._data) == 1, f"item() requires 1 element, got {len(self._data)}"
        v = self._data[0]
        return abs(v) if self._lazy_abs else float(v)

    def tolist(self) -> Any:
        flat = list(self._materialized_data())
        if len(self._shape) == 0:
            return flat[0]
        if len(self._shape) == 1:
            return flat

        def _nest(vals: List[float], dims: Tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return vals
            stride = _prod(dims[1:])
            return [_nest(vals[i * stride : (i + 1) * stride], dims[1:]) for i in range(dims[0])]

        return _nest(flat, self._shape)

    def __getitem__(self, key: Any) -> _ShimTensor:
        if isinstance(key, slice):
            sliced = self._data[key]
            if self._lazy_abs:
                sliced = array.array("f", (abs(v) for v in sliced))
            return _ShimTensor(
                sliced,
                shape=(len(sliced),),
                dtype=self.dtype,
                device=self.device,
                requires_grad=False,
            )
        if isinstance(key, int):
            v = self._data[key]
            if self._lazy_abs:
                v = abs(v)
            return _ShimTensor(array.array("f", [v]), shape=(), dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"Unsupported slice key: {key!r}")

    def __gt__(self, other: Any) -> _ShimTensor:
        o = _as_shim_tensor(other, dtype=self.dtype, device=self.device)
        sh, buf = _bcast_binary(self, o, lambda x, y: 1.0 if x > y else 0.0)
        return _ShimTensor(buf, shape=sh, dtype=_BOOL, device=self.device)

    def __add__(self, other: Any) -> _ShimTensor:
        o = _as_shim_tensor(other, dtype=self.dtype, device=self.device)
        sh, buf = _bcast_binary(self, o, lambda x, y: x + y)
        req = _GRAD_ENABLED and (self.requires_grad or o.requires_grad)
        out = _ShimTensor(
            buf, shape=sh, dtype=self.dtype, device=self.device,
            requires_grad=req, _parents=(self, o) if req else (),
        )
        if req:
            def _bw(g: array.array) -> None:
                if self.requires_grad:
                    self._accum_grad(_reduce_grad(g, len(self._data)))
                if o.requires_grad:
                    o._accum_grad(_reduce_grad(g, len(o._data)))
            out._backward_fn = _bw
        return out

    def __radd__(self, other: Any) -> _ShimTensor:
        return self.__add__(other)

    def __sub__(self, other: Any) -> _ShimTensor:
        o = _as_shim_tensor(other, dtype=self.dtype, device=self.device)
        sh, buf = _bcast_binary(self, o, lambda x, y: x - y)
        req = _GRAD_ENABLED and (self.requires_grad or o.requires_grad)
        out = _ShimTensor(
            buf, shape=sh, dtype=self.dtype, device=self.device,
            requires_grad=req, _parents=(self, o) if req else (),
        )
        if req:
            def _bw(g: array.array) -> None:
                if self.requires_grad:
                    self._accum_grad(_reduce_grad(g, len(self._data)))
                if o.requires_grad:
                    o._accum_grad(_reduce_grad(array.array("f", (-v for v in g)), len(o._data)))
            out._backward_fn = _bw
        return out

    def __rsub__(self, other: Any) -> _ShimTensor:
        return _as_shim_tensor(other, dtype=self.dtype, device=self.device).__sub__(self)

    def __mul__(self, other: Any) -> _ShimTensor:
        o = _as_shim_tensor(other, dtype=self.dtype, device=self.device)
        sh, buf = _bcast_binary(self, o, lambda x, y: x * y)
        req = _GRAD_ENABLED and (self.requires_grad or o.requires_grad)
        out = _ShimTensor(
            buf, shape=sh, dtype=self.dtype, device=self.device,
            requires_grad=req, _parents=(self, o) if req else (),
        )
        if req:
            def _bw(g: array.array) -> None:
                if self.requires_grad:
                    _, ga = _bcast_binary(_ShimTensor(g, shape=sh), o, lambda x, y: x * y)
                    self._accum_grad(_reduce_grad(ga, len(self._data)))
                if o.requires_grad:
                    _, gb = _bcast_binary(_ShimTensor(g, shape=sh), self, lambda x, y: x * y)
                    o._accum_grad(_reduce_grad(gb, len(o._data)))
            out._backward_fn = _bw
        return out

    def __rmul__(self, other: Any) -> _ShimTensor:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> _ShimTensor:
        o = _as_shim_tensor(other, dtype=self.dtype, device=self.device)
        sh, buf = _bcast_binary(self, o, lambda x, y: x / y)
        req = _GRAD_ENABLED and (self.requires_grad or o.requires_grad)
        out = _ShimTensor(
            buf, shape=sh, dtype=self.dtype, device=self.device,
            requires_grad=req, _parents=(self, o) if req else (),
        )
        if req:
            def _bw(g: array.array) -> None:
                if self.requires_grad:
                    _, ga = _bcast_binary(_ShimTensor(g, shape=sh), o, lambda x, y: x / y)
                    self._accum_grad(_reduce_grad(ga, len(self._data)))
                if o.requires_grad:
                    _, gb = _bcast_binary(self, o, lambda x, y: -x / (y * y))
                    _, gb2 = _bcast_binary(_ShimTensor(g, shape=sh), _ShimTensor(gb, shape=sh), lambda x, y: x * y)
                    o._accum_grad(_reduce_grad(gb2, len(o._data)))
            out._backward_fn = _bw
        return out

    def sum(self) -> _ShimTensor:
        s = sum(self._materialized_data())
        req = _GRAD_ENABLED and self.requires_grad
        out = _ShimTensor(
            array.array("f", [s]), shape=(), dtype=self.dtype, device=self.device,
            requires_grad=req, _parents=(self,) if req else (),
        )
        if req:
            def _bw(g: array.array) -> None:
                self._accum_grad(array.array("f", [g[0]] * len(self._data)))
            out._backward_fn = _bw
        return out

    def _accum_grad(self, g: array.array) -> None:
        if self.grad is None:
            self.grad = _ShimTensor(array.array("f", g), shape=self._shape, dtype=self.dtype, device=self.device)
        else:
            self.grad._data = array.array("f", (a + b for a, b in zip(self.grad._data, g)))

    def backward(self, grad_output: Optional[_ShimTensor] = None) -> None:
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
        g0 = array.array("f", [1.0] * len(self._data)) if grad_output is None else array.array("f", grad_output._data)
        self._accum_grad(g0)
        for node in reversed(topo):
            if node._backward_fn is not None and node.grad is not None:
                node._backward_fn(node.grad._data)


def _reduce_grad(g: array.array, target_len: int) -> array.array:
    if len(g) == target_len:
        return array.array("f", g)
    if target_len == 1:
        return array.array("f", [sum(g)])
    raise ValueError(f"Cannot reduce grad len {len(g)} to {target_len}")


class _ShimNoGrad:
    def __enter__(self) -> None:
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False

    def __exit__(self, *args: Any) -> None:
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev


class _ShimParameter(_ShimTensor):
    def __init__(self, data: _ShimTensor, requires_grad: bool = True) -> None:
        super().__init__(
            array.array("f", data._data),
            shape=data._shape,
            dtype=data.dtype,
            device=data.device,
            requires_grad=requires_grad,
        )


class _ShimModule:
    def __init__(self) -> None:
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, _ShimParameter):
            self._parameters[name] = value
        elif isinstance(value, _ShimModule):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, tensor: Optional[_ShimTensor]) -> None:
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def train(self, mode: bool = True) -> _ShimModule:
        object.__setattr__(self, "training", bool(mode))
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> _ShimModule:
        return self.train(False)

    def to(self, *args: Any, **kwargs: Any) -> _ShimModule:
        return self

    def parameters(self) -> List[_ShimParameter]:
        out = list(self._parameters.values())
        for m in self._modules.values():
            out.extend(m.parameters())
        return out

    def buffers(self) -> List[_ShimTensor]:
        out = [b for b in self._buffers.values() if b is not None]
        for m in self._modules.values():
            out.extend(m.buffers())
        return out

    def state_dict(self, prefix: str = "") -> Dict[str, _ShimTensor]:
        sd: Dict[str, _ShimTensor] = {}
        for k, v in self._parameters.items():
            sd[prefix + k] = v.detach().clone()
        for k, v in self._buffers.items():
            if v is not None:
                sd[prefix + k] = v.detach().clone()
        for k, m in self._modules.items():
            sd.update(m.state_dict(prefix=f"{prefix}{k}."))
        return sd

    def load_state_dict(self, state_dict: Dict[str, _ShimTensor], strict: bool = True) -> Any:
        expected = self.state_dict()
        missing = [k for k in expected.keys() if k not in state_dict]
        unexpected = [k for k in state_dict.keys() if k not in expected]
        if strict and (missing or unexpected):
            raise RuntimeError(f"strict load failed: missing={missing}, unexpected={unexpected}")
        for k, v in state_dict.items():
            if k not in expected:
                continue
            parts = k.split(".")
            cur: Any = self
            for part in parts[:-1]:
                cur = cur._modules[part]
            leaf = parts[-1]
            if leaf in cur._parameters:
                if cur._parameters[leaf].shape != v.shape:
                    raise RuntimeError(f"Shape mismatch for {k}: {cur._parameters[leaf].shape} vs {v.shape}")
                cur._parameters[leaf].copy_(v)
            elif leaf in cur._buffers:
                if cur._buffers[leaf].shape != v.shape:
                    raise RuntimeError(f"Shape mismatch for {k}: {cur._buffers[leaf].shape} vs {v.shape}")
                cur._buffers[leaf].copy_(v)
        return _IncompatibleKeys(missing_keys=missing, unexpected_keys=unexpected)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


class _ShimModuleList(_ShimModule):
    def __init__(self, modules: Sequence[_ShimModule] = ()) -> None:
        super().__init__()
        self._items: List[_ShimModule] = []
        for idx, m in enumerate(modules):
            self._items.append(m)
            self._modules[str(idx)] = m

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> _ShimModule:
        return self._items[idx]

    def __iter__(self):
        return iter(self._items)


class _ShimLinear(_ShimModule):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = _ShimParameter(_ShimTensor(array.array("f", [0.0] * (out_features * in_features)), shape=(out_features, in_features)))
        if bias:
            self.bias = _ShimParameter(_ShimTensor(array.array("f", [0.0] * out_features), shape=(out_features,)))
        else:
            self.bias = None

    def forward(self, x: _ShimTensor) -> _ShimTensor:
        return x


class _ShimGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.seed = 0

    def manual_seed(self, seed: int) -> _ShimGenerator:
        self.seed = int(seed)
        return self


def _build_shim_modules() -> Dict[str, types.ModuleType]:
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _ShimTensor
    torch_mod.float32 = _FLOAT32
    torch_mod.float64 = _FLOAT64
    torch_mod.bfloat16 = _BFLOAT16
    torch_mod.int64 = _INT64
    torch_mod.int32 = _INT32
    torch_mod.uint8 = _UINT8
    torch_mod.bool = _BOOL
    torch_mod.Generator = _ShimGenerator
    torch_mod.no_grad = _ShimNoGrad

    def _tensor(data: Any, *, dtype: _ShimDType = _FLOAT32, device: Any = "cpu", requires_grad: bool = False) -> _ShimTensor:
        return _ShimTensor(data, dtype=dtype, device=device, requires_grad=requires_grad)

    def _zeros(shape: Any, *, dtype: _ShimDType = _FLOAT32, device: Any = "cpu") -> _ShimTensor:
        sh = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        return _ShimTensor(array.array("f", [0.0] * _prod(sh)), shape=sh, dtype=dtype, device=device)

    def _ones(shape: Any, *, dtype: _ShimDType = _FLOAT32, device: Any = "cpu") -> _ShimTensor:
        sh = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        return _ShimTensor(array.array("f", [1.0] * _prod(sh)), shape=sh, dtype=dtype, device=device)

    def _full(shape: Any, fill_value: float, *, dtype: _ShimDType = _FLOAT32, device: Any = "cpu") -> _ShimTensor:
        sh = (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)
        return _ShimTensor(array.array("f", [float(fill_value)] * _prod(sh)), shape=sh, dtype=dtype, device=device)

    def _quantile(x: _ShimTensor, q: float) -> _ShimTensor:
        # Enforce PyTorch's exact 2^24 (~16.77M) element limit!
        if x.numel() > _QUANTILE_MAX_ELEMENTS:
            raise RuntimeError("quantile() input tensor is too large")
        vals = sorted(x._materialized_data())
        n = len(vals)
        if n == 0:
            return _ShimTensor(0.0, dtype=_FLOAT32, device=x.device)
        idx = float(q) * (n - 1)
        lo = int(math.floor(idx))
        hi = min(n - 1, lo + 1)
        frac = idx - lo
        qv = vals[lo] * (1.0 - frac) + vals[hi] * frac
        return _ShimTensor(qv, dtype=_FLOAT32, device=x.device)

    def _round(x: _ShimTensor) -> _ShimTensor:
        return _ShimTensor(
            array.array("f", (float(round(v)) for v in x._materialized_data())),
            shape=x.shape,
            dtype=x.dtype,
            device=x.device,
        )

    def _clamp(x: _ShimTensor, min_val: float, max_val: float) -> _ShimTensor:
        lo, hi = float(min_val), float(max_val)
        return _ShimTensor(
            array.array("f", (lo if v < lo else (hi if v > hi else v) for v in x._materialized_data())),
            shape=x.shape,
            dtype=x.dtype,
            device=x.device,
        )

    def _where(cond: _ShimTensor, x: _ShimTensor, y: _ShimTensor) -> _ShimTensor:
        out = array.array(
            "f",
            (xv if cv != 0.0 else yv for cv, xv, yv in zip(cond._data, x._data, y._data)),
        )
        return _ShimTensor(out, shape=x.shape, dtype=x.dtype, device=x.device)

    def _cat(tensors: Sequence[_ShimTensor], dim: int = 0) -> _ShimTensor:
        assert dim == 0
        buf = array.array("f")
        total = 0
        for t in tensors:
            buf.extend(t._materialized_data())
            total += t.shape[0] if t.ndim > 0 else 1
        tail = tensors[0].shape[1:] if tensors and tensors[0].ndim > 1 else ()
        return _ShimTensor(buf, shape=(total,) + tail, dtype=tensors[0].dtype, device=tensors[0].device)

    def _save(obj: Any, path: Any) -> None:
        with open(path, "wb") as f:
            pickle.dump(obj, f)

    def _load(path: Any, map_location: Any = None, weights_only: Any = False) -> Any:
        with open(path, "rb") as f:
            return pickle.load(f)

    torch_mod.tensor = _tensor
    torch_mod.zeros = _zeros
    torch_mod.ones = _ones
    torch_mod.full = _full
    torch_mod.quantile = _quantile
    torch_mod.round = _round
    torch_mod.clamp = _clamp
    torch_mod.where = _where
    torch_mod.cat = _cat
    torch_mod.save = _save
    torch_mod.load = _load

    # torch.nn & torch.nn.functional & torch.nn.init
    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _ShimModule
    nn_mod.ModuleList = _ShimModuleList
    nn_mod.Parameter = _ShimParameter
    nn_mod.Linear = _ShimLinear

    init_mod = types.ModuleType("torch.nn.init")
    init_mod.normal_ = lambda t, mean=0.0, std=0.02, generator=None: t
    init_mod.zeros_ = lambda t: t.copy_(_zeros(t.shape, dtype=t.dtype, device=t.device))
    nn_mod.init = init_mod

    f_mod = types.ModuleType("torch.nn.functional")
    nn_mod.functional = f_mod
    torch_mod.nn = nn_mod

    dist_mod = types.ModuleType("torch.distributed")
    torch_mod.distributed = dist_mod

    optim_mod = types.ModuleType("torch.optim")
    optim_mod.Optimizer = object
    torch_mod.optim = optim_mod

    # Minimal stubs for heavy training-only imports
    np_mod = types.ModuleType("numpy")
    tf_mod = types.ModuleType("transformers")
    tf_mod.AutoConfig = object
    tf_mod.AutoModelForCausalLM = object
    tf_mu_mod = types.ModuleType("transformers.modeling_utils")
    tf_mu_mod.ALL_ATTENTION_FUNCTIONS = types.SimpleNamespace(register=lambda *a, **k: None)

    sa_dsa_bb = types.ModuleType("sparseattn.dsa.backbone")
    sa_dsa_bb.install_fla_conv = lambda *a, **k: None
    sa_ab = types.ModuleType("sparseattn.research.ablation_trainer")
    sa_ab.atomic_torch_save = _save
    sa_ev = types.ModuleType("sparseattn.research.eval_multi_ckpt")
    sa_ev._exact_teacher_probs_for_queries = lambda *a, **k: None
    sa_fkl = types.ModuleType("sparseattn.research.fused_rhead_kl")
    sa_fkl.fused_rhead_stripe_kl = lambda *a, **k: None
    sa_muon = types.ModuleType("sparseattn.research.muon_opt")
    sa_muon.HybridMuonAdamW = object
    sa_batches = types.ModuleType("sparseattn.training_data.batches")
    sa_batches.PackedDataset = object

    # Lightweight LayerSharedIndexerStack + IndexerV2Config stub matching real structure
    from dataclasses import asdict, dataclass

    @dataclass(frozen=True)
    class _ShimIndexerV2Config:
        hidden_size: int = 32
        num_groups: int = 2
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
            pass

        def to_dict(self) -> Dict[str, object]:
            return asdict(self)

    class _ShimCleanIndexer(_ShimModule):
        def __init__(self, cfg: _ShimIndexerV2Config, seed: int = 41) -> None:
            super().__init__()
            self.cfg = cfg
            self.wq = _ShimLinear(cfg.hidden_size, cfg.num_groups * cfg.heads_per_group * cfg.key_dim, bias=False)
            self.wk = _ShimLinear(cfg.hidden_size, cfg.num_groups * cfg.key_dim, bias=False)
            self.weights_proj = _ShimLinear(cfg.hidden_size, cfg.num_groups * cfg.heads_per_group, bias=False)
            self.k_scale_factor = 1.0 + 0.1 * (seed % 7)

        def project_tokens(
            self,
            hidden: _ShimTensor,
            positions: _ShimTensor,
            *,
            cu_seqlens: Any = None,
            pose_generator: Any = None,
            detach_input: bool = True,
        ) -> Tuple[_ShimTensor, _ShimTensor, _ShimTensor]:
            # Preserve requires_grad from hidden when detach_input=False, else attach to wk.weight
            x = hidden.detach() if detach_input else hidden
            # Simple linear scaling so keys depend deterministically on x + wk.weight
            k_out = x * (1.0 + self.wk.weight[0]) if self.wk.weight.numel() > 0 else x
            return x, k_out, x

    class _ShimLayerSharedIndexerStack(_ShimModule):
        def __init__(self, num_layers: int, cfg: _ShimIndexerV2Config, base_seed: int = 41) -> None:
            super().__init__()
            self.num_layers = num_layers
            self.cfg = cfg
            self.modules_unique = _ShimModuleList(
                [_ShimCleanIndexer(cfg, seed=base_seed + i * 101) for i in range(num_layers)]
            )

        def for_layer(self, layer_idx: int) -> _ShimCleanIndexer:
            return self.modules_unique[layer_idx]

    sa_idx = types.ModuleType("sparseattn.research.indexer_v2")
    sa_idx.IndexerV2Config = _ShimIndexerV2Config
    sa_idx.LayerSharedIndexerStack = _ShimLayerSharedIndexerStack

    return {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.nn.functional": f_mod,
        "torch.nn.init": init_mod,
        "torch.distributed": dist_mod,
        "torch.optim": optim_mod,
        "numpy": np_mod,
        "transformers": tf_mod,
        "transformers.modeling_utils": tf_mu_mod,
        "sparseattn.dsa.backbone": sa_dsa_bb,
        "sparseattn.research.ablation_trainer": sa_ab,
        "sparseattn.research.eval_multi_ckpt": sa_ev,
        "sparseattn.research.fused_rhead_kl": sa_fkl,
        "sparseattn.research.indexer_v2": sa_idx,
        "sparseattn.research.muon_opt": sa_muon,
        "sparseattn.training_data.batches": sa_batches,
    }


@pytest.fixture(scope="module")
def trainer_env():
    """Load `scripts/train_track1a_v2_balancing.py` using real torch if present, else scoped shim."""
    use_real_torch = _has_real_torch()
    saved_modules: Dict[str, Optional[types.ModuleType]] = {}
    mod_name = "_test_train_track1a_v2_balancing_mod"

    if not use_real_torch:
        stubs = _build_shim_modules()
        for name, mod in stubs.items():
            saved_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod

    try:
        spec = importlib.util.spec_from_file_location(mod_name, TRAINER_PATH)
        assert spec is not None and spec.loader is not None
        trainer_mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = trainer_mod
        spec.loader.exec_module(trainer_mod)
        import torch as torch_mod  # real torch or our scoped shim

        yield trainer_mod, torch_mod, use_real_torch
    finally:
        sys.modules.pop(mod_name, None)
        if not use_real_torch:
            for name, old in saved_modules.items():
                if old is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old


# ==============================================================================
# 1. STE Gradient Flow & Forward Quantization Exactness
# ==============================================================================


def test_fake_quant_int4_static_values_and_ste_gradient(trainer_env) -> None:
    tr, torch, _ = trainer_env

    # Values spanning negative/positive interior of [-7s, 7s] plus clipped outliers
    scale = torch.tensor([0.5], dtype=torch.float32)
    vals = [-10.0, -3.5, -1.6, -0.3, 0.0, 0.26, 1.4, 3.4, 3.5, 12.0]
    k = torch.tensor(vals, dtype=torch.float32, requires_grad=True)

    k_q = tr.fake_quant_int4_static(k, scale)
    got = k_q.detach().tolist()
    expected = [max(-7.0, min(7.0, float(round(v / 0.5)))) * 0.5 for v in vals]
    for g_v, e_v in zip(got, expected):
        assert math.isclose(g_v, e_v, abs_tol=1e-6), f"got={g_v}, expected={e_v}"

    # Verify clipped tails hit exact +/- 7 * scale
    assert math.isclose(got[0], -3.5, abs_tol=1e-6)
    assert math.isclose(got[-1], 3.5, abs_tol=1e-6)

    # STE gradient check: loss = sum(k_q) -> dL/dk must be non-zero and exact 1.0 inside [-7s, 7s]
    loss = k_q.sum()
    loss.backward()
    assert k.grad is not None
    grad_vals = k.grad.tolist()
    for idx, v in enumerate(vals):
        if -7.0 * 0.5 <= v <= 7.0 * 0.5:
            assert math.isclose(grad_vals[idx], 1.0, abs_tol=1e-6), (
                f"Expected exact STE grad 1.0 inside [-7s, 7s] at idx={idx} (v={v}), got {grad_vals[idx]}"
            )
    assert all(abs(g) > 0.0 for g in grad_vals)

    # Weighted upstream gradient check: d(sum(w * k_q))/dk == w
    weights = [0.2, -1.5, 3.0, 0.7, -0.4, 2.2, -0.8, 1.1, 0.5, -2.0]
    k2 = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
    w_t = torch.tensor(weights, dtype=torch.float32)
    out2 = tr.fake_quant_int4_static(k2, 0.5)
    (out2 * w_t).sum().backward()
    assert k2.grad is not None
    for g_v, w_v in zip(k2.grad.tolist(), weights):
        assert math.isclose(g_v, w_v, abs_tol=1e-6)

    # Tiny/zero scale clamps safely to >= 1e-6 without NaN/Inf
    k_zero = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True)
    kq_zero = tr.fake_quant_int4_static(k_zero, 0.0)
    assert all(math.isfinite(v) and v == 0.0 for v in kq_zero.detach().tolist())


# ==============================================================================
# 2. Large-Tensor (>16M Elements) Quantile Safety
# ==============================================================================


def test_large_tensor_quantile_safety_over_16m(trainer_env) -> None:
    tr, torch, use_real_torch = trainer_env

    # Build a genuine 17,000,000-element tensor (> 2^24 = 16,777,216 PyTorch quantile limit!)
    n_period = 1000
    n_repeats = 17_000
    total_elems = n_period * n_repeats
    assert total_elems > (1 << 24)

    # Periodic values with |x| uniformly spanning [0.001, 1.000], plus 0.5% outliers at 5.0
    # Exactly 5 out of 1000 entries have |x| = 5.0 (top 0.5%), and 995 entries span 0.001..0.995
    # so the true p99.5 of |k| is right near 0.995..5.0 (specifically ~0.995 for 995th/1000).
    period_vals = [((i + 1) / 1000.0) * (1.0 if i % 2 == 0 else -1.0) for i in range(995)] + [5.0] * 5
    if use_real_torch:
        base = torch.tensor(period_vals, dtype=torch.float32)
        big = base.repeat(n_repeats)
    else:
        big = torch.tensor(array.array("f", period_vals) * n_repeats, dtype=torch.float32)
    assert big.numel() == total_elems

    # First prove raw torch.quantile on >16M elements DOES crash (guards against removing stride!)
    with pytest.raises(RuntimeError, match="too large"):
        torch.quantile(big, 0.995)

    # Now verify compute_int4_static_scale handles 17M elements cleanly & accurately
    scale = tr.compute_int4_static_scale(big, q=0.995, max_samples=1_000_000, min_scale=1e-6)
    assert scale.shape == (1,)
    assert scale.dtype == torch.float32
    s_val = float(scale.item())
    assert math.isfinite(s_val)
    # With stride=17 (coprime to 1000!), the subsampled distribution preserves the exact 1000-bin
    # histogram: 99.5% <= 0.995, 0.5% == 5.0, so p99.5 / 7.0 is in [0.99/7, 5.0/7] and close to ~0.14..0.72
    assert 0.10 < s_val < 0.75, f"Unexpected subsampled scale {s_val}"

    # On real PyTorch, also test full StaticInt4KeyQuantizer.forward on the 17M tensor!
    if use_real_torch:
        qm = tr.StaticInt4KeyQuantizer(quantile=0.995, ema_decay=0.99, max_samples=1_000_000)
        qm.train(True)
        out = qm(big)
        assert out.shape == big.shape
        assert math.isclose(float(qm.k_int4_scale.item()), s_val, rel_tol=1e-6)
    else:
        # In pure-Python mode, verify StaticInt4KeyQuantizer striding with max_samples < numel
        small_big = torch.tensor(array.array("f", period_vals) * 20, dtype=torch.float32)  # 20,000 elems
        qm = tr.StaticInt4KeyQuantizer(quantile=0.995, ema_decay=0.99, max_samples=2000)
        qm.train(True)
        out = qm(small_big)
        assert out.shape == small_big.shape
        assert float(qm.k_int4_scale.item()) > 0.0


# ==============================================================================
# 3. EMA Scale Update & Eval Determinism
# ==============================================================================


def test_ema_scale_update_and_eval_determinism(trainer_env) -> None:
    tr, torch, _ = trainer_env

    qm = tr.StaticInt4KeyQuantizer(quantile=0.995, ema_decay=0.99, max_samples=1_000_000, min_scale=1e-6)

    # Initial registered buffer `[1]` fp32 initialized to 0.0 (uninitialized)
    assert "k_int4_scale" in qm.state_dict()
    assert qm.k_int4_scale.shape == (1,)
    assert qm.k_int4_scale.dtype == torch.float32
    assert float(qm.k_int4_scale.item()) == 0.0

    batch_a = torch.tensor([float(i - 50) * 0.04 for i in range(101)], dtype=torch.float32)  # |x| in [0, 2.0]
    batch_b = torch.tensor([float(i - 50) * 0.20 for i in range(101)], dtype=torch.float32)  # |x| in [0, 10.0]
    cur_a = float(tr.compute_int4_static_scale(batch_a, q=0.995).item())
    cur_b = float(tr.compute_int4_static_scale(batch_b, q=0.995).item())
    assert cur_b > cur_a * 4.0

    # Eval BEFORE training (k_int4_scale == 0.0): falls back to batch p99.5/7 without mutating buffer
    qm.eval()
    eval0_out = qm(batch_a)
    assert float(qm.k_int4_scale.item()) == 0.0
    ref_eval0 = tr.fake_quant_int4_static(batch_a, cur_a)
    for x, y in zip(eval0_out.detach().tolist(), ref_eval0.detach().tolist()):
        assert math.isclose(x, y, abs_tol=1e-6)

    # Step 0 training: direct assign (k_int4_scale == cur_a, NOT 0.01 * cur_a!)
    qm.train(True)
    batch_a_grad = torch.tensor(batch_a.tolist(), dtype=torch.float32, requires_grad=True)
    tr0_out = qm(batch_a_grad)
    assert math.isclose(float(qm.k_int4_scale.item()), cur_a, rel_tol=1e-6, abs_tol=1e-7)
    tr0_out.sum().backward()
    assert batch_a_grad.grad is not None
    assert all(math.isclose(g, 1.0, abs_tol=1e-6) for g in batch_a_grad.grad.tolist())

    # Step 1 training: EMA update 0.99 * old + 0.01 * cur_b
    _ = qm(batch_b)
    expected_s1 = 0.99 * cur_a + 0.01 * cur_b
    assert math.isclose(float(qm.k_int4_scale.item()), expected_s1, rel_tol=1e-5, abs_tol=1e-6)

    # Step 2 training: EMA update again
    _ = qm(batch_b)
    expected_s2 = 0.99 * expected_s1 + 0.01 * cur_b
    assert math.isclose(float(qm.k_int4_scale.item()), expected_s2, rel_tol=1e-5, abs_tol=1e-6)

    # Eval AFTER training: MUST use learned k_int4_scale deterministically (no mutation, batch-independent!)
    qm.eval()
    learned_s = float(qm.k_int4_scale.item())
    probe = torch.tensor([-1.2, -0.5, 0.0, 0.5, 1.2], dtype=torch.float32)
    probe_with_huge_outliers = torch.tensor([-1.2, -0.5, 0.0, 0.5, 1.2, 500.0, -500.0], dtype=torch.float32)

    out_eval_1 = qm(probe)
    out_eval_2 = qm(probe_with_huge_outliers)
    assert math.isclose(float(qm.k_int4_scale.item()), learned_s, rel_tol=0.0, abs_tol=0.0)
    assert out_eval_1.detach().tolist() == out_eval_2.detach().tolist()[:5]

    ref_learned = tr.fake_quant_int4_static(probe, learned_s)
    for x, y in zip(out_eval_1.detach().tolist(), ref_learned.detach().tolist()):
        assert math.isclose(x, y, abs_tol=1e-6)


# ==============================================================================
# 4. `build_wave6_int4_qat_polish_specs()` Structure & Warmstart Mapping
# ==============================================================================


def test_wave6_int4_qat_polish_specs_and_warmstart_mapping(trainer_env) -> None:
    tr, _, _ = trainer_env

    specs = tr.build_wave6_int4_qat_polish_specs()
    assert len(specs) == 4

    by_name = {s["name"]: s for s in specs}
    expected_table = {
        "w6_d32_lse_qswiglu256_s1_int4qat": (
            32, 16, "lse", "high_freq", 8, 256, True, "swiglu", 1, "int4_static_p995",
            "s1_d32_r16_lse_hf8_qswiglu256_s1",
        ),
        "w6_d32_lse_qswiglu256_s1_fp8": (
            32, 16, "lse", "high_freq", 8, 256, True, "swiglu", 1, "none",
            "s1_d32_r16_lse_hf8_qswiglu256_s1",
        ),
        "w6_d64_lse_qswiglu256_s1_int4qat": (
            64, 16, "lse", "high_freq", 8, 256, True, "swiglu", 1, "int4_static_p995",
            "s1_d64_r16_lse_hf8_qswiglu256_s1",
        ),
        "w6_d16_relu_hf4_qswiglu256_s1_fp8": (
            16, 16, "relu", "high_freq", 4, 256, True, "swiglu", 1, "none",
            "s1_d16_r16_relu_hf4_qswiglu256_s1",
        ),
    }
    assert set(by_name.keys()) == set(expected_table.keys())

    # Cross-check exact architectural parity with `small_d_ladder_v2` warmstart sources!
    src_by_name = {s["name"]: s for s in tr.build_small_d_ladder_v2_specs()}
    arch_keys = (
        "key_dim",
        "heads_per_group",
        "activation",
        "rope_mode",
        "rope_dim",
        "rope_max_wavelength",
        "w_bias_init",
        "mlp_bottleneck",
        "q_only_mlp",
        "adapter_type",
        "input_shift",
    )
    for name, (d, r, act, rmode, rdim, bn, qonly, atype, shift, kq, ws_src) in expected_table.items():
        sp = by_name[name]
        assert sp["key_dim"] == d
        assert sp["heads_per_group"] == r
        assert sp["activation"] == act
        assert sp["rope_mode"] == rmode
        assert sp["rope_dim"] == rdim
        assert sp["mlp_bottleneck"] == bn
        assert sp["q_only_mlp"] is qonly
        assert sp["adapter_type"] == atype
        assert sp["input_shift"] == shift
        assert sp["k_quant_mode"] == kq
        assert sp["warmstart_from"] == ws_src
        assert ws_src in src_by_name, f"Missing warmstart source {ws_src} in small_d_ladder_v2"
        src = src_by_name[ws_src]
        for ak in arch_keys:
            assert sp[ak] == src[ak], f"{name} mismatch vs {ws_src} on {ak}: {sp[ak]} != {src[ak]}"

    # Existing suites must stay 100% unchanged (no k_quant_mode or k_quant_mode == "none")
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
    ):
        for sp in builder():
            assert sp.get("k_quant_mode", "none") == "none"


# ==============================================================================
# 5. Wrapper Integration, Checkpoint Serialization & Warmstart Round-Trip
# ==============================================================================


def test_wrapper_checkpoint_and_warmstart_roundtrip(trainer_env, tmp_path: Path) -> None:
    tr, torch, use_real_torch = trainer_env

    icfg = tr.IndexerV2Config(
        hidden_size=32,
        num_groups=2,
        heads_per_group=4,
        key_dim=32,
        rope_mode="high_freq",
        rope_dim=8,
        rope_max_wavelength=2048.0,
        activation="lse",
        q_rms_norm=True,
        k_rms_norm=True,
        per_group_k=True,
        w_bias_init=32 ** -0.5,
    )
    num_layers = 3

    # Invalid k_quant_mode must raise ValueError
    with pytest.raises(ValueError, match="Unsupported k_quant_mode"):
        tr.BalancingStudentWrapper(num_layers, icfg, k_quant_mode="int2_bogus")

    # Non-QAT source student (simulating small_d_ladder_v2 checkpoint)
    src_wrapper = tr.BalancingStudentWrapper(
        num_layers,
        icfg,
        mlp_bottleneck=16,
        q_only_mlp=True,
        adapter_type="swiglu",
        k_quant_mode="none",
        seed=41,
    )
    assert len(src_wrapper.k_quantizers) == 0
    src_payload = tr.build_checkpoint_payload(
        src_wrapper,
        att_layers=[3, 7, 11],
        num_attn=num_layers,
        input_shift=1,
        step=320,
        tokens=20_000_000,
    )
    assert src_payload["k_quant_mode"] == "none"
    assert "k_quantizers" not in src_payload
    assert "k_int4_scale" not in src_payload

    stage0_dir = tmp_path / "small_d_ladder_v2"
    src_ckpt_path = stage0_dir / "s1_d32_r16_lse_hf8_qswiglu256_s1" / "weights-final.pt"
    src_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(src_payload, src_ckpt_path)

    # Stage 1 QAT student warmstarting from `warmstart_from`
    qat_spec = tr.build_wave6_int4_qat_polish_specs()[0]
    resolved_s1 = tr.resolve_warmstart_ckpt_path(stage0_dir, qat_spec)
    assert resolved_s1 == src_ckpt_path

    qat_wrapper = tr.BalancingStudentWrapper(
        num_layers,
        icfg,
        mlp_bottleneck=16,
        q_only_mlp=True,
        adapter_type="swiglu",
        k_quant_mode="int4_static_p995",
        seed=99,
    )
    assert len(qat_wrapper.k_quantizers) == num_layers

    ws_s1 = tr.load_student_warmstart(qat_wrapper, resolved_s1)
    # Only the num_layers k_int4_scale buffers should be missing!
    assert len(ws_s1["missing_keys"]) == num_layers
    assert all("k_int4_scale" in k for k in ws_s1["missing_keys"])
    assert ws_s1["unexpected_keys"] == []
    assert ws_s1["loaded_count"] == ws_s1["total_expected"] - num_layers
    for i in range(num_layers):
        assert float(qat_wrapper.k_quantizers[i].k_int4_scale.item()) == 0.0

    # Simulate per-layer QAT training updating scales to distinct layer values
    qat_wrapper.train(True)
    for i in range(num_layers):
        fake_k = torch.tensor([float(j - 50) * (0.05 * (i + 1)) for j in range(101)], dtype=torch.float32)
        _ = qat_wrapper.k_quantizers[i](fake_k)
        assert float(qat_wrapper.k_quantizers[i].k_int4_scale.item()) > 0.0
    learned_scales = [float(qat_wrapper.k_quantizers[i].k_int4_scale.item()) for i in range(num_layers)]
    assert learned_scales[0] < learned_scales[1] < learned_scales[2]

    # Save Stage 1 QAT checkpoint & verify payload structure
    stage1_dir = tmp_path / "wave6_stage1"
    s1_ckpt_path = stage1_dir / str(qat_spec["name"]) / "weights-final.pt"
    s1_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    qat_payload = tr.build_checkpoint_payload(
        qat_wrapper,
        att_layers=[3, 7, 11],
        num_attn=num_layers,
        input_shift=1,
        step=480,
        tokens=30_000_000,
    )
    assert qat_payload["k_quant_mode"] == "int4_static_p995"
    assert "k_quantizers" in qat_payload
    assert "k_int4_scale" in qat_payload
    assert qat_payload["k_int4_scale"].shape == (num_layers,)
    for i in range(num_layers):
        assert math.isclose(float(qat_payload["k_int4_scale"][i].item()), learned_scales[i], rel_tol=1e-6)
    # Stack keys remain 100% identical to non-QAT checkpoint (strict=True compatible!)
    assert set(qat_payload["stack"].keys()) == set(src_payload["stack"].keys())
    torch.save(qat_payload, s1_ckpt_path)

    # Stage 2 warmstart: resolves exact spec["name"] first and restores exact k_int4_scale with 0 missing!
    resolved_s2 = tr.resolve_warmstart_ckpt_path(stage1_dir, qat_spec)
    assert resolved_s2 == s1_ckpt_path

    qat_wrapper_s2 = tr.BalancingStudentWrapper(
        num_layers,
        icfg,
        mlp_bottleneck=16,
        q_only_mlp=True,
        adapter_type="swiglu",
        k_quant_mode="int4_static_p995",
        seed=123,
    )
    ws_s2 = tr.load_student_warmstart(qat_wrapper_s2, resolved_s2)
    assert ws_s2["missing_keys"] == []
    assert ws_s2["unexpected_keys"] == []
    assert ws_s2["loaded_count"] == ws_s2["total_expected"]
    for i in range(num_layers):
        assert math.isclose(
            float(qat_wrapper_s2.k_quantizers[i].k_int4_scale.item()),
            learned_scales[i],
            rel_tol=1e-6,
        )

    # Fallback warmstart when only flat `k_int4_scale` tensor is present (no `k_quantizers` dict)
    flat_only_payload = {k: v for k, v in qat_payload.items() if k != "k_quantizers"}
    flat_ckpt_path = tmp_path / "flat_only.pt"
    torch.save(flat_only_payload, flat_ckpt_path)
    qat_wrapper_flat = tr.BalancingStudentWrapper(
        num_layers, icfg, mlp_bottleneck=16, q_only_mlp=True, adapter_type="swiglu", k_quant_mode="int4_static_p995"
    )
    ws_flat = tr.load_student_warmstart(qat_wrapper_flat, flat_ckpt_path)
    assert ws_flat["missing_keys"] == []
    for i in range(num_layers):
        assert math.isclose(
            float(qat_wrapper_flat.k_quantizers[i].k_int4_scale.item()),
            learned_scales[i],
            rel_tol=1e-6,
        )

    # Missing warmstart path raises FileNotFoundError loudly
    with pytest.raises(FileNotFoundError, match="Warmstart checkpoint not found"):
        tr.resolve_warmstart_ckpt_path(tmp_path / "does_not_exist", qat_spec)

    # When real PyTorch is present, verify end-to-end project_layer STE + eval_int4_and_subpage_topk compat!
    if use_real_torch:
        import scripts.eval_int4_and_subpage_topk as ev_mod

        loaded = ev_mod.load_indexer_checkpoint(s1_ckpt_path, device="cpu")
        assert loaded.num_layers == num_layers
        assert loaded.cfg.key_dim == 32
        assert loaded.input_shift == 1

        qat_wrapper_s2.train(True)
        x = torch.randn(16, 32)
        pos = torch.arange(16, dtype=torch.long)
        q_o, k_o, w_o = qat_wrapper_s2.project_layer(0, x, x, pos)
        assert k_o.shape == (16, 2, 32)
        (q_o.sum() + k_o.sum() + w_o.sum()).backward()
        assert qat_wrapper_s2.stack.for_layer(0).wk.weight.grad is not None
        assert float(qat_wrapper_s2.stack.for_layer(0).wk.weight.grad.abs().sum().item()) > 0.0


# ==============================================================================
# 6. CLI Flags & LR Schedule Helpers
# ==============================================================================


def test_cli_parser_and_lr_schedule(trainer_env) -> None:
    tr, _, _ = trainer_env

    ap = tr.build_arg_parser()
    args = ap.parse_args(
        [
            "--out-dir", "/tmp/w6_s2",
            "--suite", "wave6_int4_qat_polish",
            "--init-from-dir", "/tmp/w6_s1",
            "--train-plan", "plan-65536",
            "--steps", "160",
            "--lr", "5e-4",
            "--warmup-steps", "10",
            "--min-lr-ratio", "0.05",
        ]
    )
    assert args.suite == "wave6_int4_qat_polish"
    assert args.init_from_dir == Path("/tmp/w6_s1")
    assert args.train_plan == "plan-65536"
    assert math.isclose(args.lr, 5e-4)
    assert args.warmup_steps == 10
    assert math.isclose(args.min_lr_ratio, 0.05)

    # Defaults stay backward-compatible
    args_def = ap.parse_args(["--out-dir", "/tmp/default_run"])
    assert args_def.init_from_dir is None
    assert args_def.lr is None
    assert args_def.warmup_steps is None
    assert math.isclose(args_def.min_lr_ratio, 0.1)

    # LR multiplier: linear warmup -> cosine decay to min_lr_ratio
    assert math.isclose(tr.compute_lr_multiplier(1, 100, 10, 0.1), 0.1)
    assert math.isclose(tr.compute_lr_multiplier(10, 100, 10, 0.1), 1.0)
    assert math.isclose(tr.compute_lr_multiplier(55, 100, 10, 0.1), 0.55)
    assert math.isclose(tr.compute_lr_multiplier(100, 100, 10, 0.1), 0.1)

    # Zero warmup starts at 1.0 on step 1 and decays cleanly to min_lr_ratio
    assert math.isclose(tr.compute_lr_multiplier(1, 50, 0, 0.05), 1.0)
    assert math.isclose(tr.compute_lr_multiplier(50, 50, 0, 0.05), 0.05)


def test_recipe_guard_and_anticollapse_lab_suite(trainer_env) -> None:
    tr, _, _ = trainer_env

    # 1. Raw LSE and raw ReLU without anti-collapse flags MUST trigger guard warnings
    raw_specs = [
        {"name": "bad_lse", "activation": "lse", "heads_per_group": 16},
        {"name": "bad_relu", "activation": "relu", "heads_per_group": 16},
        {"name": "optout_lse", "activation": "lse", "heads_per_group": 16, "allow_raw_lse": True},
        {"name": "optout_relu", "activation": "relu", "heads_per_group": 16, "allow_raw_relu": True},
    ]
    warns = tr.validate_recipe_specs(raw_specs)
    assert len(warns) == 2
    assert any("bad_lse" in w and "LSE" in w for w in warns)
    assert any("bad_relu" in w and "ReLU" in w for w in warns)

    # 2. Historical wave6_int4_qat_polish specs are detected as missing anti-collapse
    assert len(tr.validate_recipe_specs(tr.build_wave6_int4_qat_polish_specs())) == 4

    # 3. New wave6_recipe_anticollapse_lab suite has 6 matched students and 0 guard warnings
    ac_specs = tr.build_wave6_recipe_anticollapse_lab_specs()
    assert len(ac_specs) == 6
    assert tr.validate_recipe_specs(ac_specs) == []
    names = {s["name"] for s in ac_specs}
    assert "rc_d32_r16_lse_ac_qsw256_s1_int4" in names
    assert "rc_d32_r8_lse_ac_qsw256_s1_int4" in names
    assert "rc_d32_r8_relu_ac_qsw256_s1_int4" in names
    assert "rc_d32_r8_lse_ac_qsw256_s3_int4" in names
    assert "rc_d16_r8_lse_ac_qsw256_s1_int4" in names

    # 4. CLI accepts wave6_recipe_anticollapse_lab
    ap = tr.build_arg_parser()
    args = ap.parse_args(["--out-dir", "/tmp/ac_lab", "--suite", "wave6_recipe_anticollapse_lab"])
    assert args.suite == "wave6_recipe_anticollapse_lab"
