"""Small ONNX graph construction kit and external-data weight store for VLM M1.

All ops are standard ONNX opset 21 ops (no contrib/custom ops, no ai.onnx.ml).
External tensor data is written deterministically (64-byte aligned, fixed order).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from _common import EXPORTER_VERSION, SafeTensorsReader

INLINE_LIMIT_BYTES = 65536
ALIGN = 64


def _prod(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


class WeightStore:
    """Writes external tensor data (.onnx.data) and builds TensorProto initializers.

    ``dtype`` is ``"float32"`` (M1 baseline) or ``"float16"`` (M4 production
    variant).  The deterministic layout, alignment and external-data metadata
    are shared by both variants.
    """

    def __init__(
        self,
        model_dir: Path,
        blob_basename: str,
        st: SafeTensorsReader,
        *,
        dtype: str = "float32",
        reuse_meta: dict[str, Any] | None = None,
    ):
        if dtype not in ("float32", "float16"):
            raise ValueError(f"unsupported WeightStore dtype {dtype}")
        self.dtype = dtype
        self.proto_dtype = TensorProto.FLOAT if dtype == "float32" else TensorProto.FLOAT16
        self.np_dtype = np.float32 if dtype == "float32" else np.float16
        self.itemsize = 4 if dtype == "float32" else 2
        self.model_dir = Path(model_dir)
        self.blob_basename = blob_basename
        self.blob_path = self.model_dir / blob_basename
        self.tmp_path = self.model_dir / (blob_basename + ".tmp")
        self.st = st
        self.tmp_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = None
        self.tensors: list[TensorProto] = []
        self.by_name: dict[str, TensorProto] = {}
        self.external_meta: list[dict[str, Any]] = []
        self.inline_meta: list[dict[str, Any]] = []
        self._finished = False
        self.reuse = reuse_meta is not None
        self._reuse_external: dict[str, dict[str, Any]] = {}
        if reuse_meta is not None:
            if not self.blob_path.is_file():
                raise FileNotFoundError(f"reuse blob missing: {self.blob_path}")
            for e in reuse_meta.get("external_tensors") or reuse_meta.get("external") or []:
                self._reuse_external[e["name"]] = e
        elif self.blob_path.exists():
            self.blob_path.unlink()

    def _open(self) -> None:
        if self._f is None:
            self._f = open(self.tmp_path, "wb")

    def add_const(self, name: str, array: np.ndarray) -> TensorProto:
        if name in self.by_name:
            return self.by_name[name]
        arr = np.ascontiguousarray(array.astype(self.np_dtype, copy=False))
        t = numpy_helper.from_array(arr, name=name)
        self.tensors.append(t)
        self.by_name[name] = t
        self.inline_meta.append({"name": name, "shape": list(arr.shape), "nbytes": int(arr.nbytes), "dtype": self.dtype})
        return t

    def add(self, name: str, source_name: str, *, reshape: Sequence[int] | None = None, transpose: bool = False) -> TensorProto:
        if name in self.by_name:
            return self.by_name[name]
        dtype, src_shape, _ = self.st.info(source_name)
        if dtype not in ("BF16", "F32"):
            raise ValueError(f"unsupported safetensors dtype {dtype} for {source_name}")
        arr_shape = tuple(int(d) for d in (reshape if reshape is not None else src_shape))
        if _prod(arr_shape) != _prod(src_shape):
            raise ValueError(f"reshape mismatch for {source_name}: {src_shape} -> {arr_shape}")
        if transpose:
            if len(arr_shape) != 2:
                raise ValueError(f"transpose requires 2D tensor: {source_name} {arr_shape}")
            target_shape = (arr_shape[1], arr_shape[0])
        else:
            target_shape = arr_shape
        numel = _prod(target_shape)
        nbytes = numel * self.itemsize
        if nbytes <= INLINE_LIMIT_BYTES:
            arr = self.st.read_f32(source_name).reshape(arr_shape)
            if transpose:
                arr = np.ascontiguousarray(arr.T)
            else:
                arr = np.ascontiguousarray(arr)
            arr = np.ascontiguousarray(arr.astype(self.np_dtype, copy=False))
            t = numpy_helper.from_array(arr, name=name)
            self.tensors.append(t)
            self.by_name[name] = t
            self.inline_meta.append({"name": name, "shape": list(target_shape), "nbytes": nbytes, "source": source_name, "dtype": self.dtype})
            return t

        if self.reuse:
            e = self._reuse_external.get(name)
            if e is None:
                raise KeyError(f"reuse metadata missing external tensor {name}")
            if list(e["shape"]) != list(target_shape) or int(e["length"]) != nbytes or e.get("dtype", self.dtype) != self.dtype:
                raise RuntimeError(f"reuse metadata mismatch for {name}: {e} vs shape={target_shape} nbytes={nbytes} dtype={self.dtype}")
            t = TensorProto()
            t.name = name
            t.data_type = self.proto_dtype
            t.dims.extend(int(d) for d in target_shape)
            t.data_location = TensorProto.EXTERNAL
            for k, v in (("location", self.blob_basename), ("offset", str(e["offset"])), ("length", str(e["length"]))):
                kv = t.external_data.add()
                kv.key = k
                kv.value = v
            self.tensors.append(t)
            self.by_name[name] = t
            self.external_meta.append(dict(e))
            return t

        self._open()
        pad = (-self._f.tell()) % ALIGN
        if pad:
            self._f.write(b"\x00" * pad)
        offset = self._f.tell()
        if transpose:
            rows, cols = arr_shape
            out = np.empty((cols, rows), dtype=self.np_dtype)
            for r0, blk in self.st.iter_f32_blocks(source_name, block_rows=1024):
                r1 = r0 + blk.shape[0]
                out[:, r0:r1] = blk.T.astype(self.np_dtype)
            written = out.nbytes
            self._f.write(memoryview(out).cast("B"))
            del out
        else:
            if len(arr_shape) != 2:
                arr = self.st.read_f32(source_name).reshape(arr_shape)
                arr = np.ascontiguousarray(arr.astype(self.np_dtype, copy=False))
                self._f.write(memoryview(arr).cast("B"))
                written = arr.nbytes
            else:
                written = 0
                for _, blk in self.st.iter_f32_blocks(source_name, block_rows=2048):
                    out = np.ascontiguousarray(blk.astype(self.np_dtype, copy=False))
                    self._f.write(memoryview(out).cast("B"))
                    written += out.nbytes
        if written != nbytes:
            raise RuntimeError(f"external tensor size mismatch {name}: {written} != {nbytes}")

        t = TensorProto()
        t.name = name
        t.data_type = self.proto_dtype
        t.dims.extend(int(d) for d in target_shape)
        t.data_location = TensorProto.EXTERNAL
        for k, v in (("location", self.blob_basename), ("offset", str(offset)), ("length", str(nbytes))):
            e = t.external_data.add()
            e.key = k
            e.value = v
        self.tensors.append(t)
        self.by_name[name] = t
        self.external_meta.append(
            {
                "name": name,
                "source": source_name,
                "source_shape": list(src_shape),
                "reshape": list(reshape) if reshape is not None else None,
                "transpose": transpose,
                "shape": list(target_shape),
                "dtype": self.dtype,
                "offset": offset,
                "length": nbytes,
            }
        )
        return t

    def copy_from(self, other: "WeightStore") -> None:
        """Reuse protobuf initializer list (debug graphs reference same blob file)."""
        if self._f is not None:
            raise RuntimeError("cannot copy into an already-written store")
        self.tensors = list(other.tensors)
        self.by_name = dict(other.by_name)
        self.external_meta = list(other.external_meta)
        self.inline_meta = list(other.inline_meta)

    def finish(self) -> None:
        if self._finished:
            return
        if self.reuse:
            self._finished = True
            return
        if self._f is not None:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()
            self._f = None
            if self.blob_path.exists():
                self.blob_path.unlink()
            os.replace(self.tmp_path, self.blob_path)
        self._finished = True

    def abort(self) -> None:
        if self.reuse:
            return
        if self._f is not None:
            try:
                self._f.close()
            except Exception:
                pass
            self._f = None
        if self.tmp_path.exists():
            try:
                self.tmp_path.unlink()
            except Exception:
                pass


class ExistingGraphWeightStore:
    """Read-only weight store backed by an existing delivery ONNX graph.

    Used when rebuilding graph protos without the multi-GB source
    safetensors file: external weight data stays referenced in the existing
    .onnx.data blob and small inline weight tensors are copied from the old
    graph protobuf.  Only names declared in the prior export record are
    exposed; new auto constants are added by GraphBuilder after the weights.
    """

    def __init__(self, model_path: Path, record_rec: dict[str, Any], *, dtype: str = "float32"):
        if dtype not in ("float32", "float16"):
            raise ValueError(f"unsupported ExistingGraphWeightStore dtype {dtype}")
        self.dtype = dtype
        self.proto_dtype = TensorProto.FLOAT if dtype == "float32" else TensorProto.FLOAT16
        self.external_meta = list(record_rec.get("external_tensors") or [])
        self.inline_meta = list(record_rec.get("inline_tensors") or [])
        names = {e["name"] for e in self.external_meta} | {e["name"] for e in self.inline_meta}
        if not names:
            raise RuntimeError("ExistingGraphWeightStore: prior record has no weight tensors")
        model = onnx.load(str(model_path), load_external_data=False)
        by_name = {t.name: t for t in model.graph.initializer}
        missing = sorted(names - set(by_name))
        if missing:
            raise KeyError(f"existing graph missing recorded initializers: {missing[:5]}")
        self.tensors = [t for t in model.graph.initializer if t.name in names]
        self.by_name = {t.name: t for t in self.tensors}

    def _get(self, name: str) -> TensorProto:
        t = self.by_name.get(name)
        if t is None:
            raise KeyError(f"existing graph weight not in prior record: {name}")
        return t

    def add(self, name: str, source_name: str, *, reshape: Sequence[int] | None = None, transpose: bool = False) -> TensorProto:
        return self._get(name)

    def add_const(self, name: str, array: np.ndarray) -> TensorProto:
        return self._get(name)

    def finish(self) -> None:
        return None

    def abort(self) -> None:
        return None


class GraphBuilder:
    def __init__(
        self,
        graph_name: str,
        *,
        opset: int = 21,
        ir_version: int = 10,
        dtype: str = "float32",
    ):
        if dtype not in ("float32", "float16"):
            raise ValueError(f"unsupported GraphBuilder dtype {dtype}")
        self.graph_name = graph_name
        self.opset = opset
        self.ir_version = ir_version
        self.dtype = dtype
        self.float_dtype = TensorProto.FLOAT if dtype == "float32" else TensorProto.FLOAT16
        self.np_dtype = np.float32 if dtype == "float32" else np.float16
        self.float_const_dtype = np.float32 if dtype == "float32" else np.float16
        self.nodes: list[Any] = []
        self.initializers: list[Any] = []
        self.inputs: list[Any] = []
        self.outputs: list[Any] = []
        self._init_names: set[str] = set()
        self._shape_cache: dict[str, str] = {}
        self._node_counter = 0
        self._const_counter = 0
        self._tmp_counter = 0
        self._uid_prefix: dict[str, int] = {}
        # WeightStore initializers are attached via attach_weights().
        self.weights: WeightStore | None = None

    # -- naming ------------------------------------------------------------
    def uid(self, hint: str, *, prefix: str | None = None) -> str:
        base = prefix or hint
        n = self._uid_prefix.get(base, 0)
        self._uid_prefix[base] = n + 1
        return f"{base}_{n:04d}"

    # -- weights -----------------------------------------------------------
    def attach_weights(self, ws: WeightStore) -> None:
        self.weights = ws
        for t in ws.tensors:
            if t.name in self._init_names:
                raise RuntimeError(f"duplicate initializer {t.name}")
            self._init_names.add(t.name)
            self.initializers.append(t)

    # -- graph IO ----------------------------------------------------------
    def input(self, name: str, dtype: int, shape: Sequence[Any]) -> None:
        self.inputs.append(helper.make_tensor_value_info(name, dtype, list(shape)))

    def output(self, name: str, dtype: int, shape: Sequence[Any] | None) -> None:
        self.outputs.append(helper.make_tensor_value_info(name, dtype, list(shape) if shape is not None else None))

    # -- constants ---------------------------------------------------------
    def _add_init(self, name: str, proto: Any) -> str:
        if name in self._init_names:
            raise RuntimeError(f"duplicate initializer {name}")
        self._init_names.add(name)
        self.initializers.append(proto)
        return name

    def const_f32(self, name: str, value: Any, shape: Sequence[int] | None = None) -> str:
        arr = np.asarray(value, dtype=self.np_dtype)
        if shape is not None:
            arr = arr.reshape(tuple(shape))
        # NOTE: np.ascontiguousarray promotes 0-D arrays to shape (1,)!
        if arr.ndim > 0:
            arr = np.ascontiguousarray(arr)
        return self._add_init(name, numpy_helper.from_array(arr, name=name))

    def const_f32_stable(self, name: str, value: Any, shape: Sequence[int] | None = None) -> str:
        """Always materialize an FP32 constant (used inside FP32-stable ops)."""
        arr = np.asarray(value, dtype=np.float32)
        if shape is not None:
            arr = arr.reshape(tuple(shape))
        if arr.ndim > 0:
            arr = np.ascontiguousarray(arr)
        return self._add_init(name, numpy_helper.from_array(arr, name=name))

    def const_i64(self, name: str, value: Any, shape: Sequence[int] | None = None) -> str:
        arr = np.asarray(value, dtype=np.int64)
        if shape is not None:
            arr = arr.reshape(tuple(shape))
        if arr.ndim > 0:
            arr = np.ascontiguousarray(arr)
        return self._add_init(name, numpy_helper.from_array(arr, name=name))

    def const_auto_i64(self, value: Any) -> str:
        name = f"const_i64_{self._const_counter:05d}"
        self._const_counter += 1
        return self.const_i64(name, value)

    def const_auto_f32(self, value: Any) -> str:
        name = f"const_f32_{self._const_counter:05d}"
        self._const_counter += 1
        return self.const_f32(name, value)

    def const_auto_f32_stable(self, value: Any) -> str:
        name = f"const_stable_f32_{self._const_counter:05d}"
        self._const_counter += 1
        return self.const_f32_stable(name, value)

    # -- nodes -------------------------------------------------------------
    def op(self, op_type: str, inputs: Sequence[str], outputs: str | Sequence[str] | None = None, **attrs: Any) -> Any:
        if outputs is None:
            out = self.uid(f"{op_type.lower()}_out")
            outs = [out]
        elif isinstance(outputs, str):
            outs = [outputs]
        else:
            outs = list(outputs)
        node_name = f"{op_type}_{self._node_counter:05d}"
        self._node_counter += 1
        self.nodes.append(helper.make_node(op_type, list(inputs), outs, name=node_name, **attrs))
        return outs[0] if len(outs) == 1 else outs

    def cast(self, x: str, to: int) -> str:
        return self.op("Cast", [x], to=to)

    def shape_vec(self, x: str) -> str:
        if x not in self._shape_cache:
            self._shape_cache[x] = self.op("Shape", [x])
        return self._shape_cache[x]

    def dim_vec(self, x: str, axis: int) -> str:
        """Return shape dim as int64 tensor of shape [1]."""
        if axis < 0:
            raise ValueError("negative axis not supported here")
        idx = self.const_auto_i64(np.array([axis], dtype=np.int64))
        return self.op("Gather", [self.shape_vec(x), idx], axis=0)

    def dim_scalar(self, x: str, axis: int) -> str:
        idx = self.const_auto_i64(np.array(axis, dtype=np.int64))
        return self.op("Gather", [self.shape_vec(x), idx], axis=0)

    def make_shape_tensor(self, parts: Sequence[int | str]) -> str:
        tensors: list[str] = []
        for p in parts:
            if isinstance(p, int):
                tensors.append(self.const_auto_i64(np.array([p], dtype=np.int64)))
            else:
                # assume 1-D int64 tensor; if scalar, unsqueeze
                tensors.append(p)
        if len(tensors) == 1:
            return tensors[0]
        return self.op("Concat", tensors, axis=0)

    def reshape(self, x: str, shape: Sequence[int | str]) -> str:
        if all(isinstance(p, int) for p in shape):
            shape_t = self.const_auto_i64(np.array(shape, dtype=np.int64))
        else:
            shape_t = self.make_shape_tensor(shape)
        return self.op("Reshape", [x, shape_t])

    def reshape_like_prefix(self, x: str, src: str, rank_prefix: int, tail_shape: Sequence[int]) -> str:
        parts: list[int | str] = [self.dim_vec(src, i) for i in range(rank_prefix)]
        parts.extend(int(t) for t in tail_shape)
        shape_t = self.op("Concat", parts, axis=0) if len(parts) > 1 else parts[0]
        return self.op("Reshape", [x, shape_t])

    def unsqueeze(self, x: str, axes: int | Sequence[int]) -> str:
        if isinstance(axes, int):
            axes = [axes]
        axes_t = self.const_auto_i64(np.array(axes, dtype=np.int64))
        return self.op("Unsqueeze", [x, axes_t])

    def squeeze(self, x: str, axes: int | Sequence[int]) -> str:
        if isinstance(axes, int):
            axes = [axes]
        axes_t = self.const_auto_i64(np.array(axes, dtype=np.int64))
        return self.op("Squeeze", [x, axes_t])

    def slice_(self, x: str, starts: Sequence[int], ends: Sequence[int], axes: Sequence[int], steps: Sequence[int] | None = None) -> str:
        starts_t = self.const_auto_i64(np.array(starts, dtype=np.int64))
        ends_t = self.const_auto_i64(np.array(ends, dtype=np.int64))
        axes_t = self.const_auto_i64(np.array(axes, dtype=np.int64))
        ins = [x, starts_t, ends_t, axes_t]
        if steps is not None:
            steps_t = self.const_auto_i64(np.array(steps, dtype=np.int64))
            ins.append(steps_t)
        return self.op("Slice", ins)

    def range_(self, start: int | str, limit: int | str, delta: int = 1) -> str:
        s = start if isinstance(start, str) else self.const_auto_i64(np.array(start, dtype=np.int64))
        l = limit if isinstance(limit, str) else self.const_auto_i64(np.array(limit, dtype=np.int64))
        d = delta if isinstance(delta, str) else self.const_auto_i64(np.array(delta, dtype=np.int64))
        return self.op("Range", [s, l, d])

    def reduce_mean_last(self, x: str, keepdims: int = 1) -> str:
        axes = self.const_auto_i64(np.array([-1], dtype=np.int64))
        return self.op("ReduceMean", [x, axes], keepdims=keepdims)

    def build_proto(self, doc_string: str | None = None) -> Any:
        graph = helper.make_graph(
            self.nodes,
            self.graph_name,
            self.inputs,
            self.outputs,
            initializer=self.initializers,
        )
        model = helper.make_model(
            graph,
            producer_name=EXPORTER_VERSION,
            opset_imports=[helper.make_opsetid("", self.opset)],
            ir_version=self.ir_version,
        )
        if doc_string:
            model.doc_string = doc_string
        return model


def save_model(path: Path, model: Any, *, check: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(model.SerializeToString(deterministic=True))
        f.flush()
        os.fsync(f.fileno())
    # Validate structure and resolve/check external data relative to this path.
    # Debug graphs share weight blobs via hardlinks (which onnx.checker rejects
    # by its anti-hardlink policy) and are validated by actual ORT execution.
    if check:
        onnx.checker.check_model(str(tmp))
    os.replace(tmp, path)


def graph_operator_counts(model: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for n in model.graph.node:
        counts[n.op_type] = counts.get(n.op_type, 0) + 1
    return dict(sorted(counts.items()))
