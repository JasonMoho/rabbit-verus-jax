"""Pure-JAX HDF5 input loader, external likelihood terms, auxiliary bundles,
and Combine datacard parser/converter.

Mirrors ``WMass/rabbit`` ``inputdata.py``, ``auxiliary.py``,
``external_likelihood.py``, ``h5pyutils_read.py``, ``h5pyutils_write.py``,
``datacard_parser.py``, and ``datacard_converter.py`` in pure NumPy/SciPy/JAX
(FP64 enabled, zero TensorFlow dependency).
"""

from __future__ import annotations

import fnmatch
import gzip
import io
import logging
import math
import os
import pickle
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import h5py

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):
    _cur_xla = os.environ.get("XLA_FLAGS", "").strip()
    os.environ["XLA_FLAGS"] = (f"{_cur_xla} --xla_gpu_autotune_level=0").strip()

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy import sparse as sp_sparse

from . import _verified_kernels as _vk
from . import _verus_native as _vn

try:
    import hdf5plugin  # type: ignore[import-not-found]

    _HAS_HDF5PLUGIN = True
    _DEFAULT_COMPRESSION_KWARGS: dict[str, Any] = dict(
        hdf5plugin.Blosc2(cname="lz4", clevel=5)
    )
except ImportError:  # pragma: no cover - optional compression filter
    hdf5plugin = None
    _HAS_HDF5PLUGIN = False
    _DEFAULT_COMPRESSION_KWARGS = {"compression": "gzip"}

logger = logging.getLogger(__name__)


# =============================================================================
# Natural sorting (1:1 with rabbit.common)
# =============================================================================


def natural_sort_key(s: str) -> list[Any]:
    parts = re.split(r"(\d+)", str(s))
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def natural_sort(strings: Iterable[str]) -> list[str]:
    return sorted(strings, key=natural_sort_key)


def natural_sort_dict(dictionary: dict[str, Any]) -> dict[str, Any]:
    return {k: dictionary[k] for k in natural_sort(dictionary.keys())}


# =============================================================================
# Lightweight histogram axis objects + hist-free meta unpickler
# =============================================================================


@dataclass(frozen=True)
class AxisTraits:
    underflow: bool = False
    overflow: bool = False


class SimpleAxis:
    """Minimal axis object compatible with ``hist.axis.*`` attributes.

    Exposes ``.name``, ``.size``, ``.extent``, ``.edges``, ``.centers``,
    ``.traits`` (``underflow`` / ``overflow``), and ``.bin(i)``.
    """

    def __init__(
        self,
        edges: Optional[Sequence[float]] = None,
        *,
        name: str = "",
        size: Optional[int] = None,
        underflow: bool = False,
        overflow: bool = False,
        categories: Optional[Sequence[Any]] = None,
    ):
        self.name = str(name)
        self.traits = AxisTraits(underflow=bool(underflow), overflow=bool(overflow))
        self.categories = list(categories) if categories is not None else None
        if edges is not None:
            self._edges = np.asarray(edges, dtype=np.float64)
            self._size = max(0, int(self._edges.size) - 1)
        elif categories is not None:
            self._size = len(self.categories)
            self._edges = np.arange(self._size + 1, dtype=np.float64)
        elif size is not None:
            self._size = int(size)
            self._edges = np.arange(self._size + 1, dtype=np.float64)
        else:
            self._size = 0
            self._edges = np.array([0.0], dtype=np.float64)

    @property
    def size(self) -> int:
        return self._size

    @property
    def extent(self) -> int:
        return self._size + int(self.traits.underflow) + int(self.traits.overflow)

    @property
    def edges(self) -> np.ndarray:
        return self._edges

    @property
    def centers(self) -> np.ndarray:
        if self._edges.size < 2:
            return np.zeros((0,), dtype=np.float64)
        return 0.5 * (self._edges[:-1] + self._edges[1:])

    def bin(self, idx: int) -> Any:
        if self.categories is not None:
            return self.categories[idx]
        return (float(self._edges[idx]), float(self._edges[idx + 1]))

    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        return (
            f"SimpleAxis(name={self.name!r}, size={self.size}, "
            f"underflow={self.traits.underflow}, overflow={self.traits.overflow})"
        )

    @classmethod
    def regular(
        cls,
        bins: int,
        start: float,
        stop: float,
        *,
        name: str = "",
        underflow: bool = False,
        overflow: bool = False,
    ) -> "SimpleAxis":
        edges = np.linspace(float(start), float(stop), int(bins) + 1, dtype=np.float64)
        return cls(
            edges=edges,
            name=name,
            underflow=underflow,
            overflow=overflow,
        )

    @classmethod
    def variable(
        cls,
        edges: Sequence[float],
        *,
        name: str = "",
        underflow: bool = False,
        overflow: bool = False,
    ) -> "SimpleAxis":
        return cls(
            edges=np.asarray(edges, dtype=np.float64),
            name=name,
            underflow=underflow,
            overflow=overflow,
        )

    @classmethod
    def integer(
        cls,
        start: int,
        stop: int,
        *,
        name: str = "",
        underflow: bool = False,
        overflow: bool = False,
    ) -> "SimpleAxis":
        edges = np.arange(int(start), int(stop) + 1, dtype=np.float64)
        return cls(
            edges=edges,
            name=name,
            underflow=underflow,
            overflow=overflow,
        )

    @classmethod
    def str_category(
        cls,
        categories: Sequence[Union[str, bytes]],
        *,
        name: str = "",
        growth: bool = False,
    ) -> "SimpleAxis":
        cats = [
            c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in categories
        ]
        return cls(categories=cats, name=name, underflow=False, overflow=False)


class _StubAxisProxy(SimpleAxis):
    """Unpickling placeholder for ``hist.axis.*`` / ``boost_histogram.axis.*``."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(size=0)
        self._raw_args = args
        self._raw_kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        # Handle boost_histogram / hist pickle state formats:
        # Often tuple (version, dict_or_tuple) or dict with edges/bins/metadata.
        self._parse_bh_state(state)

    def _parse_bh_state(self, state: Any) -> None:
        name = ""
        underflow = False
        overflow = False
        edges: Optional[np.ndarray] = None
        categories: Optional[list[Any]] = None

        def _extract_name(meta: Any) -> str:
            if isinstance(meta, dict):
                return str(meta.get("name", ""))
            if isinstance(meta, str):
                return meta
            return getattr(meta, "name", "")

        def _walk(obj: Any) -> None:
            nonlocal name, underflow, overflow, edges, categories
            if isinstance(obj, dict):
                if "name" in obj and not name:
                    name = str(obj["name"])
                if "metadata" in obj and not name:
                    name = _extract_name(obj["metadata"])
                if "edges" in obj and edges is None:
                    edges = np.asarray(obj["edges"], dtype=np.float64)
                if "categories" in obj and categories is None:
                    categories = list(obj["categories"])
                if "underflow" in obj:
                    underflow = bool(obj["underflow"])
                if "overflow" in obj:
                    overflow = bool(obj["overflow"])
                if "options" in obj and isinstance(obj["options"], int):
                    # boost_histogram option bits: underflow=1, overflow=2
                    underflow = bool(obj["options"] & 1)
                    overflow = bool(obj["options"] & 2)
                if (
                    edges is None
                    and "size" in obj
                    and "start" in obj
                    and "stop" in obj
                ):
                    edges = np.linspace(
                        float(obj["start"]),
                        float(obj["stop"]),
                        int(obj["size"]) + 1,
                        dtype=np.float64,
                    )
            elif isinstance(obj, (tuple, list)):
                # Common boost_histogram Regular state: (n, start, stop, options, metadata, ...)
                if (
                    edges is None
                    and len(obj) >= 3
                    and isinstance(obj[0], (int, np.integer))
                    and isinstance(obj[1], (int, float, np.number))
                    and isinstance(obj[2], (int, float, np.number))
                ):
                    edges = np.linspace(
                        float(obj[1]),
                        float(obj[2]),
                        int(obj[0]) + 1,
                        dtype=np.float64,
                    )
                for item in obj:
                    if isinstance(item, np.ndarray) and item.ndim == 1 and edges is None:
                        if item.dtype.kind in ("i", "u", "f"):
                            edges = item.astype(np.float64)
                    elif isinstance(item, dict):
                        _walk(item)
                    elif isinstance(item, (tuple, list)):
                        _walk(item)

        _walk(state)
        SimpleAxis.__init__(
            self,
            edges=edges,
            name=name,
            underflow=underflow,
            overflow=overflow,
            categories=categories,
        )


def _make_stub_axis(cls_name: str, *args: Any, **kwargs: Any) -> SimpleAxis:
    """Reconstructor helper for pickled ``boost_histogram``/``hist`` axes."""
    name = ""
    if "name" in kwargs:
        name = str(kwargs["name"])
    elif "metadata" in kwargs:
        md = kwargs["metadata"]
        name = str(md.get("name", "")) if isinstance(md, dict) else str(md or "")
    underflow = bool(kwargs.get("underflow", False))
    overflow = bool(kwargs.get("overflow", False))

    lname = cls_name.lower()
    if "regular" in lname and len(args) >= 3:
        return SimpleAxis.regular(
            int(args[0]),
            float(args[1]),
            float(args[2]),
            name=name,
            underflow=underflow,
            overflow=overflow,
        )
    if "integer" in lname and len(args) >= 2:
        return SimpleAxis.integer(
            int(args[0]),
            int(args[1]),
            name=name,
            underflow=underflow,
            overflow=overflow,
        )
    if "variable" in lname and len(args) >= 1:
        return SimpleAxis.variable(
            args[0], name=name, underflow=underflow, overflow=overflow
        )
    if "category" in lname and len(args) >= 1:
        return SimpleAxis.str_category(args[0], name=name)
    return _StubAxisProxy(*args, **kwargs)


class _SafeMetaUnpickler(pickle.Unpickler):
    """Unpickler that degrades missing ``hist``/``boost_histogram``/``wums``
    classes into ``SimpleAxis`` / lightweight objects."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except Exception:
            if any(
                module.startswith(pfx)
                for pfx in ("hist", "boost_histogram", "wums", "narf")
            ):
                if "axis" in module.lower() or "axis" in name.lower() or name in (
                    "Regular",
                    "Variable",
                    "Integer",
                    "IntCategory",
                    "StrCategory",
                    "Boolean",
                ):
                    return _StubAxisProxy

                class _GenericStub:
                    def __init__(self, *a: Any, **kw: Any) -> None:
                        self.args = a
                        self.kwargs = kw

                    def __setstate__(self, st: Any) -> None:
                        self.state = st

                return _GenericStub
            raise


def _load_meta_from_h5(meta_obj: Any) -> dict[str, Any]:
    """Load the ``meta`` HDF5 group/dataset written by ``wums.ioutils`` or this module."""
    # Try wums first if available.
    try:
        from wums.ioutils import pickle_load_h5py  # type: ignore[import-not-found]

        loaded = pickle_load_h5py(meta_obj)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass

    raw_bytes: Optional[bytes] = None
    if isinstance(meta_obj, h5py.Group):
        for key in ("pickle_data", "data", "bytes"):
            if key in meta_obj:
                raw_bytes = bytes(
                    np.asarray(meta_obj[key][()], dtype=np.uint8).tobytes()
                )
                break
    elif isinstance(meta_obj, h5py.Dataset):
        raw_bytes = bytes(np.asarray(meta_obj[()], dtype=np.uint8).tobytes())

    if not raw_bytes:
        return {}

    # Decompress if gzip or zlib wrapped
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    elif raw_bytes[:1] != b"\x80":
        try:
            raw_bytes = zlib.decompress(raw_bytes)
        except Exception:
            pass

    try:
        loaded = pickle.loads(raw_bytes)
    except Exception:
        try:
            loaded = _SafeMetaUnpickler(io.BytesIO(raw_bytes)).load()
        except Exception as exc:
            logger.warning(f"Failed to unpickle HDF5 meta group: {exc}")
            return {}
    return loaded if isinstance(loaded, dict) else {}


def _dump_meta_to_h5(parent: h5py.Group, name: str, meta_dict: dict[str, Any]) -> None:
    """Write ``meta`` group compatible with ``wums.ioutils`` / ``_load_meta_from_h5``."""
    raw = pickle.dumps(meta_dict, protocol=pickle.HIGHEST_PROTOCOL)
    arr = np.frombuffer(raw, dtype=np.uint8)
    grp = parent.create_group(name)
    grp.create_dataset("pickle_data", data=arr, compression="gzip")


# =============================================================================
# HDF5 array & sparse tensor I/O (1:1 with h5pyutils_read / h5pyutils_write)
# =============================================================================


def read_h5_array(h5dset: h5py.Dataset, dtype: Any = None) -> np.ndarray:
    """Read an HDF5 dataset, restoring ``original_shape`` if flattened."""
    if "original_shape" in h5dset.attrs:
        shape = tuple(int(x) for x in h5dset.attrs["original_shape"])
    else:
        shape = tuple(int(x) for x in h5dset.shape)

    out_dtype = h5dset.dtype if dtype is None else np.dtype(dtype)
    if h5dset.size == 0:
        return np.zeros(shape, dtype=out_dtype)

    arr = np.empty(h5dset.shape, dtype=h5dset.dtype)
    h5dset.read_direct(arr)
    arr = arr.reshape(shape)
    if dtype is not None and arr.dtype != out_dtype:
        arr = arr.astype(out_dtype)
    return arr


def write_flat_in_chunks(
    arr: np.ndarray,
    h5group: h5py.Group,
    outname: str,
    maxChunkBytes: int = 1024**2,
    compress: bool = True,
) -> int:
    """Write ``arr`` flattened in chunks, stamping ``original_shape`` attr."""
    arr = np.asarray(arr)
    arrflat = arr.reshape(-1)
    esize = np.dtype(arrflat.dtype).itemsize
    nbytes = int(arrflat.size * esize)

    if arrflat.size == 0:
        chunksize = 1
        extra_kwargs: dict[str, Any] = {"chunks": None}
    else:
        chunksize = int(min(arrflat.size, max(1, math.floor(maxChunkBytes / esize))))
        extra_kwargs = {"chunks": (chunksize,)}
        if compress:
            extra_kwargs.update(_DEFAULT_COMPRESSION_KWARGS)

    h5dset = h5group.create_dataset(
        outname,
        arrflat.shape,
        dtype=arrflat.dtype,
        **extra_kwargs,
    )

    for ielem in range(0, arrflat.size, chunksize):
        aout = arrflat[ielem : ielem + chunksize]
        if np.count_nonzero(aout):
            h5dset[ielem : ielem + chunksize] = aout

    h5dset.attrs["original_shape"] = np.array(arr.shape, dtype=np.int64)
    return nbytes


def write_sparse(
    indices: np.ndarray,
    values: np.ndarray,
    dense_shape: Sequence[int],
    h5group: h5py.Group,
    outname: str,
    maxChunkBytes: int = 1024**2,
) -> int:
    """Write a canonical COO sparse tensor group ``indices``, ``values``, ``dense_shape``."""
    outgroup = h5group.create_group(outname)
    nbytes = 0
    nbytes += write_flat_in_chunks(
        np.asarray(indices), outgroup, "indices", maxChunkBytes, compress=True
    )
    nbytes += write_flat_in_chunks(
        np.asarray(values), outgroup, "values", maxChunkBytes, compress=False
    )
    outgroup.attrs["dense_shape"] = np.array(dense_shape, dtype=np.int64)
    return nbytes


@dataclass
class SparseTensorData:
    """Pure-NumPy/JAX representation of a canonical COO / CSR sparse tensor.

    Supports both COO ``(indices, values, dense_shape)`` and 2-D CSR
    ``(indptr, col_indices, data)`` views without TensorFlow.
    """

    indices: np.ndarray
    values: np.ndarray
    dense_shape: tuple[int, ...]
    _csr_indptr: Optional[np.ndarray] = field(default=None, repr=False)
    _csr_col_indices: Optional[np.ndarray] = field(default=None, repr=False)
    _csr_data: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.dense_shape

    @property
    def ndim(self) -> int:
        return len(self.dense_shape)

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def nnz(self) -> int:
        return int(self.values.size)

    @property
    def jnp_indices(self) -> jax.Array:
        return jnp.asarray(self.indices, dtype=jnp.int64)

    @property
    def jnp_values(self) -> jax.Array:
        return jnp.asarray(self.values)

    def to_scipy_csr(self) -> sp_sparse.csr_matrix:
        if len(self.dense_shape) != 2:
            raise ValueError(
                f"CSR view requires a 2-D sparse tensor, got shape {self.dense_shape}"
            )
        nrows, ncols = self.dense_shape
        if (
            self._csr_indptr is not None
            and self._csr_col_indices is not None
            and self._csr_data is not None
        ):
            return sp_sparse.csr_matrix(
                (self._csr_data, self._csr_col_indices, self._csr_indptr),
                shape=(nrows, ncols),
            )
        if self.nnz == 0:
            return sp_sparse.csr_matrix((nrows, ncols), dtype=self.values.dtype)
        return sp_sparse.coo_matrix(
            (self.values, (self.indices[:, 0], self.indices[:, 1])),
            shape=(nrows, ncols),
        ).tocsr()

    def csr_arrays(self) -> tuple[jax.Array, jax.Array, jax.Array, tuple[int, int]]:
        csr = self.to_scipy_csr()
        return (
            jnp.asarray(csr.indptr, dtype=jnp.int64),
            jnp.asarray(csr.indices, dtype=jnp.int64),
            jnp.asarray(csr.data),
            (int(csr.shape[0]), int(csr.shape[1])),
        )

    def to_dense_numpy(self) -> np.ndarray:
        out = np.zeros(self.dense_shape, dtype=self.values.dtype)
        if self.nnz > 0:
            idx_tuple = tuple(self.indices[:, axis] for axis in range(self.ndim))
            np.add.at(out, idx_tuple, self.values)
        return out

    def to_dense(self) -> jax.Array:
        return jnp.asarray(self.to_dense_numpy())

    def matvec(self, vec: jax.Array) -> jax.Array:
        """Pure-JAX differentiable sparse matrix-vector / matrix-matrix product.

        Computes ``M @ vec`` for 2-D ``M`` of shape ``(nrows, ncols)`` and
        ``vec`` of shape ``(ncols,)`` or ``(ncols, B)``.
        """
        if len(self.dense_shape) != 2:
            raise ValueError(
                f"matvec requires a 2-D sparse tensor, got shape {self.dense_shape}"
            )
        nrows = self.dense_shape[0]
        v = jnp.asarray(vec)
        is_1d = v.ndim == 1
        if is_1d:
            v = v[:, None]
        if self.nnz == 0:
            res = jnp.zeros((nrows, v.shape[1]), dtype=jnp.result_type(self.values, v))
            return res[:, 0] if is_1d else res
        rows = self.jnp_indices[:, 0]
        cols = self.jnp_indices[:, 1]
        vals = self.jnp_values.astype(v.dtype)
        contrib = vals[:, None] * v[cols]
        res = jax.ops.segment_sum(contrib, rows, num_segments=nrows)
        return res[:, 0] if is_1d else res


def read_h5_sparse(h5group: h5py.Group) -> SparseTensorData:
    """Read an HDF5 sparse tensor stored as COO (``indices``, ``values``) or
    CSR (``indptr``, ``indices``, ``values``/``data``)."""
    dense_shape_attr = h5group.attrs.get("dense_shape", h5group.attrs.get("shape"))
    dense_shape = (
        tuple(int(x) for x in dense_shape_attr) if dense_shape_attr is not None else ()
    )

    if "indptr" in h5group:
        indptr = read_h5_array(h5group["indptr"], dtype=np.int64).ravel()
        col_idx = read_h5_array(h5group["indices"], dtype=np.int64).ravel()
        val_key = "values" if "values" in h5group else "data"
        vals = read_h5_array(h5group[val_key]).ravel()
        n_rows = max(0, int(indptr.size) - 1)
        counts = np.diff(indptr) if n_rows > 0 else np.zeros((0,), dtype=np.int64)
        rows = np.repeat(np.arange(n_rows, dtype=np.int64), counts)
        indices = (
            np.stack([rows, col_idx], axis=-1)
            if vals.size > 0
            else np.zeros((0, 2), dtype=np.int64)
        )
        if not dense_shape:
            n_cols = int(np.max(col_idx)) + 1 if col_idx.size > 0 else 0
            dense_shape = (n_rows, n_cols)
        return SparseTensorData(
            indices=indices,
            values=vals,
            dense_shape=dense_shape,
            _csr_indptr=indptr,
            _csr_col_indices=col_idx,
            _csr_data=vals,
        )

    indices = read_h5_array(h5group["indices"], dtype=np.int64)
    val_key = "values" if "values" in h5group else "data"
    vals = read_h5_array(h5group[val_key]).ravel()
    rank = len(dense_shape) if dense_shape else (indices.shape[1] if indices.ndim == 2 else 2)
    if vals.size == 0:
        indices = np.zeros((0, rank), dtype=np.int64)
    elif indices.ndim == 1 and indices.size % vals.size == 0:
        indices = indices.reshape((vals.size, indices.size // vals.size))
    return SparseTensorData(indices=indices, values=vals, dense_shape=dense_shape)


# =============================================================================
# Auxiliary bundles (1:1 with rabbit.auxiliary + duplicate-name ValueError guard)
# =============================================================================


@dataclass
class AuxiliaryBundle:
    """Named bundle of arbitrary numeric ndarrays and/or 1-D string lists."""

    name: str
    datasets: dict[str, Any]


def initial_params_name(model: str, process: str, channel: str) -> str:
    """Canonical auxiliary bundle name for a param model's initial parameters."""
    return f"initial_params_{model}_{process}_{channel}"


def read_initial_params(
    indata: Any, name: str
) -> tuple[Optional[np.ndarray], Optional[int]]:
    """Return ``(params, order)`` from auxiliary bundle ``name``, or ``(None, None)``."""
    bundle = getattr(indata, "auxiliary", {}).get(name)
    if bundle is None:
        return None, None
    if "params" not in bundle:
        raise ValueError(
            f"auxiliary bundle '{name}' has no 'params' dataset, found {sorted(bundle)}"
        )
    params = np.asarray(bundle["params"])
    order = None
    if "order" in bundle:
        order = int(np.asarray(bundle["order"]).reshape(-1)[0])
    return params, order


def _is_string_array(arr: np.ndarray) -> bool:
    return arr.dtype.kind in ("U", "S", "O")


def _normalize_auxiliary_list(
    auxiliary: Union[
        AuxiliaryBundle,
        Sequence[Union[AuxiliaryBundle, dict[str, Any]]],
        dict[str, dict[str, Any]],
    ]
) -> list[AuxiliaryBundle]:
    if not auxiliary:
        return []
    if isinstance(auxiliary, AuxiliaryBundle):
        return [auxiliary]
    if isinstance(auxiliary, dict):
        if "name" in auxiliary and "datasets" in auxiliary and isinstance(
            auxiliary["name"], str
        ):
            return [AuxiliaryBundle(auxiliary["name"], dict(auxiliary["datasets"]))]
        return [
            AuxiliaryBundle(str(k), dict(v)) for k, v in auxiliary.items()
        ]
    out: list[AuxiliaryBundle] = []
    for item in auxiliary:
        if isinstance(item, AuxiliaryBundle):
            out.append(item)
        elif isinstance(item, dict):
            out.append(AuxiliaryBundle(str(item["name"]), dict(item["datasets"])))
        else:
            raise TypeError(
                f"Expected AuxiliaryBundle or dict with 'name'/'datasets', got {type(item).__name__}"
            )
    return out


def write_auxiliary_to_h5(
    parent: h5py.Group,
    auxiliary: Union[
        AuxiliaryBundle,
        Sequence[Union[AuxiliaryBundle, dict[str, Any]]],
        dict[str, dict[str, Any]],
    ],
    maxChunkBytes: int = 1024**2,
) -> int:
    """Serialize auxiliary bundles under ``parent['auxiliary']``.

    Raises ``ValueError`` if two bundles share the same name (or if a bundle
    name already exists in an existing ``parent['auxiliary']`` group).
    """
    bundles = _normalize_auxiliary_list(auxiliary)
    if not bundles:
        return 0

    seen: set[str] = set()
    if "auxiliary" in parent:
        aux_group = parent["auxiliary"]
        seen.update(aux_group.keys())
    else:
        aux_group = None

    for b in bundles:
        if b.name in seen:
            raise ValueError(
                f"Duplicate auxiliary bundle name: '{b.name}' already added"
            )
        seen.add(b.name)

    if aux_group is None:
        aux_group = parent.create_group("auxiliary")

    nbytes = 0
    for b in bundles:
        g = aux_group.create_group(b.name)
        for key, val in b.datasets.items():
            arr = np.asarray(val)
            if _is_string_array(arr):
                flat = arr.reshape(-1)
                ds = g.create_dataset(
                    key,
                    [flat.size],
                    dtype=h5py.special_dtype(vlen=str),
                    compression="gzip",
                )
                ds[...] = [
                    s.decode("utf-8") if isinstance(s, bytes) else str(s)
                    for s in flat
                ]
            else:
                nbytes += write_flat_in_chunks(
                    arr, g, key, maxChunkBytes=maxChunkBytes
                )
    return nbytes


write_auxiliary_group = write_auxiliary_to_h5


def read_auxiliary_from_h5(
    aux_group: Optional[h5py.Group],
) -> dict[str, dict[str, Union[np.ndarray, list[str]]]]:
    """Decode an HDF5 ``auxiliary`` group into ``{name: {key: ndarray | list[str]}}``."""
    if aux_group is None:
        return {}

    out: dict[str, dict[str, Union[np.ndarray, list[str]]]] = {}
    for name, g in aux_group.items():
        bundle: dict[str, Union[np.ndarray, list[str]]] = {}
        for key, ds in g.items():
            if h5py.check_string_dtype(ds.dtype):
                bundle[key] = [
                    s.decode("utf-8") if isinstance(s, bytes) else str(s)
                    for s in ds[...]
                ]
            else:
                bundle[key] = read_h5_array(ds)
        out[str(name)] = bundle
    return out


# =============================================================================
# External likelihood terms (1:1 with rabbit.external_likelihood)
# =============================================================================


def gaussian_scalars(
    grad: Optional[np.ndarray],
    hess: Optional[np.ndarray],
    name: str = "<unnamed>",
) -> tuple[float, float]:
    """Derive ``(const, lognorm)`` for a dense Gaussian external term.

    ``const = 0.5 g^T H^-1 g`` and ``lognorm = 0.5 (k log(2 pi) - log det H)``.
    Exact 1:1 with ``rabbit.external_likelihood.gaussian_scalars``.
    """
    if hess is None:
        return 0.0, 0.0

    H = np.asarray(hess, dtype=np.float64)
    k = H.shape[0]
    g = None if grad is None else np.asarray(grad, dtype=np.float64).ravel()

    const = 0.0
    Hs = 0.5 * (H + H.T)
    if g is not None and np.any(g != 0.0):
        eigvals = np.linalg.eigvalsh(Hs)
        tol = max(k, 1) * np.finfo(np.float64).eps * max(float(np.abs(eigvals).max()), 1.0)
        if float(np.abs(eigvals).min()) > tol:
            y = np.linalg.solve(Hs, g)
        else:
            y = np.linalg.pinv(Hs, rcond=tol) @ g
            residual = Hs @ y - g
            if np.linalg.norm(residual) > 1e-8 * max(float(np.linalg.norm(g)), 1.0):
                logger.warning(
                    f"External likelihood term '{name}': the Hessian is singular and "
                    "the gradient has a component outside its range, so the term is "
                    "unbounded below and cannot be centered. Using the pseudo-inverse "
                    "for the in-range part; absolute NLL values remain offset."
                )
        const = float(
            _vk.edm_dot_half(
                jnp.asarray(g, dtype=jnp.float64), jnp.asarray(y, dtype=jnp.float64)
            )
        )

    sign, logdet = np.linalg.slogdet(Hs)
    if sign <= 0:
        logger.warning(
            f"External likelihood term '{name}': the Hessian is not positive "
            "definite, so the term is not a normalizable Gaussian. Skipping its "
            "log-normalization; the full NLL remains offset for this term."
        )
        lognorm = 0.0
    else:
        lognorm = float(
            _vk.gaussian_lognorm_from_logdet(
                jnp.asarray(float(k), dtype=jnp.float64),
                jnp.asarray(float(logdet), dtype=jnp.float64),
            )
        )

    return const, lognorm


def read_external_terms_from_h5(ext_group: Optional[h5py.Group]) -> list[dict[str, Any]]:
    """Decode an HDF5 ``external_terms`` group into a list of raw dicts."""
    if ext_group is None:
        return []

    terms: list[dict[str, Any]] = []
    for tname, tg in ext_group.items():
        raw_params = tg["params"][...]
        params = np.array(
            [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in raw_params]
        )
        grad_values = (
            read_h5_array(tg["grad_values"]) if "grad_values" in tg.keys() else None
        )
        hess_dense = (
            read_h5_array(tg["hess_dense"]) if "hess_dense" in tg.keys() else None
        )
        hess_sparse = (
            read_h5_sparse(tg["hess_sparse"]) if "hess_sparse" in tg.keys() else None
        )
        mcstat_var = None
        if "mcstat_variance" in tg.attrs:
            v = tg.attrs["mcstat_variance"]
            mcstat_var = v.decode("utf-8") if isinstance(v, bytes) else str(v)

        terms.append(
            {
                "name": str(tname),
                "params": params,
                "grad_values": grad_values,
                "hess_dense": hess_dense,
                "hess_sparse": hess_sparse,
                "const": float(tg["const"][()]) if "const" in tg.keys() else None,
                "lognorm": (
                    float(tg["lognorm"][()]) if "lognorm" in tg.keys() else None
                ),
                "mcstat_variance": mcstat_var,
            }
        )
    return terms


def sparse_hessian_terms(terms: Iterable[dict[str, Any]]) -> list[str]:
    """Names of raw external terms whose Hessian is stored sparse."""
    return [
        str(t["name"])
        for t in terms
        if t.get("hess_dense") is None and t.get("hess_sparse") is not None
    ]


def build_jax_external_terms(
    terms: Sequence[dict[str, Any]],
    parms: Sequence[Union[str, bytes]],
    dtype: Any = jnp.float64,
) -> list[dict[str, Any]]:
    """Turn raw external-term dicts into JAX-side per-term dicts ready for the fitter."""
    parms_str = [
        p.decode("utf-8") if isinstance(p, bytes) else str(p) for p in parms
    ]
    parms_idx = {name: i for i, name in enumerate(parms_str)}
    if len(parms_idx) != len(parms_str):
        raise RuntimeError(
            "Duplicate parameter names in fitter parameter list; "
            "external term resolution requires unique names."
        )

    out: list[dict[str, Any]] = []
    for term in terms:
        params = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in term["params"]
        ]
        indices = np.empty(len(params), dtype=np.int64)
        for i, p in enumerate(params):
            j = parms_idx.get(p, -1)
            if j < 0:
                raise RuntimeError(
                    f"External likelihood term '{term['name']}' parameter "
                    f"'{p}' not found in fit parameters"
                )
            indices[i] = j
        jax_indices = jnp.asarray(indices, dtype=jnp.int64)

        jax_grad = (
            jnp.asarray(term["grad_values"], dtype=dtype)
            if term["grad_values"] is not None
            else None
        )

        jax_hess_dense = None
        hess_sparse_obj: Optional[SparseTensorData] = None
        if term["hess_dense"] is not None:
            jax_hess_dense = jnp.asarray(term["hess_dense"], dtype=dtype)
        elif term["hess_sparse"] is not None:
            hess_sparse_obj = term["hess_sparse"]

        const = term.get("const")
        lognorm = term.get("lognorm")
        if const is None or lognorm is None:
            if term["hess_dense"] is not None:
                d_const, d_lognorm = gaussian_scalars(
                    term["grad_values"], term["hess_dense"], term["name"]
                )
                const = d_const if const is None else const
                lognorm = d_lognorm if lognorm is None else lognorm
            elif term["hess_sparse"] is not None:
                grad = term["grad_values"]
                if const is None and (grad is None or not np.any(grad)):
                    const = 0.0
                if const is None:
                    logger.warning(
                        f"External likelihood term '{term['name']}' has a sparse "
                        "Hessian, a nonzero gradient and no stored centering "
                        "constant, which here would need a sparse solve. The term "
                        "is not centered, so absolute NLL values (reduced and "
                        "full) are offset by a constant for it; fits and NLL "
                        "differences are unaffected."
                    )
                    const = 0.0
                if lognorm is None:
                    logger.warning(
                        f"External likelihood term '{term['name']}' has a sparse "
                        "Hessian and no stored log-normalization, which here would "
                        "need a sparse log-determinant. The full NLL lacks this "
                        "term's Gaussian normalization; the reduced NLL and the fit "
                        "are unaffected."
                    )
                    lognorm = 0.0
            else:
                const = 0.0 if const is None else const
                lognorm = 0.0 if lognorm is None else lognorm

        out.append(
            {
                "name": term["name"],
                "indices": jax_indices,
                "grad": jax_grad,
                "hess_dense": jax_hess_dense,
                "hess_sparse": hess_sparse_obj,
                "const": float(const),
                "lognorm": float(lognorm),
            }
        )
    return out


def compute_external_nll(
    terms: Sequence[dict[str, Any]],
    x: jax.Array,
    dtype: Any = jnp.float64,
    full_nll: bool = False,
) -> Optional[jax.Array]:
    """Evaluate scalar (or batched ``[B]``) NLL contribution of external terms."""
    if not terms:
        return None
    offset = sum(
        t.get("const", 0.0) + (t.get("lognorm", 0.0) if full_nll else 0.0)
        for t in terms
    )
    x = jnp.asarray(x, dtype=dtype)
    batched = x.ndim == 2
    if not batched:
        total0 = jnp.asarray(offset, dtype=dtype)
        for term in terms:
            x_sub = x[term["indices"]]
            if "center" in term and term["center"] is not None:
                x_sub = x_sub - jnp.asarray(term["center"], dtype=dtype)
            if term["hess_dense"] is not None:
                g_vec = term["grad"] if term["grad"] is not None else jnp.zeros_like(x_sub)
                total0 = total0 + _vk.external_quad_nll(x_sub, term["hess_dense"], g_vec)
            else:
                if term["grad"] is not None:
                    total0 = total0 + jnp.sum(term["grad"] * x_sub)
                if term.get("hess_sparse") is not None:
                    Hx = term["hess_sparse"].matvec(x_sub[:, None])[:, 0]
                    total0 = total0 + 0.5 * jnp.sum(x_sub * Hx)
        return total0
    total = jnp.full((x.shape[1],), offset, dtype=dtype)
    for term in terms:
        x_sub = x[term["indices"]]  # [k, B]
        if "center" in term and term["center"] is not None:
            x_sub = x_sub - jnp.asarray(term["center"], dtype=dtype)[:, None]
        if term["grad"] is not None:
            total = total + jnp.sum(term["grad"][:, None] * x_sub, axis=0)
        if term["hess_dense"] is not None:
            total = total + 0.5 * jnp.sum(
                x_sub * (term["hess_dense"] @ x_sub), axis=0
            )
        elif term.get("hess_sparse") is not None:
            Hx = term["hess_sparse"].matvec(x_sub)
            total = total + 0.5 * jnp.sum(x_sub * Hx, axis=0)
    return total


# =============================================================================
# JaxFitInputData (1:1 with rabbit.inputdata.FitInputData)
# =============================================================================


def _to_bytes_array(raw: Any) -> np.ndarray:
    items = [
        x.encode("utf-8") if isinstance(x, str) else bytes(x) for x in raw
    ]
    if not items:
        return np.array([], dtype="S1")
    return np.array(items)


class JaxFitInputData:
    """Pure-JAX loader and container for ``WMass/rabbit`` HDF5 fit tensors.

    Supports both dense (``hnorm`` / ``hlogk``) and sparse COO/CSR
    (``hnorm_sparse`` / ``hlogk_sparse``) tensors, masked channels,
    ``hdata_var``, ``hdata_cov_inv``, ``hsumw`` / ``hsumw2`` / ``hkstat``,
    ``hconstraintweights``, ``hnoiidxs``, ``external_terms`` (dense & sparse,
    with ``mcstat_variance`` moment detection), ``auxiliary`` bundles,
    ``hbetavariations``, and k-fold debiasing tensors (``hnorm_folds``,
    ``hsumw2_folds``, ``hlogk_folds``, ``hlogk_folds_delta``,
    ``hmcstat_folded_syst_idx``).
    """

    def __init__(
        self,
        filename: Optional[Union[str, Path]] = None,
        pseudodata: Optional[Sequence[str]] = None,
        host_memory: bool = False,
    ):
        del host_memory  # JAX handles device placement transparently
        self.filename = str(filename) if filename is not None else None
        if filename is not None:
            self._load_h5(filename, pseudodata=pseudodata)

    @classmethod
    def from_hdf5(
        cls,
        filename: Union[str, Path],
        pseudodata: Optional[Sequence[str]] = None,
    ) -> "JaxFitInputData":
        return cls(filename, pseudodata=pseudodata)

    @classmethod
    def from_arrays(
        cls,
        *,
        procs: Sequence[Union[str, bytes]],
        signals: Sequence[Union[str, bytes]],
        data_obs: np.ndarray,
        norm: Union[np.ndarray, SparseTensorData],
        systs: Sequence[Union[str, bytes]] = (),
        systsnoconstraint: Sequence[Union[str, bytes]] = (),
        systgroups: Sequence[Union[str, bytes]] = (),
        systgroupidxs: Sequence[Sequence[int]] = (),
        noiidxs: Sequence[int] = (),
        logk: Optional[Union[np.ndarray, SparseTensorData]] = None,
        constraintweights: Optional[np.ndarray] = None,
        sumw: Optional[np.ndarray] = None,
        sumw2: Optional[np.ndarray] = None,
        data_var: Optional[np.ndarray] = None,
        data_cov_inv: Optional[np.ndarray] = None,
        betavar: Optional[np.ndarray] = None,
        channel_info: Optional[dict[str, dict[str, Any]]] = None,
        symmetric_tensor: bool = True,
        systematic_type: str = "log_normal",
        external_terms: Optional[list[dict[str, Any]]] = None,
        auxiliary: Optional[dict[str, dict[str, Any]]] = None,
        dtype: Any = jnp.float64,
    ) -> "JaxFitInputData":
        """Construct an in-memory ``JaxFitInputData`` directly from arrays."""
        obj = cls(filename=None)
        obj.procs = _to_bytes_array(procs)
        obj.signals = _to_bytes_array(signals)
        obj.systs = _to_bytes_array(systs)
        obj.systsnoconstraint = _to_bytes_array(systsnoconstraint)
        obj.systgroups = _to_bytes_array(systgroups)
        obj.systgroupidxs = np.array(
            [np.asarray(g, dtype=np.int32) for g in systgroupidxs], dtype=object
        )
        obj.noiidxs = np.asarray(noiidxs, dtype=np.int32)
        obj.pseudodatanames = np.array([], dtype=str)

        obj.data_obs = jnp.asarray(data_obs, dtype=dtype)
        obj.data_var = (
            jnp.asarray(data_var, dtype=dtype) if data_var is not None else None
        )
        obj.data_cov_inv = (
            jnp.asarray(data_cov_inv, dtype=dtype)
            if data_cov_inv is not None
            else None
        )
        obj.dtype = obj.data_obs.dtype

        obj.sparse = isinstance(norm, SparseTensorData)
        if obj.sparse:
            obj.norm = norm
            obj.logk = (
                logk
                if logk is not None
                else SparseTensorData(
                    indices=np.zeros((0, 2), dtype=np.int64),
                    values=np.zeros((0,), dtype=np.float64),
                    dense_shape=(norm.nnz, len(obj.systs)),
                )
            )
            obj.logk_csr = obj.logk.to_scipy_csr()
        else:
            obj.norm = jnp.asarray(norm, dtype=obj.dtype)
            if logk is None:
                lk_shape = (
                    (obj.norm.shape[0], obj.norm.shape[1], len(obj.systs))
                    if symmetric_tensor
                    else (obj.norm.shape[0], obj.norm.shape[1], 2, len(obj.systs))
                )
                obj.logk = jnp.zeros(lk_shape, dtype=obj.dtype)
            else:
                obj.logk = jnp.asarray(logk, dtype=obj.dtype)
            obj.logk_csr = None

        obj.constraintweights = (
            jnp.asarray(constraintweights, dtype=obj.dtype)
            if constraintweights is not None
            else jnp.ones((len(obj.systs),), dtype=obj.dtype)
        )
        obj.betavar = (
            jnp.asarray(betavar, dtype=obj.dtype) if betavar is not None else None
        )

        obj.nbins = int(obj.data_obs.shape[-1])
        obj.nbinsfull = int(obj.norm.shape[0])
        obj.nbinsmasked = obj.nbinsfull - obj.nbins
        obj.nproc = int(len(obj.procs))
        obj.nsyst = int(len(obj.systs))
        obj.nsystnoconstraint = int(len(obj.systsnoconstraint))
        obj.nsignals = int(len(obj.signals))
        obj.nsystgroups = int(len(obj.systgroups))

        obj.symmetric_tensor = bool(symmetric_tensor)
        obj.systematic_type = str(systematic_type)
        obj.metadata = {
            "symmetric_tensor": obj.symmetric_tensor,
            "systematic_type": obj.systematic_type,
        }

        if channel_info is not None:
            obj.channel_info = channel_info
        else:
            obj.channel_info = {
                "ch0": {
                    "axes": [SimpleAxis.integer(0, obj.nbins, name="obs")],
                    "masked": False,
                    "flow": False,
                }
            }
            if obj.nbinsmasked:
                obj.channel_info["ch1_masked"] = {
                    "axes": [SimpleAxis.integer(0, obj.nbinsmasked, name="masked")],
                    "masked": True,
                    "flow": False,
                }
        obj._finalize_channel_offsets()

        obj.sumw = (
            jnp.asarray(sumw, dtype=obj.dtype)
            if sumw is not None
            else (obj.norm.to_dense() if obj.sparse else obj.norm)
        )
        obj.sumw2 = (
            jnp.asarray(sumw2, dtype=obj.dtype)
            if sumw2 is not None
            else jnp.zeros_like(obj.sumw)
        )

        obj.norm_folds = None
        obj.sumw2_folds = None
        obj.mcstat_fold_k = None
        obj.logk_folds = None
        obj.logk_folds_delta = None
        obj.mcstat_folded_syst_idx = None

        obj.axis_procs = SimpleAxis.str_category(obj.procs, name="processes")
        obj.external_terms = list(external_terms) if external_terms is not None else []
        obj.mcstat_moment_variance = {
            t["name"]: t["mcstat_variance"]
            for t in obj.external_terms
            if t.get("mcstat_variance") is not None
        }
        obj.auxiliary = dict(auxiliary) if auxiliary is not None else {}
        return obj

    def _finalize_channel_offsets(self) -> None:
        ibin = 0
        for channel, info in self.channel_info.items():
            info.setdefault("masked", False)
            info.setdefault("flow", False)
            axes = info["axes"]
            flow = bool(info["flow"])
            shape = tuple(a.extent if flow else a.size for a in axes)
            size = int(np.prod(shape)) if shape else 0
            info["start"] = ibin
            info["stop"] = ibin + size
            ibin += size

    def _load_h5(
        self,
        filename: Union[str, Path],
        pseudodata: Optional[Sequence[str]] = None,
    ) -> None:
        with h5py.File(str(filename), mode="r") as f:
            self.procs = _to_bytes_array(f["hprocs"][...])
            self.signals = _to_bytes_array(f["hsignals"][...])
            self.systs = _to_bytes_array(f["hsysts"][...])
            self.systsnoconstraint = _to_bytes_array(f["hsystsnoconstraint"][...])
            self.systgroups = _to_bytes_array(f["hsystgroups"][...])
            self.systgroupidxs = f["hsystgroupidxs"][...]

            self.noiidxs = (
                f["hnoiidxs"][...]
                if "hnoiidxs" in f.keys()
                else f["hnoigroupidxs"][...]
            )

            if "hpseudodatanames" in f.keys():
                self.pseudodatanames = np.array(
                    [
                        s.decode("utf-8") if isinstance(s, bytes) else str(s)
                        for s in f["hpseudodatanames"][...]
                    ],
                    dtype=str,
                )
            else:
                self.pseudodatanames = np.array([], dtype=str)

            if "hdata_cov_inv" in f.keys():
                self.data_cov_inv = jnp.asarray(read_h5_array(f["hdata_cov_inv"]))
            else:
                self.data_cov_inv = None

            if pseudodata is not None:
                self.pseudodata_obs = jnp.asarray(read_h5_array(f["hpseudodata"]))
                if "hpseudodatavar" in f.keys():
                    self.pseudodata_var = jnp.asarray(
                        read_h5_array(f["hpseudodatavar"])
                    )
                else:
                    self.pseudodata_var = None

                if len(pseudodata) > 0:
                    if not np.all(np.isin(pseudodata, self.pseudodatanames)):
                        missing = [
                            pd for pd in pseudodata if pd not in self.pseudodatanames
                        ]
                        raise ValueError(f"Missing pseudodata: {missing}")

                    mask = np.isin(self.pseudodatanames, pseudodata)
                    indices = np.where(mask)[0]
                    if not indices.size:
                        raise ValueError(
                            f"Invalid pseudodata choice {pseudodata}. "
                            f"Valid choices are {self.pseudodatanames}"
                        )
                    self.pseudodata_obs = self.pseudodata_obs[:, indices]
                    if self.pseudodata_var is not None and self.pseudodata_var.ndim >= 2:
                        self.pseudodata_var = self.pseudodata_var[:, indices]
                    self.pseudodatanames = self.pseudodatanames[indices]

            self.data_obs = jnp.asarray(read_h5_array(f["hdata_obs"]))
            if "hdata_var" in f.keys():
                self.data_var = jnp.asarray(read_h5_array(f["hdata_var"]))
            else:
                self.data_var = None

            self.constraintweights = jnp.asarray(read_h5_array(f["hconstraintweights"]))

            self.sparse = "hnorm" not in f
            if self.sparse:
                self.norm = read_h5_sparse(f["hnorm_sparse"])
                self.logk = read_h5_sparse(f["hlogk_sparse"])
                self.logk_csr = (
                    self.logk.to_scipy_csr() if self.logk.ndim == 2 else None
                )
            else:
                self.norm = jnp.asarray(read_h5_array(f["hnorm"]))
                # Keep dense logk on host CPU memory until JaxFitter performs
                # any fold preprocessing / reshaping and uploads a single copy
                # to GPU (prevents 2x-3x multi-GB GPU OOM on 18k-bin fits).
                self.logk = read_h5_array(f["hlogk"])
                self.logk_csr = None

            if "hbetavariations" in f.keys():
                self.betavar = jnp.asarray(read_h5_array(f["hbetavariations"]))
            else:
                self.betavar = None

            self.dtype = self.data_obs.dtype
            self.nbins = int(self.data_obs.shape[-1])
            self.nbinsfull = int(self.norm.shape[0])
            self.nbinsmasked = self.nbinsfull - self.nbins
            self.nproc = int(len(self.procs))
            self.nsyst = int(len(self.systs))
            self.nsystnoconstraint = int(len(self.systsnoconstraint))
            self.nsignals = int(len(self.signals))
            self.nsystgroups = int(len(self.systgroups))

            self.metadata: dict[str, Any] = {}
            if "meta" in f.keys():
                self.metadata = _load_meta_from_h5(f["meta"])

            if "channel_info" in self.metadata:
                self.channel_info = self.metadata["channel_info"]
            else:
                self.channel_info = {
                    "ch0": {
                        "axes": [SimpleAxis.integer(0, self.nbins, name="obs")],
                        "masked": False,
                        "flow": False,
                    }
                }
                if self.nbinsmasked:
                    self.channel_info["ch1_masked"] = {
                        "axes": [
                            SimpleAxis.integer(0, self.nbinsmasked, name="masked")
                        ],
                        "masked": True,
                        "flow": False,
                    }

            self.symmetric_tensor = bool(self.metadata.get("symmetric_tensor", False))
            if self.metadata.get("exponential_transform", False):
                raise NotImplementedError(
                    "exponential_transform functionality has been removed.   "
                    "Please use systematic_type normal instead"
                )
            self.systematic_type = str(
                self.metadata.get("systematic_type", "log_normal")
            )

            if "hsumw2" in f.keys():
                self.sumw = jnp.asarray(read_h5_array(f["hsumw"]))
                self.sumw2 = jnp.asarray(read_h5_array(f["hsumw2"]))
            else:
                kstat = jnp.asarray(read_h5_array(f["hkstat"]))
                self.sumw = self.expected_events_nominal()
                self.sumw2 = _vk.bb_sumw2_from_kstat(self.sumw, kstat)

            if "hnorm_folds" in f.keys():
                # Keep fold tensors in host NumPy memory so opt-out and noisy-template
                # sharing run in-place on CPU with zero GPU spike before a single upload.
                self.norm_folds = read_h5_array(f["hnorm_folds"])
                self.mcstat_fold_k = int(
                    f.attrs.get("mcstat_fold_k", self.norm_folds.shape[0])
                )
                if "hsumw2_folds" not in f.keys():
                    raise RuntimeError(
                        "The input has MC-stat fold templates but no per-fold "
                        "variances (hsumw2_folds); rewrite it with the current "
                        "TensorWriter."
                    )
                self.sumw2_folds = read_h5_array(f["hsumw2_folds"])
            else:
                self.norm_folds = None
                self.sumw2_folds = None
                self.mcstat_fold_k = None

            if "hlogk_folds" in f.keys():
                self.logk_folds = read_h5_array(f["hlogk_folds"])
            else:
                self.logk_folds = None

            if "hlogk_folds_delta" in f.keys():
                self.logk_folds_delta = read_h5_array(f["hlogk_folds_delta"])
                self.mcstat_folded_syst_idx = read_h5_array(
                    f["hmcstat_folded_syst_idx"]
                )
            else:
                self.logk_folds_delta = None
                self.mcstat_folded_syst_idx = None

            self._finalize_channel_offsets()
            has_dense_lk = (not self.sparse) and (self.nsyst > 0) and (self.logk is not None)
            layout_err = _vn.validate_hdf5_layout(
                nbins=self.nbins,
                nbinsfull=self.nbinsfull,
                nproc=self.nproc,
                nsyst=self.nsyst,
                nsystnoconstraint=self.nsystnoconstraint,
                nsignals=self.nsignals,
                logk_dim0=int(self.logk.shape[0]) if has_dense_lk else 0,
                logk_dim1=int(self.logk.shape[1]) if has_dense_lk else 0,
                has_logk=has_dense_lk,
                has_folds=self.norm_folds is not None,
                k_folds=int(self.mcstat_fold_k or 0),
                fold_nbins=int(self.norm_folds.shape[1]) if self.norm_folds is not None else 0,
            )
            if layout_err != 0:
                raise ValueError(f"Invalid Rabbit HDF5 layout (Verus layout code {layout_err})")
            if self.nsyst > 0 and self.systgroupidxs is not None and len(self.systgroupidxs):
                flat_g = np.concatenate([np.asarray(g, dtype=np.int64).ravel() for g in self.systgroupidxs if len(g)]) if any(len(g) for g in self.systgroupidxs) else np.zeros((0,), dtype=np.int64)
                if flat_g.size and not _vn.validate_index_bounds(flat_g, self.nsyst):
                    raise ValueError("Invalid systgroupidxs: systematic index out of bounds")
            self.axis_procs = SimpleAxis.str_category(self.procs, name="processes")

            self.external_terms = read_external_terms_from_h5(f.get("external_terms"))
            self.mcstat_moment_variance: dict[str, str] = {}
            if "external_terms" in f:
                for tname, tg in f["external_terms"].items():
                    if "mcstat_variance" in tg.attrs:
                        v = tg.attrs["mcstat_variance"]
                        self.mcstat_moment_variance[str(tname)] = (
                            v.decode("utf-8") if isinstance(v, bytes) else str(v)
                        )

            self.auxiliary = read_auxiliary_from_h5(f.get("auxiliary"))

    @property
    def norm_dense(self) -> jax.Array:
        if self.sparse:
            return self.norm.to_dense().astype(self.dtype)
        return jnp.asarray(self.norm, dtype=self.dtype)

    def expected_events_nominal(self) -> jax.Array:
        rnorm = jnp.ones((self.nproc,), dtype=self.dtype)
        if self.sparse:
            return self.norm.matvec(rnorm).astype(self.dtype)
        return jnp.matmul(self.norm, rnorm)


# =============================================================================
# Combine Datacard Parser & Converter (1:1 with datacard_parser/converter.py)
# =============================================================================


class DatacardParser:
    """Parser for Combine datacard text / files (1:1 with ``rabbit.datacard_parser``)."""

    def __init__(self) -> None:
        self.imax: Optional[str] = None
        self.jmax: Optional[str] = None
        self.kmax: Optional[str] = None
        self.bins: list[str] = []
        self.observations: dict[str, float] = {}
        self.processes: list[str] = []
        self.process_indices: dict[str, int] = {}
        self.rates: dict[tuple[str, str], float] = {}
        self.systematics: list[dict[str, Any]] = []
        self.shapes: list[dict[str, Any]] = []
        self.bin_process_map: dict[str, dict[str, float]] = {}
        self.param_lines: list[list[str]] = []
        self.rate_params: list[list[str]] = []
        self.group_lines: list[list[str]] = []
        self.nuisance_edits: list[list[str]] = []
        self.max_depth: int = 0

    def parse_text(
        self, content: str, base_dir: Optional[Union[str, Path]] = None
    ) -> "DatacardParser":
        lines = [line.strip() for line in content.split("\n")]
        lines = [line for line in lines if line and not line.startswith("#")]

        self._parse_header(lines)
        self._parse_observations(lines)
        self._parse_processes_and_rates(lines)
        self._parse_shapes(lines, base_dir=base_dir)
        self._parse_systematics(lines)
        self._parse_additional_directives(lines)
        return self

    def parse_file(self, filename: Union[str, Path]) -> "DatacardParser":
        path_str = str(filename)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Datacard file not found: {path_str}")
        with open(path_str, "r", encoding="utf-8") as fh:
            content = fh.read()
        return self.parse_text(content, base_dir=os.path.dirname(os.path.abspath(path_str)))

    def _parse_header(self, lines: list[str]) -> None:
        for line in lines:
            if line.startswith("imax"):
                parts = line.split()
                self.imax = parts[1] if parts[1] != "*" else None
            elif line.startswith("jmax"):
                parts = line.split()
                self.jmax = parts[1] if parts[1] != "*" else None
            elif line.startswith("kmax"):
                parts = line.split()
                self.kmax = parts[1] if parts[1] != "*" else None

    def _is_process_bin_line(self, lines: list[str], index: int) -> bool:
        if 0 < index < len(lines) - 2:
            if lines[index + 1].startswith("process"):
                return True
        return False

    def _parse_observations(self, lines: list[str]) -> None:
        bin_line = None
        obs_line = None
        for i, line in enumerate(lines):
            if (
                line.startswith("bin")
                and not bin_line
                and not self._is_process_bin_line(lines, i)
            ):
                bin_line = line
            elif line.startswith("observation") and not obs_line:
                obs_line = line

        if bin_line and obs_line:
            bin_parts = bin_line.split()[1:]
            obs_parts = obs_line.split()[1:]
            self.bins = bin_parts
            if len(bin_parts) == len(obs_parts):
                for b, o in zip(bin_parts, obs_parts):
                    self.observations[b] = float(o)

    def _parse_processes_and_rates(self, lines: list[str]) -> None:
        bin_line = process_name_line = process_index_line = rate_line = None
        for i in range(len(lines) - 3):
            if (
                lines[i].startswith("bin")
                and lines[i + 1].startswith("process")
                and lines[i + 2].startswith("process")
                and lines[i + 3].startswith("rate")
            ):
                bin_line = lines[i]
                process_name_line = lines[i + 1]
                process_index_line = lines[i + 2]
                rate_line = lines[i + 3]
                break

        if bin_line and process_name_line and process_index_line and rate_line:
            bins = bin_line.split()[1:]
            process_names = process_name_line.split()[1:]
            process_indices = process_index_line.split()[1:]
            rates = rate_line.split()[1:]

            self.processes = list(dict.fromkeys(process_names))
            for name, idx in zip(process_names, process_indices):
                self.process_indices[name] = int(idx)

            for b, p, r in zip(bins, process_names, rates):
                rate = float(r)
                self.bin_process_map.setdefault(b, {})[p] = rate
                self.rates[(b, p)] = rate

    def _parse_shapes(
        self, lines: list[str], base_dir: Optional[Union[str, Path]] = None
    ) -> None:
        for line in lines:
            if line.startswith("shapes"):
                parts = line.split()
                if len(parts) >= 5:
                    file_path = parts[3]
                    if file_path != "FAKE":
                        if not os.path.isabs(file_path) and base_dir is not None:
                            file_path = os.path.join(str(base_dir), file_path)
                        if not os.path.exists(file_path):
                            raise FileNotFoundError(
                                f"ROOT file with shapes not found: {file_path}"
                            )
                    shape_info: dict[str, Any] = {
                        "process": parts[1],
                        "channel": parts[2],
                        "file": file_path,
                        "histogram_pattern": parts[4],
                    }
                    self.max_depth = max(self.max_depth, parts[4].count("/"))
                    if len(parts) >= 6:
                        shape_info["histogram_syst_pattern"] = parts[5]
                    self.shapes.append(shape_info)

    def _parse_systematics(self, lines: list[str]) -> None:
        rate_index = None
        for i, line in enumerate(lines):
            if line.startswith("rate"):
                rate_index = i
                break
        if rate_index is None:
            return

        for i in range(rate_index + 1, len(lines)):
            parts = lines[i].split()
            if len(parts) < 2:
                continue
            if parts[1] in (
                "shapes",
                "nuisance",
                "param",
                "rateParam",
                "group",
                "extArg",
            ):
                break
            if parts[1] in ("lnN", "shape", "gmN", "lnU", "shapeN", "shape?", "shapeU"):
                syst_name = parts[0]
                syst_type = parts[1]
                syst_info: dict[str, Any] = {
                    "name": syst_name,
                    "type": syst_type,
                    "effects": {},
                }
                if syst_type == "gmN" and len(parts) > 2:
                    syst_info["n_events"] = int(parts[2])
                    effects_start = 3
                else:
                    effects_start = 2

                if len(parts) > effects_start:
                    effects = parts[effects_start:]
                    bin_process_pairs = list(self.rates.keys())
                    if len(effects) == len(bin_process_pairs):
                        for (b, p), eff in zip(bin_process_pairs, effects):
                            if eff != "-":
                                syst_info["effects"][(b, p)] = eff
                self.systematics.append(syst_info)

    def _parse_additional_directives(self, lines: list[str]) -> None:
        for line in lines:
            parts = line.split()
            if len(parts) < 2:
                continue
            reduced_parts = [parts[0], *parts[2:]]
            if parts[1] == "param":
                self.param_lines.append(reduced_parts)
            elif parts[1] == "rateParam":
                self.rate_params.append(reduced_parts)
            elif parts[1] == "group":
                self.group_lines.append(reduced_parts)
            elif parts[1] == "nuisance" and len(parts) >= 3 and parts[2] == "edit":
                self.nuisance_edits.append([parts[0], *parts[3:]])

    def get_summary(self) -> dict[str, Any]:
        return {
            "channels": self.imax if self.imax else len(self.bins),
            "backgrounds": (
                self.jmax
                if self.jmax
                else len(
                    [p for p in self.processes if self.process_indices.get(p, 0) > 0]
                )
            ),
            "systematics": self.kmax if self.kmax else len(self.systematics),
            "bins": self.bins,
            "observations": self.observations,
            "processes": self.processes,
            "signal_processes": [
                p for p in self.processes if self.process_indices.get(p, 0) <= 0
            ],
            "background_processes": [
                p for p in self.processes if self.process_indices.get(p, 0) > 0
            ],
            "systematics_count": len(self.systematics),
            "has_shapes": len(self.shapes) > 0,
            "rate_params": self.rate_params,
            "param_lines": self.param_lines,
            "group_lines": self.group_lines,
            "nuisance_edits": self.nuisance_edits,
        }


def parse_datacard(
    path_or_text: Union[str, Path],
    *,
    base_dir: Optional[Union[str, Path]] = None,
) -> DatacardParser:
    """Parse a Combine datacard from either a file path or raw text string."""
    parser = DatacardParser()
    if isinstance(path_or_text, Path):
        return parser.parse_file(path_or_text)
    if "\n" not in path_or_text and os.path.exists(path_or_text):
        return parser.parse_file(path_or_text)
    if "\n" not in path_or_text and not any(ch.isspace() for ch in path_or_text):
        raise FileNotFoundError(f"Datacard file not found: {path_or_text}")
    return parser.parse_text(path_or_text, base_dir=base_dir)


# =============================================================================
# Lightweight NumPy/HDF5 TensorWriter (for datacard conversion & tests)
# =============================================================================


@dataclass
class _SimpleHist:
    axes: list[SimpleAxis]
    _values: np.ndarray
    _variances: Optional[np.ndarray] = None

    def values(self, flow: bool = False) -> np.ndarray:
        del flow
        return self._values

    def variances(self, flow: bool = False) -> Optional[np.ndarray]:
        del flow
        return self._variances


class SimpleTensorWriter:
    """Pure-NumPy HDF5 writer producing canonical ``WMass/rabbit`` HDF5 files.

    Matches the subset of ``rabbit.tensorwriter.TensorWriter`` needed by
    ``DatacardConverter`` and unit tests (dense & sparse, asymmetric/symmetric
    logk, masked channels, auxiliary bundles with duplicate-name guard,
    external terms, and beta variations).
    """

    def __init__(
        self,
        *,
        sparse: bool = False,
        dtype: Any = np.float64,
        systematic_type: str = "log_normal",
        chunkSize: int = 1024**2,
        logkepsilon: float = 0.0,
    ):
        self.sparse = bool(sparse)
        self.dtype = np.dtype(dtype)
        self.idxdtype = np.dtype(np.int64)
        self.systematic_type = str(systematic_type)
        self.symmetric_tensor = True
        self.chunkSize = int(chunkSize)
        self.logkepsilon = float(logkepsilon)

        self.channels: dict[str, dict[str, Any]] = {}
        self.nbinschan: dict[str, int] = {}
        self.signals: set[str] = set()
        self.bkgs: set[str] = set()
        self.systsstandard: set[str] = set()
        self.systsnoconstraint: set[str] = set()
        self.systsnoi: set[str] = set()
        self.dict_systgroups: dict[str, set[str]] = {}

        self.dict_data_obs: dict[str, np.ndarray] = {}
        self.dict_data_var: dict[str, np.ndarray] = {}
        self.dict_norm: dict[str, dict[str, np.ndarray]] = {}
        self.dict_sumw2: dict[str, dict[str, np.ndarray]] = {}
        self.dict_logkavg: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self.dict_logkhalfdiff: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self.pseudodata_names: list[str] = []
        self.auxiliary: list[AuxiliaryBundle] = []
        self.external_terms: list[dict[str, Any]] = []
        self.mcstat_moment_variance: dict[str, str] = {}

    def add_channel(
        self,
        axes: Sequence[SimpleAxis],
        name: str,
        *,
        masked: bool = False,
        flow: bool = False,
    ) -> None:
        axes_list = list(axes)
        nbins = int(np.prod([a.extent if flow else a.size for a in axes_list]))
        self.channels[name] = {"axes": axes_list, "masked": bool(masked), "flow": bool(flow)}
        self.nbinschan[name] = nbins
        self.dict_norm[name] = {}
        self.dict_sumw2[name] = {}
        self.dict_logkavg[name] = {}
        self.dict_logkhalfdiff[name] = {}

    def _flat_vals_vars(self, h: Any, channel: str) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(h, "values"):
            vals = np.asarray(h.values(), dtype=self.dtype).reshape(-1)
            raw_var = h.variances() if hasattr(h, "variances") else None
            variances = (
                np.asarray(raw_var, dtype=self.dtype).reshape(-1)
                if raw_var is not None
                else np.zeros_like(vals)
            )
        else:
            vals = np.asarray(h, dtype=self.dtype).reshape(-1)
            variances = np.zeros_like(vals)
        if vals.size != self.nbinschan[channel]:
            raise ValueError(
                f"Histogram size {vals.size} does not match channel '{channel}' "
                f"size {self.nbinschan[channel]}"
            )
        return vals, variances

    def add_data(self, h: Any, channel: str) -> None:
        vals, variances = self._flat_vals_vars(h, channel)
        if not np.any(variances):
            variances = vals.copy()
        self.dict_data_obs[channel] = vals
        self.dict_data_var[channel] = variances

    def add_process(
        self, h: Any, name: str, channel: str, *, signal: bool = False
    ) -> None:
        vals, variances = self._flat_vals_vars(h, channel)
        if signal:
            self.signals.add(name)
        else:
            self.bkgs.add(name)
        self.dict_norm[channel][name] = vals
        self.dict_sumw2[channel][name] = variances
        self.dict_logkavg[channel].setdefault(name, {})
        self.dict_logkhalfdiff[channel].setdefault(name, {})

    def book_systematic(
        self,
        name: str,
        *,
        constrained: bool = True,
        noi: bool = False,
        groups: Optional[Sequence[str]] = None,
    ) -> None:
        if constrained:
            self.systsstandard.add(name)
        else:
            self.systsnoconstraint.add(name)
        if noi:
            self.systsnoi.add(name)
        if groups:
            for g in groups:
                self.dict_systgroups.setdefault(g, set()).add(name)

    def get_logk(
        self,
        syst: np.ndarray,
        norm: np.ndarray,
        kfac: float = 1.0,
        systematic_type: Optional[str] = None,
    ) -> np.ndarray:
        stype = systematic_type or self.systematic_type
        if not np.all(np.isfinite(syst)):
            raise RuntimeError("NaN or Inf values encountered in systematic!")
        if stype == "log_normal":
            return np.asarray(
                _vk.tensor_writer_logk_log_normal(
                    jnp.asarray(syst, dtype=jnp.float64),
                    jnp.asarray(norm, dtype=jnp.float64),
                    float(kfac),
                    float(self.logkepsilon),
                ),
                dtype=self.dtype,
            )
        elif stype == "normal":
            return np.asarray(
                _vk.tensor_writer_logk_normal(
                    jnp.asarray(syst, dtype=jnp.float64),
                    jnp.asarray(norm, dtype=jnp.float64),
                    float(kfac),
                ),
                dtype=self.dtype,
            )
        raise RuntimeError(f"Invalid systematic_type {stype}")

    def _compute_asym_syst(
        self,
        logkup: np.ndarray,
        logkdown: np.ndarray,
        name: str,
        process: str,
        channel: str,
        *,
        symmetrize: Optional[str] = "average",
        constrained: bool = True,
        noi: bool = False,
        groups: Optional[Sequence[str]] = None,
    ) -> tuple[np.ndarray, str]:
        var_name_out = name
        up_j = jnp.asarray(logkup, dtype=jnp.float64)
        dn_j = jnp.asarray(logkdown, dtype=jnp.float64)
        if symmetrize == "conservative":
            logkavg_proc = np.asarray(_vk.asym_syst_conservative(up_j, dn_j), dtype=self.dtype)
        elif symmetrize == "average":
            logkavg_proc = np.asarray(_vk.asym_syst_avg(up_j, dn_j), dtype=self.dtype)
        elif symmetrize in ("linear", "quadratic"):
            diff_fact = math.sqrt(3.0) if symmetrize == "quadratic" else 1.0
            logkavg_proc = np.asarray(_vk.asym_syst_avg(up_j, dn_j), dtype=self.dtype)
            logkdiff_proc = np.asarray(
                _vk.asym_syst_halfdiff(up_j, dn_j, float(diff_fact)), dtype=self.dtype
            )
            var_name_out = name + "SymAvg"
            var_name_diff = name + "SymDiff"
            self.dict_logkavg[channel][process][var_name_diff] = logkdiff_proc
            self.book_systematic(
                var_name_diff, constrained=constrained, noi=noi, groups=groups
            )
        else:
            self.symmetric_tensor = False
            logkavg_proc = np.asarray(_vk.asym_syst_avg(up_j, dn_j), dtype=self.dtype)
            logkhalfdiff_proc = np.asarray(
                _vk.asym_syst_halfdiff(up_j, dn_j, 1.0), dtype=self.dtype
            )
            self.dict_logkhalfdiff[channel][process][name] = logkhalfdiff_proc
        return logkavg_proc, var_name_out

    def add_norm_systematic(
        self,
        name: str,
        process: Union[str, Sequence[str]],
        channel: str,
        uncertainty: Any,
        *,
        constrained: bool = True,
        noi: bool = False,
        groups: Optional[Sequence[str]] = None,
        symmetrize: Optional[str] = "average",
    ) -> None:
        if not isinstance(process, (list, tuple, np.ndarray)):
            process_list = [process]
        else:
            process_list = list(process)

        if (
            len(process_list) == 1
            and np.ndim(uncertainty) == 1
            and len(uncertainty) == 2
        ):
            unc_list: list[Any] = [uncertainty]
        elif not isinstance(uncertainty, (list, tuple, np.ndarray)):
            unc_list = [uncertainty]
        else:
            unc_list = list(uncertainty)

        if len(unc_list) != 1 and len(process_list) != len(unc_list):
            raise RuntimeError(
                f"uncertainty must be either a scalar or list with the same length "
                f"as the list of processes but len(process) = {len(process_list)} "
                f"and len(uncertainty) = {len(unc_list)}"
            )
        if len(unc_list) == 1:
            unc_list = unc_list * len(process_list)

        var_name_out = name
        for p, u in zip(process_list, unc_list):
            norm = self.dict_norm[channel][p]
            if isinstance(u, (list, tuple, np.ndarray)):
                if len(u) != 2:
                    raise RuntimeError(
                        f"lnN uncertainty can only be a scalar or a 2-element list, got {len(u)}"
                    )
                logkup = self.get_logk(norm * float(u[0]), norm)
                logkdown = -self.get_logk(norm * float(u[1]), norm)
                logkavg, var_name_out = self._compute_asym_syst(
                    logkup,
                    logkdown,
                    name,
                    p,
                    channel,
                    symmetrize=symmetrize,
                    constrained=constrained,
                    noi=noi,
                    groups=groups,
                )
            else:
                logkavg = self.get_logk(norm * float(u), norm)
            self.dict_logkavg[channel][p][var_name_out] = logkavg

        self.book_systematic(
            var_name_out, constrained=constrained, noi=noi, groups=groups
        )

    def add_systematic(
        self,
        h: Any,
        name: str,
        process: str,
        channel: str,
        *,
        kfactor: float = 1.0,
        mirror: bool = True,
        symmetrize: Optional[str] = "average",
        constrained: bool = True,
        noi: bool = False,
        groups: Optional[Sequence[str]] = None,
    ) -> None:
        norm = self.dict_norm[channel][process]
        if isinstance(h, (list, tuple)):
            syst_up, _ = self._flat_vals_vars(h[0], channel)
            syst_dn, _ = self._flat_vals_vars(h[1], channel)
            logkup = self.get_logk(syst_up, norm, kfac=kfactor)
            logkdn = -self.get_logk(syst_dn, norm, kfac=kfactor)
            logkavg, var_name_out = self._compute_asym_syst(
                logkup,
                logkdn,
                name,
                process,
                channel,
                symmetrize=symmetrize,
                constrained=constrained,
                noi=noi,
                groups=groups,
            )
        else:
            syst_up, _ = self._flat_vals_vars(h, channel)
            logkup = self.get_logk(syst_up, norm, kfac=kfactor)
            if mirror:
                logkavg = logkup
                var_name_out = name
            else:
                logkdn = np.zeros_like(logkup)
                logkavg, var_name_out = self._compute_asym_syst(
                    logkup,
                    logkdn,
                    name,
                    process,
                    channel,
                    symmetrize=symmetrize,
                    constrained=constrained,
                    noi=noi,
                    groups=groups,
                )
        self.dict_logkavg[channel][process][var_name_out] = logkavg
        self.book_systematic(
            var_name_out, constrained=constrained, noi=noi, groups=groups
        )

    def add_auxiliary(self, name: str, datasets: dict[str, Any]) -> None:
        if any(b.name == name for b in self.auxiliary):
            raise ValueError(
                f"Duplicate auxiliary bundle name: '{name}' already added"
            )
        self.auxiliary.append(AuxiliaryBundle(name=str(name), datasets=dict(datasets)))

    def get_systs(self) -> list[str]:
        return list(natural_sort(self.systsnoconstraint)) + list(
            natural_sort(self.systsstandard)
        )

    def write(
        self,
        outfolder: Union[str, Path] = "./",
        outfilename: str = "rabbit_input.hdf5",
        meta_data_dict: Optional[dict[str, Any]] = None,
    ) -> str:
        if self.signals.intersection(self.bkgs):
            raise RuntimeError(
                f"Processes '{self.signals.intersection(self.bkgs)}' found as signal and background"
            )

        procs = sorted(list(self.signals)) + sorted(list(self.bkgs))
        nproc = len(procs)
        systs = self.get_systs()
        nsyst = len(systs)

        # Unmasked channels first, then masked channels (matching rabbit convention)
        ordered_channels = [
            (c, info) for c, info in self.channels.items() if not info["masked"]
        ] + [
            (c, info) for c, info in self.channels.items() if info["masked"]
        ]
        ordered_channel_dict = {c: info for c, info in ordered_channels}

        nbins = sum(
            self.nbinschan[c] for c, info in ordered_channels if not info["masked"]
        )
        nbinsfull = sum(self.nbinschan[c] for c, _ in ordered_channels)

        norm = np.zeros((nbinsfull, nproc), dtype=self.dtype)
        sumw = np.zeros((nbinsfull, nproc), dtype=self.dtype)
        sumw2 = np.zeros((nbinsfull, nproc), dtype=self.dtype)
        data_obs = np.zeros((nbins,), dtype=self.dtype)
        data_var = np.zeros((nbins,), dtype=self.dtype)

        if self.symmetric_tensor:
            logk = np.zeros((nbinsfull, nproc, nsyst), dtype=self.dtype)
        else:
            logk = np.zeros((nbinsfull, nproc, 2, nsyst), dtype=self.dtype)

        ibin = 0
        for chan, info in ordered_channels:
            nb = self.nbinschan[chan]
            for iproc, proc in enumerate(procs):
                if proc not in self.dict_norm[chan]:
                    continue
                norm[ibin : ibin + nb, iproc] = self.dict_norm[chan][proc]
                sumw[ibin : ibin + nb, iproc] = self.dict_norm[chan][proc]
                sumw2[ibin : ibin + nb, iproc] = self.dict_sumw2[chan][proc]
                for isyst, syst in enumerate(systs):
                    if syst in self.dict_logkavg[chan][proc]:
                        if self.symmetric_tensor:
                            logk[ibin : ibin + nb, iproc, isyst] = self.dict_logkavg[
                                chan
                            ][proc][syst]
                        else:
                            logk[ibin : ibin + nb, iproc, 0, isyst] = self.dict_logkavg[
                                chan
                            ][proc][syst]
                    if (
                        not self.symmetric_tensor
                        and syst in self.dict_logkhalfdiff[chan][proc]
                    ):
                        logk[ibin : ibin + nb, iproc, 1, isyst] = (
                            self.dict_logkhalfdiff[chan][proc][syst]
                        )
            if not info["masked"]:
                data_obs[ibin : ibin + nb] = self.dict_data_obs.get(
                    chan, np.zeros((nb,), dtype=self.dtype)
                )
                data_var[ibin : ibin + nb] = self.dict_data_var.get(
                    chan, np.zeros((nb,), dtype=self.dtype)
                )
            ibin += nb

        os.makedirs(str(outfolder), exist_ok=True)
        outpath = os.path.join(str(outfolder), outfilename)
        if not outpath.endswith((".hdf5", ".h5")):
            outpath += ".hdf5"

        meta = dict(meta_data_dict) if meta_data_dict is not None else {}
        meta.update(
            {
                "channel_info": ordered_channel_dict,
                "symmetric_tensor": self.symmetric_tensor,
                "systematic_type": self.systematic_type,
            }
        )
        meta.setdefault("meta_info", {})

        syst_to_idx = {s: i for i, s in enumerate(systs)}
        systsnoconstraint = list(natural_sort(self.systsnoconstraint))
        noiidxs = [syst_to_idx[n] for n in natural_sort(self.systsnoi)]
        systgroups = list(natural_sort(self.dict_systgroups.keys()))
        systgroupidxs = [
            np.array([syst_to_idx[s] for s in self.dict_systgroups[g]], dtype=np.int32)
            for g in systgroups
        ]

        constraintweights = np.ones((nsyst,), dtype=self.dtype)
        for s in systsnoconstraint:
            constraintweights[syst_to_idx[s]] = 0.0

        with h5py.File(outpath, mode="w") as f:
            _dump_meta_to_h5(f, "meta", meta)

            def _create_str_ds(ds_name: str, values: Sequence[str]) -> None:
                ds = f.create_dataset(
                    f"h{ds_name}",
                    [len(values)],
                    dtype=h5py.special_dtype(vlen=str),
                    compression="gzip",
                )
                ds[...] = list(values)

            _create_str_ds("procs", procs)
            _create_str_ds("signals", sorted(list(self.signals)))
            _create_str_ds("systs", systs)
            _create_str_ds("systsnoconstraint", systsnoconstraint)
            _create_str_ds("systgroups", systgroups)

            ds_grp = f.create_dataset(
                "hsystgroupidxs",
                [len(systgroupidxs)],
                dtype=h5py.special_dtype(vlen=np.dtype("int32")),
                compression="gzip",
            )
            ds_grp[...] = systgroupidxs

            ds_noi = f.create_dataset(
                "hnoiidxs", [len(noiidxs)], dtype="int32", compression="gzip"
            )
            ds_noi[...] = noiidxs
            _create_str_ds("pseudodatanames", self.pseudodata_names)

            write_flat_in_chunks(
                constraintweights, f, "hconstraintweights", maxChunkBytes=self.chunkSize
            )
            write_flat_in_chunks(
                data_obs, f, "hdata_obs", maxChunkBytes=self.chunkSize
            )
            if np.any(data_var != data_obs):
                write_flat_in_chunks(
                    data_var, f, "hdata_var", maxChunkBytes=self.chunkSize
                )
            write_flat_in_chunks(
                np.zeros((nbins, 0), dtype=self.dtype),
                f,
                "hpseudodata",
                maxChunkBytes=self.chunkSize,
            )
            write_flat_in_chunks(sumw, f, "hsumw", maxChunkBytes=self.chunkSize)
            write_flat_in_chunks(sumw2, f, "hsumw2", maxChunkBytes=self.chunkSize)

            if self.sparse:
                nz_b, nz_p = np.nonzero(norm)
                norm_indices = np.stack([nz_b, nz_p], axis=-1).astype(np.int64)
                norm_values = norm[nz_b, nz_p]
                write_sparse(
                    norm_indices,
                    norm_values,
                    (nbinsfull, nproc),
                    f,
                    "hnorm_sparse",
                    maxChunkBytes=self.chunkSize,
                )
                nnz_norm = int(norm_values.size)
                if self.symmetric_tensor:
                    lk_2d = logk[nz_b, nz_p, :]  # [nnz_norm, nsyst]
                    lk_cols = nsyst
                else:
                    lk_avg = logk[nz_b, nz_p, 0, :]
                    lk_hd = logk[nz_b, nz_p, 1, :]
                    lk_2d = np.concatenate([lk_avg, lk_hd], axis=-1)
                    lk_cols = 2 * nsyst
                lk_r, lk_c = np.nonzero(lk_2d)
                lk_indices = (
                    np.stack([lk_r, lk_c], axis=-1).astype(np.int64)
                    if lk_r.size > 0
                    else np.zeros((0, 2), dtype=np.int64)
                )
                lk_values = lk_2d[lk_r, lk_c] if lk_r.size > 0 else np.zeros((0,), dtype=self.dtype)
                write_sparse(
                    lk_indices,
                    lk_values,
                    (nnz_norm, lk_cols),
                    f,
                    "hlogk_sparse",
                    maxChunkBytes=self.chunkSize,
                )
            else:
                write_flat_in_chunks(norm, f, "hnorm", maxChunkBytes=self.chunkSize)
                write_flat_in_chunks(logk, f, "hlogk", maxChunkBytes=self.chunkSize)

            write_auxiliary_to_h5(f, self.auxiliary, maxChunkBytes=self.chunkSize)

        return outpath


class DatacardConverter:
    """Convert Combine datacards (and optional ROOT shape files via uproot)
    to ``WMass/rabbit`` HDF5 tensors.

    Exact 1:1 semantics with ``rabbit.datacard_converter.DatacardConverter``.
    """

    def __init__(
        self,
        datacard_file: Union[str, Path],
        *,
        symmetrize: Optional[str] = None,
        mass: str = "125.38",
        rate_param_kappa: float = 1.01,
    ):
        self.datacard_file = str(datacard_file)
        self.parser = DatacardParser()
        self.mass = str(mass)
        self.symmetrize = symmetrize
        self.rate_param_kappa = float(rate_param_kappa)
        self.yield_axis = SimpleAxis.integer(0, 1, name="yield")
        self._root_files: dict[str, Any] = {}

    def parse(self) -> "DatacardConverter":
        self.parser.parse_file(self.datacard_file)
        return self

    def _open_uproot_file(self, file_path: str) -> Any:
        if file_path not in self._root_files:
            import uproot  # type: ignore[import-not-found]

            resolved = file_path
            if not os.path.isabs(resolved):
                datacard_dir = os.path.dirname(os.path.abspath(self.datacard_file))
                resolved = os.path.join(datacard_dir, resolved)
            if not os.path.exists(resolved):
                raise FileNotFoundError(f"ROOT file not found: {resolved}")
            self._root_files[file_path] = uproot.open(resolved)
        return self._root_files[file_path]

    def get_histogram(
        self,
        shape_info: Optional[dict[str, Any]],
        process: str,
        bin_name: str,
        systematic: Optional[str] = None,
        demand: bool = True,
    ) -> Optional[_SimpleHist]:
        if not shape_info or shape_info["file"] == "FAKE":
            return None

        file_path = shape_info["file"]
        if systematic and "histogram_syst_pattern" in shape_info:
            hist_name = (
                shape_info["histogram_syst_pattern"]
                .replace("$PROCESS", process)
                .replace("$CHANNEL", bin_name)
                .replace("$SYSTEMATIC", systematic)
                .replace("$MASS", self.mass)
            )
        else:
            hist_name = (
                shape_info["histogram_pattern"]
                .replace("$PROCESS", process)
                .replace("$CHANNEL", bin_name)
                .replace("$MASS", self.mass)
            )
            if systematic:
                hist_name = f"{hist_name}_{systematic}"

        rfile = self._open_uproot_file(file_path)
        histogram = None
        try:
            histogram = rfile[hist_name]
        except KeyError:
            histogram = None

        if histogram is None or not getattr(histogram, "classname", "").startswith("TH1"):
            if demand:
                raise ValueError(f"Histogram {hist_name} not found in {file_path}")
            return None

        vals = np.asarray(histogram.values(), dtype=np.float64)
        variances = histogram.variances()
        if variances is not None:
            variances = np.asarray(variances, dtype=np.float64)
        edges = np.asarray(histogram.axis().edges(), dtype=np.float64)
        ax = SimpleAxis.variable(edges, name="obs")
        return _SimpleHist(axes=[ax], _values=vals, _variances=variances)

    def convert_to_hdf5(self, sparse: bool = False) -> SimpleTensorWriter:
        self.parse()

        shape_map: dict[tuple[str, str], dict[str, Any]] = {}
        for shape in self.parser.shapes:
            proc_pat = shape["process"]
            chan_pat = shape["channel"]
            processes = (
                ["data_obs", *self.parser.processes]
                if proc_pat == "*"
                else [proc_pat]
            )
            channels = self.parser.bins if chan_pat == "*" else [chan_pat]
            for p in processes:
                for c in channels:
                    shape_map[(p, c)] = shape

        writer = SimpleTensorWriter(sparse=sparse)

        for bin_name in self.parser.bins:
            for process_name in ["data_obs", *self.parser.bin_process_map.get(bin_name, {})]:
                shape_info = (
                    shape_map.get((process_name, bin_name))
                    or shape_map.get(("*", bin_name))
                    or shape_map.get((process_name, "*"))
                    or shape_map.get(("*", "*"))
                )
                if shape_info and shape_info["file"] != "FAKE":
                    h_proc = self.get_histogram(shape_info, process_name, bin_name)
                    assert h_proc is not None
                    rate = self.parser.rates.get((bin_name, process_name))
                    if rate is not None and rate > 0:
                        integral = float(np.sum(h_proc.values()))
                        if abs(integral - rate) > 0.01 * max(1.0, rate):
                            raise ValueError(
                                f"Mismatch in normalizations for bin {bin_name}, "
                                f"process {process_name}: rate {rate}, "
                                f"template integral {integral}"
                            )
                else:
                    if process_name == "data_obs":
                        rate = self.parser.observations.get(bin_name, 0.0)
                    else:
                        rate = self.parser.rates[(bin_name, process_name)]
                    h_proc = _SimpleHist(
                        axes=[self.yield_axis],
                        _values=np.array([rate], dtype=np.float64),
                        _variances=np.array([0.0], dtype=np.float64),
                    )

                if process_name == "data_obs":
                    writer.add_channel(h_proc.axes, bin_name)
                    writer.add_data(h_proc, bin_name)
                else:
                    writer.add_process(
                        h_proc,
                        process_name,
                        bin_name,
                        signal=self.parser.process_indices.get(process_name, 0) <= 0,
                    )

        # rateParam directives -> unconstrained lnN with kappa = rate_param_kappa
        for parts in self.parser.rate_params:
            name = parts[0]
            channel_pattern = parts[1]
            process_pattern = parts[2]
            _value = float(parts[3])
            del _value

            matched = False
            for channel in self.parser.bins:
                if not fnmatch.fnmatch(channel, channel_pattern):
                    continue
                processes = [
                    process
                    for process in self.parser.bin_process_map.get(channel, {})
                    if fnmatch.fnmatch(process, process_pattern)
                ]
                if not processes:
                    continue
                matched = True
                writer.add_norm_systematic(
                    name,
                    processes,
                    channel,
                    [self.rate_param_kappa] * len(processes),
                    constrained=False,
                )

            if not matched:
                raise ValueError(
                    f"rateParam {name}: no bin matching '{channel_pattern}' has a "
                    f"process matching '{process_pattern}'"
                )

        def _add_norm_syst(
            syst_name: str,
            process: str,
            channel: str,
            effect: str,
            constrained: bool = True,
        ) -> None:
            if "/" in effect:
                down, up = effect.split("/")
                writer.add_norm_systematic(
                    syst_name,
                    process,
                    channel,
                    [(float(up), float(down))],
                    constrained=constrained,
                    symmetrize=self.symmetrize or "average",
                )
            else:
                writer.add_norm_systematic(
                    syst_name,
                    process,
                    channel,
                    float(effect),
                    constrained=constrained,
                )

        for syst in self.parser.systematics:
            if syst["type"] in ("shape", "shapeN", "shape?", "shapeU"):
                for (bin_name, process_name), effect in syst["effects"].items():
                    if effect not in ("-", "0"):
                        shape_info = (
                            shape_map.get((process_name, bin_name))
                            or shape_map.get(("*", bin_name))
                            or shape_map.get((process_name, "*"))
                            or shape_map.get(("*", "*"))
                        )
                        hist_up = self.get_histogram(
                            shape_info,
                            process_name,
                            bin_name,
                            f"{syst['name']}Up",
                            demand=syst["type"] != "shape?",
                        )
                        hist_dn = self.get_histogram(
                            shape_info,
                            process_name,
                            bin_name,
                            f"{syst['name']}Down",
                            demand=syst["type"] != "shape?",
                        )
                        if hist_up is None and hist_dn is None:
                            _add_norm_syst(syst["name"], process_name, bin_name, effect)
                        else:
                            writer.add_systematic(
                                [hist_up, hist_dn],
                                syst["name"],
                                process_name,
                                bin_name,
                                kfactor=float(effect),
                                constrained=syst["type"] != "shapeU",
                                symmetrize=self.symmetrize,
                            )
            elif syst["type"] in ("lnN", "lnU"):
                for (bin_name, process_name), effect in syst["effects"].items():
                    if effect not in ("-", "0"):
                        _add_norm_syst(
                            syst["name"],
                            process_name,
                            bin_name,
                            effect,
                            constrained=syst["type"] != "lnU",
                        )

        return writer


def convert_datacard_to_rabbit_hdf5(
    datacard_path: Union[str, Path],
    out_hdf5: Union[str, Path],
    *,
    sparse: bool = False,
    symmetrize: Optional[str] = None,
    mass: str = "125.38",
    rate_param_kappa: float = 1.01,
) -> str:
    """Convert a Combine datacard directly into a ``WMass/rabbit`` HDF5 file."""
    converter = DatacardConverter(
        datacard_path,
        symmetrize=symmetrize,
        mass=mass,
        rate_param_kappa=rate_param_kappa,
    )
    writer = converter.convert_to_hdf5(sparse=sparse)
    out_p = Path(out_hdf5)
    return writer.write(outfolder=out_p.parent, outfilename=out_p.name)


__all__ = [
    "AxisTraits",
    "SimpleAxis",
    "SparseTensorData",
    "AuxiliaryBundle",
    "JaxFitInputData",
    "DatacardParser",
    "SimpleTensorWriter",
    "DatacardConverter",
    "natural_sort_key",
    "natural_sort",
    "natural_sort_dict",
    "read_h5_array",
    "read_h5_sparse",
    "write_flat_in_chunks",
    "write_sparse",
    "initial_params_name",
    "read_initial_params",
    "write_auxiliary_to_h5",
    "write_auxiliary_group",
    "read_auxiliary_from_h5",
    "gaussian_scalars",
    "read_external_terms_from_h5",
    "sparse_hessian_terms",
    "build_jax_external_terms",
    "compute_external_nll",
    "parse_datacard",
    "convert_datacard_to_rabbit_hdf5",
]
