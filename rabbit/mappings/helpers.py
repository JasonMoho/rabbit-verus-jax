"""Pure-JAX FP64 mapping helpers (1:1 with upstream `rabbit/mappings/helpers.py`)."""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Mapping as TypingMapping, Optional, Sequence

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from rabbit import common
from rabbit_jax.io_and_aux import SimpleAxis

# Dictionary mapping baseline class names to their module filenames
baseline_mappings: dict[str, str] = {
    "BaseMapping": "mapping",
    "Select": "mapping",
    "Project": "project",
    "Normalize": "project",
    "Ratio": "ratio",
    "Difference": "ratio",
    "Normratio": "ratio",
    "Asymmetry": "ratio",
    "AngularCoefficients": "angular_coefficients",
    "LamTung": "angular_coefficients",
}


def load_mapping(class_name: str, *args: Any, **kwargs: Any) -> Any:
    """Instantiate a built-in or dotted-path mapping via `parse_args`."""
    mapping_cls = common.load_class_from_module(
        class_name, baseline_mappings, base_dir="rabbit.mappings"
    )
    return mapping_cls.parse_args(*args, **kwargs)


def load_mappings(specs: Sequence[Sequence[str]], indata: Any) -> list[Any]:
    """Load a list of CLI `-m/--mapping` token sequences."""
    out: list[Any] = []
    for margs in specs:
        if not margs:
            continue
        out.append(load_mapping(margs[0], indata, *margs[1:]))
    return out


def _axis_edges(ax: Any) -> np.ndarray:
    if hasattr(ax, "edges"):
        return np.asarray(ax.edges, dtype=np.float64)
    return np.arange(int(ax.size) + 1, dtype=np.float64)


def _axes_equal(axes_a: Sequence[Any], axes_b: Sequence[Any]) -> bool:
    if len(axes_a) != len(axes_b):
        return False
    for a, b in zip(axes_a, axes_b):
        if not isinstance(a, SimpleAxis) and not isinstance(b, SimpleAxis):
            if a != b:
                return False
            continue
        if str(getattr(a, "name", "")) != str(getattr(b, "name", "")):
            return False
        if int(a.size) != int(b.size):
            return False
        cats_a = getattr(a, "categories", None)
        cats_b = getattr(b, "categories", None)
        if cats_a is not None or cats_b is not None:
            if cats_a != cats_b:
                return False
        else:
            ea = _axis_edges(a)
            eb = _axis_edges(b)
            if ea.shape != eb.shape or not np.allclose(ea, eb):
                return False
    return True


def make_int_category_axis(size: int, name: str) -> Any:
    """Create a `hist.axis.IntCategory` if `hist` is installed, else `SimpleAxis`."""
    try:
        import hist  # type: ignore[import-not-found]

        return hist.axis.IntCategory(range(int(size)), name=str(name), overflow=False)
    except ImportError:
        return SimpleAxis.integer(0, int(size), name=str(name), underflow=False, overflow=False)


def clone_axis_with_name(ax: Any, new_name: str) -> Any:
    """Clone an axis object and rename it without mutating the original."""
    if isinstance(ax, SimpleAxis):
        return SimpleAxis(
            edges=ax.edges.copy(),
            name=str(new_name),
            underflow=ax.traits.underflow,
            overflow=ax.traits.overflow,
            categories=None if ax.categories is None else list(ax.categories),
        )
    ax_copy = deepcopy(ax)
    ax_copy.__dict__["name"] = str(new_name)
    return ax_copy


def _resolve_coord_to_index(ax: Any, coord: complex, *, is_stop: bool = False) -> int:
    """Convert a `hist`-style complex coordinate (`val * 1j`) to an integer bin index."""
    loc = float(coord.imag)
    if not isinstance(ax, SimpleAxis) and hasattr(ax, "index"):
        return int(ax.index(loc))
    edges = _axis_edges(ax)
    # Match exact bin edge if close (e.g. slice(0j, 5j))
    close_idx = np.where(np.isclose(edges, loc))[0]
    if close_idx.size > 0:
        return int(close_idx[0])
    pos = int(np.searchsorted(edges, loc, side="right")) - 1
    if is_stop and pos < 0:
        return 0
    return max(0, min(pos, int(ax.size)))


def _slice_axis_and_resolve(
    ax: Any,
    sel: Any,
    *,
    n_bins: int,
) -> tuple[Optional[Any], Any, Optional[tuple[np.ndarray, int]]]:
    """Apply an axis selection `sel` to `ax`.

    Returns:
      - `new_ax`: resulting axis after selection (or `None` if reduced by scalar index)
      - `np_sel`: pure-integer / pure-slice index usable on JAX arrays
      - `step_rebin`: optional `(segment_ids, num_segments)` when `sel` is a slice with `step > 1`
    """
    if isinstance(sel, complex):
        idx = _resolve_coord_to_index(ax, sel, is_stop=False)
        return None, int(idx), None

    if isinstance(sel, (int, np.integer)):
        idx = int(sel)
        if idx < 0:
            idx += n_bins
        if idx < 0 or idx >= n_bins:
            raise IndexError(f"Index {sel} out of bounds for axis '{ax.name}' of size {n_bins}")
        return None, idx, None

    if isinstance(sel, slice):
        start = sel.start
        stop = sel.stop
        step = sel.step

        if isinstance(start, complex):
            start = _resolve_coord_to_index(ax, start, is_stop=False)
        elif start is not None:
            start = int(start)

        if isinstance(stop, complex):
            stop = _resolve_coord_to_index(ax, stop, is_stop=True)
        elif stop is not None:
            stop = int(stop)

        # In upstream `hist`, slice(start, stop, step) with integer step means rebin(step)!
        rebin_step = int(step) if (step is not None and int(step) > 1) else None
        base_slice = slice(start, stop, None)
        start_i, stop_i, _ = base_slice.indices(n_bins)
        sliced_len = max(0, stop_i - start_i)

        step_rebin: Optional[tuple[np.ndarray, int]] = None
        if rebin_step is not None:
            n_groups = sliced_len // rebin_step
            seg = np.full(sliced_len, -1, dtype=np.int64)
            for g in range(n_groups):
                seg[g * rebin_step : (g + 1) * rebin_step] = g
            step_rebin = (seg, n_groups)

        # Build the resulting axis
        if not isinstance(ax, SimpleAxis):
            try:
                import hist  # type: ignore[import-not-found]

                h_tmp = hist.Hist(ax)
                if rebin_step is not None:
                    h_tmp = h_tmp[{ax.name: slice(start, stop, hist.rebin(rebin_step))}]
                else:
                    h_tmp = h_tmp[{ax.name: base_slice}]
                return h_tmp.axes[0], base_slice, step_rebin
            except Exception:
                pass

        cats = getattr(ax, "categories", None)
        if cats is not None:
            new_cats = list(cats)[base_slice]
            new_ax = SimpleAxis(
                categories=new_cats,
                name=ax.name,
                underflow=ax.traits.underflow,
                overflow=ax.traits.overflow,
            )
            return new_ax, base_slice, step_rebin

        edges = _axis_edges(ax)
        sliced_edges = edges[start_i : stop_i + 1]
        if rebin_step is not None:
            n_groups = sliced_len // rebin_step
            new_edges = sliced_edges[0 : n_groups * rebin_step + 1 : rebin_step]
        else:
            new_edges = sliced_edges
        new_ax = SimpleAxis(
            edges=new_edges,
            name=ax.name,
            underflow=ax.traits.underflow,
            overflow=ax.traits.overflow,
        )
        return new_ax, base_slice, step_rebin

    raise TypeError(f"Unsupported axis selection {sel!r} for axis '{ax.name}'")


def _rebin_axis_edges(ax: Any, new_edges: np.ndarray) -> tuple[Any, np.ndarray, int]:
    """Rebin `ax` onto `new_edges` (subset of `ax.edges`), returning `(new_ax, segment_ids, num_segments)`."""
    old_edges = _axis_edges(ax)
    new_edges_arr = np.asarray(new_edges, dtype=np.float64)
    if new_edges_arr.size < 2:
        raise ValueError(f"rebin edges for axis '{ax.name}' must have at least 2 entries, got {new_edges_arr}")

    segment_ids = np.zeros(len(old_edges) - 1, dtype=np.int64)
    segment = -1
    for idx, v in enumerate(old_edges[:-1]):
        if any(np.isclose(v, x) for x in new_edges_arr):
            segment += 1
        segment_ids[idx] = segment

    if not np.isclose(new_edges_arr[-1], old_edges[-1]):
        segment_ids[segment_ids == segment] = -1

    num_segments = int(np.max(segment_ids) + 1) if segment_ids.size and int(np.max(segment_ids)) >= 0 else 0

    if not isinstance(ax, SimpleAxis):
        try:
            import hist  # type: ignore[import-not-found]

            new_ax = hist.axis.Variable(
                new_edges_arr,
                name=ax.name,
                underflow=bool(ax.traits.underflow),
                overflow=bool(ax.traits.overflow),
            )
            return new_ax, segment_ids, num_segments
        except Exception:
            pass

    new_ax = SimpleAxis(
        edges=new_edges_arr,
        name=ax.name,
        underflow=bool(ax.traits.underflow),
        overflow=bool(ax.traits.overflow),
    )
    return new_ax, segment_ids, num_segments


def segment_sum_along_axis(
    values: jax.Array,
    segment_ids: jax.Array,
    axis: int,
    num_segments: int,
) -> jax.Array:
    """Differentiable FP64 JAX segment sum along `axis` ignoring negative `segment_ids`."""
    x = jnp.moveaxis(values, axis, 0)
    seg = jnp.asarray(segment_ids, dtype=jnp.int32)
    # Route dropped bins (segment_id < 0) into a sentinel bucket at index `num_segments`, then slice it off.
    seg_safe = jnp.where((seg >= 0) & (seg < num_segments), seg, num_segments)
    summed = jax.ops.segment_sum(x, seg_safe, num_segments=int(num_segments) + 1)[: int(num_segments)]
    return jnp.moveaxis(summed, 0, axis)


def parse_axis_selection(
    selection_str: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[str]]:
    """Parse `<axis_0>:<sel_0>,<axis_1>:<sel_1>,...` (1:1 with upstream)."""
    sel: dict[str, Any] = {}
    sum_axes: list[str] = []
    rebin_axes: dict[str, np.ndarray] = {}
    if selection_str != "None:None":
        selections = re.split(r",(?![^()]*\))", selection_str)
        for s in selections:
            sl: Any = None
            k, v = s.split(":")
            if "slice" in v:
                slice_args: list[Any] = []
                for x in v[6:-1].split(","):
                    xs = x.strip()
                    if xs == "None":
                        slice_args.append(None)
                    elif "j" in xs:
                        slice_args.append(complex(xs))
                    else:
                        slice_args.append(int(xs))
                sl = slice(*slice_args)
            elif v == "sum":
                sum_axes.append(k)
            elif v.startswith("rebin"):
                arr = np.fromstring(v[6:-1], sep=",", dtype=np.float64)
                rebin_axes[k] = arr
            elif v == "None":
                sl = slice(None)
            else:
                x = complex(v) if "j" in v else int(v)
                sl = slice(x, x + 1)
                # always sum/reduce this axis if only one bin is selected
                sum_axes.append(k)
            if sl is not None:
                sel[k] = sl

    return sel, rebin_axes, sum_axes


class Term:
    """Differentiable FP64 JAX channel/process/axis selection, rebinning, and summation."""

    def __init__(
        self,
        indata: Any,
        channel: str,
        processes: Optional[Sequence[str]] = None,
        selections: Optional[TypingMapping[str, Any]] = None,
        rebin_axes: Optional[TypingMapping[str, Sequence[float]]] = None,
        sum_axes: Optional[Sequence[str]] = None,
    ):
        processes = [] if processes is None else list(processes)
        selections = {} if selections is None else dict(selections)
        rebin_axes = {} if rebin_axes is None else dict(rebin_axes)
        sum_axes = [] if sum_axes is None else list(sum_axes)

        if channel not in indata.channel_info:
            raise KeyError(
                f"Channel '{channel}' not found in indata. Available channels: {list(indata.channel_info.keys())}"
            )
        info = indata.channel_info[channel]

        self.start = int(info["start"])
        self.stop = int(info["stop"])

        channel_axes = list(info["axes"])
        channel_axes_names = [a.name for a in channel_axes]

        self.has_data = (not bool(info.get("masked", False))) and (len(processes) == 0)
        self.flow = bool(info.get("flow", False))
        self.exp_shape = tuple(int(a.extent if self.flow else a.size) for a in channel_axes)

        procs_str = [
            p.decode("utf-8") if isinstance(p, bytes) else str(p)
            for p in np.asarray(indata.procs)
        ]
        if len(processes) > 0:
            missing_p = [p for p in processes if p not in procs_str]
            if missing_p:
                raise RuntimeError(
                    f"Not all selection processes found in channel. Selection processes: {processes}, Channel processes: {procs_str}"
                )
            self.proc_idxs: list[int] = [i for i, p in enumerate(procs_str) if p in processes]
        else:
            self.proc_idxs = []

        if selections:
            missing_ax = [k for k in selections.keys() if k not in channel_axes_names]
            if missing_ax:
                raise RuntimeError(
                    f"Not all selection axes found in channel. Selection axes: {list(selections.keys())}, Channel axes: {channel_axes_names}"
                )

        # Resolve per-axis selections and build post-selection axes
        raw_selections: list[Any] = []
        post_sel_axes: list[Any] = []
        self.segment_ids: dict[int, np.ndarray] = {}
        self.num_segments: dict[int, int] = {}

        for orig_i, ax in enumerate(channel_axes):
            if ax.name in selections:
                new_ax, np_sel, step_rebin = _slice_axis_and_resolve(
                    ax, selections[ax.name], n_bins=self.exp_shape[orig_i]
                )
                raw_selections.append(np_sel)
                if new_ax is not None:
                    post_i = len(post_sel_axes)
                    post_sel_axes.append(new_ax)
                    if step_rebin is not None:
                        self.segment_ids[post_i] = step_rebin[0]
                        self.num_segments[post_i] = int(step_rebin[1])
            else:
                raw_selections.append(slice(None))
                post_sel_axes.append(ax)

        self.selections: Optional[tuple[Any, ...]] = (
            tuple(raw_selections) if selections else None
        )

        # Apply explicit rebin_axes onto post-selection axes
        for ax_name, new_edges in rebin_axes.items():
            post_names = [a.name for a in post_sel_axes]
            if ax_name not in post_names:
                raise RuntimeError(
                    f"Rebin axis '{ax_name}' not found among active axes {post_names}"
                )
            key = post_names.index(ax_name)
            rebinned_ax, seg_ids, n_seg = _rebin_axis_edges(post_sel_axes[key], np.asarray(new_edges, dtype=np.float64))
            post_sel_axes[key] = rebinned_ax
            if key in self.segment_ids:
                # Compose with earlier step-rebin if any
                prev = self.segment_ids[key]
                composed = np.where(prev >= 0, seg_ids[np.maximum(prev, 0)], -1)
                self.segment_ids[key] = composed
            else:
                self.segment_ids[key] = seg_ids
            self.num_segments[key] = int(n_seg)

        self._segment_ids_j: dict[int, jax.Array] = {
            k: jnp.asarray(v, dtype=jnp.int32) for k, v in self.segment_ids.items()
        }

        post_names = [a.name for a in post_sel_axes]
        self.sum_idxs = [i for i, n in enumerate(post_names) if n in sum_axes]
        self.channel_axes = [a for a in post_sel_axes if a.name not in sum_axes]

    @property
    def out_shape(self) -> tuple[int, ...]:
        """Shape of the output of `select(..., inclusive=True)`."""
        return tuple(int(a.extent if self.flow else a.size) for a in self.channel_axes)

    def output_indices(self) -> np.ndarray:
        """Flat output bin index contributed to by each input bin of this channel, or -1 if dropped."""
        coords: list[np.ndarray] = []
        sizes: list[int] = []
        kept_post_idx: list[Optional[int]] = []
        post_i = 0

        for i, n in enumerate(self.exp_shape):
            c = np.full(n, -1, dtype=np.int64)
            s = self.selections[i] if self.selections is not None else slice(None)
            if isinstance(s, (int, np.integer)):
                c[int(s)] = 0
                coords.append(c)
                sizes.append(1)
                kept_post_idx.append(None)
                continue

            sel_view = c[s]
            c[s] = np.arange(len(sel_view), dtype=np.int64)
            size = int(len(sel_view))
            if post_i in self.segment_ids:
                seg = self.segment_ids[post_i]
                selected = c >= 0
                c[selected] = seg[c[selected]]
                size = int(self.num_segments[post_i])
            coords.append(c)
            sizes.append(size)
            kept_post_idx.append(post_i)
            post_i += 1

        indices = np.zeros(self.exp_shape, dtype=np.int64)
        selected = np.ones(self.exp_shape, dtype=bool)
        for i, c in enumerate(coords):
            shape = [-1 if j == i else 1 for j in range(len(self.exp_shape))]
            c_r = c.reshape(shape)
            selected &= c_r >= 0
            p_i = kept_post_idx[i]
            if p_i is not None and p_i not in self.sum_idxs:
                indices = indices * sizes[i] + np.where(c_r >= 0, c_r, 0)

        return np.where(selected, indices, -1).reshape(-1)

    def select(
        self,
        values: Any,
        normalize: bool = False,
        inclusive: bool = True,
    ) -> jax.Array:
        arr = jnp.asarray(values, dtype=jnp.float64)
        arr = arr[self.start : self.stop]

        if arr.ndim == 1:
            arr = jnp.reshape(arr, self.exp_shape)
        else:
            if len(self.proc_idxs) > 0:
                arr = jnp.take(arr, jnp.asarray(self.proc_idxs, dtype=jnp.int32), axis=-1)
            arr = jnp.reshape(arr, (*self.exp_shape, int(arr.shape[1])))
            if inclusive:
                arr = jnp.sum(arr, axis=-1)

        if self.selections is not None:
            arr = arr[self.selections]

        if len(self._segment_ids_j) > 0:
            for axis_i, seg_j in self._segment_ids_j.items():
                arr = segment_sum_along_axis(arr, seg_j, axis_i, self.num_segments[axis_i])

        if len(self.sum_idxs) > 0:
            arr = jnp.sum(arr, axis=tuple(self.sum_idxs))

        if normalize:
            norm = jnp.sum(arr)
            arr = arr / norm

        return arr


__all__ = [
    "baseline_mappings",
    "load_mapping",
    "load_mappings",
    "parse_axis_selection",
    "segment_sum_along_axis",
    "make_int_category_axis",
    "clone_axis_with_name",
    "Term",
]
