"""Drop-in `rabbit.io_tools` compatible with upstream `WMass/rabbit` fitresult `.hdf5` files.

Writes exact `wums.ioutils.pickle_dump_h5py` + `hist.Hist` + `H5PickleProxy` layout when
`wums` & `hist` are installed (e.g. CERN `wmassdevrolling:latest`), and provides a
self-consistent pure-`h5py` fallback reader/writer when running in minimal Python envs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import h5py
import numpy as np

logger = logging.getLogger(__name__)

CONTOUR_SCAN = "contour_scan"


def _get_git_hash(repo_root: Optional[Path] = None) -> str:
    root = Path(__file__).resolve().parents[1] if repo_root is None else Path(repo_root)
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
        if res.returncode == 0:
            val = res.stdout.strip()
            if val:
                return val
    except Exception:
        pass
    return "unknown"


def _get_package_version() -> str:
    try:
        from importlib.metadata import version as _pkg_version

        return str(_pkg_version("rabbit-verus-jax"))
    except Exception:
        return "0.1.0"


def _sanitize_meta_value(val: Any) -> Any:
    if val is None or isinstance(val, (str, bool, int, float)):
        return val
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _sanitize_meta_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, np.ndarray)):
        return [_sanitize_meta_value(x) for x in list(val)]
    return str(val)


def make_meta_info_dict(
    args: Optional[Any] = None,
    *,
    argv: Optional[Sequence[str]] = None,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Build upstream-compatible `meta_info` dictionary (command, timestamp, git hash/version, args)."""
    base: dict[str, Any] = {}
    try:
        from wums import output_tools  # type: ignore[import-not-found]

        if args is not None and hasattr(output_tools, "make_meta_info_dict"):
            wums_meta = output_tools.make_meta_info_dict(args=args)
            if isinstance(wums_meta, Mapping):
                base.update(dict(wums_meta))
    except Exception:
        pass

    cmd_tokens = sys.argv if argv is None else [sys.argv[0], *[str(x) for x in argv]]
    base.setdefault("time", datetime.now(timezone.utc).isoformat())
    base.setdefault("command", " ".join(str(x) for x in cmd_tokens))
    base.setdefault("git_hash", _get_git_hash(repo_root))
    base.setdefault("version", _get_package_version())
    base.setdefault("engine", "rabbit_verus_jax")
    if args is not None and "args" not in base:
        raw_args = vars(args) if hasattr(args, "__dict__") else (dict(args) if isinstance(args, Mapping) else {})
        base["args"] = {str(k): _sanitize_meta_value(v) for k, v in raw_args.items()}
    return base


class _SimpleHistView:
    """Minimal `hist.Hist`-compatible view for pure-h5py fallback without `wums`/`hist`."""

    def __init__(
        self,
        values: np.ndarray,
        axes: dict[str, list[str]],
        variances: Optional[np.ndarray] = None,
    ):
        self._values = np.asarray(values, dtype=np.float64)
        self._variances = None if variances is None else np.asarray(variances, dtype=np.float64)
        self.axes = axes
        self._axis_names = list(axes.keys())

    def values(self) -> np.ndarray:
        return self._values

    def variances(self) -> Optional[np.ndarray]:
        return self._variances

    @property
    def variance(self) -> float:
        if self._variances is None:
            return 0.0
        return float(np.asarray(self._variances).reshape(-1)[0])

    @property
    def value(self) -> float:
        return float(np.asarray(self._values).reshape(-1)[0])

    def __getitem__(self, sel: Mapping[str, Any]) -> "_SimpleHistView":
        idx: list[Any] = []
        new_axes: dict[str, list[str]] = {}
        for nm in self._axis_names:
            labels = self.axes[nm]
            if nm in sel:
                target = sel[nm]
                pos = labels.index(target) if isinstance(target, str) else int(target)
                idx.append(pos)
            else:
                idx.append(slice(None))
                new_axes[nm] = labels
        v = self._values[tuple(idx)]
        var = None if self._variances is None else self._variances[tuple(idx)]
        return _SimpleHistView(np.asarray(v), new_axes, None if var is None else np.asarray(var))


class _SimpleProxy:
    def __init__(self, obj: Any):
        self._obj = obj

    def get(self) -> Any:
        return self._obj


def _read_fallback_group(g: h5py.Group) -> dict[str, Any]:
    out: dict[str, Any] = {
        k: (v.decode("utf-8") if isinstance(v, bytes) else v)
        for k, v in g.attrs.items()
    }
    for k, item in g.items():
        if isinstance(item, h5py.Group) and "values" in item:
            vals = np.asarray(item["values"][...], dtype=np.float64)
            var = np.asarray(item["variances"][...], dtype=np.float64) if "variances" in item else None
            axes: dict[str, list[str]] = {}
            if "axis_names" in item.attrs:
                ordered_axes = [
                    s.decode("utf-8") if isinstance(s, bytes) else str(s)
                    for s in item.attrs["axis_names"]
                ]
            else:
                raw_axes = [ak[len("axes_") :] for ak in item.keys() if ak.startswith("axes_")]
                if set(raw_axes) == {"parms", "impacts"}:
                    ordered_axes = ["parms", "impacts"]
                elif set(raw_axes) == {"parms_x", "parms_y"}:
                    ordered_axes = ["parms_x", "parms_y"]
                else:
                    ordered_axes = raw_axes
            for aname in ordered_axes:
                ak = f"axes_{aname}"
                if ak in item:
                    axes[aname] = [
                        s.decode("utf-8") if isinstance(s, bytes) else str(s)
                        for s in item[ak][...]
                    ]
            out[k] = _SimpleProxy(_SimpleHistView(vals, axes, var))
        elif isinstance(item, h5py.Group):
            out[k] = _read_fallback_group(item)
        else:
            raw = item[...]
            if h5py.check_string_dtype(item.dtype):
                out[k] = np.array(
                    [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in raw],
                    dtype=str,
                )
            else:
                out[k] = np.asarray(raw)
    return out


def get_fitresult(fitresult_filename: str | Path | h5py.File, result: Optional[str] = None, meta: bool = False) -> Any:
    close_after = False
    if isinstance(fitresult_filename, (str, Path)):
        h5file = h5py.File(str(fitresult_filename), mode="r")
        close_after = True
    else:
        h5file = fitresult_filename

    loaded_wums = False
    try:
        key = "results"
        if result is not None:
            key = f"{key}_{result}"
        elif key not in h5file.keys():
            key = f"{key}_asimov"
        if key not in h5file.keys():
            raise ValueError(f"'{key}' not in h5file, available keys are {list(h5file.keys())}")

        h5results: Any = None
        meta_obj: Any = None
        try:
            from wums import ioutils  # type: ignore[import-not-found]

            if isinstance(h5file[key], h5py.Group) and (
                "pickle_data" in h5file[key] or "bytes" in h5file[key] or "data" in h5file[key] or any(
                    isinstance(v, h5py.Dataset) for v in h5file[key].values()
                )
            ):
                h5results = ioutils.pickle_load_h5py(h5file[key])
                if meta and "meta" in h5file:
                    meta_obj = ioutils.pickle_load_h5py(h5file["meta"])
                loaded_wums = True
        except Exception:
            loaded_wums = False

        if not loaded_wums:
            h5results = _read_fallback_group(h5file[key])
            if meta and "meta" in h5file:
                meta_obj = _read_fallback_group(h5file["meta"])

        if meta:
            return h5results, meta_obj
        return h5results
    finally:
        # Keep h5file open when wums H5PickleProxy objects hold lazy references to it (1:1 with upstream)
        if close_after and not loaded_wums:
            h5file.close()


def get_poi_names(meta: Mapping[str, Any]) -> np.ndarray:
    pois = list(meta.get("pois", meta.get("signals", [])))
    nois = list(meta.get("nois", []))
    return np.asarray([*pois, *nois], dtype=str)


def get_syst_labels(fitresult: Mapping[str, Any]) -> np.ndarray:
    h = fitresult["parms"].get()
    return np.array(h.axes["parms"])


def _one_sigma(h_contour: Any) -> Any:
    for level in h_contour.axes["confidence_level"]:
        if float(level) == 1.0:
            return h_contour[{"confidence_level": level}]
    return None


def _filter_nuisance_data(
    labels: np.ndarray,
    pulls: np.ndarray,
    constraints: np.ndarray,
    keep_patterns: Optional[str | Sequence[str]] = None,
    exclude_patterns: Optional[str | Sequence[str]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if keep_patterns is None and exclude_patterns is None:
        return labels, pulls, constraints
    if isinstance(keep_patterns, str):
        keep_patterns = [keep_patterns]
    if isinstance(exclude_patterns, str):
        exclude_patterns = [exclude_patterns]
    keep_list = list(keep_patterns or [])
    excl_list = list(exclude_patterns or [])

    def matches_any(patterns: Sequence[str], label: str) -> bool:
        return any(re.search(pat, str(label)) for pat in patterns)

    mask = np.ones(len(labels), dtype=bool)
    if keep_list:
        mask &= np.array([matches_any(keep_list, l) for l in labels])
    if excl_list:
        mask &= ~np.array([matches_any(excl_list, l) for l in labels])
    filtered_labels = labels[mask]
    filtered_pulls = pulls[mask]
    if np.ndim(constraints) == 0:
        filtered_constraints = constraints
    else:
        filtered_constraints = np.take(constraints, np.nonzero(mask)[0], axis=0)
    return filtered_labels, filtered_pulls, filtered_constraints


def asym_constraints(
    fitresult: Mapping[str, Any],
    labels: Sequence[str],
    sigmas: np.ndarray,
    prefit: bool = False,
) -> np.ndarray:
    constraints = np.stack([-sigmas, sigmas], axis=-1)
    if prefit:
        return constraints
    sources = []
    if "impacts_asym" in fitresult.keys():
        sources.append(fitresult["impacts_asym"].get())
    if CONTOUR_SCAN in fitresult.keys():
        h = _one_sigma(fitresult[CONTOUR_SCAN].get())
        if h is not None:
            sources.append(h)
    if not sources:
        raise ValueError("Asymmetric constraints need --asymImpacts or --contourScan")
    index = {str(l): i for i, l in enumerate(labels)}
    for h in sources:
        parms = [str(p) for p in h.axes["parms"]]
        values = h.values()
        for i, name in enumerate(h.axes["impacts"]):
            if name in index and name in parms:
                constraints[index[name]] = values[i, :, parms.index(name)]
    return constraints


def get_pulls_and_constraints(
    fitresult: Mapping[str, Any],
    prefit: bool = False,
    asym: bool = False,
    keep_nuisances: Optional[str | Sequence[str]] = None,
    exclude_nuisances: Optional[str | Sequence[str]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hist_name = "parms_prefit" if prefit else "parms"
    h_parms = fitresult[hist_name].get()
    labels = np.array(h_parms.axes["parms"])
    pulls = h_parms.values()
    constraints = np.sqrt(np.maximum(h_parms.variances(), 0.0))
    if asym:
        constraints = asym_constraints(fitresult, labels, constraints, prefit=prefit)
    return _filter_nuisance_data(
        labels, pulls, constraints, keep_patterns=keep_nuisances, exclude_patterns=exclude_nuisances
    )


def read_impacts_poi(
    fitresult: Mapping[str, Any],
    poi: str,
    grouped: bool = False,
    impact_type: str = "traditional",
    pulls: bool = False,
    add_total: bool = True,
    asym: bool = False,
) -> Any:
    impact_name = "impacts"
    if impact_type != "traditional":
        impact_name = f"{impact_type}_{impact_name}"
    if asym:
        impact_name += "_asym"
    if grouped:
        impact_name += "_grouped"
    h_impacts = fitresult[impact_name].get()[{"parms": poi}]
    impacts = h_impacts.values()
    labels = np.array(h_impacts.axes["impacts"])
    if add_total and "Total" not in labels:
        h_parms = fitresult["parms"].get()
        total = float(np.sqrt(max(h_parms[{"parms": poi}].variance, 0.0)))
        if impacts.ndim == 2:
            impacts = np.append(impacts, [[-total, total]], axis=0)
        else:
            impacts = np.append(impacts, total)
        labels = np.append(labels, "Total")
    if pulls:
        pulls_labels, p_post, c_post = get_pulls_and_constraints(fitresult, asym=asym and impact_type == "traditional")
        _, p_pre, c_pre = get_pulls_and_constraints(fitresult, asym=asym and impact_type == "traditional", prefit=True)
        if len(pulls_labels) != len(labels):
            mask = [l in labels for l in pulls_labels]
            p_post, p_pre = p_post[mask], p_pre[mask]
            c_post, c_pre = c_post[mask], c_pre[mask]
        return p_post, p_pre, c_post, c_pre, impacts, labels
    return impacts, labels


def get_postfit_hist_cov(
    fitresult: Mapping[str, Any], mapping: str = "BaseMapping", channels: Optional[Sequence[str]] = None
) -> tuple[list[Any], np.ndarray, list[str]]:
    result = fitresult.get("mappings", fitresult.get("physics_models", {}))
    if mapping not in result:
        raise IOError(f"{mapping} not found in fitresults, available mappings are {list(result.keys())}")
    m = result[mapping]
    cov = m["hist_postfit_inclusive_cov"].get().values()
    if channels is not None:
        found = [c for c in m["channels"].keys() if c in channels]
        if list(channels) != list(found):
            raise RuntimeError(f"Channel mismatch: requested {channels}, found {found}")
        h_data = [m["channels"][c]["hist_postfit_inclusive"].get() for c in channels]
        ch_idxs = [i for i, c in enumerate(m["channels"].keys()) if c in channels]
        stops = np.cumsum([len(c["hist_postfit_inclusive"].get().values().flatten()) for c in m["channels"].values()])
        starts = np.array([0, *stops[:-1]])
        idxs = np.concatenate([np.arange(starts[i], stops[i]) for i in ch_idxs])
        cov = cov[np.ix_(idxs, idxs)]
        return h_data, cov, found
    found = list(m["channels"].keys())
    h_data = [c["hist_postfit_inclusive"].get() for c in m["channels"].values()]
    return h_data, cov, found


def _is_hist_spec(obj: Any) -> bool:
    return isinstance(obj, Mapping) and bool(obj.get("__hist_spec__", False))


def _to_hist_axis(ax: Any) -> Any:
    """Convert a `SimpleAxis` or axis descriptor dict to a real `hist.axis.*` object."""
    import hist  # type: ignore[import-not-found]

    if isinstance(ax, Mapping):
        kind = str(ax.get("kind", "str"))
        name = str(ax.get("name", ""))
        if kind == "str":
            return hist.axis.StrCategory([str(x) for x in ax["labels"]], name=name)
        if kind == "int":
            return hist.axis.Integer(
                int(ax["start"]),
                int(ax["stop"]),
                name=name,
                underflow=bool(ax.get("underflow", False)),
                overflow=bool(ax.get("overflow", False)),
            )
        if kind == "regular":
            return hist.axis.Regular(
                int(ax["bins"]),
                float(ax["start"]),
                float(ax["stop"]),
                name=name,
                underflow=bool(ax.get("underflow", False)),
                overflow=bool(ax.get("overflow", False)),
            )
        return hist.axis.Variable(
            np.asarray(ax["edges"], dtype=np.float64),
            name=name,
            underflow=bool(ax.get("underflow", False)),
            overflow=bool(ax.get("overflow", False)),
        )

    # Already a real hist/boost_histogram axis?
    if not hasattr(ax, "categories") and hasattr(ax, "traits") and type(ax).__module__.startswith(("hist", "boost_histogram")):
        return ax

    name = str(getattr(ax, "name", ""))
    cats = getattr(ax, "categories", None)
    if cats is not None:
        return hist.axis.StrCategory([str(x) for x in cats], name=name)
    edges = np.asarray(ax.edges, dtype=np.float64)
    traits = getattr(ax, "traits", None)
    uf = bool(getattr(traits, "underflow", False)) if traits is not None else False
    of = bool(getattr(traits, "overflow", False)) if traits is not None else False
    return hist.axis.Variable(edges, name=name, underflow=uf, overflow=of)


def _axis_labels_and_edges(ax: Any) -> tuple[str, list[str], Optional[np.ndarray]]:
    """Return `(name, string_labels, optional_edges)` for fallback pure-h5py serialization."""
    if isinstance(ax, Mapping):
        name = str(ax.get("name", ""))
        kind = str(ax.get("kind", "str"))
        if kind == "str":
            return name, [str(x) for x in ax["labels"]], None
        if kind == "int":
            start, stop = int(ax["start"]), int(ax["stop"])
            edges = np.arange(start, stop + 1, dtype=np.float64)
            return name, [str(i) for i in range(start, stop)], edges
        if kind == "regular":
            edges = np.linspace(float(ax["start"]), float(ax["stop"]), int(ax["bins"]) + 1, dtype=np.float64)
            return name, [str(i) for i in range(int(ax["bins"]))], edges
        edges = np.asarray(ax["edges"], dtype=np.float64)
        return name, [str(i) for i in range(max(0, edges.size - 1))], edges

    name = str(getattr(ax, "name", ""))
    cats = getattr(ax, "categories", None)
    if cats is not None:
        return name, [str(x) for x in cats], None
    if hasattr(ax, "edges"):
        edges = np.asarray(ax.edges, dtype=np.float64)
        return name, [str(i) for i in range(max(0, edges.size - 1))], edges
    # Fallback for hist.axis.StrCategory when hist is installed
    try:
        lbls = [str(x) for x in ax]
        return name, lbls, None
    except Exception:
        size = int(getattr(ax, "size", 0))
        return name, [str(i) for i in range(size)], None


def _build_wums_hist_proxy(spec: Mapping[str, Any]) -> Any:
    import hist  # type: ignore[import-not-found]
    from wums import ioutils  # type: ignore[import-not-found]

    axes = [_to_hist_axis(a) for a in spec["axes"]]
    vals = np.asarray(spec["values"], dtype=np.float64)
    variances = None if spec.get("variances") is None else np.asarray(spec["variances"], dtype=np.float64)
    flow = bool(spec.get("flow", False))
    storage_type = hist.storage.Weight() if variances is not None else hist.storage.Double()
    h = hist.Hist(*axes, storage=storage_type, name=str(spec["name"]), label=spec.get("label"))

    if flow:
        shape = [len(a) if isinstance(a, hist.axis.StrCategory) else a.extent for a in h.axes]
        vals_r = vals.reshape(shape)
        var_r = None if variances is None else variances.reshape(shape)
        for i, a in enumerate(h.axes):
            if isinstance(a, hist.axis.StrCategory):
                pad_shape = list(vals_r.shape)
                pad_shape[i] = 1
                vals_r = np.concatenate([vals_r, np.ones(pad_shape, dtype=vals_r.dtype)], axis=i)
                if var_r is not None:
                    var_r = np.concatenate([var_r, np.ones(pad_shape, dtype=var_r.dtype)], axis=i)
        h.values(flow=True)[...] = vals_r
        if var_r is not None:
            h.variances(flow=True)[...] = var_r
    else:
        h.values()[...] = vals.reshape(h.shape)
        if variances is not None:
            h.variances()[...] = variances.reshape(h.shape)
    return ioutils.H5PickleProxy(h)


def _convert_tree_for_wums(obj: Any) -> Any:
    if _is_hist_spec(obj):
        return _build_wums_hist_proxy(obj)
    if isinstance(obj, Mapping):
        return {str(k): _convert_tree_for_wums(v) for k, v in obj.items()}
    return obj


def write_fitresults_hdf5(
    out_path: str | Path,
    results_by_key: Mapping[str, Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Write multi-result `fitresults.hdf5` (`results`, `results_asimov`, etc.) in exact upstream schema."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import hist  # type: ignore[import-not-found]
        from wums import ioutils  # type: ignore[import-not-found]

        has_wums_hist = True
    except ImportError:
        has_wums_hist = False

    out_meta = dict(meta)
    if "meta_info" not in out_meta or not isinstance(out_meta["meta_info"], Mapping):
        out_meta["meta_info"] = make_meta_info_dict()
    if "meta_info_input" not in out_meta or out_meta["meta_info_input"] is None:
        out_meta["meta_info_input"] = {}
    for k in ("pois", "signals", "nois", "procs", "systs", "systgroups"):
        if k in out_meta:
            out_meta[k] = np.asarray(out_meta[k], dtype=str)

    if has_wums_hist:
        with h5py.File(str(path), "w") as hf:
            for res_key, r in results_by_key.items():
                all_names = [str(x) for x in r["param_names"]]
                pois = [str(x) for x in r.get("poi_names", [])]
                target_names = [str(x) for x in r.get("impact_target_names", pois)]
                systs = [str(x) for x in r.get("syst_names", [])]
                params = np.asarray(r["params"], dtype=np.float64)
                post_var = np.asarray(r["variances"], dtype=np.float64)
                init_p = np.asarray(r["prefit_params"], dtype=np.float64)
                pre_var = np.asarray(r["prefit_variances"], dtype=np.float64)

                ax_p = hist.axis.StrCategory(all_names, name="parms")
                h_p = hist.Hist(ax_p, storage=hist.storage.Weight(), name="parms")
                h_p.values()[...] = params
                h_p.variances()[...] = post_var

                h_pre = hist.Hist(ax_p, storage=hist.storage.Weight(), name="parms_prefit")
                h_pre.values()[...] = init_p
                h_pre.variances()[...] = pre_var

                res_obj: dict[str, Any] = {
                    "parms": ioutils.H5PickleProxy(h_p),
                    "parms_prefit": ioutils.H5PickleProxy(h_pre),
                    "nllvalfull": float(r["nllvalfull"]),
                    "nllvalreduced": float(r["nllvalreduced"]),
                    "edmval": float(r["edmval"]),
                    "status": int(r["status"]),
                    "covstatus": int(r["covstatus"]),
                }
                if r.get("cov") is not None:
                    cov = np.asarray(r["cov"], dtype=np.float64)
                    h_cov = hist.Hist(
                        hist.axis.StrCategory(all_names, name="parms_x"),
                        hist.axis.StrCategory(all_names, name="parms_y"),
                        storage=hist.storage.Double(),
                        name="cov",
                    )
                    h_cov.values()[...] = cov
                    res_obj["cov"] = ioutils.H5PickleProxy(h_cov)

                for mat_key, labels_key, hname in (
                    ("impacts", "impact_labels", "impacts"),
                    ("impacts_grouped", "impact_group_labels", "impacts_grouped"),
                    ("global_impacts", "global_impact_labels", "global_impacts"),
                    ("global_impacts_grouped", "global_impact_group_labels", "global_impacts_grouped"),
                    ("gaussian_global_impacts", "gaussian_global_impact_labels", "gaussian_global_impacts"),
                    (
                        "gaussian_global_impacts_grouped",
                        "gaussian_global_impact_group_labels",
                        "gaussian_global_impacts_grouped",
                    ),
                ):
                    if r.get(mat_key) is not None and len(target_names) > 0:
                        mat = np.asarray(r[mat_key], dtype=np.float64)
                        lbls = [str(x) for x in r.get(labels_key, systs)]
                        if mat.shape == (len(target_names), len(lbls)):
                            h_m = hist.Hist(
                                hist.axis.StrCategory(target_names, name="parms"),
                                hist.axis.StrCategory(lbls, name="impacts"),
                                storage=hist.storage.Double(),
                                name=hname,
                            )
                            h_m.values()[...] = mat
                            res_obj[hname] = ioutils.H5PickleProxy(h_m)

                if r.get("mappings"):
                    res_obj["mappings"] = _convert_tree_for_wums(r["mappings"])

                for hspec_key in ("step_tau", "step_lcurve", "best_tau", "best_lcurve"):
                    if r.get(hspec_key) is not None:
                        res_obj[hspec_key] = _convert_tree_for_wums(r[hspec_key])

                for extra in (
                    "chi2",
                    "ndf",
                    "significance",
                    "scans",
                    "limits",
                    "saturated_tests",
                    "minimizer_status",
                    "minimizer_result",
                ):
                    if extra in r and r[extra] is not None:
                        res_obj[extra] = r[extra]

                ioutils.pickle_dump_h5py(str(res_key), res_obj, hf)
            ioutils.pickle_dump_h5py("meta", out_meta, hf)
        return {"format": "wums_hist", "path": str(path)}

    logger.warning(
        "Package 'wums' (and/or 'hist') is not installed; writing pure-h5py fallback "
        "format to %s. Upstream rabbit plotting scripts (e.g. rabbit_plot_*.py) "
        "require wums-formatted HDF5 output; install 'wums' and 'hist' for full "
        "upstream plotting compatibility.",
        path,
    )

    vlen_str = h5py.special_dtype(vlen=str)

    def _write_hist_spec_group(parent: h5py.Group, name: str, spec: Mapping[str, Any]) -> None:
        gh = parent.create_group(str(name))
        axis_names: list[str] = []
        for idx_a, ax in enumerate(spec["axes"]):
            aname, lbls, edges = _axis_labels_and_edges(ax)
            if not aname:
                aname = f"axis_{idx_a}"
            axis_names.append(aname)
            gh.create_dataset(
                f"axes_{aname}",
                data=np.array(lbls, dtype=object),
                dtype=vlen_str,
            )
            if edges is not None:
                gh.create_dataset(f"edges_{aname}", data=np.asarray(edges, dtype=np.float64))
        gh.attrs["axis_names"] = axis_names
        if spec.get("label") is not None:
            gh.attrs["label"] = str(spec["label"])
        gh.create_dataset("values", data=np.asarray(spec["values"], dtype=np.float64))
        if spec.get("variances") is not None:
            gh.create_dataset("variances", data=np.asarray(spec["variances"], dtype=np.float64))

    def _write_dict_group(parent: h5py.Group, name: str, data: Mapping[str, Any]) -> None:
        if _is_hist_spec(data):
            _write_hist_spec_group(parent, name, data)
            return
        sub = parent.create_group(str(name))
        for k, v in data.items():
            if v is None:
                continue
            key_s = str(k)
            if _is_hist_spec(v):
                _write_hist_spec_group(sub, key_s, v)
            elif isinstance(v, Mapping):
                _write_dict_group(sub, key_s, v)
            elif isinstance(v, (bool, np.bool_)):
                sub.attrs[key_s] = bool(v)
            elif isinstance(v, (int, np.integer)):
                sub.attrs[key_s] = int(v)
            elif isinstance(v, (float, np.floating)):
                sub.attrs[key_s] = float(v)
            elif isinstance(v, bytes):
                sub.attrs[key_s] = v.decode("utf-8", errors="replace")
            elif isinstance(v, str):
                sub.attrs[key_s] = v
            elif isinstance(v, (list, tuple, np.ndarray)):
                try:
                    arr = np.asarray(v)
                except ValueError:
                    sub.attrs[key_s] = json.dumps(_sanitize_meta_value(v))
                    continue
                if arr.dtype.kind in ("U", "S", "O"):
                    flat_strs = [
                        x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x)
                        for x in arr.ravel()
                    ]
                    sub.create_dataset(
                        key_s,
                        data=np.array(flat_strs, dtype=object),
                        dtype=vlen_str,
                    )
                else:
                    sub.create_dataset(key_s, data=arr)
            else:
                sub.attrs[key_s] = str(v)

    with h5py.File(str(path), "w") as hf:
        hf.attrs["engine"] = str(out_meta.get("engine", "rabbit_jax"))
        for res_key, r in results_by_key.items():
            g = hf.create_group(str(res_key))
            g.attrs["nllvalfull"] = float(r["nllvalfull"])
            g.attrs["nllvalreduced"] = float(r["nllvalreduced"])
            g.attrs["edmval"] = float(r["edmval"])
            g.attrs["status"] = int(r["status"])
            g.attrs["covstatus"] = int(r["covstatus"])

            all_names = [str(x) for x in r["param_names"]]
            pois = [str(x) for x in r.get("poi_names", [])]
            target_names = [str(x) for x in r.get("impact_target_names", pois)]
            systs = [str(x) for x in r.get("syst_names", [])]

            gp = g.create_group("parms")
            gp.create_dataset("axes_parms", data=np.array(all_names, dtype=object), dtype=vlen_str)
            gp.create_dataset("values", data=np.asarray(r["params"], dtype=np.float64))
            gp.create_dataset("variances", data=np.asarray(r["variances"], dtype=np.float64))

            gpre = g.create_group("parms_prefit")
            gpre.create_dataset("axes_parms", data=np.array(all_names, dtype=object), dtype=vlen_str)
            gpre.create_dataset("values", data=np.asarray(r["prefit_params"], dtype=np.float64))
            gpre.create_dataset("variances", data=np.asarray(r["prefit_variances"], dtype=np.float64))

            if r.get("cov") is not None:
                gc = g.create_group("cov")
                gc.create_dataset("axes_parms_x", data=np.array(all_names, dtype=object), dtype=vlen_str)
                gc.create_dataset("axes_parms_y", data=np.array(all_names, dtype=object), dtype=vlen_str)
                gc.create_dataset("values", data=np.asarray(r["cov"], dtype=np.float64))

            for mat_key, labels_key, hname in (
                ("impacts", "impact_labels", "impacts"),
                ("impacts_grouped", "impact_group_labels", "impacts_grouped"),
                ("global_impacts", "global_impact_labels", "global_impacts"),
                ("global_impacts_grouped", "global_impact_group_labels", "global_impacts_grouped"),
                ("gaussian_global_impacts", "gaussian_global_impact_labels", "gaussian_global_impacts"),
                (
                    "gaussian_global_impacts_grouped",
                    "gaussian_global_impact_group_labels",
                    "gaussian_global_impacts_grouped",
                ),
            ):
                if r.get(mat_key) is not None and len(target_names) > 0:
                    mat = np.asarray(r[mat_key], dtype=np.float64)
                    lbls = [str(x) for x in r.get(labels_key, systs)]
                    if mat.shape == (len(target_names), len(lbls)):
                        gm = g.create_group(hname)
                        gm.attrs["axis_names"] = ["parms", "impacts"]
                        gm.create_dataset("axes_parms", data=np.array(target_names, dtype=object), dtype=vlen_str)
                        gm.create_dataset("axes_impacts", data=np.array(lbls, dtype=object), dtype=vlen_str)
                        gm.create_dataset("values", data=mat)

            if r.get("mappings"):
                _write_dict_group(g, "mappings", r["mappings"])

            for hspec_key in ("step_tau", "step_lcurve", "best_tau", "best_lcurve"):
                if r.get(hspec_key) is not None:
                    _write_hist_spec_group(g, hspec_key, r[hspec_key])

            if r.get("chi2") is not None:
                g.attrs["chi2"] = float(r["chi2"])
                g.attrs["ndf"] = int(r.get("ndf", 0))
            if r.get("significance"):
                gs = g.create_group("significance")
                for pk, sv in r["significance"].items():
                    z_val = sv.get("Z", sv.get("z_value", 0.0)) if isinstance(sv, dict) else sv
                    gs.attrs[str(pk)] = float(z_val)
            if r.get("scans"):
                gsc = g.create_group("scans")
                for pk, sd in r["scans"].items():
                    sub = gsc.create_group(str(pk))
                    sub.create_dataset("grid", data=np.asarray(sd["grid"], dtype=np.float64))
                    sub.create_dataset("delta_2nll", data=np.asarray(sd["delta_2nll"], dtype=np.float64))
            for min_key in ("minimizer_status", "minimizer_result"):
                mv = r.get(min_key)
                if isinstance(mv, Mapping):
                    _write_dict_group(g, min_key, mv)
                elif mv is not None:
                    g.attrs[min_key] = mv

        gm = hf.create_group("meta")
        for k, v in out_meta.items():
            if v is None:
                continue
            key_s = str(k)
            if isinstance(v, Mapping):
                _write_dict_group(gm, key_s, v)
            elif isinstance(v, (bool, np.bool_)):
                gm.attrs[key_s] = bool(v)
            elif isinstance(v, (str, int, float, np.number)):
                gm.attrs[key_s] = v
            elif isinstance(v, (list, tuple, np.ndarray)):
                try:
                    arr = np.asarray(v)
                except ValueError:
                    gm.attrs[key_s] = json.dumps(_sanitize_meta_value(v))
                    continue
                if arr.dtype.kind in ("U", "S", "O"):
                    gm.create_dataset(
                        key_s,
                        data=np.array(
                            [x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x) for x in arr.ravel()],
                            dtype=object,
                        ),
                        dtype=vlen_str,
                    )
                else:
                    gm.create_dataset(key_s, data=arr)
            else:
                gm.attrs[key_s] = str(v)
    return {"format": "h5py_fallback", "path": str(path)}
