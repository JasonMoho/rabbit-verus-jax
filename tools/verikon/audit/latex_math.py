"""Deterministic AST-to-LaTeX renderer, AD-guard extractor, and terminal Unicode math formatter."""

from __future__ import annotations

import ast
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_LATEX_SYMBOL_MAP = {
    "_PI": r"\pi",
    "_B0CONST": r"b_0",
    "_ZETA2": r"\zeta_2",
    "_ZETA3": r"\zeta_3",
    "_ZETA4": r"\zeta_4",
    "_ZETA5": r"\zeta_5",
    "_EULER_GAMMA": r"\gamma_E",
    "_LN2": r"\ln 2",
    "lam_inf": r"\lambda_\infty",
    "lam2": r"\lambda_2",
    "lam4": r"\lambda_4",
    "lam6": r"\lambda_6",
    "dlam2": r"\Delta\lambda_2",
    "lam2_f": r"\lambda_{2,f}",
    "bT": r"b_T",
    "qT": r"q_T",
    "qT_lo": r"q_{T,\mathrm{lo}}",
    "qT_hi": r"q_{T,\mathrm{hi}}",
    "mu": r"\mu",
    "mu_min": r"\mu_{\min}",
    "mu0_start": r"\mu_0",
    "as0": r"\alpha_s^0",
    "as_": r"\alpha_s",
    "asB": r"\alpha_s(\mu_B)",
    "alpha0": r"\alpha_0",
    "b0_bmax": r"b_0 / b_{\max}",
    "b0": r"\beta_0",
    "b1": r"\beta_1",
    "b2": r"\beta_2",
    "b3": r"\beta_3",
    "b4": r"\beta_4",
    "G0": r"\Gamma_0",
    "G1": r"\Gamma_1",
    "G2": r"\Gamma_2",
    "G3": r"\Gamma_3",
    "G4": r"\Gamma_4",
    "g0": r"\gamma_0",
    "g1": r"\gamma_1",
    "g2": r"\gamma_2",
    "g3": r"\gamma_3",
    "eta": r"\eta",
    "Kg": r"K_\gamma",
    "mZ": r"m_Z",
    "mW": r"m_W",
    "GZ": r"\Gamma_Z",
    "GW": r"\Gamma_W",
    "aem": r"\alpha_{\mathrm{em}}",
    "s2": r"\sin^2\theta_W",
    "softplus_s": r"s_{\mathrm{sp}}",
    "bmax": r"b_{\max}",
    "b_max": r"b_{\max}",
    "Q0": r"Q_0",
    "mH": r"m_H",
    "mt": r"m_t",
    "mb": r"m_b",
    "mc": r"m_c",
    "nf": r"n_f",
    "theta": r"\theta",
    "alpha": r"\alpha",
    "beta": r"\beta",
    "gamma": r"\gamma",
    "nu": r"\nu",
    "x0": r"x_0",
    "x_phys": r"x_{\mathrm{phys}}",
    "cw": r"w_c",
    "cw_s": r"w_{c,s}",
    "nobs": r"n_{\mathrm{obs}}",
    "nexp": r"n_{\mathrm{exp}}",
    "varnobs": r"\sigma_{\mathrm{obs}}^2",
    "kstat": r"k_{\mathrm{stat}}",
    "beta0": r"\beta_0",
    "mta": r"m_{\theta\alpha}",
    "rnorm": r"r_{\mathrm{norm}}",
    "var_tot": r"\sigma_{\mathrm{tot}}^2",
    "var_bb": r"\sigma_{\mathrm{BB}}^2",
}

# Plain-English physics symbol glossary for auto-generated equation topic legends: (meaning, units)
_SYMBOL_GLOSSARY: Dict[str, Tuple[str, str]] = {
    "x_phys": ("Constrained physical nuisance parameter", "—"),
    "x0": ("Nominal (prior mean) nuisance value", "—"),
    "cw": ("Constraint weight (inverse prior variance)", "—"),
    "cw_s": ("Subset constraint weights", "—"),
    "nu": ("Degrees of freedom ($\\nu > 0$)", "—"),
    "nobs": ("Observed bin yield", "events"),
    "nexp": ("Expected bin yield", "events"),
    "varnobs": ("Observed bin variance", "events$^2$"),
    "kstat": ("MC effective-event scale factor", "—"),
    "beta": ("Bin-by-bin MC stat scale factor", "—"),
    "beta0": ("Nominal bin-by-bin MC stat scale", "—"),
    "theta": ("Nuisance parameter vector", "—"),
    "mta": ("Asymmetric morphing vector", "—"),
    "bT": ("Transverse impact parameter", "GeV$^{-1}$"),
    "qT": ("Transverse momentum", "GeV"),
    "qT_lo": ("Lower $q_T$ bin edge", "GeV"),
    "qT_hi": ("Upper $q_T$ bin edge", "GeV"),
    "Y": ("Boson rapidity", "—"),
    "lam_inf": ("Asymptotic non-perturbative scale ($\\lambda_\\infty$)", "GeV"),
    "lam2": ("Quadratic non-perturbative parameter ($\\lambda_2$)", "GeV$^2$"),
    "lam2_f": ("Flavor-dependent $\\lambda_2$", "GeV$^2$"),
    "dlam2": ("Rapidity-dependent shift in $\\lambda_2$", "GeV$^2$"),
    "lam4": ("Quartic non-perturbative parameter ($\\lambda_4$)", "GeV$^4$"),
    "lam6": ("Sextic non-perturbative parameter ($\\lambda_6$)", "GeV$^6$"),
    "softplus_s": ("Softplus smoothing width", "GeV$^2$"),
    "bmax": ("Maximum impact parameter cutoff", "GeV$^{-1}$"),
    "b_max": ("Maximum impact parameter cutoff", "GeV$^{-1}$"),
    "mu": ("Renormalization / factorization scale", "GeV"),
    "mu_min": ("Minimum evolution scale", "GeV"),
    "mu0_start": ("Initial evolution scale", "GeV"),
    "Q0": ("Reference hard scale", "GeV"),
    "as_": ("Strong coupling $\\alpha_s(\\mu)$", "—"),
    "as0": ("Initial strong coupling $\\alpha_s(\\mu_0)$", "—"),
    "asB": ("Strong coupling at beam scale $\\alpha_s(\\mu_B)$", "—"),
    "alpha0": ("Reference coupling $\\alpha_0$", "—"),
    "aem": ("Electromagnetic coupling $\\alpha_{\\mathrm{em}}$", "—"),
    "s2": ("Weak mixing angle $\\sin^2\\theta_W$", "—"),
    "mZ": ("$Z$-boson mass", "GeV"),
    "mW": ("$W$-boson mass", "GeV"),
    "mH": ("Higgs-boson mass", "GeV"),
    "mt": ("Top-quark mass", "GeV"),
    "mb": ("Bottom-quark mass", "GeV"),
    "mc": ("Charm-quark mass", "GeV"),
    "GZ": ("$Z$-boson decay width", "GeV"),
    "GW": ("$W$-boson decay width", "GeV"),
    "nf": ("Number of active quark flavors", "—"),
    "b0": ("1-loop QCD $\\beta$-function coefficient (or $2 e^{-\\gamma_E}$)", "—"),
    "b1": ("2-loop QCD $\\beta$-function coefficient", "—"),
    "b2": ("3-loop QCD $\\beta$-function coefficient", "—"),
    "G0": ("1-loop cusp anomalous dimension", "—"),
    "G1": ("2-loop cusp anomalous dimension", "—"),
    "G2": ("3-loop cusp anomalous dimension", "—"),
    "g0": ("1-loop non-cusp anomalous dimension", "—"),
    "g1": ("2-loop non-cusp anomalous dimension", "—"),
    "eta": ("Rapidity evolution exponent", "—"),
    "Kg": ("Rapidity anomalous dimension kernel", "—"),
    "theta": ("Nuisance parameter vector", "—"),
    "nexp": ("Expected bin yield", "events"),
    "nobs": ("Observed bin count", "events"),
    "varnobs": ("Observed bin variance", "events$^2$"),
    "rnorm": ("Nominal process normalization scaling", "—"),
    "mta": ("Asymmetric morphing nuisance vector", "—"),
}


def _latex_ident(name: str) -> str:
    if name in _LATEX_SYMBOL_MAP:
        return _LATEX_SYMBOL_MAP[name]
    if "_" in name:
        base, rest = name.split("_", 1)
        rest_clean = rest.replace("_", r"\_")
        base_tex = _LATEX_SYMBOL_MAP.get(base, rf"\mathrm{{{base}}}" if len(base) >= 3 and base.isalpha() else base)
        m_sub = re.match(r"^(.*)_\{([^}]+)\}$", base_tex)
        if m_sub:
            return f"{m_sub.group(1)}_{{{m_sub.group(2)},\\,\\mathrm{{{rest_clean}}}}}"
        if "_" in base_tex:
            return f"{{{base_tex}}}_{{\\mathrm{{{rest_clean}}}}}"
        return f"{base_tex}_{{\\mathrm{{{rest_clean}}}}}"
    if len(name) >= 3 and name.isalpha():
        return rf"\mathrm{{{name}}}"
    return name


def _resolve_inline(node: ast.AST, inline_env: Dict[str, ast.AST]) -> ast.AST:
    seen: Set[str] = set()
    cur = node
    while isinstance(cur, ast.Name) and cur.id in inline_env and cur.id not in seen:
        seen.add(cur.id)
        cur = inline_env[cur.id]
    return cur


def _is_const_num(node: ast.AST, val: float) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value) == val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -float(node.operand.value) == val
    return False


def _is_leaf_expr(node: ast.AST, inline_env: Dict[str, ast.AST]) -> bool:
    r = _resolve_inline(node, inline_env)
    if isinstance(r, (ast.Constant, ast.Name)):
        return True
    if (
        isinstance(r, ast.Call)
        and isinstance(r.func, ast.Attribute)
        and r.func.attr in ("ones_like", "zeros_like")
    ):
        return True
    if isinstance(r, ast.UnaryOp) and isinstance(_resolve_inline(r.operand, inline_env), (ast.Constant, ast.Name)):
        return True
    return False


def _count_math_uses(node: ast.AST, counts: Dict[str, int]) -> None:
    """Count mathematical uses of variables, ignoring shape-only args of `ones_like`/`zeros_like`."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("ones_like", "zeros_like"):
        return
    if isinstance(node, ast.Name):
        counts[node.id] = counts.get(node.id, 0) + 1
        return
    for child in ast.iter_child_nodes(node):
        _count_math_uses(child, counts)


def _is_const_div(node: ast.AST, inline_env: Dict[str, ast.AST]) -> Optional[Tuple[ast.AST, ast.AST]]:
    r = _resolve_inline(node, inline_env)
    if isinstance(r, ast.BinOp) and isinstance(r.op, ast.Div):
        rl = _resolve_inline(r.left, inline_env)
        rr = _resolve_inline(r.right, inline_env)
        if isinstance(rl, (ast.Constant, ast.UnaryOp)) and isinstance(rr, (ast.Constant, ast.UnaryOp)):
            return rl, rr
    return None


def _is_square_of(sq: ast.AST, base: ast.AST, inline_env: Dict[str, ast.AST]) -> bool:
    rsq = _resolve_inline(sq, inline_env)
    rb = _resolve_inline(base, inline_env)
    if isinstance(rsq, ast.BinOp) and isinstance(rsq.op, ast.Mult):
        rl = _resolve_inline(rsq.left, inline_env)
        rr = _resolve_inline(rsq.right, inline_env)
        bd = ast.dump(rb)
        return ast.dump(rl) == bd and ast.dump(rr) == bd
    return False


def _format_num_latex(v: Any) -> str:
    if isinstance(v, bool):
        return r"\mathrm{true}" if v else r"\mathrm{false}"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e9:
            return str(int(v))
        return f"{v:g}"
    return str(v)


def _wrap_power_base(base: str) -> str:
    if len(base) > 2 and not (base.startswith(r"\left(") and base.endswith(r"\right)")):
        if any(ch in base for ch in ("+", "-", r"\frac", " ")):
            return rf"\left({base}\right)"
    return base


def _emit_power(base: str, exp: int) -> str:
    """Emit base^exp without ever producing illegal KaTeX double superscripts like b_T^2^2."""
    m = re.match(r"^(.*)\^(\d+)$", base)
    if m:
        new_exp = int(m.group(2)) * exp
        return f"{m.group(1)}^{{{new_exp}}}" if new_exp > 9 else f"{m.group(1)}^{new_exp}"
    m2 = re.match(r"^(.*)\^\{(\d+)\}$", base)
    if m2:
        new_exp = int(m2.group(2)) * exp
        return f"{m2.group(1)}^{{{new_exp}}}" if new_exp > 9 else f"{m2.group(1)}^{new_exp}"
    if "^" in base and not (base.startswith(r"\left(") and base.endswith(r"\right)")):
        base = rf"\left({base}\right)"
    else:
        base = _wrap_power_base(base)
    return f"{base}^{{{exp}}}" if exp > 9 else f"{base}^{exp}"


def _ast_to_latex(
    node: ast.AST,
    inline_env: Dict[str, ast.AST],
    alias_env: Dict[str, str],
    prec: int = 0,
    known_conds: Optional[Dict[str, bool]] = None,
    guards_out: Optional[List[str]] = None,
) -> str:
    """Render a Python SSA AST node to clean LaTeX with precedence-aware parentheses and exact branch simplification."""
    kc = known_conds or {}
    node = _resolve_inline(node, inline_env)

    if isinstance(node, ast.Constant):
        return _format_num_latex(node.value)

    if isinstance(node, ast.Name):
        if node.id in alias_env:
            return alias_env[node.id]
        return _latex_ident(node.id)

    def _rec(n_ast: ast.AST, p: int = 0, k: Optional[Dict[str, bool]] = None, g: Optional[List[str]] = guards_out) -> str:
        return _ast_to_latex(n_ast, inline_env, alias_env, p, kc if k is None else k, g)

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            op_res = _resolve_inline(node.operand, inline_env)
            # -(exp(x) - 1) == 1 - exp(x)
            if (
                isinstance(op_res, ast.Call)
                and isinstance(op_res.func, ast.Attribute)
                and op_res.func.attr == "expm1"
                and len(op_res.args) == 1
            ):
                arg = _rec(op_res.args[0], 0)
                s = rf"1 - \exp\!\left({arg}\right)"
                return rf"\left({s}\right)" if prec > 10 else s
            inner = _rec(op_res, 30)
            if inner.startswith("-"):
                return inner[1:]
            s = f"-{inner}"
            return rf"\left({s}\right)" if prec > 20 else s
        if isinstance(node.op, ast.UAdd):
            return _rec(node.operand, prec)
        if isinstance(node.op, ast.Invert):
            inner = _rec(node.operand, 30)
            return rf"\neg\left({inner}\right)"

    if isinstance(node, (ast.List, ast.Tuple)):
        elts = ",\\; ".join(_rec(e, 0) for e in node.elts)
        return rf"\left[{elts}\right]"

    if isinstance(node, ast.Subscript):
        val_s = _rec(node.value, 40)
        sl = node.slice
        # Suppress pure NumPy/JAX broadcasting slices like `[..., None]` or `[:, None]`
        if isinstance(sl, ast.Tuple) and sl.elts and all(
            (isinstance(e, ast.Constant) and (e.value is Ellipsis or e.value is None))
            or (isinstance(e, ast.Slice) and e.lower is None and e.upper is None and e.step is None)
            for e in sl.elts
        ):
            return val_s
        if isinstance(sl, ast.Slice):
            lo = _rec(sl.lower, 0, g=None) if sl.lower else "0"
            hi = _rec(sl.upper, 0, g=None) if sl.upper else ""
            idx_s = f"{lo}:{hi}"
        elif isinstance(sl, ast.Tuple):
            idx_s = ", ".join(_rec(e, 0, g=None) for e in sl.elts)
        else:
            idx_s = _rec(sl, 0, g=None)
        return rf"{val_s}\left[{idx_s}\right]"

    if isinstance(node, ast.Attribute):
        val_s = _rec(node.value, 40)
        attr_clean = node.attr.replace("_", r"\_")
        return rf"{val_s}.\mathrm{{{attr_clean}}}"

    if isinstance(node, ast.BinOp):
        rl = _resolve_inline(node.left, inline_env)
        rr = _resolve_inline(node.right, inline_env)

        if isinstance(node.op, ast.BitAnd):
            l_s = _rec(rl, 5, g=None)
            r_s = _rec(rr, 5, g=None)
            return rf"\left({l_s} \land {r_s}\right)"
        if isinstance(node.op, ast.BitOr):
            l_s = _rec(rl, 5, g=None)
            r_s = _rec(rr, 5, g=None)
            return rf"\left({l_s} \lor {r_s}\right)"
        if isinstance(node.op, ast.MatMult):
            l_s = _rec(rl, 20)
            r_s = _rec(rr, 20)
            return f"{l_s} \\, {r_s}"

        if isinstance(node.op, ast.Mult):
            if _is_const_num(rl, 1.0):
                return _rec(rr, prec)
            if _is_const_num(rr, 1.0):
                return _rec(rl, prec)
            if _is_const_num(rl, -1.0):
                inner = _rec(rr, 30)
                s = f"-{inner}"
                return rf"\left({s}\right)" if prec > 20 else s
            # Detect x^2 * x -> x^3 and x * x^2 -> x^3
            if _is_square_of(rl, rr, inline_env):
                return _emit_power(_rec(rr, 40), 3)
            if _is_square_of(rr, rl, inline_env):
                return _emit_power(_rec(rl, 40), 3)
            # Detect x * x -> x^2 (combining nested powers so (b_T^2)^2 -> b_T^4)
            if ast.dump(rl) == ast.dump(rr):
                return _emit_power(_rec(rl, 40), 2)
            l_s = _rec(rl, 20)
            r_s = _rec(rr, 20)
            s = f"{l_s} \\cdot {r_s}"
            return rf"\left({s}\right)" if prec > 20 else s

        if isinstance(node.op, ast.Div):
            # Flatten (a/b) / c -> a / (b * c) for rational numerators like (2/5) / s_sp
            cdiv = _is_const_div(rl, inline_env)
            if cdiv is not None:
                num_s = _rec(cdiv[0], 0)
                den_a = _rec(cdiv[1], 20)
                den_b = _rec(rr, 20)
                s = rf"\frac{{{num_s}}}{{{den_a} {den_b}}}"
                return rf"\left({s}\right)" if prec > 35 else s
            l_s = _rec(rl, 0)
            r_s = _rec(rr, 0)
            if l_s.startswith("-") and " " not in l_s and "+" not in l_s[1:]:
                s = rf"-\frac{{{l_s[1:]}}}{{{r_s}}}"
            else:
                s = rf"\frac{{{l_s}}}{{{r_s}}}"
            return rf"\left({s}\right)" if prec > 35 else s

        if isinstance(node.op, ast.Add):
            if _is_const_num(rl, 0.0):
                return _rec(rr, prec)
            if _is_const_num(rr, 0.0):
                return _rec(rl, prec)
            l_s = _rec(rl, 10)
            r_s = _rec(rr, 10)
            s = f"{l_s} - {r_s[1:]}" if r_s.startswith("-") else f"{l_s} + {r_s}"
            return rf"\left({s}\right)" if prec > 10 else s

        if isinstance(node.op, ast.Sub):
            if _is_const_num(rr, 0.0):
                return _rec(rl, prec)
            l_s = _rec(rl, 10)
            r_s = _rec(rr, 15)
            s = f"{l_s} - {r_s}"
            return rf"\left({s}\right)" if prec > 10 else s

        if isinstance(node.op, ast.Pow):
            l_s = _rec(rl, 40)
            r_s = _rec(rr, 0)
            if "^" in l_s and not (l_s.startswith(r"\left(") and l_s.endswith(r"\right)")):
                l_s = rf"\left({l_s}\right)"
            else:
                l_s = _wrap_power_base(l_s)
            return f"{l_s}^{{{r_s}}}"

    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op_map = {
            ast.Eq: "=", ast.NotEq: r"\neq", ast.Lt: "<",
            ast.LtE: r"\le", ast.Gt: ">", ast.GtE: r"\ge",
        }
        op_tex = op_map.get(type(node.ops[0]), "?")
        l_s = _ast_to_latex(node.left, inline_env, alias_env, 0, kc)
        r_s = _ast_to_latex(node.comparators[0], inline_env, alias_env, 0, kc)
        return f"{l_s} {op_tex} {r_s}"

    if isinstance(node, ast.Call):
        fn_name = ""
        if isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            fn_name = node.func.id

        # Exact branch-condition propagation for `where(cond, then, else)` (including `~cond`)
        if fn_name == "where" and len(node.args) == 3:
            cond_res = _resolve_inline(node.args[0], inline_env)
            negated = False
            base_cond = cond_res
            if isinstance(cond_res, ast.UnaryOp) and isinstance(cond_res.op, ast.Invert):
                negated = True
                base_cond = _resolve_inline(cond_res.operand, inline_env)
            cond_key = ast.dump(base_cond)
            if cond_key in kc:
                truth = (not kc[cond_key]) if negated else kc[cond_key]
                branch = node.args[1] if truth else node.args[2]
                return _ast_to_latex(branch, inline_env, alias_env, prec, kc, guards_out)
            c_tex = _ast_to_latex(cond_res, inline_env, alias_env, 0, kc, None)
            kc_t = {**kc, cond_key: (not negated)}
            kc_f = {**kc, cond_key: negated}

            # Separate pure AD/singularity safety guards (e.g. `where(nu > 0, expr, 0)` or `where(t == 0, 0, sqrt(t))`)
            # from true piecewise physics models so physicists see clean textbook equations + explicit guard notes.
            def _is_scalar_guard_const(n_ast: ast.AST) -> Optional[str]:
                r = _resolve_inline(n_ast, inline_env)
                if isinstance(r, ast.Constant) and isinstance(r.value, (int, float)) and not isinstance(r.value, bool):
                    return _format_num_latex(r.value)
                if isinstance(r, ast.Call) and isinstance(r.func, ast.Attribute) and r.func.attr in ("zeros_like", "ones_like"):
                    return "0" if r.func.attr == "zeros_like" else "1"
                return None

            if (
                guards_out is not None
                and isinstance(cond_res, ast.Compare)
                and len(cond_res.ops) == 1
                and len(cond_res.comparators) == 1
                and _is_const_num(_resolve_inline(cond_res.comparators[0], inline_env), 0.0)
            ):
                op = cond_res.ops[0]
                lhs_tex = _ast_to_latex(cond_res.left, inline_env, alias_env, 0, kc, None)
                t_const = _is_scalar_guard_const(node.args[1])
                f_const = _is_scalar_guard_const(node.args[2])
                if isinstance(op, (ast.Gt, ast.GtE, ast.NotEq)) and f_const is not None and t_const is None:
                    neg_op = {ast.Gt: r"\le", ast.GtE: "<", ast.NotEq: "="}[type(op)]
                    t_tex = _ast_to_latex(node.args[1], inline_env, alias_env, prec, kc_t, guards_out)
                    note = f"when ${lhs_tex} {neg_op} 0$, guarded term returns ${f_const}$ (AD-safe)"
                    if note not in guards_out:
                        guards_out.append(note)
                    return t_tex
                if isinstance(op, ast.Eq) and t_const is not None and f_const is None:
                    f_tex = _ast_to_latex(node.args[2], inline_env, alias_env, prec, kc_f, guards_out)
                    note = f"when ${lhs_tex} = 0$, guarded term returns ${t_const}$ (AD-safe)"
                    if note not in guards_out:
                        guards_out.append(note)
                    return f_tex

            t_tex = _ast_to_latex(node.args[1], inline_env, alias_env, 0, kc_t, guards_out)
            f_tex = _ast_to_latex(node.args[2], inline_env, alias_env, 0, kc_f, guards_out)
            return rf"\begin{{cases}} {t_tex}, & {c_tex} \\ {f_tex}, & \text{{otherwise}} \end{{cases}}"

        # JAX `.at[idx].add(val)` scatter-add pattern
        if (
            fn_name == "add"
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Attribute)
            and node.func.value.value.attr == "at"
            and len(node.args) == 1
        ):
            idx_node = node.func.value.slice
            if isinstance(idx_node, ast.Tuple):
                idx_s = ", ".join(_ast_to_latex(e, inline_env, alias_env, 0, kc) for e in idx_node.elts)
            else:
                idx_s = _ast_to_latex(idx_node, inline_env, alias_env, 0, kc)
            val_s = _ast_to_latex(node.args[0], inline_env, alias_env, 0, kc)
            return rf"\operatorname{{scatter\_add}}\!\left({val_s} \to [{idx_s}]\right)"

        args = [_ast_to_latex(a, inline_env, alias_env, 0, kc, guards_out) for a in node.args]

        if fn_name == "int" and len(args) == 1:
            return args[0]
        if fn_name == "matmul" and len(args) == 2:
            return f"{args[0]} \\, {args[1]}"
        if fn_name == "sum" and len(args) >= 1:
            return rf"\sum \left({args[0]}\right)"
        if fn_name == "maximum" and len(args) == 2:
            return rf"\max\!\left({args[0]}, {args[1]}\right)"
        if fn_name == "minimum" and len(args) == 2:
            return rf"\min\!\left({args[0]}, {args[1]}\right)"
        if fn_name == "clip" and len(args) == 3:
            return rf"\operatorname{{clip}}\!\left({args[0]}, {args[1]}, {args[2]}\right)"
        if fn_name == "reshape" and isinstance(node.func, ast.Attribute):
            recv = _ast_to_latex(node.func.value, inline_env, alias_env, 0, kc)
            shape_s = ", ".join(args)
            return rf"\operatorname{{reshape}}\!\left({recv},\; {shape_s}\right)"
        if fn_name == "exp" and len(args) == 1:
            return rf"\exp\!\left({args[0]}\right)"
        if fn_name == "expm1" and len(args) == 1:
            return rf"\left(\exp\!\left({args[0]}\right) - 1\right)"
        if fn_name == "log" and len(args) == 1:
            return rf"\ln\!\left({args[0]}\right)"
        if fn_name == "log1p" and len(args) == 1:
            return rf"\ln\!\left(1 + {args[0]}\right)"
        if fn_name == "sqrt" and len(args) == 1:
            return rf"\sqrt{{{args[0]}}}"
        if fn_name == "square" and len(args) == 1:
            return _emit_power(args[0], 2)
        if fn_name in ("tanh", "sinh", "cosh", "sin", "cos", "tan", "arctan") and len(args) == 1:
            tex_fn = "arctan" if fn_name == "arctan" else fn_name
            return rf"\{tex_fn}\!\left({args[0]}\right)"
        if fn_name == "abs" and len(args) == 1:
            return rf"\left|{args[0]}\right|"
        if fn_name == "real" and len(args) == 1:
            return rf"\operatorname{{Re}}\!\left({args[0]}\right)"
        if fn_name == "imag" and len(args) == 1:
            return rf"\operatorname{{Im}}\!\left({args[0]}\right)"
        if fn_name == "conj" and len(args) == 1:
            return rf"\overline{{{args[0]}}}"
        if fn_name == "iscomplexobj" and len(args) == 1:
            return rf"{args[0]} \in \mathbb{{C}}"
        if fn_name in ("ones_like", "zeros_like") and len(args) == 1:
            return "1" if fn_name == "ones_like" else "0"
        if fn_name == "asarray" and len(args) >= 1:
            return args[0]
        if fn_name == "power" and len(args) == 2:
            return rf"\left({args[0]}\right)^{{{args[1]}}}"
        escaped = fn_name.replace("_", r"\_")
        arg_str = ", ".join(args)
        return rf"\mathrm{{{escaped}}}\!\left({arg_str}\right)"

    if isinstance(node, ast.IfExp):
        test_s = _ast_to_latex(node.test, inline_env, alias_env, 0, kc, guards_out)
        body_s = _ast_to_latex(node.body, inline_env, alias_env, 0, kc, guards_out)
        orelse_s = _ast_to_latex(node.orelse, inline_env, alias_env, 0, kc, guards_out)
        return rf"\begin{{cases}} {body_s}, & {test_s} \\ {orelse_s}, & \text{{otherwise}} \end{{cases}}"

    return r"\mathrm{expr}"


_EQUATION_TOPICS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Barlow–Beeston Bin-by-Bin Uncertainties", ("bb_", "solve_quad_", "gamma_full_")),
    ("Systematic Morphing & Expected Yields", ("expected_norm_", "rabbit_")),
    ("Likelihoods & Nuisance Constraints", ("poisson_", "chisq_", "covariance_", "gaussian_", "student_t_")),
    ("Parameter Impacts", ("global_impacts_",)),
    ("Non-Perturbative Models", ("np_",)),
    ("Heavy-Quark Mass Effects", ("hq_",)),
    ("QCD Running Coupling, Scales & Evolution", ("alphas_", "cusp_", "noncusp_", "gamma_", "gnu_", "dglap_", "scale_")),
    ("Fixed-Order & Matching", ("fo_", "dd_")),
    ("Jet-Veto & Higgs Cross Sections", ("ptjet_", "higgs_", "pt_")),
    ("Electroweak & QED Corrections", ("qed_", "ew_")),
    ("Soft, Beam & Special Math", ("soft_", "beam_", "kpc_", "dilog_")),
]


def _classify_equation_topic(fn_name: str) -> str:
    for topic, prefixes in _EQUATION_TOPICS:
        if any(fn_name.startswith(p) for p in prefixes):
            return topic
    return "Other Verified Formulas"


def _find_verified_kernels_and_check(root: Path) -> Tuple[Optional[Path], str]:
    """Locate Verus-emitted `_verified_kernels.py` under `root` and run `--check` if emitter exists."""
    kfiles = sorted(root.rglob("_verified_kernels.py"))
    kfiles = [p for p in kfiles if "target" not in p.parts and "build" not in p.parts]
    if not kfiles:
        return None, ""
    kpy = kfiles[0]
    emitter_status = "not checked locally (build the Verus emitter to run `--check`)"
    for cand in sorted(root.rglob("emit_*")):
        if cand.is_file() and os.access(cand, os.X_OK) and "build" in cand.parts:
            chk = subprocess.run([str(cand), "--check", str(kpy)], capture_output=True, text=True, check=False)
            if chk.returncode == 0:
                emitter_status = f"PASS (`{cand.name} --check` matched `{kpy.name}` byte-for-byte)"
            else:
                emitter_status = f"DRIFT (`{cand.name} --check` failed)"
            break
    return kpy, emitter_status


def _topic_slug(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")


def _md_anchor(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "", text.lower().replace(" ", "-"))


def _extract_kernel_equations_with_guards(
    src_text: str,
    kernel_filter: Optional[str] = None,
) -> List[Tuple[str, str, str, str, List[str], List[str]]]:
    """Parse `_verified_kernels.py` and return [(topic, fn_name, doc, latex_block, params, guards), ...]."""
    tree = ast.parse(src_text)
    entries: List[Tuple[str, str, str, str, List[str], List[str]]] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name.startswith("_"):
            continue
        if kernel_filter and kernel_filter not in node.name:
            continue

        doc = ast.get_docstring(node) or ""
        params = [a.arg for a in node.args.args]

        assigns: List[Tuple[str, ast.AST]] = []
        ret_expr: Optional[ast.AST] = None
        for st in node.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                assigns.append((st.targets[0].id, st.value))
            elif isinstance(st, ast.Return):
                ret_expr = st.value
        if ret_expr is None:
            continue

        ret_name = ret_expr.id if isinstance(ret_expr, ast.Name) else None
        use_counts: Dict[str, int] = {}
        for _, rhs in assigns:
            _count_math_uses(rhs, use_counts)
        _count_math_uses(ret_expr, use_counts)

        inline_env: Dict[str, ast.AST] = {}
        alias_env: Dict[str, str] = {}
        kept_raw: List[Tuple[str, ast.AST]] = []

        for var, rhs in assigns:
            is_trivial = isinstance(rhs, (ast.Constant, ast.Name, ast.Compare)) or (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Attribute)
                and rhs.func.attr in ("ones_like", "zeros_like", "asarray")
            ) or (
                isinstance(rhs, ast.BinOp)
                and _is_leaf_expr(rhs.left, inline_env)
                and _is_leaf_expr(rhs.right, inline_env)
            ) or (
                isinstance(rhs, ast.Call)
                and isinstance(rhs.func, ast.Attribute)
                and rhs.func.attr == "where"
                and len(rhs.args) == 3
                and _is_leaf_expr(rhs.args[1], inline_env)
                and _is_leaf_expr(rhs.args[2], inline_env)
            )
            if var == ret_name or is_trivial or use_counts.get(var, 0) <= 1:
                inline_env[var] = rhs
                continue
            placeholder = f"__T_{var}__"
            alias_env[var] = placeholder
            kept_raw.append((placeholder, rhs))

        guards: List[str] = []
        if isinstance(ret_expr, ast.Tuple):
            ret_parts = [_ast_to_latex(e, inline_env, alias_env, 0, None, guards) for e in ret_expr.elts]
            ret_tex = r"\left(" + ",\\; ".join(ret_parts) + r"\right)"
        else:
            ret_tex = _ast_to_latex(ret_expr, inline_env, alias_env, 0, None, guards)

        rendered_raw = [(ph, _ast_to_latex(rhs, inline_env, alias_env, 0, None, guards)) for ph, rhs in kept_raw]
        needed: Set[str] = set()
        for ph, _ in rendered_raw:
            if ph in ret_tex:
                needed.add(ph)
        for ph, rhs_tex in reversed(rendered_raw):
            if ph in needed:
                for cand_ph, _ in rendered_raw:
                    if cand_ph in rhs_tex:
                        needed.add(cand_ph)

        kept_filtered = [(ph, rhs_tex) for ph, rhs_tex in rendered_raw if ph in needed]
        rename: Dict[str, str] = {}
        for idx, (ph, _) in enumerate(kept_filtered, 1):
            rename[ph] = f"t_{{{idx}}}"

        def _apply_rename(s: str) -> str:
            for ph, rep in rename.items():
                s = s.replace(ph, rep)
            return s

        kept_steps_tex = [(rename[ph], _apply_rename(rhs_tex)) for ph, rhs_tex in kept_filtered]
        ret_tex = _apply_rename(ret_tex)
        clean_guards: List[str] = []
        for g in guards:
            g2 = _apply_rename(g)
            if "__T_" not in g2 and g2 not in clean_guards:
                clean_guards.append(g2)

        param_tex = ", ".join(_latex_ident(p) for p in params)
        if kept_steps_tex:
            body_lines = [r"\begin{aligned}"]
            for alias, rhs_tex in kept_steps_tex:
                body_lines.append(rf"{alias} &= {rhs_tex} \\")
            body_lines.append(rf"f({param_tex}) &= {ret_tex}")
            body_lines.append(r"\end{aligned}")
            latex_block = "$$\n" + "\n".join(body_lines) + "\n$$"
        else:
            latex_block = f"$$\nf({param_tex}) = {ret_tex}\n$$"

        entries.append((_classify_equation_topic(node.name), node.name, doc, latex_block, params, clean_guards))

    return entries


def _extract_kernel_equations_from_source(
    src_text: str,
    kernel_filter: Optional[str] = None,
) -> List[Tuple[str, str, str, str, List[str]]]:
    """Parse `_verified_kernels.py` source and return [(topic, fn_name, doc, latex_block, params), ...]."""
    return [
        (topic, fn_name, doc, latex_block, params)
        for topic, fn_name, doc, latex_block, params, _ in _extract_kernel_equations_with_guards(
            src_text, kernel_filter=kernel_filter
        )
    ]


def _group_equations_by_topic(
    entries: Sequence[Tuple[str, str, str, str, List[str]]],
) -> List[Tuple[str, List[Tuple[str, str, str, List[str]]]]]:
    by_topic: Dict[str, List[Tuple[str, str, str, List[str]]]] = {}
    for topic, fn_name, doc, latex_block, params in entries:
        by_topic.setdefault(topic, []).append((fn_name, doc, latex_block, params))
    topic_order = [t for t, _ in _EQUATION_TOPICS if t in by_topic]
    if "Other Verified Formulas" in by_topic:
        topic_order.append("Other Verified Formulas")
    return [(t, by_topic[t]) for t in topic_order]


def render_verified_kernels_latex(
    kernels_py: Path,
    *,
    kernel_filter: Optional[str] = None,
    emitter_status: str = "",
    back_link: Optional[str] = None,
) -> str:
    """Deterministically render textbook LaTeX equations from Verus-emitted `_verified_kernels.py`."""
    entries = _extract_kernel_equations_from_source(
        kernels_py.read_text(encoding="utf-8"),
        kernel_filter=kernel_filter,
    )

    out: List[str] = []
    if back_link:
        out.extend([f"[← Back to Verification Summary]({back_link})", ""])
    out.extend([
        f"# Verified Physics Equations: `{kernels_py.parent.name}`",
        "",
        f"> Generated automatically from verified code (`{kernels_py.name}`). Nothing here is hand-maintained.",
        f"> Rendered **{len(entries)}** verified physics formulas.",
    ])
    if emitter_status:
        out.append(f"> **Build byte-check:** {emitter_status}")
    out.append("")

    if len(entries) > 8 and not kernel_filter:
        grouped = _group_equations_by_topic(entries)
        out.append("## Topics")
        out.append("")
        out.append("| Topic | Formulas |")
        out.append("| :--- | :---: |")
        for t, items in grouped:
            out.append(f"| [{t}](#{_md_anchor(t)}) | {len(items)} |")
        out.append("")

        for t, items in grouped:
            out.append(f"## {t}")
            out.append("")
            out.append("<details>")
            out.append(f"<summary>Show {len(items)} formulas</summary>")
            out.append("")
            for fn_name, doc, latex_block, _ in items:
                out.append(f"### `{fn_name}`")
                if doc:
                    out.append(f"> {doc}")
                out.append("")
                out.append(latex_block)
                out.append("")
            out.append("</details>")
            out.append("")
    else:
        for _, fn_name, doc, latex_block, _ in entries:
            out.append(f"### `{fn_name}`")
            if doc:
                out.append(f"> {doc}")
            out.append("")
            out.append(latex_block)
            out.append("")

    return "\n".join(out)



def _dedup_observable_guards(guards: Sequence[str]) -> List[str]:
    """Collapse contradictory inner/outer IR guards on the same condition, keeping the outermost return value."""
    by_cond: Dict[str, str] = {}
    order: List[str] = []
    for g in guards:
        m = re.match(r"^(when\s+\$[^$]+\$),\s*(.+)$", g.strip())
        if m:
            ck = m.group(1)
            if ck not in by_cond:
                order.append(ck)
                # Keep the first (outermost observable) guard for this condition
                by_cond[ck] = g.strip().replace("guarded term returns", "returns")
        else:
            if g not in by_cond:
                order.append(g)
                by_cond[g] = g
    return [by_cond[k] for k in order]


def _latex_to_terminal_math(latex: str) -> str:
    """Convert rendered LaTeX formula block into clean, readable Unicode math for terminal output."""
    s = latex.replace("$$", "").replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "")
    s = s.replace(r"\left(", "(").replace(r"\right)", ")").replace(r"\left[", "[").replace(r"\right]", "]")
    s = s.replace(r"\left|", "|").replace(r"\right|", "|").replace(r"\!", "").replace(r"\;", " ")
    s = s.replace("&=", "=").replace(r"\\", "\n")
    s = s.replace(r"\lambda_\infty", "λ∞").replace(r"\Delta\lambda_2", "Δλ₂").replace(r"\lambda_2", "λ₂")
    s = s.replace(r"\lambda_4", "λ₄").replace(r"\lambda_6", "λ₆").replace(r"\theta", "θ").replace(r"\alpha_s", "αs")
    s = s.replace(r"b_T", "bT").replace(r"s_{\mathrm{sp}}", "s_sp").replace(r"\cdot", "·").replace(r"\le", "≤").replace(r"\ge", "≥").replace(r"\neq", "≠")
    s = re.sub(r"\\operatorname\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\(exp|tanh|sinh|cosh|sin|cos|tan|ln|sqrt|max|min)", r"\1", s)
    s = re.sub(r"t_\{(\d+)\}", r"t\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    for _ in range(5):
        s2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if s2 == s:
            break
        s = s2
    s = s.replace(r"\begin{cases}", "piecewise(").replace(r"\end{cases}", ")")
    lines = ["    " + ln.strip() for ln in s.splitlines() if ln.strip()]
    return "\n".join(lines)


