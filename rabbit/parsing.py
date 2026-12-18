"""Drop-in 1:1 port of upstream `WMass/rabbit/rabbit/parsing.py` (zero TensorFlow)."""

from __future__ import annotations

import argparse

from . import __backend__  # noqa: F401
from rabbit_jax.bbstat import VALID_BIN_BY_BIN_STAT_TYPES


class OptionalListAction(argparse.Action):
    """Accept `--flag` (empty list => match all) or `--flag a b ...`."""

    def __call__(self, parser, namespace, values, option_string=None):
        if values is None or len(values) == 0:
            setattr(namespace, self.dest, [".*"])
        else:
            setattr(namespace, self.dest, list(values))


def _add_base_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=3,
        choices=[0, 1, 2, 3, 4],
        help="Set verbosity level with logging, the larger the more verbose",
    )
    parser.add_argument(
        "--noColorLogger",
        action="store_true",
        help="Do not use logging with colors",
    )
    return parser


def _add_output_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "-o",
        "--outpath",
        type=str,
        default="./",
        help="Base path for output",
    )
    parser.add_argument(
        "-p",
        "--postfix",
        default=None,
        type=str,
        help="Postfix for output file name",
    )
    return parser


def add_impact_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--impactType",
        type=str,
        default="traditional",
        choices=[None, "none", "traditional", "global", "gaussian_global", "nonprofiled"],
        help="Which type of impacts to show",
    )
    parser.add_argument(
        "--asymImpacts",
        action="store_true",
        help="Read asymmetric impacts instead of symmetric impacts",
    )
    parser.add_argument(
        "-m",
        "--mapping",
        default=None,
        type=str,
        nargs="+",
        help="Mapping name",
    )
    parser.add_argument(
        "--relative",
        action="store_true",
        help="Plot relative uncertainty",
    )
    return parser


def add_style_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    choices_padding = ["auto", "lower left", "lower right", "upper left", "upper right"]
    parser.add_argument("--noEnergy", action="store_true")
    parser.add_argument("--legPos", type=str, default="upper right")
    parser.add_argument("--legSize", type=str, default="small")
    parser.add_argument("--legCols", type=int, default=2)
    parser.add_argument("--legPadding", type=str, default="auto", choices=choices_padding)
    parser.add_argument("--lowerLegPos", type=str, default="upper left")
    parser.add_argument("--lowerLegCols", type=int, default=2)
    parser.add_argument("--lowerLegPadding", type=str, default="auto", choices=choices_padding)
    parser.add_argument("--noSciy", action="store_true")
    parser.add_argument("--yscale", type=float)
    parser.add_argument("--ylim", type=float, nargs=2)
    parser.add_argument("--xlim", type=float, nargs=2)
    parser.add_argument("--rrange", type=float, nargs=2, default=[0.9, 1.1])
    parser.add_argument("--logy", action="store_true")
    parser.add_argument("--customFigureWidth", type=float, default=None)
    parser.add_argument("--xlabel", type=str, default=None)
    parser.add_argument("--ylabel", type=str, default=None)
    return parser


def _stall_rel_tol(value: str) -> float:
    fval = float(value)
    if fval < 0.0:
        raise argparse.ArgumentTypeError(f"--stallRelTol must be >= 0, got {fval}")
    return fval


def common_parser() -> argparse.ArgumentParser:
    """Exact upstream `WMass/rabbit` common fitter parser."""
    parser = argparse.ArgumentParser()
    _add_base_args(parser)
    _add_output_args(parser)

    parser.add_argument("filename", help="filename of the main hdf5 input")
    parser.add_argument("--eager", action="store_true", default=False)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--earlyStopping", default=20, type=int)
    parser.add_argument("--stallRelTol", default=0.0, type=_stall_rel_tol)
    parser.add_argument("--maxRestarts", default=-1, type=int)
    parser.add_argument(
        "--minimizerMethod",
        default="trust-krylov",
        type=str,
        choices=[
            "trust-krylov",
            "trust-exact",
            "trust-constr",
            "tf-trust-exact",
            "tf-trust-ncg",
            "tf-trust-krylov",
            "BFGS",
            "L-BFGS-B",
            "CG",
            "trust-ncg",
            "dogleg",
        ],
    )
    parser.add_argument("--nDevices", default=1, type=int)
    parser.add_argument("--devices", default=None, type=int, nargs="+")
    parser.add_argument("--precondition", action="store_true")
    parser.add_argument("--preconditionParams", default=None, type=str, nargs="+")
    parser.add_argument(
        "--preconditionBlocks",
        nargs="?",
        default="auto",
        type=str,
        choices=["auto", "expressions", "none"],
    )
    parser.add_argument("--preconditionBlockThreshold", default=0.1, type=float)
    parser.add_argument(
        "--preconditionFrom",
        default="hessian",
        type=str,
        choices=["hessian", "gaussnewton"],
    )
    parser.add_argument("--preconditionRidge", default=1e-8, type=float)
    parser.add_argument(
        "--preconditionTransform",
        default="ridge",
        type=str,
        choices=["ridge", "spectral"],
    )
    parser.add_argument("--snapshotFile", default=None, type=str)
    parser.add_argument("--snapshotInterval", default=0.0, type=float)
    parser.add_argument("--hvpBatch", default=None, type=int)
    parser.add_argument(
        "--hvpMethod",
        default="fwdrev",
        type=str,
        choices=["fwdrev", "revrev"],
    )
    parser.add_argument(
        "--jitCompile",
        default="auto",
        type=str,
        choices=["auto", "on", "off"],
    )
    parser.add_argument("--chisqFit", default=False, action="store_true")
    parser.add_argument("--chisqVariance", default=None, type=str, choices=["data", "mc"])
    parser.add_argument("--covarianceFit", default=False, action="store_true")
    parser.add_argument("--noHessian", default=False, action="store_true")
    parser.add_argument("--noEDM", default=False, action="store_true")
    parser.add_argument("--minimizerMaxiter", type=int, default=None)
    parser.add_argument("--minimizerGtol", type=float, default=None)
    parser.add_argument("--minimizerFtol", type=float, default=None)
    parser.add_argument("--minimizerXtol", type=float, default=None)
    parser.add_argument("--minimizerBarrierTol", type=float, default=None)
    parser.add_argument("--minimizerInitialBarrier", type=float, default=None)
    parser.add_argument("--minimizerInitialBarrierTol", type=float, default=None)
    parser.add_argument("--minimizerInitialTrRadius", type=float, default=None)
    parser.add_argument(
        "--minimizerWarmStart",
        choices=["auto", "on", "off"],
        default="auto",
    )
    parser.add_argument("--forceLinear", default=False, action="store_true")
    parser.add_argument("--prefitUnconstrainedNuisanceUncertainty", default=0.0, type=float)
    parser.add_argument(
        "--unblind",
        type=str,
        default=[],
        nargs="*",
        action=OptionalListAction,
    )
    parser.add_argument("--blindingGroup", type=str, default=[], nargs="*")
    parser.add_argument(
        "--blindingFrame",
        type=str,
        default="auto",
        choices=["auto", "data", "mc"],
    )
    parser.add_argument("--setConstraintMinimum", default=[], nargs=2, action="append")
    parser.add_argument("--freezeParameters", type=str, default=[], nargs="+")
    parser.add_argument("--pseudoData", default=None, type=str, nargs="*")
    parser.add_argument("-t", "--toys", default=[-1], type=int, nargs="+")
    parser.add_argument(
        "--toysSystRandomize",
        default="frequentist",
        choices=["frequentist", "bayesian", "none"],
    )
    parser.add_argument(
        "--toysDataRandomize",
        default="poisson",
        choices=["poisson", "normal", "none"],
    )
    parser.add_argument(
        "--toysDataMode",
        default="expected",
        choices=["expected", "observed"],
    )
    parser.add_argument("--toysRandomizeParameters", default=False, action="store_true")
    parser.add_argument("--seed", default=123456789, type=int)
    parser.add_argument("--expectSignal", default=None, nargs=2, action="append")
    parser.add_argument("--allowNegativeParam", default=False, action="store_true")
    parser.add_argument("--noBinByBinStat", default=False, action="store_true")
    parser.add_argument(
        "--binByBinStatType",
        default="automatic",
        choices=["automatic", *VALID_BIN_BY_BIN_STAT_TYPES],
    )
    parser.add_argument("--binByBinStatMode", default="lite", choices=["lite", "full"])
    parser.add_argument("--binByBinStatDynamic", default=False, action="store_true")
    parser.add_argument("--minBBKstat", default=0.0, type=float)
    parser.add_argument(
        "--mcStatDebias",
        default="none",
        choices=["none", "continuousM", "kfold"],
    )
    parser.add_argument(
        "--mcStatDebiasCov",
        default="sandwich",
        choices=["curvature", "sandwich", "dataPropagated"],
    )
    parser.add_argument("--mcStatFoldBound", default=0.0, type=float)
    parser.add_argument("--mcStatFoldMaxDeviation", default=0.0, type=float)
    parser.add_argument("--mcStatFoldMinKstat", default=0.0, type=float)
    parser.add_argument(
        "--mcStatFoldBoundForm",
        default="taper",
        choices=["taper", "tanh"],
    )
    parser.add_argument("--covMode", default="observed", choices=["observed", "fisher", "sandwich"])
    parser.add_argument("--paramModel", default=None, nargs="+", action="append")
    parser.add_argument("-m", "--mapping", nargs="+", action="append", default=[])
    parser.add_argument("--compositeMapping", action="store_true")
    parser.add_argument("-r", "--regularization", nargs="+", action="append", default=[])
    parser.add_argument("--constraintActiveTol", type=float, default=1e-5)
    parser.add_argument("--constraints", nargs="+", action="append", default=[])
    return parser


def plot_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    _add_base_args(parser)
    _add_output_args(parser)
    add_style_args(parser)
    parser.add_argument("infile", type=str)
    parser.add_argument("--eoscp", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--result", default=None, type=str)
    parser.add_argument("--title", default="Rabbit", type=str)
    parser.add_argument("--subtitle", default="", type=str)
    parser.add_argument("--titlePos", type=int, default=2)
    parser.add_argument("--scaleTextSize", type=float, default=1.0)
    parser.add_argument("--lumi", type=float, default=None)
    return parser


def print_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    _add_base_args(parser)
    parser.add_argument("infile", type=str)
    parser.add_argument("--result", default=None, type=str)
    return parser
