#!/usr/bin/env python3
"""Drop-in replacement for upstream `WMass/rabbit/bin/rabbit_text2hdf5.py` (ZERO TensorFlow)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from pprint import pprint
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rabbit import parsing  # noqa: E402
from rabbit.datacard_converter import DatacardConverter  # noqa: E402


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert Combine datacard and ROOT files to rabbit HDF5 format (pure-JAX / zero TF)"
    )
    parsing._add_base_args(parser)
    parsing._add_output_args(parser)
    parser.add_argument("datacard", help="Path to the datacard file")
    parser.add_argument(
        "--outname",
        default=None,
        help="output file name, if 'None' same as input datacard but with .hdf5 extension",
    )
    parser.add_argument("--sparse", default=False, action="store_true", help="Make sparse tensor")
    parser.add_argument(
        "--symmetrize",
        default=None,
        choices=[None, "conservative", "average", "linear", "quadratic"],
        type=str,
        help="Symmetrize tensor",
    )
    parser.add_argument(
        "--mass",
        type=str,
        default="125.38",
        help="Higgs boson mass to replace $MASS string in datacard",
    )
    parser.add_argument("--root", action="store_true", help="Use root to load histograms, otherwise uproot")
    parser.add_argument(
        "--rateParamKappa",
        type=float,
        default=1.01,
        help="Each rateParam becomes an unconstrained lnN nuisance theta with rate = kappa**theta",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = make_parser().parse_args(argv)
    converter = DatacardConverter(
        args.datacard,
        use_root=args.root,
        mass=args.mass,
        symmetrize=args.symmetrize,
        rate_param_kappa=args.rateParamKappa,
    )
    writer = converter.convert_to_hdf5(sparse=args.sparse)
    if args.verbose >= 3 and hasattr(converter.parser, "get_summary"):
        pprint(converter.parser.get_summary())

    directory = args.outpath
    filename = args.outname
    if filename is None:
        filename = os.path.splitext(os.path.basename(args.datacard))[0]
    if args.postfix:
        filename += f"_{args.postfix}"
    os.makedirs(directory, exist_ok=True)
    writer.write(outfolder=directory, outfilename=filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
