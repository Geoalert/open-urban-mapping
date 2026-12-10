"""Command line: ``roofbench download`` and ``roofbench score``."""
import argparse
import importlib
import inspect
import os
import sys

import pandas as pd


def load_model(spec: str):
    """``package.module:attr`` -> the model. A class is instantiated with no arguments."""
    module_name, sep, attr = spec.partition(':')
    if not sep or not attr:
        raise SystemExit(f'--model {spec!r}: expected package.module:attribute')
    sys.path.insert(0, os.getcwd())
    obj = importlib.import_module(module_name)
    for part in attr.split('.'):
        obj = getattr(obj, part)
    return obj() if inspect.isclass(obj) else obj


HEADLINE = ['group', 'scenes', 'pixel_IoU', 'boundary_IoU', 'object_F1', 'outline_acc_1m',
            'outline_ext_acc_1m', 'vector_F1', 'vector_IoU', 'PRS', 'prs_coverage']


def _dataset_option(parser):
    from roofbench.dataset import DATASETS, DEFAULT_DATASET
    parser.add_argument('--dataset', choices=sorted(DATASETS), default=DEFAULT_DATASET,
                        help=f'which benchmark (default: {DEFAULT_DATASET})')


def main(argv=None):
    p = argparse.ArgumentParser(prog='roofbench', description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)

    d = sub.add_parser('download', help='fetch the benchmark from Hugging Face')
    d.add_argument('--to', required=True, help='directory to put the dataset in')
    d.add_argument('--scenes', nargs='+', default=None, help='only these scenes')
    d.add_argument('--force', action='store_true', help='download files already present again')
    _dataset_option(d)

    s = sub.add_parser('score', help='score a model on the benchmark')
    s.add_argument('--model', required=True, help='package.module:attribute of the model')
    s.add_argument('--data-root', required=True, help='a copy of the dataset')
    s.add_argument('--scenes', nargs='+', default=None, help='only these scenes')
    s.add_argument('--group-by', default=None,
                   help='also pool per value of this metadata column (e.g. continent)')
    s.add_argument('--out', default='results', help='directory for the CSVs (default: results)')
    s.add_argument('--name', default=None, help='file prefix (default: the attribute name)')
    s.add_argument('--save-polygons', default=None, metavar='DIR',
                   help="write the model's polygons there, one <scene>.geojson per scene")
    _dataset_option(s)

    args = p.parse_args(argv)
    from roofbench import download, evaluate

    if args.command == 'download':
        download(args.to, args.scenes, force=args.force, dataset=args.dataset)
        print(f'done: {args.to}')
        return 0

    model = load_model(args.model)
    name = args.name or args.model.rpartition(':')[2].split('.')[-1]
    _, summary = evaluate(model, args.data_root, scenes=args.scenes, out_dir=args.out,
                          name=name, group_by=args.group_by, polygons_dir=args.save_polygons,
                          dataset=args.dataset)
    cols = [c for c in HEADLINE if c in summary.columns]
    with pd.option_context('display.width', 200, 'display.max_columns', None,
                           'display.float_format', '{:.3f}'.format):
        print()
        print(summary[cols].to_string(index=False))
    print(f'\nWrote {name}_scenes.csv, {name}_summary.csv and {name}_run.json to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
