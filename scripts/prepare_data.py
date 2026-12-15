"""Prepare the frozen KoWit-24 input data or import the original notebook 01 archive."""
import argparse
import json
from pathlib import Path

from kowit_clpf.data import download_and_prepare, import_archive

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--download', action='store_true', help='Fetch pinned upstream sources')
    mode.add_argument('--archive', type=Path, help='Import a local notebook 01 ZIP')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'work')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/data.json').read_text(encoding='utf-8'))
    if args.archive:
        import_archive(args.archive, args.output_dir, config)
    else:
        download_and_prepare(args.output_dir, config)
    print(f'Data preparation checks passed: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
