"""Verify the integrity of the curated experimental artifacts."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ('results/', 'figures/')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_artifacts(root=ROOT):
    root = Path(root).resolve()

    manifest = json.loads(
        (root / 'configs/artifacts.json').read_text(encoding='utf-8')
    )

    require(
        manifest['schema_version'] == 1,
        'Unsupported manifest version',
    )
    require(
        manifest['hash_algorithm'] == 'sha256',
        'Unsupported hash algorithm',
    )
    require(
        manifest['scope'] == list(SCOPE),
        'Unexpected artifact scope',
    )

    files = manifest['files']

    require(
        isinstance(files, dict) and files,
        'Invalid artifact inventory',
    )
    require(
        manifest['artifact_count'] == len(files),
        'Artifact count mismatch',
    )

    counts = Counter()
    total_size = 0

    for relative, entry in files.items():
        path = PurePosixPath(relative)

        require(
            not path.is_absolute()
            and '..' not in path.parts
            and path.as_posix() == relative
            and relative.startswith(SCOPE)
            and len(path.parts) >= 2,
            f'Invalid artifact path: {relative}',
        )

        require(
            type(entry['size_bytes']) is int
            and entry['size_bytes'] >= 0,
            f'Invalid artifact size: {relative}',
        )

        require(
            isinstance(entry['sha256'], str)
            and re.fullmatch(
                r'[0-9a-f]{64}', entry['sha256']
            ) is not None,
            f'Invalid SHA-256: {relative}',
        )

        counts[path.suffix] += 1
        total_size += entry['size_bytes']

    require(
        dict(counts) == manifest['file_type_counts'],
        'File type counts mismatch',
    )
    require(
        total_size == manifest['total_size_bytes'],
        'Total size mismatch',
    )

    actual = set()

    for directory in SCOPE:
        base = root / directory

        require(
            base.is_dir() and not base.is_symlink(),
            f'Invalid artifact directory: {directory}',
        )

        for path in base.rglob('*'):
            relative = path.relative_to(root).as_posix()

            require(
                not path.is_symlink(),
                f'Symbolic link: {relative}',
            )

            if path.is_dir():
                continue

            require(
                path.is_file(),
                f'Not a regular file: {relative}',
            )

            actual.add(relative)

    missing = sorted(set(files) - actual)
    unexpected = sorted(actual - set(files))

    require(not missing, f'Missing artifacts: {missing}')
    require(not unexpected, f'Unexpected artifacts: {unexpected}')

    for relative, entry in sorted(files.items()):
        raw = (root / relative).read_bytes()

        require(
            len(raw) == entry['size_bytes'],
            f'Size mismatch: {relative}',
        )

        require(
            hashlib.sha256(raw).hexdigest() == entry['sha256'],
            f'SHA-256 mismatch: {relative}',
        )

    return manifest


def main():
    try:
        manifest = verify_artifacts()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(
            f'Artifact verification failed: {exc}'
        ) from None

    count = manifest['artifact_count']

    print(f'Artifact integrity: {count}/{count} VERIFIED')
    print(f'Total size: {manifest["total_size_bytes"]} bytes')
    print('All artifact checks passed.')


if __name__ == '__main__':
    main()
