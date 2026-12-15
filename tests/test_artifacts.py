"""Integrity and validation tests for the curated experiment artifacts."""
import hashlib
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    return importlib.import_module('verify_artifacts')


@pytest.fixture
def artifact_repository(tmp_path):
    root = tmp_path

    (root / 'configs').mkdir()
    (root / 'results').mkdir()
    (root / 'figures').mkdir()

    relative = 'results/example.csv'
    payload = b'ID,F1\nCLPF,0.75\n'

    (root / relative).write_bytes(payload)

    manifest = {
        'schema_version': 1,
        'description': 'Synthetic artifact inventory',
        'hash_algorithm': 'sha256',
        'scope': ['results/', 'figures/'],
        'artifact_count': 1,
        'file_type_counts': {'.csv': 1},
        'total_size_bytes': len(payload),
        'files': {
            relative: {
                'sha256': hashlib.sha256(payload).hexdigest(),
                'size_bytes': len(payload),
            },
        },
    }

    manifest_path = root / 'configs/artifacts.json'
    manifest_path.write_text(
        json.dumps(manifest),
        encoding='utf-8',
    )

    return root, relative, manifest


def test_repository_artifact_integrity(verifier):
    manifest = verifier.verify_artifacts(ROOT)

    assert manifest['artifact_count'] == 76
    assert manifest['total_size_bytes'] == 2422966

    assert manifest['file_type_counts'] == {
        '.csv': 50,
        '.json': 11,
        '.jsonl': 1,
        '.png': 14,
    }


def test_valid_artifact_inventory(verifier, artifact_repository):
    root, _, manifest = artifact_repository

    assert verifier.verify_artifacts(root) == manifest


@pytest.mark.parametrize('case, message', [
    ('size', 'Size mismatch'),
    ('hash', 'SHA-256 mismatch'),
    ('missing', 'Missing artifacts'),
    ('unexpected', 'Unexpected artifacts'),
    ('symlink', 'Symbolic link'),
])
def test_invalid_artifacts(
    verifier, artifact_repository, case, message
):
    root, relative, _ = artifact_repository
    path = root / relative

    if case == 'size':
        path.write_bytes(path.read_bytes() + b'\n')

    elif case == 'hash':
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])

    elif case == 'missing':
        path.unlink()

    elif case == 'unexpected':
        (root / 'results/unexpected.csv').write_text(
            'unexpected',
            encoding='utf-8',
        )

    elif case == 'symlink':
        (root / 'results/link.csv').symlink_to(path)

    with pytest.raises(ValueError, match=message):
        verifier.verify_artifacts(root)


@pytest.mark.parametrize('case, message', [
    ('version', 'Unsupported manifest version'),
    ('algorithm', 'Unsupported hash algorithm'),
    ('scope', 'Unexpected artifact scope'),
    ('count', 'Artifact count mismatch'),
    ('path', 'Invalid artifact path'),
    ('types', 'File type counts mismatch'),
    ('total_size', 'Total size mismatch'),
])
def test_invalid_artifact_manifest(
    verifier, artifact_repository, case, message
):
    root, relative, manifest = artifact_repository

    if case == 'version':
        manifest['schema_version'] = 2

    elif case == 'algorithm':
        manifest['hash_algorithm'] = 'md5'

    elif case == 'scope':
        manifest['scope'] = ['data/']

    elif case == 'count':
        manifest['artifact_count'] += 1

    elif case == 'path':
        manifest['files']['results/../example.csv'] = (
            manifest['files'].pop(relative)
        )

    elif case == 'types':
        manifest['file_type_counts'] = {'.json': 1}

    elif case == 'total_size':
        manifest['total_size_bytes'] += 1

    (root / 'configs/artifacts.json').write_text(
        json.dumps(manifest),
        encoding='utf-8',
    )

    with pytest.raises(ValueError, match=message):
        verifier.verify_artifacts(root)
