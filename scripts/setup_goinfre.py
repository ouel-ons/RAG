"""Install heavy project assets on 42's goinfre without changing shell profiles."""
import argparse
import getpass
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def setup(root: Path, repo: Path) -> Path:
    """Prepare isolated storage, migrate caches/data, and install locked packages."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'Storage root does not exist: {root}')
    identity = hashlib.sha256(str(repo).encode()).hexdigest()[:8]
    storage = root / f'rag-against-the-machine-{identity}'
    mappings = {'.venv': storage / 'venv', '.cache': storage / 'cache',
                'data': storage / 'data'}
    # Inspect every destination before moving anything. Virtual environments
    # contain absolute paths and must be recreated rather than relocated.
    for name, target in mappings.items():
        local = repo / name
        if local.is_symlink():
            if local.resolve() != target:
                raise ValueError(f'{local} already links elsewhere; preserve it first')
        elif local.exists():
            if not local.is_dir():
                raise ValueError(f'{local} is not a directory')
            if name == '.venv':
                raise ValueError('Existing .venv cannot be relocated safely. '
                                 'Rename it to .venv.backup, then rerun; '
                                 'remove the backup after verifying the new '
                                 'environment.')
            if target.exists():
                raise ValueError(f'Both {local} and {target} exist; '
                                 'merge them manually')
    uv = shutil.which('uv')
    if uv is None:
        raise ValueError('uv is required. Install it using the official instructions '
                         'in README.md (the goinfre section).')
    storage.mkdir(parents=True, exist_ok=True)
    for name in ('.cache', 'data'):
        local, target = repo / name, mappings[name]
        if local.exists() and not local.is_symlink():
            shutil.move(str(local), str(target))
        target.mkdir(parents=True, exist_ok=True)
        if not local.is_symlink():
            local.symlink_to(target, target_is_directory=True)
    variables = {
        'UV_PROJECT_ENVIRONMENT': str(mappings['.venv']),
        'UV_CACHE_DIR': str(mappings['.cache'] / 'uv'),
        'UV_PYTHON_INSTALL_DIR': str(storage / 'python'),
        'UV_TOOL_DIR': str(storage / 'uv-tools'),
        'UV_TOOL_BIN_DIR': str(storage / 'bin'),
        'UV_LINK_MODE': 'copy',
        'HF_HOME': str(mappings['.cache'] / 'huggingface'),
        'HF_HUB_CACHE': str(mappings['.cache'] / 'huggingface/hub'),
        'SENTENCE_TRANSFORMERS_HOME': str(mappings['.cache'] / 'sentence-transformers'),
        'TORCH_HOME': str(mappings['.cache'] / 'torch'),
        'XDG_CACHE_HOME': str(mappings['.cache']),
        'PIP_CACHE_DIR': str(mappings['.cache'] / 'pip'),
        'TMPDIR': str(storage / 'tmp'),
    }
    Path(variables['TMPDIR']).mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.update(variables)
    env_file = repo / '.goinfre.env'
    env_file.write_text('# Generated local configuration; source in each new shell.\n' +
                        ''.join(f'export {k}={shlex.quote(v)}\n'
                                for k, v in variables.items()))
    if not mappings['.venv'].is_dir():
        subprocess.run([uv, 'venv', str(mappings['.venv'])],
                       cwd=repo, env=environment, check=True)
    if not (repo / '.venv').is_symlink():
        (repo / '.venv').symlink_to(mappings['.venv'], target_is_directory=True)
    subprocess.run([uv, 'sync', '--frozen'], cwd=repo, env=environment, check=True)
    print(f'Installed in {storage}\nRun: source {shlex.quote(str(env_file))}')
    return storage


def main() -> None:
    """Select campus storage and report actionable errors without tracebacks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path('/goinfre') / getpass.getuser(),
                        help='Personal storage directory (default /goinfre/$USER)')
    args = parser.parse_args()
    try:
        setup(args.root, Path(__file__).resolve().parents[1])
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'goinfre setup failed: {exc}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
