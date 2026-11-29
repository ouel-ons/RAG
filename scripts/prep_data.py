"""Prepare the subject archives without downloading or installing vLLM."""
import shutil
from pathlib import Path
from zipfile import ZipFile


def unpack(archive: Path, destination: Path, prefix: str = "") -> None:
    """Validate archive paths and CRCs, preserving existing local files."""
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError(f"corrupt ZIP: {archive}")
        for item in bundle.infolist():
            if item.is_dir() or not item.filename.startswith(prefix):
                continue
            target = (destination / item.filename[len(prefix):]).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("unsafe ZIP path")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with bundle.open(item) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)


def main() -> None:
    """Extract corpus, datasets and the Linux evaluator to ignored paths."""
    unpack(Path('zip_files/vllm-0.10.1.zip'), Path('data/raw'))
    unpack(Path('zip_files/datasets_public.zip'), Path('data/datasets'),
           'datasets_public/public/')
    unpack(Path('zip_files/moulinette.zip'), Path('data/tools'))
    tool = Path('data/tools/moulinette-ubuntu')
    tool.chmod(0o755)
    print('Prepared data/raw, data/datasets, and data/tools')


if __name__ == '__main__':
    main()
