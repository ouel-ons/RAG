"""Non-crashing Fire entry point with machine-readable error reporting."""
import json
import sys
import fire
from src.cli import Pipeline


def main() -> None:
    """Run the requested command, reporting user errors without a traceback."""
    try:
        fire.Fire(Pipeline)
    except KeyboardInterrupt:
        print('Interrupted.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}),
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
