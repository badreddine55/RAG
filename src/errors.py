"""Error handling shared by the CLI commands."""

import functools
import sys
from typing import Any, Callable


def handle_errors(func: Callable[..., None]) -> Callable[..., None]:
    """Turn expected errors into one readable line and exit code 1."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            func(*args, **kwargs)
        except (ValueError, OSError) as err:
            print(f"Error: {err}", file=sys.stderr)
            raise SystemExit(1) from err
        except Exception as err:
            print(
                f"Unexpected error: {type(err).__name__}: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from err

    return wrapper