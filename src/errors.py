"""Provide centralized error handling for CLI commands."""

import functools
import sys
from typing import Callable, ParamSpec

from pydantic import ValidationError


P = ParamSpec("P")


def handle_errors(
    func: Callable[P, None],
) -> Callable[P, None]:
    """Handle CLI exceptions and exit with a readable message."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        """Execute a CLI command with exception handling."""
        try:
            func(*args, **kwargs)

        except FileNotFoundError as err:
            print(
                f"Error: File not found: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None

        except PermissionError as err:
            print(
                f"Error: Permission denied: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None

        except ValidationError as err:
            print(
                f"Error: Invalid data: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None

        except (ValueError, TypeError) as err:
            print(
                f"Error: Invalid input: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None

        except OSError as err:
            print(
                f"Error: System error: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None

        except KeyboardInterrupt:
            print(
                "\nOperation cancelled.",
                file=sys.stderr,
            )
            raise SystemExit(130) from None

        except Exception as err:
            print(
                f"Unexpected error: {type(err).__name__}: {err}",
                file=sys.stderr,
            )
            raise SystemExit(1) from None

    return wrapper
