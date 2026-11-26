"""Load and validate question datasets from JSON files."""

from pathlib import Path

from pydantic import ValidationError

from .schemas import RagDataset


class DatasetLoader:
    """Read dataset files and turn failures into clean errors."""

    @staticmethod
    def load_dataset(path: str) -> RagDataset:
        """Load a dataset file and return a validated RagDataset.

        Args:
            path: Path to a dataset JSON file.

        Returns:
            The validated dataset.

        Raises:
            ValueError: If the file is missing, unreadable, not valid
                UTF-8, not valid JSON, or has the wrong structure.
        """
        try:
            text = Path(path).read_text(encoding="utf-8")
            return RagDataset.model_validate_json(text)
        except FileNotFoundError as err:
            raise ValueError(f"Dataset not found: {path}") from err
        except ValidationError as err:
            raise ValueError(
                f"Invalid dataset {path}: {err.error_count()} error(s)"
            ) from err
        except UnicodeDecodeError as err:
            raise ValueError(f"Dataset is not valid UTF-8: {path}") from err
        except OSError as err:
            raise ValueError(f"Cannot read dataset {path}: {err}") from err