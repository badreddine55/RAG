"""Load and validate question datasets from JSON files."""

from pathlib import Path

from pydantic import ValidationError

from .schemas import RagDataset


class DatasetLoader:
    """Read and validate question dataset files."""

    @staticmethod
    def load_dataset(path: str) -> RagDataset:
        """Load a dataset and return a validated RagDataset.

        Args:
            path: Path to the dataset JSON file.

        Returns:
            The validated question dataset.

        Raises:
            OSError: If the file cannot be opened or read.
            ValueError: If the encoding or dataset is invalid.
        """
        try:
            content = Path(path).read_text(encoding="utf-8")

        except UnicodeDecodeError as err:
            raise ValueError(
                f"Dataset is not valid UTF-8: {path}"
            ) from err

        try:
            return RagDataset.model_validate_json(content)

        except ValidationError as err:
            raise ValueError(
                f"Invalid dataset {path}: {err}"
            ) from err
