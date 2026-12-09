"""Evaluate retrieval results using Recall@k."""

import warnings
from pathlib import Path

from pydantic import ValidationError

from .schemas import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


class Evaluator:
    """Compare retrieved sources against ground-truth sources."""

    def __init__(
        self,
        iou_threshold: float = 0.05,
    ) -> None:
        """Initialize the minimum IoU threshold."""
        if not 0 < iou_threshold <= 1:
            raise ValueError(
                "IoU threshold must be between 0 and 1"
            )

        self.iou_threshold = iou_threshold

    @staticmethod
    def iou(
        a: MinimalSource,
        b: MinimalSource,
    ) -> float:
        """Return the intersection over union of two sources."""
        if a.file_path != b.file_path:
            return 0.0

        start = max(
            a.first_character_index,
            b.first_character_index,
        )

        end = min(
            a.last_character_index,
            b.last_character_index,
        )

        intersection = max(0, end - start)

        length_a = (
            a.last_character_index
            - a.first_character_index
        )

        length_b = (
            b.last_character_index
            - b.first_character_index
        )

        if length_a <= 0 or length_b <= 0:
            return 0.0

        union = length_a + length_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def is_found(
        self,
        correct: MinimalSource,
        retrieved: list[MinimalSource],
    ) -> bool:
        """Check whether a correct source was retrieved."""
        return any(
            self.iou(correct, source) >= self.iou_threshold
            for source in retrieved
        )

    def question_recall(
        self,
        correct: list[MinimalSource],
        retrieved: list[MinimalSource],
        k: int,
    ) -> float:
        """Calculate Recall@k for one question."""
        if k <= 0:
            raise ValueError("k must be a positive integer")

        if not correct:
            return 0.0

        top_k = retrieved[:k]

        found = sum(
            1 for source in correct
            if self.is_found(source, top_k)
        )

        return found / len(correct)

    def evaluate(
        self,
        results: StudentSearchResults,
        dataset: RagDataset,
        ks: tuple[int, ...] = (
            1, 3, 5, 10, 20, 50, 100
        ),
    ) -> dict[int, float]:
        """Calculate average recall across matched questions."""
        if any(k <= 0 for k in ks):
            raise ValueError("All k values must be positive")

        valid_ks = tuple(
            k for k in ks
            if k <= results.k
        )

        if not valid_ks:
            raise ValueError(
                "No evaluation k fits the retrieval depth"
            )

        indexes_dataset: dict[str, list[MinimalSource]] = {}

        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                continue

            if question.question_id in indexes_dataset:
                raise ValueError(
                    "Duplicate ground-truth question ID: "
                    f"{question.question_id}"
                )

            indexes_dataset[question.question_id] = (
                question.sources
            )

        totals = {k: 0.0 for k in valid_ks}

        count = 0
        unmatched = 0

        seen_ids: set[str] = set()

        for item in results.search_results:
            if item.question_id in seen_ids:
                raise ValueError(
                    f"Duplicate question ID: {item.question_id}"
                )

            seen_ids.add(item.question_id)

            correct = indexes_dataset.get(item.question_id)

            if not correct:
                unmatched += 1
                continue

            count += 1

            for k in valid_ks:
                totals[k] += self.question_recall(
                    correct,
                    item.retrieved_sources,
                    k,
                )

        if count == 0:
            raise ValueError(
                "No question matched the ground truth"
            )

        missing = len(
            set(indexes_dataset) - seen_ids
        )

        if unmatched or missing:
            warnings.warn(
                f"Evaluation coverage: {count} matched, "
                f"{unmatched} unmatched or empty, "
                f"{missing} missing questions.",
                stacklevel=2,
            )

        return {
            k: totals[k] / count
            for k in valid_ks
        }

    def evaluate_files(
        self,
        results_path: str,
        dataset_path: str,
    ) -> dict[int, float]:
        """Load and evaluate two JSON files."""
        try:
            results = StudentSearchResults.model_validate_json(
                Path(results_path).read_text(
                    encoding="utf-8"
                )
            )

            dataset = RagDataset.model_validate_json(
                Path(dataset_path).read_text(
                    encoding="utf-8"
                )
            )

        except ValidationError as err:
            raise ValueError(
                f"Invalid JSON structure: {err}"
            ) from err

        except UnicodeError as err:
            raise ValueError(
                f"Invalid file encoding: {err}"
            ) from err

        return self.evaluate(results, dataset)
