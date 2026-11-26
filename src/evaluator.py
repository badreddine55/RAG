"""Compute recall@k of search results against a ground-truth dataset."""

from pathlib import Path

from pydantic import ValidationError

from .schemas import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


class Evaluator:
    """Compare retrieved sources with the correct sources."""

    def __init__(self, iou_threshold: float = 0.05) -> None:
        """Set the minimum IoU needed to count a source as found."""
        self.iou_threshold = iou_threshold

    @staticmethod
    def iou(a: MinimalSource, b: MinimalSource) -> float:
        """Return the IoU of two sources, 0.0 if files differ."""
        if a.file_path != b.file_path:
            return 0.0
        
        start = max(a.first_character_index , b.first_character_index)
        end = min(a.last_character_index , b.last_character_index)

        intersection = max(0 ,end - start)

        length_a = (a.last_character_index - a.first_character_index)
        length_b = (b.last_character_index - b.first_character_index)
        
        union = (length_a + length_b) - intersection
        if union <= 0:
            return 0.0
        else:
            return intersection / union

    def is_found(
        self,
        correct: MinimalSource,
        retrieved: list[MinimalSource],
    ) -> bool:
        """Check if any retrieved source matches a correct source."""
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
        """Return recall@k for one question."""
        if not correct:
            return 0.0
        top_k = retrieved[:k]
        found = sum(1 for c in correct if self.is_found(c, top_k))
        return found / len(correct)

    def evaluate(
        self,
        results: StudentSearchResults,
        dataset: RagDataset,
        ks: tuple[int, ...] = (1, 3, 5, 10),
    ) -> dict[int, float]:
        """Return the average recall@k for each k."""

        indexes_dataset: dict[str, list[MinimalSource]] = {
            q.question_id: q.sources
            for q in dataset.rag_questions
            if isinstance(q, AnsweredQuestion)
        }

        totals = {k: 0.0 for k in ks}
        count = 0

        for item in results.search_results:
            correct = indexes_dataset.get(item.question_id)
            if not correct:
                continue
            count += 1
            for k in ks:
                totals[k] += self.question_recall(
                    correct, item.retrieved_sources, k
                )

        if count == 0:
            raise ValueError("No question matched the ground truth")

        return {k: totals[k] / count for k in ks}

    def evaluate_files(
        self,
        results_path: str,
        dataset_path: str,
    ) -> dict[int, float]:
        """Load both JSON files and return the recall@k values."""
        try:
            results = StudentSearchResults.model_validate_json(
                Path(results_path).read_text(encoding="utf-8")
            )
            dataset = RagDataset.model_validate_json(
                Path(dataset_path).read_text(encoding="utf-8")
            )
        except FileNotFoundError as err:
            raise ValueError(f"File not found: {err.filename}") from err
        except ValidationError as err:
            raise ValueError(f"Invalid JSON structure: {err}") from err
        except OSError as err:
            raise ValueError(f"Cannot read file: {err}") from err

        return self.evaluate(results, dataset)