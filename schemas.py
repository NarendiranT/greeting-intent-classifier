"""JSON-friendly inference results."""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """A model prediction and a separate application routing recommendation."""

    text: str
    predicted_label: int
    intent: Literal["greeting", "non_greeting"]
    confidence: float
    greeting_probability: float
    non_greeting_probability: float
    greeting_threshold: float
    is_low_confidence: bool
    is_out_of_vocabulary: bool
    vocabulary_coverage: float
    recommended_route: Literal["greeting", "rag"]
    routing_reason: str
    inference_latency_ms: float

    def to_dict(self) -> dict[str, str | int | float | bool]:
        """Return native Python values suitable for JSON serialization."""
        return asdict(self)
