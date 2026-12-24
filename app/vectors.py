import math

from app.errors import DependencyUnavailable


def normalize_embedding(vector: list[float], dimension: int) -> list[float]:
    if len(vector) != dimension:
        raise DependencyUnavailable("embedding_invalid_dimension")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise DependencyUnavailable("embedding_invalid_vector")
    return [value / norm for value in vector]


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(map(str, vector)) + "]"
