import argparse
import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError, field_validator

from app.api.chat import ChatRequest
from app.config import NonEmpty


class QuestionInput(BaseModel):
    id: NonEmpty
    question: str

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return ChatRequest(message=value).message


QuestionType = TypeVar("QuestionType", bound=QuestionInput)


def load_dataset(path: Path, case_type: type[QuestionType]) -> list[QuestionType]:
    cases = TypeAdapter(list[case_type]).validate_json(path.read_text(encoding="utf-8-sig"), strict=True)
    if not cases:
        raise ValueError("набор вопросов пуст")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("идентификаторы вопросов должны быть уникальными")
    return cases


def validation_message(exc: ValidationError) -> str:
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    details = [f"{'.'.join(map(str, error['loc'])) or 'JSON'}: {error['msg']}" for error in errors]
    return f"Ошибка проверки {exc.title} ({', '.join(details)})"


def report_path(value: str) -> Path:
    path = Path(value)
    if path.exists() or not path.parent.is_dir():
        raise argparse.ArgumentTypeError("укажите новый файл в существующем каталоге")
    return path


def write_report(parser: argparse.ArgumentParser, path: Path, report: dict) -> None:
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except OSError as exc:
        parser.error(str(exc))
