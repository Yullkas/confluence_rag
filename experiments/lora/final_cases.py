"""Build a local question index and individual comparison tables from verified verdicts."""
import argparse
from html import escape
from pathlib import Path

from .final_run import MODELS, OUT, dataset, read
from .final_judge import SCORES, load_answer
from .final_report import report
from .final_review import load_review, reviewed

NAMES = ["4B retrieval-v2", "4B", "4B LoRA 1", "4B LoRA 3", "8B", "Ministral"]
KINDS = {"single": "Один источник", "multi": "Два источника", "negative": "Отказ",
         "hard": "Смена профиля", "numeric": "Квота", "history": "Уточнение"}


def cell(text):
    return escape(" ".join(text.split())).replace("|", "&#124;")


def render(out, judge="gpt6"):
    summary = report(out, list(MODELS), judge)
    review = load_review() if judge == "gpt6" else None
    title = "GPT-6 (Codex)" if review else "Gemma 3 12B"
    records = read(out/"checks.json")
    folder = out/"cases"
    folder.mkdir(exist_ok=True)
    index = [f"# Оценки {title} на 72 заданиях", "",
             "В ячейках указана корректность по шкале от 0 до 2. Ссылка в первом столбце открывает "
             "вопрос, эталон, источники, все шесть ответов и пояснения судьи.", "",
             "| Задание | Тип | " + " | ".join(NAMES) + " |", "|---|---|" + "---:|"*6]
    for i, row in enumerate(dataset()):
        key = row["id"]
        kind = KINDS[row["kind"]]
        values = [str(rows[i]["correctness"]) for rows in records.values()]
        index.append(f"| [{key}](cases/{key}.md) | {kind} | " + " | ".join(values) + " |")
        page = ["[Все задания](../questions.md)", "", f"# {key} · {kind}", ""]
        for turn in row.get("history", []):
            page += ["**Предыдущий вопрос**  ", cell(turn["question"]), "", cell(turn["answer"]), ""]
        page += ["**Вопрос**  ", cell(row["question"]), "", "**Эталон**  ", cell(row["answer"]), "",
                 f"Баллы {title} даны по порядку за корректность, опору на источники, ссылки и полноту. "
                 "Прочерк означает, что критерий не применялся. Строгий зачёт рассчитан автоматически.", "",
                 "| Модель | Ответ | Баллы | Обоснование судьи | Строгий зачёт |",
                 "|---|---|---|---|---|"]
        for label, name in zip(NAMES, MODELS, strict=True):
            record = records[name][i]
            answer = load_answer(out, row, name)
            verdict = (reviewed(review, row, answer)[1] if review else
                       read(out/"gemma"/f"{record['judge_key']}.json"))
            scores = " · ".join("–" if record[k] is None else str(record[k]) for k in SCORES)
            text = cell(answer["prediction"]) + (" (обрезано)" if answer["truncated"] else "")
            page.append(f"| {label} | {text} | {scores} | {cell(verdict['reason'])} | "
                        f"{'Да' if record['strict'] else 'Нет'} |")
        page += ["", "## Фрагменты в порядке выдачи", ""]
        for p in row["passages"]:
            page += [f"**{p['chunk_id']}** · {cell(p['text'])}", ""]
        (folder/f"{key}.md").write_text("\n".join(page), "utf8")
    index += ["| **Среднее** | | " + " | ".join(
        f"{v['judge']['correctness_all']['mean']:.2f}".replace(".", ",") for v in summary["models"].values()) + " |"]
    (out/"questions.md").write_text("\n".join(index)+"\n", "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--judge", choices=["gemma", "gpt6"], default="gpt6")
    args = parser.parse_args()
    render(args.out, args.judge)
