"""Original fictional policies for a separate validation set and a sealed smoke test."""
import argparse
import json
from pathlib import Path

# Each line describes one service with two independent policy documents.
# Service, object counted, profiles with limit, retention, approver, exception.
VALIDATION = """
Архив сборок «Ладога»|сборок|ветка разработки|12|5|тимлид|релизная ветка|40|90|релиз-менеджер|Сборки с меткой keep исключаются из автоочистки.
Очередь печати «Лист»|заданий|общая очередь|18|2|диспетчер|цветная очередь|6|1|дизайнер|Отменённые задания удаляются сразу.
Каталог отчётов «Компас»|отчётов|личная папка|30|14|автор|отдел|75|60|аналитик|Черновики удаляются через сутки.
Песочница «Искра»|стендов|практикум|3|7|куратор|демонстрация|2|4|методист|Продление возможно только до окончания срока.
Хранилище макетов «Палитра»|макетов|студия|24|21|редактор|подрядчик|8|3|координатор|Экспорт требует отдельного согласования.
Очередь прогона «Орбита»|запусков|быстрая проверка|50|6|разработчик|полный цикл|10|28|тестировщик|Повтор после сбоя не занимает квоту.
"""
TEST = """
Портал заявок «Маяк»|заявок|полевой офис|16|45|логист|центральный офис|65|120|секретарь|При смене офиса закрытые заявки остаются в старом разделе.
Журнал замеров «Роса»|замеров|калибровка|80|15|метролог|приёмка|140|180|инспектор|Замеры без серийного номера отклоняются.
Каталог чертежей «Вектор»|чертежей|эскиз|35|11|конструктор|проект|95|365|инженер|Для скачивания оригинала требуется отдельная заявка.
Сервис записи «Кадр»|записей|репетиция|4|2|режиссёр|эфир|9|30|продюсер|Записи открытого эфира можно выгрузить только после проверки.
Реестр поставок «Причал»|накладных|склад|48|120|кладовщик|транзит|25|18|экспедитор|Документы с расхождениями исключаются из автоматического удаления.
Обмен пакетами «Курьер»|пакетов|внутренний обмен|60|8|оператор|партнёры|15|3|менеджер|Повторная отправка требует нового номера.
"""


def make(split, *, original_validation=False):
    if split not in ("validation", "test"):
        raise ValueError("Unknown holdout")
    test = split == "test"
    source, rows = {}, []

    def add(kind, q, answer="NO_EVIDENCE", *required, **extra):
        rows.append(dict(kind=kind, question=q, answer=answer, required=list(required), **extra))

    for n, line in enumerate((TEST if test else VALIDATION).strip().splitlines()):
        svc, obj, p, a, days, who, s, b, delay, owner, rule = line.split("|")
        i = (3001 if test else 2001) + n * 2
        for key, profile, limit, period, role in [(i, p, a, days, who), (i+1, s, b, delay, owner)]:
            title = f"{svc}. Профиль «{profile}»"
            text = (f"{title}. Срок хранения составляет {period} сут. Право доступа подтверждает "
                    f"{role}. Одновременно допускается не более {limit} {obj}. {rule}" if test else
                    f"{title}. Лимит для профиля — {limit} {obj} одновременно. "
                    f"Доступ согласует {role}. Срок хранения — {period} сут. {rule}")
            source[str(key)] = dict(id=key, article_id=key, title=title, chunk_text=text)
            name = f"{svc}, профиль «{profile}»"
            ref = f"[chunk:{key}]"
            question = (f"{name}. Чьё подтверждение нужно для доступа и сколько суток хранятся данные?"
                        if test else f"{name}. Каков лимит и кто согласует доступ?")
            answer = (f"Доступ подтверждает {role}, срок хранения — {period} сут. {ref}" if test else
                      f"Лимит — {limit} {obj} одновременно. Доступ согласует {role} {ref}.")
            add("single", question, answer, role, period if test else limit)
            # Keep the first timing run reproducible. Adding n to the ID inadvertently
            # repeated the same two offsets for every pair in the original validation.
            index = n + key if original_validation and not test else key
            value = int(limit) + index % 3 - 1
            verdict = "Да" if value <= int(limit) else "Нет"
            numeric = (f"{name}. В плане одновременно {value} {obj}. Уложимся в квоту? Укажи предел."
                       if test else f"{name}. Допустимо ли одновременно {value} {obj}?")
            if not test and not original_validation:
                numeric += " Назови также верхнюю границу."
            add("numeric", numeric,
                f"{verdict}, максимум — {limit} {obj} {ref}.", verdict, limit)
            follow = "А сколько одновременно разрешено?" if test else "А на какой срок их сохраняют?"
            query = f"{name}. " + ("Сколько разрешено одновременно?" if test else "Каков срок хранения?")
            detail = limit if test else period
            add("history", follow, f"До {limit} {obj} {ref}." if test else f"{period} сут. {ref}",
                detail, query=query, history=[{"question": question, "answer": answer.split("[")[0].strip()}])
        pair = f"{svc}. Профили «{p}» и «{s}»"
        if test:
            add("multi", f"{svc}. Сопоставь «{p}» и «{s}» по лимиту и сроку хранения. Нужны оба значения для каждого.",
                f"«{p}» — максимум {a} {obj}, хранение {days} сут. [chunk:{i}]. "
                f"«{s}» — максимум {b} {obj}, хранение {delay} сут. [chunk:{i+1}].",
                p, a, days, s, b, delay, bindings=[[p, a], [p, days], [s, b], [s, delay]])
            add("multi", f"{svc}. Кто подтверждает доступ для «{s}», а сколько суток хранятся данные в «{p}»?",
                f"«{s}» — доступ подтверждает {owner} [chunk:{i+1}]. "
                f"«{p}» — хранение {days} сут. [chunk:{i}].",
                s, owner, p, days, bindings=[[s, owner], [p, days]])
        else:
            add("multi", f"{pair}. Какой срок хранения у каждого из них?",
                f"«{p}» — {days} сут. [chunk:{i}]. «{s}» — {delay} сут. [chunk:{i+1}].",
                p, days, s, delay, bindings=[[p, days], [s, delay]])
            add("multi", f"{pair}. Кто отвечает за доступ в каждом профиле?",
                f"«{p}» — {who} [chunk:{i}]. «{s}» — {owner} [chunk:{i+1}].",
                p, who, s, owner, bindings=[[p, who], [s, owner]])
        limit_q = f"{svc}. Перешли с «{p}» на «{s}». Какая квота теперь?" if test else f"{pair}. Нужен лимит только для «{s}»."
        add("hard", limit_q,
            f"Для «{s}» — до {b} {obj} одновременно [chunk:{i+1}].", b, distractor=i)
        period_q = f"{svc}. Пока используем «{p}», переход на «{s}» отложили. Сколько суток хранятся данные сейчас?" if test else f"{pair}. Уточни срок хранения именно для «{p}»."
        add("hard", period_q,
            f"Для «{p}» срок хранения составляет {days} сут. [chunk:{i}].", days, distractor=i+1)
        missing_fields = (("Какой срок согласования доступа в часах?", "Каков максимальный размер одного файла?")
                          if test else ("Сколько стоит продление?", "В какие часы работает поддержка?"))
        for missing in missing_fields:
            add("negative", f"{svc}, профиль «{p}». {missing}")
    return source, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--original-validation", action="store_true")
    args = parser.parse_args()
    for name in ("validation", "test"):
        folder = args.root / name
        folder.mkdir(parents=True, exist_ok=False)
        source, rows = make(name, original_validation=args.original_validation)
        (folder / "source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), "utf8")
        (folder / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                                   for r in rows), "utf8")
