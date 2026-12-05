"""Оценивает готовые ответы и влияние числа фрагментов на задержку"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from enterprise_gpt.application.answer_question import AnswerQuestion
from enterprise_gpt.application.rag_checks import is_refusal, missing_facts
from enterprise_gpt.domain.answer import Answer
from enterprise_gpt.entrypoints.evaluation_questions import (
    EvaluationQuestion,
    load_evaluation_questions,
)

BASELINE_K = 1
EXPERIMENT_K = (1, 3, 5, 8)
EXPERIMENT_IDS = ("workday_start", "bonus_q3", "vacation_days")
QUESTION_PATH = Path("eval/questions.yaml")
REPORT_PATH = Path("reports/rag_eval.md")


@dataclass(frozen=True)
class EvaluationResult:
    question: EvaluationQuestion
    answer: Answer
    seconds: float

    def verdict(self) -> str:
        if self.question["type"] == "out_of_base":
            return "Верный отказ" if is_refusal(self.answer.text) else "Ожидался отказ"

        facts = self.question["expected_facts"]
        sources = self.question["expected_sources"]
        context = "\n".join(
            item.chunk.text for item in self.answer.sources if item.chunk.source in sources
        )
        if not context:
            return "Нет ожидаемого источника"
        absent = missing_facts(self.answer.text, facts)
        if not absent and not is_refusal(self.answer.text):
            return "Факты и источник найдены"
        if missing_facts(context, facts):
            return "В контексте не хватает фактов"
        return f"Проверить ответ. Пропущено: {', '.join(absent)}"

    def passed(self) -> bool:
        return self.verdict() in ("Верный отказ", "Факты и источник найдены")


def run_evaluation(scenario: AnswerQuestion, model: str, output: Path = REPORT_PATH) -> None:
    questions = load_evaluation_questions(QUESTION_PATH)
    by_id = {question["id"]: question for question in questions}
    sample = [by_id[question_id] for question_id in EXPERIMENT_IDS]
    baseline = _run_questions(scenario, questions, BASELINE_K)
    baseline_by_id = {result.question["id"]: result for result in baseline}
    runs = {BASELINE_K: [baseline_by_id[item["id"]] for item in sample]}
    for top_k in EXPERIMENT_K:
        if top_k != BASELINE_K:
            runs[top_k] = _run_questions(scenario, sample, top_k)

    report = _render_report(model, baseline, runs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / output.name
        draft.write_text(report, encoding="utf-8")
        draft.replace(output)
    print(output)


def _run_questions(
    scenario: AnswerQuestion, questions: Sequence[EvaluationQuestion], top_k: int
) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []
    for index, question in enumerate(questions, start=1):
        print(
            f"Top-K {top_k} · {index}/{len(questions)} · {question['id']}",
            file=sys.stderr,
            flush=True,
        )
        started = perf_counter()
        answer = scenario.execute(question["question"], top_k=top_k)
        result = EvaluationResult(question, answer, perf_counter() - started)
        results.append(result)
        print(f"{result.verdict()} · {result.seconds:.2f} с", file=sys.stderr, flush=True)
    return results


def _render_report(
    model: str, baseline: Sequence[EvaluationResult], runs: dict[int, list[EvaluationResult]]
) -> str:
    rows = [
        "# Оценка ответов по регламентам",
        "",
        f"Модель `{model}`. Основной прогон: {len(baseline)} вопросов, Top-K = {BASELINE_K}.",
        "Для ответа по базе проверяем наличие ожидаемых фраз в тексте и нужного файла в контексте.",
        "Для вопроса вне базы проверяем формулировку отказа.",
        "",
        "## Основной прогон",
        "",
        "| Категория | Прошли проверку |",
        "| --- | ---: |",
    ]
    for category, label in (
        ("in_base", "По базе"),
        ("out_of_base", "Вне базы"),
        ("conflict", "Конфликт"),
    ):
        selected = [result for result in baseline if result.question["type"] == category]
        rows.append(
            f"| {label} | {sum(result.passed() for result in selected)} из {len(selected)} |"
        )
    rows.extend(
        [
            "",
            "## Сравнение Top-K",
            "",
            f"Одинаковые вопросы для каждого размера выдачи: {', '.join(EXPERIMENT_IDS)}.",
            "Время в таблице — среднее по этим трём вопросам, в секундах.",
            "",
            "| Top-K | Прошли проверку | Чтение промпта | Генерация | Весь запрос |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for top_k, results in runs.items():
        prefill = [result.answer.timings.prefill_seconds for result in results]
        decode = [result.answer.timings.decode_seconds for result in results]
        rows.append(
            f"| {top_k} | {sum(result.passed() for result in results)} из {len(results)} | "
            f"{_mean_seconds(prefill)} | {_mean_seconds(decode)} | "
            f"{mean(result.seconds for result in results):.2f} |"
        )

    rows.extend(["", "## Ответы основного прогона", ""])
    for result in baseline:
        rows.extend(_render_answer(result))
    for top_k, results in runs.items():
        if top_k == BASELINE_K:
            continue
        rows.extend([f"## Ответы эксперимента при Top-K = {top_k}", ""])
        for result in results:
            rows.extend(_render_answer(result))
    return "\n".join(rows)


def _render_answer(result: EvaluationResult) -> list[str]:
    answer = result.answer
    timings = answer.timings
    locations = dict.fromkeys(
        item.chunk.source
        if item.chunk.page is None
        else f"{item.chunk.source}, стр. {item.chunk.page}"
        for item in answer.sources
    )
    return [
        f"### {result.question['id']}",
        "",
        f"**Вопрос.** {result.question['question']}",
        "",
        answer.text,
        "",
        f"- Контекст — {', '.join(locations) if locations else 'пусто'}.",
        f"- Проверка — {result.verdict()}.",
        f"- Время, с — эмбеддинг {timings.embedding_seconds:.2f}, "
        f"поиск {timings.search_seconds:.2f}, "
        f"чтение промпта {_seconds(timings.prefill_seconds)}, "
        f"генерация {_seconds(timings.decode_seconds)}, всего {result.seconds:.2f}.",
        "",
    ]


def _mean_seconds(values: Sequence[float | None]) -> str:
    available = [value for value in values if value is not None]
    return _seconds(mean(available)) if available else "—"


def _seconds(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "—"
