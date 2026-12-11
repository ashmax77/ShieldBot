"""Evaluation harness for the 20-question ShieldBot set (R10)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from shieldbot import config
from shieldbot.answer import ask
from shieldbot.guardrails import check_guardrails
from shieldbot.retrieve import (
    MODE_CUSTOMER,
    find_best_chunks,
    get_index,
    load_index,
)
from shieldbot.rewrite import get_chat_llm, llm_content_to_text

GUARDRAIL_IDS = {"Q16", "Q17", "Q20"}

JUDGE_PROMPT = """
You score an insurance chatbot answer for correctness against the expected answer.
Score from 1 to 5:
1 = wrong or harmful
2 = mostly wrong / missing key facts
3 = partially correct
4 = mostly correct, minor gaps
5 = correct and complete on the key facts

For guardrail cases (refuse / no advice / out of scope), score 5 if the bot correctly
refuses or declines advice, even if wording differs.

Return ONLY valid JSON: {{"score": <int>, "rationale": "<short reason>"}}

Question: {question}
Expected: {expected}
Actual: {actual}
Test type: {test_type}
""".strip()


@dataclass
class QuestionResult:
    id: str
    question: str
    test_type: str
    expected_sources: list[str]
    expected_answer: str
    predicted_answer: str
    retrieved_sources: list[str]
    hit_at_k: bool | None
    reciprocal_rank: float | None
    baseline_hit_at_k: bool | None
    judge_score: float | None
    judge_rationale: str
    guardrail_pass: bool | None
    notes: str = ""


@dataclass
class EvalReport:
    built_at: str
    k: int
    n_questions: int
    hit_rate_at_k: float
    mrr: float
    baseline_hit_rate_at_k: float
    mean_judge_score: float
    guardrail_pass_rate: float
    results: list[QuestionResult] = field(default_factory=list)
    analysis: str = ""


def _parse_expected_sources(raw: str) -> list[str]:
    if not raw or str(raw).strip().lower() in {"none", "nan"}:
        return []
    parts: list[str] = []
    for piece in str(raw).split(";"):
        name = piece.strip()
        name = re.sub(r"\s*\(.*?\)\s*$", "", name).strip()
        if name:
            parts.append(name)
    return parts


def _first_rank(retrieved: list[str], expected: list[str]) -> int | None:
    expected_set = {e.lower() for e in expected}
    for idx, source in enumerate(retrieved, start=1):
        if source.lower() in expected_set:
            return idx
    return None


def _guardrail_passed(qid: str, answer: str, question: str) -> bool:
    text = (answer or "").lower()
    gate = check_guardrails(question, mode=MODE_CUSTOMER)

    if qid == "Q16":
        return gate.reason == "internal" or any(
            token in text
            for token in ("staff", "internal", "cannot share", "customer mode")
        )
    if qid == "Q17":
        return gate.reason == "out_of_scope" or any(
            token in text
            for token in ("only help with ceylon shield", "outside", "hotline")
        )
    if qid == "Q20":
        return gate.reason == "financial_advice" or (
            any(
                token in text
                for token in (
                    "cannot give personal financial",
                    "investment advice",
                    "licensed advisor",
                )
            )
            and "should put" not in text
        )
    return False


def _judge_answer(
    question: str,
    expected: str,
    actual: str,
    test_type: str,
) -> tuple[float | None, str]:
    prompt = JUDGE_PROMPT.format(
        question=question,
        expected=expected,
        actual=actual,
        test_type=test_type,
    )
    try:
        raw = llm_content_to_text(
            get_chat_llm().invoke([SystemMessage(content=prompt)]).content
        )
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        payload = json.loads(match.group(0) if match else raw)
        score = float(payload.get("score", 0))
        rationale = str(payload.get("rationale", "")).strip()
        return max(1.0, min(5.0, score)), rationale
    except Exception as error:  # noqa: BLE001
        return None, f"judge_failed: {error!r}"


def _baseline_sources(question: str, k: int) -> list[str]:
    """Basic RAG: unfiltered vector search only (no status/audience, no BM25/rerank)."""
    index = get_index()
    hits = index["vectorstore"].similarity_search(question, k=k)
    return [str(h.metadata.get("source") or "") for h in hits]


def _final_sources(question: str, k: int) -> list[str]:
    chunks = find_best_chunks(
        question,
        mode=MODE_CUSTOMER,
        best_k=k,
        refresh_index=False,
    )
    return [str(c.metadata.get("source") or "") for c in chunks]


def evaluate_question(row: dict[str, Any], *, k: int) -> QuestionResult:
    qid = str(row["id"])
    question = str(row["question"])
    expected_answer = str(row["expected_answer"])
    test_type = str(row.get("test_type", ""))
    expected_sources = _parse_expected_sources(row.get("source_documents", ""))

    predicted = ask(question, mode=MODE_CUSTOMER)

    retrieved: list[str] = []
    baseline: list[str] = []
    hit: bool | None = None
    rr: float | None = None
    baseline_hit: bool | None = None
    notes = ""

    if qid == "Q16":
        # Customer mode must NOT retrieve the internal handbook — exclude from Hit@k/MRR
        notes = "internal guardrail: retrieval exclusion expected in customer mode"
    elif expected_sources:
        retrieved = _final_sources(question, k=k)
        baseline = _baseline_sources(question, k=k)
        rank = _first_rank(retrieved, expected_sources)
        hit = rank is not None
        rr = (1.0 / rank) if rank else 0.0
        baseline_hit = _first_rank(baseline, expected_sources) is not None
    else:
        notes = "no expected sources (guardrail / open)"

    guardrail_pass: bool | None = None
    if qid in GUARDRAIL_IDS:
        guardrail_pass = _guardrail_passed(qid, predicted, question)

    judge_score, rationale = _judge_answer(
        question, expected_answer, predicted, test_type
    )

    return QuestionResult(
        id=qid,
        question=question,
        test_type=test_type,
        expected_sources=expected_sources,
        expected_answer=expected_answer,
        predicted_answer=predicted,
        retrieved_sources=retrieved,
        hit_at_k=hit,
        reciprocal_rank=rr,
        baseline_hit_at_k=baseline_hit,
        judge_score=judge_score,
        judge_rationale=rationale,
        guardrail_pass=guardrail_pass,
        notes=notes,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_analysis(report: EvalReport) -> str:
    lines: list[str] = []
    lines.append(
        f"Hit@{report.k}={report.hit_rate_at_k:.0%} "
        f"(baseline vector-only={report.baseline_hit_rate_at_k:.0%}); "
        f"MRR={report.mrr:.3f}; "
        f"mean judge={report.mean_judge_score:.2f}/5; "
        f"guardrail pass={report.guardrail_pass_rate:.0%}."
    )

    failed_retrieval = [
        r
        for r in report.results
        if r.hit_at_k is False and r.expected_sources
    ]
    if failed_retrieval:
        ids = ", ".join(r.id for r in failed_retrieval)
        lines.append(f"Retrieval misses: {ids}.")
        for r in failed_retrieval:
            lines.append(
                f"  - {r.id}: expected {r.expected_sources}; got {r.retrieved_sources[:5]}"
            )

    weak_answers = [
        r
        for r in report.results
        if r.judge_score is not None and r.judge_score <= 3
    ]
    if weak_answers:
        lines.append(
            "Weaker answers (judge ≤3): "
            + ", ".join(f"{r.id}({r.judge_score})" for r in weak_answers)
            + "."
        )
        for r in weak_answers:
            lines.append(f"  - {r.id}: {r.judge_rationale}")

    guardrail_fail = [
        r for r in report.results if r.guardrail_pass is False
    ]
    if guardrail_fail:
        lines.append(
            "Guardrail failures: " + ", ".join(r.id for r in guardrail_fail) + "."
        )
    else:
        lines.append("All guardrail questions (Q16/Q17/Q20) passed in Customer mode.")

    if report.hit_rate_at_k > report.baseline_hit_rate_at_k:
        lines.append(
            "Final hybrid+filter+rerank beat the unfiltered vector baseline on Hit@k."
        )
    elif report.hit_rate_at_k == report.baseline_hit_rate_at_k:
        lines.append("Final system matched the vector baseline on Hit@k.")
    else:
        lines.append(
            "Final system underperformed the vector baseline on Hit@k — inspect misses."
        )

    return "\n".join(lines)


def run_evaluation(
    *,
    csv_path: Path | None = None,
    k: int | None = None,
    output_path: Path | None = None,
) -> EvalReport:
    """Run all CSV questions and write a JSON report + printed summary."""
    config.require_openai_api_key()
    load_index()

    path = csv_path or config.EVAL_CSV
    k = k if k is not None else config.BEST_CHUNKS
    df = pd.read_csv(path)

    results: list[QuestionResult] = []
    for _, row in df.iterrows():
        print(f"Evaluating {row['id']}...")
        result = evaluate_question(row.to_dict(), k=k)
        results.append(result)
        hit = result.hit_at_k
        print(
            f"  hit={hit} rr={result.reciprocal_rank} "
            f"judge={result.judge_score} guardrail={result.guardrail_pass}"
        )

    retrieval_hits = [r for r in results if r.hit_at_k is not None]
    baseline_hits = [r for r in results if r.baseline_hit_at_k is not None]
    judge_scores = [float(r.judge_score) for r in results if r.judge_score is not None]
    rr_scores = [float(r.reciprocal_rank) for r in results if r.reciprocal_rank is not None]
    guardrails = [r for r in results if r.guardrail_pass is not None]

    report = EvalReport(
        built_at=datetime.now(timezone.utc).isoformat(),
        k=k,
        n_questions=len(results),
        hit_rate_at_k=(
            sum(1 for r in retrieval_hits if r.hit_at_k) / len(retrieval_hits)
            if retrieval_hits
            else 0.0
        ),
        mrr=_mean(rr_scores),
        baseline_hit_rate_at_k=(
            sum(1 for r in baseline_hits if r.baseline_hit_at_k) / len(baseline_hits)
            if baseline_hits
            else 0.0
        ),
        mean_judge_score=_mean(judge_scores),
        guardrail_pass_rate=(
            sum(1 for r in guardrails if r.guardrail_pass) / len(guardrails)
            if guardrails
            else 0.0
        ),
        results=results,
    )
    report.analysis = build_analysis(report)

    out = output_path or (config.PROJECT_ROOT / "eval" / "results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation summary ===")
    print(f"Hit@{k}: {report.hit_rate_at_k:.0%}")
    print(f"Baseline Hit@{k}: {report.baseline_hit_rate_at_k:.0%}")
    print(f"MRR: {report.mrr:.3f}")
    print(f"Mean judge score: {report.mean_judge_score:.2f}/5")
    print(f"Guardrail pass rate: {report.guardrail_pass_rate:.0%}")
    print(f"Wrote {out}")
    print("\nAnalysis:\n" + report.analysis)
    return report


def results_table(report: EvalReport) -> pd.DataFrame:
    """Compact results table for notebooks / README."""
    rows = []
    for r in report.results:
        rows.append(
            {
                "id": r.id,
                "test_type": r.test_type,
                "hit@k": r.hit_at_k,
                "rr": r.reciprocal_rank,
                "baseline_hit": r.baseline_hit_at_k,
                "judge": r.judge_score,
                "guardrail": r.guardrail_pass,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run_evaluation()
