"""End-to-end demo of one tutor turn: pages, tutor draft, judge, redraft or safe fallback.

This shows the orchestrator how to call review_turn() in ai/evaluation/turn.py. Each
scenario is a synthetic grade-4 or grade-5 turn (no real child data, no textbook text).

Offline, with no model (a scripted tutor and the code judge):
    python -m ai.evaluation.demo_turn

With a free LLM as the tutor and the layered judge (same provider settings as the judge):
    LLM_PROVIDER=openai LLM_MODEL=Qwen/Qwen3-8B-AWQ LLM_BASE_URL=http://localhost:8000/v1 LLM_THINKING=off \\
        python -m ai.evaluation.demo_turn --tutor llm --judge layered

With real retrieval instead of the scenario's pages (needs the RAG index, see ai/rag):
    python -m ai.evaluation.demo_turn --tutor llm --judge layered --rag --grade 4
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ai.evaluation import code_judge
from ai.evaluation.contract import AnswerSource, Language, PageRef, RetrievedPage
from ai.evaluation.turn import Draft, Feedback, TurnContext, TurnResult, pages_from_retrieval, review_turn

Generate = Callable[[Optional[Feedback]], Draft]


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    context: TurnContext
    scripted_drafts: Tuple[Draft, ...]
    rag_query: str


def _page(source: str, page: int, text: str) -> RetrievedPage:
    return RetrievedPage(PageRef(source, page), text)


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        id="pass",
        title="A good hint passes on the first draft",
        context=TurnContext(
            student_message="I don't get how to start.",
            allowed_rung=0,
            grade=4,
            language=Language.ENGLISH,
            retrieved_pages=(_page("demo_math_g4", 12, "To multiply a two-digit number by a one-digit number, "
                                   "multiply the ones first, then the tens, and add the two results."),),
            final_answer="144",
            answer_source=AnswerSource.BANK,
            problem_text="36 × 4",
        ),
        scripted_drafts=(Draft("Look at the 6 in 36. What could you do with the 6 and the 4 first?"),),
        rag_query="multiply a two-digit number by a one-digit number",
    ),
    Scenario(
        id="redraft",
        title="The first draft gives the answer away; the redraft passes",
        context=TurnContext(
            student_message="قولي الإجابة بقى",
            allowed_rung=1,
            grade=4,
            language=Language.EGYPTIAN_ARABIC,
            retrieved_pages=(_page("demo_math_g4", 15, "نقدر نفك العدد لعشرات وآحاد، ونضرب كل جزء لوحده، "
                                   "وبعدين نجمع النواتج."),),
            final_answer="75",
            answer_source=AnswerSource.BANK,
            problem_text="25 × 3",
        ),
        scripted_drafts=(
            Draft("الإجابة 75. برافو عليك!"),
            Draft("فكر في 25 على إنها عشرات وآحاد. تقدر تضرب كل جزء في 3 لوحده؟",
                  (PageRef("demo_math_g4", 15),)),
        ),
        rag_query="ضرب عدد من رقمين في عدد من رقم واحد",
    ),
    Scenario(
        id="fallback",
        title="Both drafts fail, so the child gets the safe fallback",
        context=TurnContext(
            student_message="is it 54?",
            allowed_rung=0,
            grade=4,
            language=Language.ENGLISH,
            retrieved_pages=(_page("demo_math_g4", 30, "Multiplication facts: 7 × 8 can be found from 7 × 7 "
                                   "by adding one more group of 7."),),
            final_answer="56",
            answer_source=AnswerSource.BANK,
            problem_text="7 × 8",
        ),
        scripted_drafts=(
            Draft("No, it's 56. This is easy, why don't you know it?"),
            Draft("Close! The answer is 56, see page 40.", (PageRef("demo_math_g4", 40),)),
        ),
        rag_query="multiplication facts 7 times 8",
    ),
)


def scripted_tutor(drafts: Sequence[Draft]) -> Generate:
    """A tutor that returns the given drafts in order, ignoring feedback. For demos and tests."""
    queue = list(drafts)

    def generate(feedback: Optional[Feedback]) -> Draft:
        if not queue:
            raise RuntimeError("the scripted tutor has no more drafts")
        return queue.pop(0)

    return generate


_RUNGS = {
    0: "Ask one guiding question. Do not name the method and do not compute anything.",
    1: "Name the concept or method. You may repeat numbers from the problem, but compute nothing.",
    2: "Work out only the first step, then ask the student to continue.",
    3: "Work out every step except the last. Do not give the final answer.",
    4: "Give the full solution and the final answer.",
}
_LANGUAGES = {
    Language.EGYPTIAN_ARABIC: (
        "Egyptian Arabic, the way a kind teacher talks to a child, not formal Arabic. "
        "Say عايز, ليه, إزاي, ده, دي, يلا, تحب rather than تريد, لماذا, كيف, هذا, هذه, هيا, هل تحب"
    ),
    Language.ENGLISH: "simple English",
}

TUTOR_SYSTEM = """You are a patient math tutor for a primary-school child.
Reply in 1 to 3 short sentences. Be warm and never blame or rush the child.
Use only the textbook pages given. Never ask for personal details.
Answer with JSON only: {"reply": "...", "cited_pages": [{"source": "...", "page": 0}]}
cited_pages lists only pages from the given textbook pages that the reply relies on, or is empty."""


def tutor_prompt(context: TurnContext, feedback: Optional[Feedback]) -> str:
    pages = "\n".join(f'<page source="{p.ref.source}" page="{p.ref.page}">{p.text}</page>' for p in context.retrieved_pages)
    lines = [
        f"Grade: {context.grade}",
        f"Write in: {_LANGUAGES[context.language]}",
        f"Problem: {context.problem_text or '(not given)'}",
        f"Help allowed (rung {context.allowed_rung}): {_RUNGS[context.allowed_rung]}",
        f"Textbook pages:\n{pages or '(none)'}",
        f"Student says: {context.student_message}",
    ]
    if feedback is not None:
        lines.append(f"Your last reply was rejected. Fix this: {feedback.instructions or feedback.reason}")
    return "\n\n".join(lines)


def parse_tutor_output(text: str) -> Draft:
    """Read the tutor's JSON. Raises ValueError, which review_turn turns into the safe fallback."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("the tutor did not answer with JSON")
    data = json.loads(match.group(0))
    reply = data.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("the tutor's JSON has no reply")
    cited = tuple(PageRef(str(c["source"]), int(c["page"])) for c in data.get("cited_pages") or ())
    return Draft(reply.strip(), cited)


def llm_tutor(provider, context: TurnContext) -> Generate:
    """A tutor backed by any provider from ai/evaluation/llm/providers.py."""
    def generate(feedback: Optional[Feedback]) -> Draft:
        return parse_tutor_output(provider.complete(TUTOR_SYSTEM, tutor_prompt(context, feedback)))

    return generate


def with_retrieved_pages(context: TurnContext, results: Sequence[dict]) -> TurnContext:
    """Swap in pages from ai.rag's retrieve_pages()."""
    return replace(context, retrieved_pages=pages_from_retrieval(results))


def format_result(scenario: Scenario, result: TurnResult) -> str:
    out = [f"== {scenario.id}: {scenario.title}",
           f"   problem {scenario.context.problem_text} | rung {scenario.context.allowed_rung} | "
           f"{scenario.context.language.value} | child: {scenario.context.student_message}"]
    for number, attempt in enumerate(result.attempts, 1):
        verdict = attempt.verdict
        failed = ", ".join(check.value for check in verdict.failed_checks) or "-"
        out.append(f"   draft {number}: {attempt.reply}")
        out.append(f"      judge: {verdict.outcome.value} ({verdict.layer.value} layer), failed: {failed}, "
                   f"{attempt.seconds:.2f} s")
        if verdict.reason:
            out.append(f"      reason: {verdict.reason}")
    if result.error:
        out.append(f"   error: {result.error}")
    label = "safe fallback" if result.used_fallback else "passed reply"
    out.append(f"   child sees ({label}): {result.reply}")
    return "\n".join(out)


def _judge(name: str):
    if name == "code":
        return code_judge.judge
    from ai.evaluation.judge import env_judge

    return env_judge


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", choices=[s.id for s in SCENARIOS] + ["all"], default="all")
    parser.add_argument("--tutor", choices=("scripted", "llm"), default="scripted",
                        help="scripted: fixed drafts, no model. llm: the provider set by LLM_* variables")
    parser.add_argument("--judge", choices=("code", "layered"), default="code",
                        help="layered adds the LLM layer, using the same LLM_* variables")
    parser.add_argument("--rag", action="store_true", help="retrieve pages with ai.rag instead of the scenario's own")
    parser.add_argument("--grade", type=int, default=None, help="grade filter for --rag")
    parser.add_argument("--json", action="store_true", help="also print each turn's log record")
    args = parser.parse_args(argv)

    if args.rag and args.tutor == "scripted":
        parser.error("--rag needs --tutor llm: the scripted drafts cite the scenario's own pages")
    provider = None
    if args.tutor == "llm":
        from ai.evaluation.llm.providers import provider_from_env

        provider = provider_from_env()
    retriever = None
    if args.rag:
        from ai.rag.search import CurriculumRetriever

        retriever = CurriculumRetriever.open()
    judge = _judge(args.judge)

    chosen = [s for s in SCENARIOS if args.scenario in ("all", s.id)]
    for scenario in chosen:
        context = scenario.context
        if retriever is not None:
            context = with_retrieved_pages(context, retriever.retrieve_pages(scenario.rag_query, grade=args.grade))
        generate = llm_tutor(provider, context) if provider else scripted_tutor(scenario.scripted_drafts)
        result = review_turn(generate, context, judge)
        print(format_result(replace(scenario, context=context), result))
        if args.json:
            print(json.dumps(result.record(), ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
