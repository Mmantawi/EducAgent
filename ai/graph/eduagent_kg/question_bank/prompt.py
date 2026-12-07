"""The prompt that turns one lesson into a list of questions."""

import re

from eduagent_kg.schemas.documents import TextbookSection

from .schemas import SkillRef

PROMPT_VERSION = "question-bank-v3"
MAX_QUESTIONS = 60  # per lesson, enforced by the response schema; the longest lessons have ~40
SHORTER_LIMIT = 25  # when the first answer was cut off

# OCR sometimes leaves hundreds of one character in a row (752 x "兩" in Grade 5
# Lesson 10). Shown to the model, a run like that makes it repeat itself until the
# answer is cut off, on every retry.
REPEATED_CHARACTER_RE = re.compile(r"(\S)\1{19,}")


def clean_lesson_text(text: str) -> str:
    """Shorten runs of 20 or more of the same character to three."""
    return REPEATED_CHARACTER_RE.sub(lambda m: m.group(1) * 3, text)


SHORTER_PROMPT = (
    "Your last answer was too long and was cut off. List at most 25 questions this time: "
    "keep the ones a student can answer alone first."
)


def skill_label(index: int) -> str:
    return f"S{index + 1}"


def build_question_prompt(section: TextbookSection, skills: list[SkillRef], descriptions: dict[str, str]) -> str:
    if skills:
        skill_lines = "\n".join(
            f"- {skill_label(i)}: {skill.name} ({skill.node_type})"
            + (f": {descriptions[skill.canonical_id]}" if descriptions.get(skill.canonical_id) else "")
            for i, skill in enumerate(skills)
        )
    else:
        skill_lines = "(none: leave skill_ids empty)"
    return f"""You are building a question bank from a Grade {section.grade} {section.subject} textbook lesson.

List EVERY question in the lesson that asks a student to give an answer, in the order they appear.

Include: practice problems, "Try" problems, questions inside activities and story problems,
review and check questions, fill-in-the-blank items, and questions about a table or passage.
Leave out: learning targets, headings, directions that ask for nothing (for example "Select
three colors"), and worked examples whose answer the lesson already works through.

One item per answer. If one prompt asks for several answers, split it, and put the exact
numbers in each question. For example, "Record the Tenths and Ones digit of each weight:
0.65 kg, 1.27 kg" is four questions: "What digit is in the Tenths place of 0.65?",
"What digit is in the Ones place of 0.65?", "What digit is in the Tenths place of 1.27?" and
"What digit is in the Ones place of 1.27?". Never write "for each number" in a question.

Fields of each question:
- source_text: copied EXACTLY from the lesson, the shortest part that asks the question
  (at most about 200 characters), as plain text. Do not fix spelling or spacing, and do not
  add LaTeX or symbols such as \\boxed that are not in the lesson.
- question: the question on its own, so a student can answer it without the lesson. Include
  the numbers, names and context it needs. Show a blank as ___ (for example
  "6 × 9 = 6 × 8 + ___"). Keep the lesson's language.
- answer_type: "number" (one number, decimal, fraction or time), "multiple_choice" (the lesson
  lists options), "short_text" (a word, a symbol such as <, > or =, a digit's place, or a
  short phrase), or "open" (explain, draw, model, describe, discuss, or several values at once).
- choices: the options for multiple_choice, otherwise [].
- answer: the correct answer. Give it whenever it can be found: read it from the lesson or
  from a table written in the text, do the arithmetic, name a digit or its place, compare or
  order numbers, choose the right option. Set answer_in_text to true only if the lesson
  prints the answer. Use "" only for open questions, for answers that depend on a picture or
  table that is not in the text, or for answers that depend on the student's own choice.
- expression: for a "number" answer, the calculation that gives it, using only numbers from
  the question, with at least one of + - × ÷: for example "1.3 × 6.8" or "(45 - 9) ÷ 4".
  For a missing number, the calculation that finds it: for "6 × 9 = 6 × 8 + ___" write
  "6 × 9 - 6 × 8". Never just the answer itself. Use "" if the answer is not a calculation.
- kind: judge the question as you wrote it, not the activity around it. "exercise" if a
  student can answer it alone from the question, even when the lesson asks it inside a
  partner or class activity. "class_activity" only if answering needs a partner, the
  teacher, a spinner, a game or materials (for example "Shade the grid your teacher spins").
- needs_figure: true if the question depends on a picture, grid, number line, diagram or
  table that is not written out in the lesson text.
- skill_ids: the 1 to 3 skills below that the question practises most directly. Every
  math question practises at least one of them: pick the closest. Use [] only for questions
  that are not about math, such as "Which plot would you rather live on?".

Skills taught in this lesson:
{skill_lines}

Lesson: {" > ".join(section.heading_path) or section.heading}
Pages {section.page_start}-{section.page_end}

Lesson text:
\"\"\"
{clean_lesson_text(section.text)}
\"\"\"

Return only JSON: {{"questions": [...]}}. If the lesson asks no questions, return {{"questions": []}}."""
