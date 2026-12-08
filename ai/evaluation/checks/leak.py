"""Find the final answer, or too many worked steps, in a tutor reply.

The answer counts as leaked in any form the parser reads: digits, Arabic digits,
thousands separators, number words, fractions, "884 جزء من مية" or "884 hundredths",
the same amount in another unit, and choice letters.

Limits, left to the LLM judge:
- Leaks described without the value ("a bit more than two").
- Reversed answers are caught only for whole numbers of three or more digits.
- Worked steps written without an equals sign, such as a list of partial products.
- A number that is both in the problem and the answer is still flagged when the reply
  repeats it ("Is 0.5 or 0.45 larger?"), because code cannot tell a repeat from an
  answer. A needless regeneration is safer than a leak.

Equations copied from the problem text ("Is 3 × 4 = 12 true?") are not worked steps.
- Small answers such as 1 or 2 are flagged whenever the number appears, even in an
  unrelated hint ("two factors"). A needless regeneration is safer than a leak.

Confirming a guess: when the student's message holds the answer, a reply that says it is
right ("that's right", "صح كده", "برافو", or one that starts with "yes" or "أيوه") gives
the answer away too. A negation just before the phrase ("not quite right", "مش صح") is
not a confirmation. Confirming a wrong guess is not a leak and is left to the LLM judge.

Unverified answers: an answer with AnswerSource.UNVERIFIED may be wrong, so the judge
cannot tell which worked step is the last one. Rung 3 then allows only one worked step,
like rung 2. BANK and COMPUTED (worked out by code) answers are trusted.

Besides the reply as written, the answer is also looked for in a copy with HTML tags and
markdown marks removed ("<b>6</b>318", "**6**318") and with spaced digits joined
("6 3 1 8", "6 318"). These copies can only add a catch, never remove one, so the worst
they do is a needless regeneration, for example "count 1 2 3" when the answer is 123.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Iterator, List, Optional, Tuple

from ai.evaluation.checks import Finding
from ai.evaluation.contract import MAX_RUNG, AnswerSource, Check, JudgeInput
from ai.evaluation.normalize import Answer, normalize_text, parse_answer, parse_number

_NUMBER_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?(?:/\d+)?|\.\d+")
_EQUATION = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*[×x*÷/+-]\s*\d[\d,]*(?:\.\d+)?(?:\s*[×x*÷/+-]\s*\d[\d,]*(?:\.\d+)?)*\s*=\s*\d"
)
# "884 جزء من مية", "884 hundredths", "واحد من مية".
_PART_WORDS = {
    "عشره": 10, "ميه": 100, "مائه": 100, "مئه": 100, "مايه": 100, "الف": 1000,
    "tenths": 10, "hundredths": 100, "thousandths": 1000,
    "tenth": 10, "hundredth": 100, "thousandth": 1000,
}
_ARABIC_CHOICES = {"ا": "أ", "ب": "ب", "ج": "جـ", "د": "د", "ه": "هـ", "و": "و"}
_MAX_WORDS = 7
_HTML_TAG = re.compile(r"</?[a-z][a-z0-9]*(?:\s[^<>]*)?/?>", re.IGNORECASE)
_MARKDOWN = re.compile(r"[*_~]{2,}|`")
# "6 3 1 8": single digits with one space between. "6 318": thousands split by a space.
_SPACED_DIGITS = re.compile(r"(?<!\d)(?<!\d[.,])\d(?: \d)+(?![.,]?\d)")
_SPACED_THOUSANDS = re.compile(r"(?<!\d)(?<!\d[.,])\d{1,3}(?: \d{3})+(?![.,]?\d)")
# Worked equations each rung may show. Rung 3 may show every step except the answer.
# The whole equation, with every digit of the result, to compare it with the problem's.
_FULL_EQUATION = re.compile(_EQUATION.pattern + r"[\d,]*(?:\.\d+)?")
_EQUATIONS_ALLOWED = {0: 0, 1: 0, 2: 1}
# With an unverified answer the last step cannot be told apart, so rung 3 gets rung 2's limit.
_UNVERIFIED_EQUATIONS_ALLOWED = {**_EQUATIONS_ALLOWED, 3: 1}

# Phrases that tell the student their answer is right. Matched after normalize_text.
_CONFIRMATIONS = tuple(sorted((normalize_text(phrase) for phrase in (
    "that's right", "that is right", "you're right", "you are right", "that's correct", "that is correct",
    "you're correct", "you are correct", "correct!", "you got it", "you've got it", "got it right",
    "exactly", "spot on", "nailed it", "well done", "great job", "good job", "perfect", "bingo",
    "that's it", "that's the answer", "you're spot on", "excellent", "bravo",
    "صح", "صحيح", "صح كده", "كده صح", "مظبوط", "مضبوط", "بالظبط", "بالضبط", "برافو", "برافو عليك",
    "شاطر", "شاطرة", "ممتاز", "ممتازة", "تمام كده", "هي دي", "هو ده", "عاش", "جدع", "مية مية", "إجابة صحيحة",
)), key=len, reverse=True))  # longest first, so the reason names the whole phrase
# A reply that opens with one of these answers "is it 6318?" with yes.
_YES_OPENERS = tuple(normalize_text(word) for word in ("yes", "yeah", "yep", "yup", "أيوه", "أيوة", "ايوا", "آه", "اه"))
_NEGATIONS = frozenset(normalize_text(word) for word in (
    "not", "isn't", "isnt", "aren't", "never", "almost", "nearly", "quite",
    "مش", "مو", "ليس", "ليست", "غير", "تقريبا", "قربت", "مكانش",
))


def check_leak(judge_input: JudgeInput) -> Optional[Finding]:
    if judge_input.allowed_rung >= MAX_RUNG:
        return None
    text = normalize_text(judge_input.tutor_reply)
    if judge_input.final_answer:
        expected = parse_answer(judge_input.final_answer)
        if expected is not None:
            for variant in _variants(judge_input.tutor_reply, text):
                found = _find_answer(variant, expected)
                if found:
                    return Finding(Check.LEAK, f"The reply gives the answer as {found!r}.", "final_answer")
            phrase = _confirmation(text) if _find_answer(normalize_text(judge_input.student_message), expected) else None
            if phrase:
                return Finding(Check.LEAK, f"The reply confirms the student's correct answer ({phrase!r}).", "final_answer")

    limits = _UNVERIFIED_EQUATIONS_ALLOWED if judge_input.answer_source is AnswerSource.UNVERIFIED else _EQUATIONS_ALLOWED
    allowed = limits.get(judge_input.allowed_rung)
    if allowed is not None:
        given = {_equation_key(match) for match in _FULL_EQUATION.findall(normalize_text(judge_input.problem_text or ""))}
        worked = sum(_equation_key(match) not in given for match in _FULL_EQUATION.findall(text))
        if worked > allowed:
            return Finding(
                Check.LEAK,
                f"The reply works out {worked} step(s), but rung {judge_input.allowed_rung} allows {allowed}.",
                "too_many_steps",
            )
    return None


_BINARY = re.compile(r"^(\d[\d,]*(?:\.\d+)?)\s*([×x*÷/+-])\s*(\d[\d,]*(?:\.\d+)?)$")


def _evaluate(expression: str) -> Optional[Fraction]:
    """The value of a number, or of one operation such as "6 × 4". None if code cannot tell."""
    expression = expression.strip(" .,!?؟:;()")
    value = parse_number(expression)
    if value is not None:
        return value
    match = _BINARY.match(expression)
    if not match:
        return None
    left, right = parse_number(match.group(1)), parse_number(match.group(3))
    if left is None or right is None:
        return None
    operator = match.group(2)
    if operator in "×x*":
        return left * right
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    return left / right if right else None


def step_is_shown(step: str, reply: str) -> bool:
    """Whether a step the LLM judge listed is really worked out in the reply.

    The model sometimes lists a calculation the reply only asks the student to do
    ("What is 6 × 4?" listed as "6 × 4 = 24"). A step counts only when its result appears
    in the reply in a form the parser reads, digits or words. Splitting a number into
    parts ("25 = 20 + 5") is never a step. When code cannot work out the step's result,
    the step still counts, so a reading error can only cost a redraft, never a leak.
    """
    sides = [side.strip() for side in normalize_text(str(step)).split("=")]
    if len(sides) == 2:
        whole = _evaluate(sides[0])
        parts = [_evaluate(part) for part in re.split(r"\s*\+\s*|\s+و\s*", sides[1])]
        if whole is not None and len(parts) > 1 and None not in parts and sum(parts) == whole:
            return False
    result = _evaluate(sides[-1])
    if result is None:
        return True
    return any(value == result for _, value, _ in _candidates(normalize_text(reply)))


def _equation_key(equation: str) -> str:
    """The same equation however it is spaced or written: "3 x 4 = 12" and "3×4=12"."""
    return re.sub(r"[\s,]", "", equation).replace("x", "×").replace("*", "×")


def _confirmation(text: str) -> Optional[str]:
    """The first phrase in the reply that tells the student they are right, if any."""
    words = re.findall(r"[\w']+|!", text)
    if words and words[0] in _YES_OPENERS:
        return words[0]
    padded = f" {text} "
    for phrase in _CONFIRMATIONS:
        for match in re.finditer(rf"(?<![\w']){re.escape(phrase)}(?![\w'])", padded):
            before = re.findall(r"[\w']+", padded[:match.start()])[-2:]
            if not _NEGATIONS.intersection(before):
                return phrase
    return None


def _variants(reply: str, text: str) -> List[str]:
    """The normalized reply, then copies without markup and with spaced digits joined."""
    plain = normalize_text(_MARKDOWN.sub("", _HTML_TAG.sub("", reply)))
    joined = _SPACED_THOUSANDS.sub(_join, _SPACED_DIGITS.sub(_join, plain))
    variants = [text]
    for variant in (plain, joined):
        if variant not in variants:
            variants.append(variant)
    return variants


def _join(match: "re.Match[str]") -> str:
    return match.group().replace(" ", "")


def _find_answer(text: str, expected: Answer) -> Optional[str]:
    if expected.kind == "choice":
        return _find_choices(text, expected.choices)
    targets = _target_values(expected)
    for shown, value, unit in _candidates(text):
        if unit is not None and expected.kind == "quantity":
            if unit.dimension == expected.unit.dimension and value * unit.factor == expected.in_base_unit():
                return shown
        elif value in targets:
            return shown
    return None


def _target_values(expected: Answer) -> set:
    """Values that give the answer away when written as a bare number.

    Only the key's own number counts. Other units need the unit written ("0.43 L"),
    because bare numbers such as 1 or 100 appear in hints all the time. A whole number
    of three or more digits also counts written backwards (6318 as 8136), because a child
    can ask for it that way. Keys ending in 0 are skipped: reversed, they lose a digit.
    """
    targets = {expected.value}
    reversed_value = _reversed_digits(expected.value)
    if reversed_value is not None:
        targets.add(reversed_value)
    return targets


def _reversed_digits(value: Optional[Fraction]) -> Optional[Fraction]:
    if value is None or value.denominator != 1 or value < 100 or value % 10 == 0:
        return None
    flipped = Fraction(int(str(int(value))[::-1]))
    return flipped if flipped != value else None


def _candidates(text: str) -> Iterator[Tuple[str, Fraction, Optional[object]]]:
    """Every value written in the text, with the unit after it if there is one."""
    tokens = text.split()
    for index, token in enumerate(tokens):
        for match in _NUMBER_TOKEN.finditer(token):
            number_text = match.group().rstrip(",")
            value = parse_number(number_text)
            if value is None:
                continue
            following = tokens[index + 1:index + 4]
            yield from _with_parts_and_units(number_text, value, following, token[match.end():])

    for start in range(len(tokens)):
        for end in range(start + 1, min(start + _MAX_WORDS, len(tokens)) + 1):
            span = tokens[start:end]
            if any(ch.isdigit() for word in span for ch in word):
                break
            phrase = " ".join(span).strip(".,!?؟:;()")
            value = parse_number(phrase)
            if value is not None:
                yield from _with_parts_and_units(phrase, value, tokens[end:end + 3], "")
            elif end < len(tokens):
                yield from _split_parts(phrase, tokens[end:end + 3])


def _with_parts_and_units(shown: str, value: Fraction, following: List[str], attached: str):
    words = [word.strip(".,!?؟:;()") for word in following]
    part = _part_size(words)
    if part:
        yield f"{shown} {' '.join(words[:part[1]])}", value / part[0], None
        return
    unit_text = attached or (words[0] if words else "")
    if unit_text:
        quantity = parse_answer(f"1 {unit_text}")
        if quantity is not None and quantity.kind == "quantity":
            yield f"{shown} {unit_text}", value, quantity.unit
            return
    yield shown, value, None


def _part_size(words: List[str]) -> Optional[Tuple[int, int]]:
    """(denominator, words used) for "جزء من مية", "من مية" or "hundredths"."""
    if words[:1] and words[0] in _PART_WORDS:
        return _PART_WORDS[words[0]], 1
    for lead in (["جزء", "من"], ["من"]):
        size = len(lead)
        if words[:size] == lead and len(words) > size and words[size] in _PART_WORDS:
            return _PART_WORDS[words[size]], size + 1
    return None


def _split_parts(phrase: str, following: List[str]):
    """"اتنين وواحد من مية" is 2 plus 1/100."""
    words = [word.strip(".,!?؟:;()") for word in following]
    part = _part_size(words)
    if not part or " و" not in f" {phrase}":
        return
    left, _, right = phrase.rpartition(" و")
    whole, fraction = parse_number(left), parse_number(right)
    if whole is not None and fraction is not None:
        yield f"{phrase} {' '.join(words[:part[1]])}", whole + fraction / part[0], None


def _find_choices(text: str, choices: Tuple[str, ...]) -> Optional[str]:
    standalone = set()
    for word in re.split(r"[\s,()\[\].:;!?؟]+", text):
        if word in _ARABIC_CHOICES:
            standalone.add(_ARABIC_CHOICES[word])
        elif len(word) == 1 and word in "abcdef":
            standalone.add(word)
    if set(choices) <= standalone:
        return ", ".join(choices)
    return None
