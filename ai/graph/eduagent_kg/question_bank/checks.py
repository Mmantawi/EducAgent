"""Checks run in code on every question the model returns. None of them call a model."""

import ast
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from uuid import UUID, uuid5

QUESTION_NAMESPACE = UUID("0c7f4a52-3a8e-4d0e-9a51-6f1f0b2d7c39")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
OPERATORS = str.maketrans({"×": "*", "x": "*", "X": "*", "÷": "/", "−": "-", "–": "-", "٫": "."})
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# Share of the quote's words that must appear in the lesson for an approximate match. OCR text
# has broken characters and odd spacing, so an exact match is too strict on its own.
MIN_QUOTE_COVERAGE = 0.85


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).replace("�", " ")
    value = value.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", value.casefold()).strip()


def quote_match(quote: str, text: str) -> str | None:
    """'exact', 'approximate', or None when the quote is not in the lesson."""
    quote_norm, text_norm = normalize_text(quote), normalize_text(text)
    if not quote_norm:
        return None
    if quote_norm in text_norm:
        return "exact"
    quote_words = re.findall(r"\w+", quote_norm)
    if not quote_words:
        return None
    available = Counter(re.findall(r"\w+", text_norm))
    found = 0
    for word, count in Counter(quote_words).items():
        found += min(count, available[word])
    return "approximate" if found / len(quote_words) >= MIN_QUOTE_COVERAGE else None


def make_question_id(book_id: str, section_id: str, source_text: str, question: str) -> str:
    key = "|".join((book_id, section_id, normalize_text(source_text), normalize_text(question)))
    return f"question:{uuid5(QUESTION_NAMESPACE, key)}"


def _plain_numbers(value: str) -> str:
    return THOUSANDS_RE.sub("", unicodedata.normalize("NFKC", value).translate(ARABIC_DIGITS))


def is_calculation(expression: str) -> bool:
    """True when the expression has an operation between numbers, not just a number."""
    text = _plain_numbers(expression).translate(OPERATORS)
    return bool(re.search(r"[\d)]\s*[+\-*/]\s*[\d(.]", text))


def evaluate_expression(expression: str) -> Fraction | None:
    """Exact value of an arithmetic expression (+ - × ÷ and brackets), or None."""
    text = _plain_numbers(expression).translate(OPERATORS).strip().rstrip("=").strip()
    if not text or not re.fullmatch(r"[\d.\s+\-*/()]+", text) or not re.search(r"\d", text):
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(ast.get_source_segment(text, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = value(node.operand)
            return -inner if isinstance(node.op, ast.USub) else inner
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise ZeroDivisionError
            return left / right
        raise ValueError("not arithmetic")

    try:
        return value(tree.body)
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def parse_number(answer: str) -> Fraction | None:
    """The one number in an answer ('8.84', 'الناتج ٨٫٨٤', '3/4', '1 1/2', '12 cm'), or None."""
    text = _plain_numbers(answer).replace("٫", ".")
    mixed = re.fullmatch(r"\D*?(-?\d+)\s+(\d+)\s*/\s*(\d+)\D*", text)
    if mixed and int(mixed.group(3)):
        whole, top, bottom = (int(group) for group in mixed.groups())
        return whole + Fraction(top, bottom) * (-1 if whole < 0 else 1)
    fraction = re.fullmatch(r"\D*?(-?\d+)\s*/\s*(\d+)\D*", text)
    if fraction and int(fraction.group(2)):
        return Fraction(int(fraction.group(1)), int(fraction.group(2)))
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return Fraction(numbers[0]) if len(numbers) == 1 else None


def format_number(value: Fraction) -> str:
    """A decimal when it ends ('0.125'), otherwise a fraction ('1/3')."""
    denominator = value.denominator
    for prime in (2, 5):
        while denominator % prime == 0:
            denominator //= prime
    if denominator != 1:
        return f"{value.numerator}/{value.denominator}"
    places = 0
    while (value * 10 ** places).denominator != 1:
        places += 1
    text = f"{float(value):.{places}f}" if places else str(value.numerator)
    return text


def numbers_missing_from(expression: str, *texts: str) -> list[str]:
    """Numbers used in the expression that the question never mentions."""
    available = set()
    for text in texts:
        available.update(Fraction(n) for n in NUMBER_RE.findall(_plain_numbers(text)))
    missing = []
    for number in NUMBER_RE.findall(_plain_numbers(expression)):
        if Fraction(number) not in available and number not in missing:
            missing.append(number)
    return missing


def answers_match(answer: Fraction, computed: Fraction) -> tuple[bool, bool]:
    """(match, rounded): equal, or equal once the computed value is rounded like the answer."""
    if answer == computed:
        return True, False
    places = 0
    while (answer * 10 ** places).denominator != 1 and places < 6:
        places += 1
    scale = 10 ** places
    rounded = Fraction(round(computed * scale), scale)
    return (rounded == answer and computed.denominator != 1), True


def same_answer(expected: str, given: str, numeric: bool) -> bool:
    """Do two answers say the same? Numbers compare by value ("8,000" = "8000"), text after
    normalizing case, spacing and a final full stop."""
    expected, given = expected.strip(), given.strip()
    if not expected or not given:
        return False
    if numeric:
        want, got = parse_number(expected), parse_number(given)
        if want is not None and got is not None:
            return want == got
    return _plain(expected) == _plain(given)


def _plain(text: str) -> str:
    return re.sub(r"[.\s]+$", "", normalize_text(text))
