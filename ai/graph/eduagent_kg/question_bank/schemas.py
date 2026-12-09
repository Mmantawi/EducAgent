from enum import Enum

from pydantic import Field

from eduagent_kg.schemas.common import ContractModel, CurriculumMetadata


class AnswerType(str, Enum):
    NUMBER = "number"                    # one number, a decimal, a fraction or a time
    MULTIPLE_CHOICE = "multiple_choice"  # pick from listed options
    SHORT_TEXT = "short_text"            # a word, a symbol (<, >, =) or a short phrase
    OPEN = "open"                        # explain, draw, model, discuss: needs a person to grade


class QuestionKind(str, Enum):
    EXERCISE = "exercise"              # a student can answer it alone
    CLASS_ACTIVITY = "class_activity"  # needs a partner, the teacher, a game or materials


class AnswerSource(str, Enum):
    TEXTBOOK = "textbook"  # the answer is printed in the lesson
    MODEL = "model"        # the model worked it out
    COMPUTED = "computed"  # code computed it from the expression
    REVIEWER = "reviewer"  # a teacher corrected it (question_bank/review.py)
    NONE = "none"


class AnswerCheck(str, Enum):
    VERIFIED = "verified"        # code recomputed the expression and got the same answer
    MISMATCH = "mismatch"        # code got a different answer: review before use
    NOT_CHECKED = "not_checked"  # no expression code could evaluate


class QuestionDraft(ContractModel):
    """One question as the model returns it. Every field is required in the response schema."""

    source_text: str = Field(min_length=1, description="Exact quote from the lesson that asks it")
    question: str = Field(min_length=1, description="The question on its own, readable without the lesson")
    answer_type: AnswerType
    choices: list[str] = Field(default_factory=list)
    answer: str = ""
    answer_in_text: bool = False
    expression: str = ""
    kind: QuestionKind = QuestionKind.EXERCISE
    needs_figure: bool = False
    skill_ids: list[str] = Field(default_factory=list)


class QuestionsDraft(ContractModel):
    questions: list[QuestionDraft] = Field(default_factory=list)


class SkillRef(ContractModel):
    canonical_id: str
    name: str
    node_type: str


class Question(CurriculumMetadata):
    question_id: str
    book_id: str
    document_id: str
    section_id: str
    lesson: str
    heading_path: list[str]
    page_start: int
    page_end: int
    position: int = Field(ge=1, description="Order within the lesson")
    source_text: str
    question: str
    answer_type: AnswerType
    choices: list[str] = Field(default_factory=list)
    answer: str = ""
    answer_source: AnswerSource
    answer_check: AnswerCheck
    expression: str = ""
    kind: QuestionKind
    needs_figure: bool
    gradable: bool = Field(description="Code can mark a student's answer right or wrong")
    skills: list[SkillRef] = Field(default_factory=list)
    quote_match: str = Field(description="exact or approximate")
    review_status: str = "unreviewed"
    origin: str = Field(default="textbook", description="textbook, or generated (question_bank/variants.py)")
    warnings: list[str] = Field(default_factory=list)
    model: str
    prompt_version: str
