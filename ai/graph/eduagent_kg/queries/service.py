from abc import ABC, abstractmethod

from eduagent_kg.schemas.enums import ReviewStatus
from eduagent_kg.schemas.queries import (
    ConceptDetail, ConceptSearchResponse, ConceptSourcesResponse, ConceptSummary,
    DependentsResponse,
    ExercisesResponse, PrerequisiteResponse, RelatedConceptsResponse,
)


class GraphQueryRepository(ABC):
    """Reads learning nodes (Concepts and Skills). ``statuses`` is the set of relationship
    review statuses a traversal may follow."""

    @abstractmethod
    def search_concepts(self, query: str, subject: str | None, grade: int | None, limit: int): ...

    @abstractmethod
    def get_concept(self, concept_id: str): ...

    @abstractmethod
    def get_concepts_for_sections(self, section_ids: list[str]) -> dict[str, list[ConceptSummary]]:
        """Learning nodes found in each textbook section. Sections without any are left out."""

    @abstractmethod
    def get_prerequisites(self, concept_id: str, max_depth: int, statuses: frozenset[str]): ...

    @abstractmethod
    def get_dependents(self, concept_id: str, statuses: frozenset[str]): ...

    @abstractmethod
    def get_related_concepts(self, concept_id: str, statuses: frozenset[str]): ...

    @abstractmethod
    def get_exercises(self, concept_id: str, statuses: frozenset[str]): ...

    @abstractmethod
    def get_concept_sources(self, concept_id: str): ...


class SemanticConceptSearchProvider(ABC):
    """Future extension point that preserves the public search response contract."""

    @abstractmethod
    def search(self, query: str, subject: str | None, grade: int | None, limit: int): ...


APPROVED_ONLY = frozenset({ReviewStatus.APPROVED.value})
# Preview: everything the pipeline produced except links a reviewer rejected.
NOT_REJECTED = frozenset(status.value for status in ReviewStatus if status != ReviewStatus.REJECTED)


def review_statuses(include_unreviewed: bool) -> frozenset[str]:
    return NOT_REJECTED if include_unreviewed else APPROVED_ONLY


def approved_description(description: str | None, review_status: str | None) -> str | None:
    """Descriptions are written by the model and can be wrong, so only approved ones are used,
    even in a preview. Reviewers read the others in the review queue."""
    return description if review_status in APPROVED_ONLY else None


class GraphQueryService:
    def __init__(self, repository: GraphQueryRepository) -> None:
        self.repository = repository

    def search_concepts(
        self, query: str, subject: str | None = None, grade: int | None = None, limit: int = 5
    ) -> ConceptSearchResponse:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        return ConceptSearchResponse(
            query=query,
            results=self.repository.search_concepts(query, subject, grade, limit),
        )

    def get_concept(self, concept_id: str) -> ConceptDetail | None:
        return self.repository.get_concept(concept_id)

    def get_concepts_for_sections(self, section_ids: list[str]) -> dict[str, list[ConceptSummary]]:
        """Entry point from RAG: ``section_id`` -> the concepts and skills found in it."""
        return self.repository.get_concepts_for_sections(section_ids) if section_ids else {}

    def get_prerequisites(
        self, concept_id: str, max_depth: int = 1, *, include_unreviewed: bool = False
    ) -> PrerequisiteResponse:
        if not 1 <= max_depth <= 10:
            raise ValueError("max_depth must be between 1 and 10")
        return PrerequisiteResponse(
            concept_id=concept_id, max_depth=max_depth,
            prerequisites=self.repository.get_prerequisites(
                concept_id, max_depth, review_statuses(include_unreviewed)
            ),
        )

    def get_dependents(
        self, concept_id: str, *, include_unreviewed: bool = False
    ) -> DependentsResponse:
        return DependentsResponse(
            concept_id=concept_id, dependents=self.repository.get_dependents(
                concept_id, review_statuses(include_unreviewed)
            ),
        )

    def get_related_concepts(
        self, concept_id: str, *, include_unreviewed: bool = False
    ) -> RelatedConceptsResponse:
        return RelatedConceptsResponse(
            concept_id=concept_id, related=self.repository.get_related_concepts(
                concept_id, review_statuses(include_unreviewed)
            ),
        )

    def get_exercises(
        self, concept_id: str, *, include_unreviewed: bool = False
    ) -> ExercisesResponse:
        return ExercisesResponse(
            concept_id=concept_id, exercises=self.repository.get_exercises(
                concept_id, review_statuses(include_unreviewed)
            ),
        )

    def get_concept_sources(self, concept_id: str) -> ConceptSourcesResponse:
        return ConceptSourcesResponse(
            concept_id=concept_id, sources=self.repository.get_concept_sources(concept_id)
        )
