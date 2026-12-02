from typing import Literal

from pydantic import Field

from .common import ContractModel
from .enums import NodeType, RelationshipType
from .provenance import SourceReference


class ConceptSummary(ContractModel):
    """A learning node: a Concept or a Skill."""

    concept_id: str
    node_type: NodeType = NodeType.CONCEPT
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    subject: str
    grade: int


class ConceptDetail(ConceptSummary):
    original_language: str
    sources: list[SourceReference] = Field(default_factory=list)


class RelationshipPathItem(ContractModel):
    concept: ConceptSummary
    depth: int = Field(ge=1)
    relationship_type: RelationshipType
    direction: str
    from_concept_id: str | None = Field(
        default=None, description="In a tutor context: the entry concept this was reached from"
    )
    relationship_ids: list[str] = Field(default_factory=list)
    description: str | None = Field(default=None, description="What the link means (single-hop only)")
    approved: bool = Field(default=True, description="Every link on the path is human-approved")
    provenance: list[SourceReference] = Field(default_factory=list)


class ConceptSearchResponse(ContractModel):
    query: str
    results: list[ConceptSummary]


class PrerequisiteResponse(ContractModel):
    concept_id: str
    max_depth: int
    prerequisites: list[RelationshipPathItem]


class DependentsResponse(ContractModel):
    concept_id: str
    dependents: list[RelationshipPathItem]


class RelatedConceptsResponse(ContractModel):
    concept_id: str
    related: list[RelationshipPathItem]


class ExerciseSummary(ContractModel):
    exercise_id: str
    name: str
    description: str | None = None
    subject: str
    grade: int
    relationship_id: str
    provenance: list[SourceReference] = Field(default_factory=list)


class ExercisesResponse(ContractModel):
    concept_id: str
    exercises: list[ExerciseSummary]


class ConceptSourcesResponse(ContractModel):
    concept_id: str
    sources: list[SourceReference]


class ImportStatistics(ContractModel):
    graph_id: str
    nodes_submitted: int = Field(ge=0)
    approved_relationships_submitted: int = Field(ge=0)
    relationships_excluded: int = Field(ge=0)


class RAGSectionRequest(ContractModel):
    document_id: str
    book_id: str
    section_id: str
    page_start: int
    page_end: int


class TutorGraphContext(ContractModel):
    query: str
    found: bool
    entry_method: Literal["concept_id", "sections", "text"] | None = Field(
        default=None, description="How the entry concepts were chosen"
    )
    concept: ConceptDetail | None = Field(default=None, description="Best entry concept")
    entry_concepts: list[ConceptDetail] = Field(
        default_factory=list, description="Every entry concept, best first, including `concept`"
    )
    unmatched_section_ids: list[str] = Field(
        default_factory=list, description="Requested sections with no concepts in the graph. If "
        "all are unmatched, RAG and graph were probably built from different textbook.json files"
    )
    prerequisites: list[RelationshipPathItem] = Field(default_factory=list)
    related: list[RelationshipPathItem] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    rag_section_requests: list[RAGSectionRequest] = Field(default_factory=list)
