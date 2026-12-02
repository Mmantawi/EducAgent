from collections.abc import Sequence

from eduagent_kg.resolution.normalization import normalize_text
from eduagent_kg.schemas.queries import ConceptDetail, RAGSectionRequest, TutorGraphContext

from .search import match_score
from .service import GraphQueryService


def build_tutor_graph_context(
    service: GraphQueryService, query_or_id: str, *, section_ids: Sequence[str] = (),
    max_entry_concepts: int = 3, max_prerequisite_depth: int = 1,
    include_unreviewed: bool = False,
) -> TutorGraphContext:
    """Everything the tutor needs about a question: the concepts and skills it is about, what
    must be learned before them, what they link to, and the textbook sections they come from.

    Pass the ``section_ids`` RAG retrieved for the question, best first, to start from the
    concepts in those sections. Without them, or if the graph has no concepts for any of
    them, the starting concepts come from a word search instead (see ``entry_method``).
    """
    if max_entry_concepts < 1:
        raise ValueError("max_entry_concepts must be at least 1")
    section_ids = list(dict.fromkeys(section_ids))
    by_section = service.get_concepts_for_sections(section_ids)
    unmatched = [section_id for section_id in section_ids if section_id not in by_section]

    concept = service.get_concept(query_or_id)
    if concept is not None:
        entry_method, entries = "concept_id", [concept]
    elif by_section:
        entry_method = "sections"
        entries = _from_sections(
            service, query_or_id, section_ids, by_section, max_entry_concepts
        )
    else:
        entry_method = "text"
        entries = _from_text(service, query_or_id, max_entry_concepts)
    if not entries:
        return TutorGraphContext(
            query=query_or_id, found=False, unmatched_section_ids=unmatched
        )

    prerequisites, related = {}, {}
    sources = []
    for entry in entries:
        sources.extend(entry.sources)
        came_from = {"from_concept_id": entry.concept_id}
        for item in service.get_prerequisites(
            entry.concept_id, max_depth=max_prerequisite_depth,
            include_unreviewed=include_unreviewed,
        ).prerequisites:
            known = prerequisites.get(item.concept.concept_id)
            if known is None or item.depth < known.depth:
                prerequisites[item.concept.concept_id] = item.model_copy(update=came_from)
        for item in service.get_related_concepts(
            entry.concept_id, include_unreviewed=include_unreviewed
        ).related:
            # A link between two entry concepts is found from both ends; keep it once.
            related.setdefault(tuple(item.relationship_ids), item.model_copy(update=came_from))
    for concept_id in prerequisites:
        sources.extend(service.get_concept_sources(concept_id).sources)

    unique_sources = list({source.source_ref_id: source for source in sources}.values())
    rag_requests = [
        RAGSectionRequest(
            document_id=source.document_id, book_id=source.book_id,
            section_id=source.section_id, page_start=source.page_start,
            page_end=source.page_end,
        )
        for source in {
            (item.document_id, item.book_id, item.section_id, item.page_start, item.page_end): item
            for item in unique_sources
        }.values()
    ]
    return TutorGraphContext(
        query=query_or_id, found=True, entry_method=entry_method,
        concept=entries[0], entry_concepts=entries, unmatched_section_ids=unmatched,
        prerequisites=sorted(
            prerequisites.values(), key=lambda item: (item.depth, item.concept.name)
        ),
        related=list(related.values()), sources=unique_sources,
        rag_section_requests=rag_requests,
    )


def _from_sections(
    service, query, section_ids, by_section, limit
) -> list[ConceptDetail]:
    """Concepts sharing the most words with the question first; RAG's section order breaks
    ties, so it decides alone when no words match ("what is 345 + 278")."""
    best_rank, concepts = {}, {}
    for rank, section_id in enumerate(section_ids, start=1):
        for concept in by_section.get(section_id, []):
            best_rank.setdefault(concept.concept_id, rank)
            concepts[concept.concept_id] = concept

    ordered = sorted(concepts.values(), key=lambda c: (
        -match_score(query, c.name, c.aliases, c.description),
        best_rank[c.concept_id], len(c.name.split()), c.name,
    ))
    return [service.get_concept(concept.concept_id) for concept in ordered[:limit]]


def _from_text(service, query, limit) -> list[ConceptDetail]:
    matches = service.search_concepts(query, limit=limit).results
    if matches:
        names = [matches[0].name, *matches[0].aliases]
        if normalize_text(query) in {normalize_text(name) for name in names}:
            matches = matches[:1]  # the question is exactly this concept's name
    return [service.get_concept(match.concept_id) for match in matches]
