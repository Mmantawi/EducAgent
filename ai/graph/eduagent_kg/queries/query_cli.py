"""Retrieve from the knowledge graph, from Neo4j or straight from a canonical-graph JSON file.

    python -m eduagent_kg.queries.query_cli search "subtract with regrouping"
    python -m eduagent_kg.queries.query_cli context "vertical multiplication" --max-depth 2
    python -m eduagent_kg.queries.query_cli related <concept_id>

    # No database: load the JSON file in memory. --include-unreviewed follows links nobody has
    # reviewed yet (each result says approved=true/false).
    python -m eduagent_kg.queries.query_cli --graph data/g3t1/kaggle_step4/canonical-graph.final.json \\
        --include-unreviewed context "division with a remainder"
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

from eduagent_kg.config import Settings
from eduagent_kg.console import configure_utf8_stdout
from eduagent_kg.schemas.graph import CanonicalGraph

from .memory import InMemoryGraphRepository
from .service import GraphQueryService
from .tutor_context import build_tutor_graph_context

CONCEPT_COMMANDS = ("concept", "prerequisites", "dependents", "related", "sources")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query the EduAgent knowledge graph.")
    parser.add_argument("--graph", type=Path, help="Canonical-graph JSON to query instead of Neo4j")
    parser.add_argument("--include-unreviewed", action="store_true",
                        help="Also follow unreviewed and candidate links (preview)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    search = subparsers.add_parser("search", help="Find concepts and skills by text")
    search.add_argument("query")
    search.add_argument("--subject")
    search.add_argument("--grade", type=int)
    search.add_argument("--limit", type=int, default=5)
    context = subparsers.add_parser("context", help="Tutor context for a topic or concept_id")
    context.add_argument("query")
    context.add_argument("--section-id", action="append", default=[],
                         help="Section RAG retrieved for the query, best first; repeatable")
    context.add_argument("--max-depth", type=int, default=1)
    for name in CONCEPT_COMMANDS:
        command = subparsers.add_parser(name)
        command.add_argument("concept_id")
        if name == "prerequisites":
            command.add_argument("--max-depth", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    with _service(args, parser) as service:
        result = run(service, args, parser)
    print(result.model_dump_json(indent=2))
    return 0 if getattr(result, "found", True) else 1


def run(service: GraphQueryService, args, parser: argparse.ArgumentParser):
    unreviewed = args.include_unreviewed
    if args.command == "search":
        return service.search_concepts(
            args.query, subject=args.subject, grade=args.grade, limit=args.limit
        )
    if args.command == "context":
        return build_tutor_graph_context(
            service, args.query, section_ids=args.section_id,
            max_prerequisite_depth=args.max_depth, include_unreviewed=unreviewed,
        )
    concept = service.get_concept(args.concept_id)
    if concept is None:
        parser.error(f"Concept not found: {args.concept_id}")
    if args.command == "concept":
        return concept
    if args.command == "prerequisites":
        return service.get_prerequisites(
            args.concept_id, max_depth=args.max_depth, include_unreviewed=unreviewed
        )
    if args.command == "dependents":
        return service.get_dependents(args.concept_id, include_unreviewed=unreviewed)
    if args.command == "related":
        return service.get_related_concepts(args.concept_id, include_unreviewed=unreviewed)
    return service.get_concept_sources(args.concept_id)


@contextmanager
def _service(args, parser):
    if args.graph:
        repository = InMemoryGraphRepository()
        graph = CanonicalGraph.model_validate_json(args.graph.read_text(encoding="utf-8"))
        repository.import_graph(graph, include_unreviewed=args.include_unreviewed)
        yield GraphQueryService(repository)
        return
    from eduagent_kg.storage import Neo4jGraphStore

    from .neo4j import Neo4jGraphQueryRepository

    settings = Settings()
    if not settings.neo4j_password:
        parser.error("EDUAGENT_KG_NEO4J_PASSWORD is required (or pass --graph <file.json>)")
    store = Neo4jGraphStore.connect(
        settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password,
        database=settings.neo4j_database,
    )
    try:
        store.verify_connectivity()
        yield GraphQueryService(Neo4jGraphQueryRepository(store.driver, database=store.database))
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
