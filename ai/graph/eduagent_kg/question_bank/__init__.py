"""Build a question bank from textbook sections, for knowledge tracing.

For each lesson, a model lists every question a student is asked to answer and tags it with
skills from that lesson's knowledge graph. Code then checks every item: the quote must be in
the lesson, skills must come from the lesson, and arithmetic answers are recomputed.
Nothing here is approved: every question starts as ``unreviewed``.
"""
