"""Part D: Retrieval-Augmented Generation for biomedical questions."""

from .chunk import chunk_single_abstract, chunk_all, check_lengths, CHUNK_SIZE, OVERLAP
from .embed import load_chunks, load_encoder, encode, build_index, encode_questions
from .search import (
    load_index,
    search,
    chunks_to_abstracts,
    retrieve_for_question,
    evaluate_retrieval,
    recall_at_k_curve,
    get_top_chunks_for_generation,
)
from .generate import (
    load_generator,
    build_prompt,
    generate_answer,
    extract_citations,
    evaluate_generation,
    compute_aggregate_metrics,
    save_results,
)

__all__ = [
    # chunk.py
    "chunk_single_abstract",
    "chunk_all",
    "check_lengths",
    "CHUNK_SIZE",
    "OVERLAP",
    # embed.py
    "load_chunks",
    "load_encoder",
    "encode",
    "build_index",
    "encode_questions",
    # search.py
    "load_index",
    "search",
    "chunks_to_abstracts",
    "retrieve_for_question",
    "evaluate_retrieval",
    "recall_at_k_curve",
    "get_top_chunks_for_generation",
    # generate.py
    "load_generator",
    "build_prompt",
    "generate_answer",
    "extract_citations",
    "evaluate_generation",
    "compute_aggregate_metrics",
    "save_results",
]