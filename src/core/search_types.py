"""Shared result contracts for search, cache and asynchronous callers."""

from typing import TypedDict

import pandas as pd

from .query_analyzer import QueryAnalysis


class SearchFilters(TypedDict, total=False):
    keywords: list[str]
    doc_type_hint: str
    temporal_hint: str


class RerankingStats(TypedDict, total=False):
    enabled: bool
    reason: str
    model: str
    time_ms: float
    reranked_count: int


class SearchStats(TypedDict, total=False):
    mode: str
    query: str
    query_analysis: QueryAnalysis
    filtered_to_ids: int
    bm25_results: int
    vector_results: int
    combined_results: int
    alpha: float
    search_expanded: bool
    filtering: str
    filters_applied: SearchFilters
    clusters_searched: list[int]
    cluster_filtered_count: int
    doc_type_boost: str
    temporal_sort: str
    keyword_boost: list[str]
    filtered_search_space: int
    results_count: int
    reranking: RerankingStats
    cached: bool
    error: str
    secondary_index_stale: bool
    secondary_index_error: str


SearchResult = tuple[pd.DataFrame | None, SearchStats]
