# Recall failure: --registry-qps

Question: What is the default value for the --registry-qps parameter?
Expected: 5
Source: chunk 28671 (kubernetes, HTML table: "--registry-qps int32  Default: 5")

## v0 retrieved (top 5, dense-only)
0.721  postgresql 13   libpq protocol parameter settings
0.714  kubernetes 1.24 feature gate list
0.709  postgresql 16   PQstatus function
0.709  kubernetes 1.31 yaml config example
0.707  postgresql 13   default port 5432

Target chunk: NOT RETRIEVED.

## Why
1. Dense embeddings cannot match exact identifiers. "--registry-qps" is a literal
   string with little semantic content; the query vector lands near generic
   "default value parameter" space instead.
2. The source chunk is raw HTML table markup (<td>, <tr>, colspan, &nbsp;),
   diluting what signal exists.
3. Score spread across all five results: 0.014. No discrimination between
   relevant and irrelevant — a similarity threshold would not help.

## v1 fixes to test
- Hybrid search: BM25 matches the flag string exactly
- HTML-aware parsing: strip markup, preserve table structure
