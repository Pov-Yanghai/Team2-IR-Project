# PageRank and HITS suitability

PageRank estimates the importance of a node from the incoming links it receives,
with links from important nodes contributing more. HITS assigns each node a hub
score (linking to useful authorities) and an authority score (linked from useful
hubs). Both methods rely on a graph whose edges encode meaningful relationships.

The LinkedIn Job Postings 2023–2024 tables used here contain postings, company
metadata, skills, industries, benefits, and source URLs. They do not provide
reliable job-to-job links or a citation/follow graph between postings. A shared
skill, company, or keyword could be used to manufacture edges, but those edges
would represent a newly chosen similarity graph, not relationships observed in
the source data. Applying PageRank or HITS to such a graph would therefore add an
unsupported ranking signal and could amplify popular generic terms.

For this project, PageRank and HITS are analysis-only and are not part of the core
ranker. BM25 and TF-IDF use the available text evidence directly, while Boolean
retrieval applies explicit constraints. A future graph-ranking experiment would
need a documented, defensible edge definition and separate evaluation against
the same human judgments before it could support a relevance claim.
