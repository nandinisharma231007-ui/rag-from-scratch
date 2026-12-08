# Production Retrieval Workflows Best Practices

## Document Chunking Strategy

Effective chunking balances semantic completeness with retrieval precision. Recommended defaults are a chunk size of 500 to 800 characters with 100 characters of overlap so sentences spanning chunk boundaries retain context.

## Similarity Thresholding

Setting a minimum cosine similarity threshold (such as 0.25) acts as a relevance gate. When an out-of-domain query does not match any chunk above the threshold, the retrieval chain safely abstains instead of feeding unrelated context to the LLM.
