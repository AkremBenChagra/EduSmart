"""Reranking and advanced indexing for EduSmart."""

from typing import List, Tuple

class Reranker:
    """
    Reranks search results using cross-encoder models
    Improves relevance of retrieved documents
    """
    
    def __init__(self):
        """Initialize the reranker"""
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')
            self.available = True
        except Exception as exc:
            print(f"Warning: reranking disabled ({exc})")
            self.model = None
            self.available = False
    
    def rerank(self, query: str, documents: List[Tuple], top_k: int = 3) -> List[Tuple]:
        """
        Rerank documents based on query relevance
        
        Args:
            query: Search query
            documents: List of (document, score) tuples from vector search
            top_k: Number of top results to return
            
        Returns:
            Reranked list of documents
        """
        if not self.available or not documents:
            return documents[:top_k]
        
        try:
            doc_texts = [doc.page_content for doc, _ in documents]
            scores = self.model.predict([[query, doc] for doc in doc_texts])
            ranked = list(zip(documents, scores))
            ranked.sort(key=lambda x: x[1], reverse=True)
            return [doc for doc, _ in ranked[:top_k]]
        except Exception as exc:
            print(f"Warning: reranking failed ({exc})")
            return documents[:top_k]


class QueryExpander:
    """
    Expands queries to improve retrieval
    Generates similar queries and semantic variations
    """
    
    @staticmethod
    def expand_query(query: str, variations: int = 3) -> List[str]:
        """
        Generate query variations
        
        Args:
            query: Original query
            variations: Number of variations to generate
            
        Returns:
            List of query variations
        """
        expanded = [query]
        
        # Simple expansion strategies
        
        # 1. Question to statement
        if query.endswith('?'):
            expanded.append(query[:-1].strip())
        
        # 2. Add synonyms and related terms for common tech terms
        synonyms = {
            'ip network': ['IP protocol', 'internet protocol', 'IP communication'],
            'ethernet': ['ethernet protocol', 'LAN technology', 'ethernet standard'],
            'protocol': ['network protocol', 'communication protocol', 'standard protocol'],
            'router': ['routing device', 'network router', 'routing equipment'],
            'switch': ['network switch', 'ethernet switch', 'switching device'],
            'bandwidth': ['data rate', 'transmission rate', 'capacity'],
        }
        
        query_lower = query.lower()
        for term, alts in synonyms.items():
            if term in query_lower:
                for alt in alts[:variations-len(expanded)+1]:
                    if alt not in expanded:
                        expanded.append(query_lower.replace(term, alt))
        
        return expanded[:variations]


class IndexManager:
    """
    Manages indexing strategies and metadata
    """
    
    def __init__(self, vectorstore):
        """Initialize index manager"""
        self.vectorstore = vectorstore
        self.index_metadata = {}
        self._reranker = None

    def _get_reranker(self):
        """Load the reranker once and reuse it for later searches."""
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker
    
    def get_collection_stats(self):
        """Get statistics about the collection"""
        try:
            collection = self.vectorstore._collection
            stats = {
                "total_docs": collection.count(),
                "indexed": True,
                "embedding_model": "all-MiniLM-L6-v2"
            }
            return stats
        except Exception:
            return {"error": "Unable to get stats"}
    
    def hybrid_search(self, query: str, k: int = 5, rerank: bool = True):
        """
        Perform hybrid search with reranking
        
        Args:
            query: Search query
            k: Number of results
            rerank: Whether to apply reranking
            
        Returns:
            List of (document, score) tuples
        """
        k = max(1, int(k))
        results = self.vectorstore.similarity_search_with_score(query, k=k * 2)
        
        # Rerank if enabled
        if rerank:
            results = self._get_reranker().rerank(query, results, top_k=k)
        else:
            results = results[:k]
        
        return results
    
    def semantic_search(self, query: str, k: int = 5, use_expansion: bool = True):
        """
        Semantic search with query expansion
        
        Args:
            query: Search query
            k: Number of results per query
            use_expansion: Whether to use query expansion
            
        Returns:
            Aggregated search results
        """
        queries = [query]
        
        if use_expansion:
            queries = QueryExpander.expand_query(query, variations=3)
        
        k = max(1, int(k))
        all_results = {}
        
        for q in queries:
            results = self.vectorstore.similarity_search_with_score(q, k=k)
            for doc, score in results:
                metadata = doc.metadata or {}
                doc_id = (
                    metadata.get('source_file') or metadata.get('source'),
                    metadata.get('page'),
                    doc.page_content[:200],
                )
                if doc_id not in all_results:
                    all_results[doc_id] = (doc, score)
                elif score < all_results[doc_id][1]:
                    all_results[doc_id] = (doc, score)
        
        # Chroma returns distance scores, so lower is better.
        sorted_results = sorted(all_results.values(), key=lambda x: x[1])
        return sorted_results[:k]
