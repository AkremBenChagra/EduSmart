"""LLM integration, summarization, web search, and RAG orchestration."""

from typing import Optional, List
from pathlib import Path

from config import LLM_MODEL, LLM_PROVIDER, TOP_K
from prompts import PromptTemplates
import os

class LLMProvider:
    """
    Manages LLM interactions with different providers
    """
    
    def __init__(self, provider: Optional[str] = None, model_name: Optional[str] = None):
        """
        Initialize LLM provider
        
        Args:
            provider: 'huggingface', 'openai', or 'ollama'
        """
        self.provider = (provider or LLM_PROVIDER).lower()
        self.model_name = model_name or LLM_MODEL
        self._llm = None
        self._initialized = False

    @property
    def llm(self):
        """Load the model lazily so app startup remains responsive."""
        if not self._initialized:
            self._llm = self._init_llm()
            self._initialized = True
        return self._llm
    
    def _init_llm(self):
        """Initialize the appropriate LLM"""
        if self.provider in {"none", "disabled"}:
            return None

        if self.provider == "huggingface":
            try:
                from langchain_huggingface import HuggingFacePipeline
                device = -1
                try:
                    import torch

                    device = 0 if torch.cuda.is_available() else -1
                except Exception:
                    device = -1

                return HuggingFacePipeline.from_model_id(
                    model_id=self.model_name,
                    task="text-generation",
                    device=device,
                    model_kwargs={
                        "trust_remote_code": True,
                    },
                    pipeline_kwargs={
                        "max_new_tokens": 256,
                        "temperature": 0.7,
                        "do_sample": True,
                    }
                )
            except Exception as e:
                print(f"Warning: Could not load HuggingFace LLM: {e}")
                return None
        
        elif self.provider == "ollama":
            try:
                from langchain_community.llms import Ollama
                model = os.getenv("OLLAMA_MODEL", "mistral")
                return Ollama(model=model, base_url="http://localhost:11434")
            except Exception as e:
                print(f"Warning: Could not connect to Ollama: {e}")
                return None
        
        elif self.provider == "openai":
            try:
                from langchain_openai import ChatOpenAI
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    print("Warning: OPENAI_API_KEY not set")
                    return None
                model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
                return ChatOpenAI(api_key=api_key, model=model)
            except Exception as e:
                print(f"Warning: Could not initialize OpenAI: {e}")
                return None
        
        print(f"Warning: Unknown LLM provider '{self.provider}'")
        return None
    
    def generate(self, prompt: str) -> Optional[str]:
        """Generate text using the LLM"""
        llm = self.llm
        if not llm:
            return (
                "LLM not available. Configure LLM_PROVIDER/LLM_MODEL or "
                "OPENAI_API_KEY to generate an answer from the retrieved sources."
            )
        
        try:
            result = llm.invoke(prompt)
            # Handle different return types
            if hasattr(result, 'content'):
                return result.content
            return str(result)
        except Exception as e:
            return f"Error: {e}"


class Summarizer:
    """
    Summarization service using LLM
    """
    
    def __init__(self, llm_provider: Optional[LLMProvider] = None):
        """Initialize summarizer"""
        self.llm = llm_provider or LLMProvider()
    
    def summarize(self, content: str, style: str = "bullet_points") -> str:
        """
        Summarize content
        
        Args:
            content: Text to summarize
            style: 'bullet_points', 'paragraph', or 'headline'
            
        Returns:
            Summarized content
        """
        prompt = PromptTemplates.format_prompt('summarize', content=content)
        
        if style == "bullet_points":
            prompt += "\nFormat the summary as bullet points."
        elif style == "paragraph":
            prompt += "\nFormat the summary as a single paragraph."
        elif style == "headline":
            prompt += "\nProvide only a one-sentence headline summary."
        
        return self.llm.generate(prompt)
    
    def extract_key_points(self, content: str, num_points: int = 5) -> List[str]:
        """Extract key points from content"""
        prompt = f"""Extract the {num_points} most important key points from this text:

Content:
{content}

Return only the key points as a numbered list."""
        
        result = self.llm.generate(prompt)
        if result:
            return result.split('\n')
        return []


class WebSearcher:
    """
    Web search integration for supplementary information
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize web searcher
        
        Args:
            api_key: API key for search service (Serper, Google, etc.)
        """
        self.api_key = api_key or os.getenv("SEARCH_API_KEY")
        self.available = self.api_key is not None
    
    def search(self, query: str, num_results: int = 5) -> List[dict]:
        """
        Search the web for information
        
        Args:
            query: Search query
            num_results: Number of results to return
            
        Returns:
            List of search results with title, link, snippet
        """
        if not self.available:
            return []
        
        try:
            import requests
            
            # Using Serper.dev API (free tier available)
            url = "https://google.serper.dev/search"
            headers = {
                'X-API-KEY': self.api_key,
                'Content-Type': 'application/json'
            }
            payload = {
                'q': query,
                'num': num_results
            }
            
            response = requests.post(url, json=payload, headers=headers)
            
            if response.status_code == 200:
                data = response.json()
                results = []
                
                for item in data.get('organic', [])[:num_results]:
                    results.append({
                        'title': item.get('title'),
                        'link': item.get('link'),
                        'snippet': item.get('snippet')
                    })
                
                return results
            
        except Exception as e:
            print(f"Web search error: {e}")
        
        return []
    
    def augment_answer(self, question: str, base_answer: str, 
                       use_web: bool = False) -> str:
        """
        Augment answer with web search results
        
        Args:
            question: Original question
            base_answer: Base answer from RAG
            use_web: Whether to search the web
            
        Returns:
            Augmented answer
        """
        if not use_web or not self.available:
            return base_answer
        
        # Search for additional info
        web_results = self.search(question, num_results=3)
        
        if not web_results:
            return base_answer
        
        # Format web results
        web_info = "\n\nAdditional Web Results:\n"
        for i, result in enumerate(web_results, 1):
            web_info += f"{i}. {result['title']}\n   {result['snippet']}\n   Link: {result['link']}\n"
        
        return base_answer + web_info


class RAGChain:
    """
    Complete RAG chain combining retrieval, reranking, and generation
    """
    
    def __init__(self, vectorstore, llm_provider: Optional[LLMProvider] = None,
                 use_reranking: bool = True, use_summarization: bool = False):
        """
        Initialize RAG chain
        
        Args:
            vectorstore: Chroma vectorstore
            llm_provider: LLM provider instance
            use_reranking: Whether to use reranking
            use_summarization: Whether to summarize results
        """
        self.vectorstore = vectorstore
        self.llm = llm_provider or LLMProvider()
        self.use_reranking = use_reranking
        self.use_summarization = use_summarization
        self.web_searcher = WebSearcher()
        self.summarizer = Summarizer(self.llm)
        
        if use_reranking:
            from reranker import IndexManager
            self.index_manager = IndexManager(vectorstore)
        else:
            self.index_manager = None

    def _source_name(self, doc) -> str:
        """Return a compact source label from document metadata."""
        metadata = doc.metadata or {}
        source = metadata.get('source_file') or metadata.get('source')
        if source:
            return Path(str(source)).name
        return "Unknown"

    def _retrieve_documents(self, question: str, top_k: int, use_expansion: bool):
        """Retrieve documents using the selected search strategy."""
        top_k = max(1, int(top_k))

        if use_expansion and self.index_manager:
            return self.index_manager.semantic_search(
                question,
                k=top_k,
                use_expansion=True,
            )

        if self.use_reranking and self.index_manager:
            return self.index_manager.hybrid_search(
                question,
                k=top_k,
                rerank=True,
            )

        return self.vectorstore.similarity_search_with_score(question, k=top_k)
    
    def generate_answer(self, question: str, template: str = 'qa',
                       use_web: bool = False, summarize: bool = False,
                       top_k: int = TOP_K, use_expansion: bool = False) -> dict:
        """
        Generate complete RAG answer
        
        Args:
            question: User question
            template: Prompt template to use
            use_web: Whether to augment with web search
            summarize: Whether to summarize the answer
            
        Returns:
            Dict with answer, sources, and metadata
        """
        docs = self._retrieve_documents(question, top_k, use_expansion)

        if not docs:
            return {
                'answer': (
                    "No documents were found in this collection. Choose a "
                    "populated collection or run python ingest.py first."
                ),
                'sources': [],
                'question': question,
                'used_reranking': self.use_reranking,
                'used_query_expansion': use_expansion,
                'used_web_search': use_web
            }
        
        # Format context
        context = "\n\n".join([
            f"[Source {i+1}: {self._source_name(doc)}] {doc.page_content[:500]}..."
            for i, (doc, _) in enumerate(docs)
        ])
        
        # Generate answer
        prompt = PromptTemplates.format_for_question(template, question, context)
        answer = self.llm.generate(prompt)
        
        # Augment with web search if requested
        if use_web:
            answer = self.web_searcher.augment_answer(question, answer, use_web=True)
        
        # Summarize if requested
        if summarize and answer:
            answer = self.summarizer.summarize(answer, style="paragraph")
        
        return {
            'answer': answer,
            'sources': [
                {
                    'content': doc.page_content[:200],
                    'source': self._source_name(doc),
                    'score': score
                }
                for doc, score in docs
            ],
            'question': question,
            'used_reranking': self.use_reranking,
            'used_query_expansion': use_expansion,
            'used_web_search': use_web
        }
