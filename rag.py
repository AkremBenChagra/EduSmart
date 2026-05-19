"""
Enhanced RAG System CLI
Supports multiple collections, reranking, and LLM integration
"""

from chroma_manager import ChromaCollectionManager
from reranker import IndexManager, QueryExpander
from llm_integration import RAGChain
from prompts import PromptTemplates
from config import DEFAULT_COLLECTION, TOP_K
import sys

def print_header():
    """Print welcome header"""
    print("\n" + "="*60)
    print("  EduSmart RAG System - Enhanced Query Interface")
    print("="*60 + "\n")

def show_help():
    """Show available commands"""
    help_text = """
Available Commands:
  :help              - Show this help message
  :collections       - List all collections
  :create <name>     - Create a new collection
  :switch <name>     - Switch to a collection
  :info              - Show current collection info
  :templates         - List prompt templates
  :rerank on/off     - Toggle reranking
  :expand on/off     - Toggle query expansion
  :web on/off        - Toggle web search
  :summarize         - Toggle answer summarization
  :stats             - Show collection statistics
  :exit              - Exit the program

Query Options:
  question           - Ask a question (basic query)
  :template:name:q   - Use specific template (e.g., :template:summarize:What is Ethernet?)
  
Examples:
  What is IP addressing?
  :template:explain:What does TCP do?
  :template:compare:Ethernet vs WiFi
"""
    print(help_text)

def list_collections_cmd(manager):
    """List all collections"""
    collections = manager.list_collections()
    if not collections:
        print("No collections found.")
    else:
        print("\nAvailable Collections:")
        for name, info in collections.items():
            print(f"  - {name}")
            print(f"    Description: {info.get('description', 'N/A')}")
            print(f"    Created: {info.get('created_at', 'N/A')}")
            print(f"    Docs: {info.get('doc_count', 0)}")

def show_collection_info(manager, collection_name):
    """Show information about current collection"""
    info = manager.get_collection_info(collection_name)
    if info:
        print(f"\nCollection: {collection_name}")
        print(f"  Description: {info.get('description', 'N/A')}")
        print(f"  Created: {info.get('created_at', 'N/A')}")
        print(f"  Documents: {info.get('doc_count', 0)}")
    else:
        print(f"Collection '{collection_name}' not found")

def main():
    """Main interactive RAG system"""
    
    print_header()
    
    # Initialize manager
    manager = ChromaCollectionManager()
    
    # Current collection
    current_collection = DEFAULT_COLLECTION
    vector_store = manager.get_or_create_collection(current_collection)
    
    # Initialize components
    index_manager = IndexManager(vector_store)
    rag_chain = RAGChain(vector_store, use_reranking=True, use_summarization=False)
    
    # Settings
    use_reranking = True
    use_expansion = False
    use_web = False
    use_summarization = False
    
    print(f"[OK] Loaded collection: {current_collection}")
    print("Type ':help' for commands or ask a question\n")
    
    while True:
        try:
            user_input = input("Query> ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.startswith(':'):
                cmd_parts = user_input[1:].split()
                command = cmd_parts[0].lower()
                
                if command == 'exit':
                    print("Goodbye!")
                    break
                
                elif command == 'help':
                    show_help()
                
                elif command == 'collections':
                    list_collections_cmd(manager)
                
                elif command == 'create' and len(cmd_parts) > 1:
                    new_name = cmd_parts[1]
                    manager.create_collection(new_name, f"Collection: {new_name}")
                
                elif command == 'switch' and len(cmd_parts) > 1:
                    new_collection = cmd_parts[1]
                    if new_collection in manager.list_collections():
                        current_collection = new_collection
                        vector_store = manager.get_vectorstore(new_collection)
                        index_manager = IndexManager(vector_store)
                        rag_chain = RAGChain(vector_store, use_reranking=use_reranking)
                        print(f"[OK] Switched to collection: {new_collection}")
                    else:
                        print(f"Collection '{new_collection}' not found")
                
                elif command == 'info':
                    show_collection_info(manager, current_collection)
                
                elif command == 'templates':
                    print("\nAvailable Prompt Templates:")
                    for tmpl in PromptTemplates.list_templates():
                        print(f"  - {tmpl}")
                
                elif command == 'rerank' and len(cmd_parts) > 1:
                    use_reranking = cmd_parts[1].lower() == 'on'
                    rag_chain.use_reranking = use_reranking
                    print(f"Reranking: {'ON' if use_reranking else 'OFF'}")
                
                elif command == 'expand' and len(cmd_parts) > 1:
                    use_expansion = cmd_parts[1].lower() == 'on'
                    print(f"Query expansion: {'ON' if use_expansion else 'OFF'}")
                
                elif command == 'web' and len(cmd_parts) > 1:
                    use_web = cmd_parts[1].lower() == 'on'
                    print(f"Web search: {'ON' if use_web else 'OFF'}")
                
                elif command == 'summarize':
                    use_summarization = not use_summarization
                    print(f"Summarization: {'ON' if use_summarization else 'OFF'}")
                
                elif command == 'stats':
                    stats = index_manager.get_collection_stats()
                    print("\nCollection Statistics:")
                    for key, value in stats.items():
                        print(f"  {key}: {value}")
                
                else:
                    print("Unknown command. Type ':help' for help.")
            
            # Handle template queries
            elif user_input.startswith(':template:'):
                parts = user_input[10:].split(':', 1)
                if len(parts) == 2:
                    template_name = parts[0]
                    question = parts[1]
                    
                    print(f"\nUsing template: {template_name}")
                    print("-" * 60)
                    
                    result = rag_chain.generate_answer(
                        question,
                        template=template_name,
                        use_web=use_web,
                        summarize=use_summarization
                    )
                    
                    print(f"\nAnswer:\n{result['answer']}")
                    print("\nSources:")
                    for i, source in enumerate(result['sources'], 1):
                        print(f"  {i}. {source['source']} (relevance: {source['score']:.2f})")
                        print(f"     {source['content']}")
            
            # Regular question
            else:
                print("-" * 60)
                
                if use_expansion:
                    expanded_queries = QueryExpander.expand_query(user_input, variations=3)
                    print(f"Query variations: {expanded_queries}")
                
                # Generate answer
                result = rag_chain.generate_answer(
                    user_input,
                    use_web=use_web,
                    summarize=use_summarization,
                    top_k=TOP_K,
                    use_expansion=use_expansion
                )
                
                print(f"\n Answer:\n{result['answer']}")
                
                print("\n Sources:")
                for i, source in enumerate(result['sources'], 1):
                    print(f"  {i}. {source['source']} (relevance: {source['score']:.2f})")
                    print(f"     {source['content'][:100]}...")
                
                print()
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
