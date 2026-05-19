"""
Streamlit Web Interface for EduSmart RAG System
Modern graphical interface for querying and managing the RAG system
"""

import streamlit as st
from chroma_manager import ChromaCollectionManager
from reranker import IndexManager
from llm_integration import RAGChain
from prompts import PromptTemplates
from config import DEFAULT_COLLECTION
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="EduSmart RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .answer-box {
        background-color: #e8f5e9;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
@st.cache_resource
def init_manager():
    return ChromaCollectionManager()

@st.cache_resource
def init_rag_chain(collection_name):
    manager = init_manager()
    vector_store = manager.get_vectorstore(collection_name)
    return RAGChain(vector_store, use_reranking=True)

def best_collection_index(collection_names, collections):
    """Prefer a collection that already has documents."""
    for index, name in enumerate(collection_names):
        if collections.get(name, {}).get("doc_count", 0) > 0:
            return index
    return 0

# Main title
st.markdown("<h1 class='main-title'>🎓 EduSmart RAG System</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Educational Retrieval-Augmented Generation Platform</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Collection selection
    manager = init_manager()
    collections = manager.list_collections()
    collection_names = list(collections.keys()) if collections else [DEFAULT_COLLECTION]
    
    current_collection = st.selectbox(
        "Collection",
        collection_names,
        index=best_collection_index(collection_names, collections),
        key="collection"
    )
    
    st.divider()
    
    # Query options
    st.subheader("Query Options")
    use_reranking = st.checkbox("Use Reranking", value=True, help="Re-rank results for better relevance")
    use_expansion = st.checkbox("Query Expansion", value=False, help="Generate query variations")
    use_web = st.checkbox("Web Search", value=False, help="Augment with web search results")
    use_summarization = st.checkbox("Summarize", value=False, help="Summarize the answer")
    
    st.divider()
    
    # Display settings
    st.subheader("Display")
    show_metadata = st.checkbox("Show Metadata", value=True)
    top_k = st.slider("Number of Results", 1, 10, 3)
    
    st.divider()
    
    # Collection management
    st.subheader("Collection Management")
    with st.expander("Create New Collection"):
        new_collection_name = st.text_input("Collection Name")
        new_collection_desc = st.text_area("Description")
        if st.button("Create"):
            if new_collection_name.strip():
                manager.create_collection(new_collection_name, new_collection_desc)
                init_manager.clear()
                init_rag_chain.clear()
                st.success(f"Created collection: {new_collection_name.strip()}")
                st.rerun()
            else:
                st.warning("Collection name is required")
    
    # Show collection info
    if current_collection:
        st.subheader("Collection Info")
        info = manager.get_collection_info(current_collection)
        if info:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Documents", info.get("doc_count", 0))
            with col2:
                st.metric("Created", info.get("created_at", "N/A")[:10])

# Main content area
# Tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Query", "📚 Collections", "📋 Templates", "📊 Analytics"])

with tab1:
    # Query interface
    st.header("Ask a Question")
    
    # Get RAG chain
    rag_chain = init_rag_chain(current_collection)
    rag_chain.use_reranking = use_reranking
    
    # Template selection
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input(
            "Your Question",
            placeholder="e.g., What is IP addressing?",
            key="question_input"
        )
    with col2:
        template = st.selectbox(
            "Template",
            PromptTemplates.list_templates(),
            index=0,
            key="template"
        )
    
    # Search button
    if st.button("🔍 Search", use_container_width=True):
        if question:
            with st.spinner("Searching and analyzing..."):
                try:
                    # Generate answer
                    result = rag_chain.generate_answer(
                        question,
                        template=template,
                        use_web=use_web,
                        summarize=use_summarization,
                        top_k=top_k,
                        use_expansion=use_expansion
                    )
                    
                    # Display answer
                    st.markdown("<div class='answer-box'>", unsafe_allow_html=True)
                    st.subheader("Answer")
                    st.write(result['answer'])
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Display sources
                    st.subheader("📖 Sources")
                    
                    for i, source in enumerate(result['sources'], 1):
                        score = source.get('score')
                        score_label = f"{score:.2f}" if isinstance(score, (int, float)) else "N/A"
                        with st.expander(f"Source {i} - {source['source']} (Distance: {score_label})"):
                            st.markdown(f"**File:** {source['source']}")
                            if show_metadata:
                                st.markdown(f"**Vector Distance:** {score_label}")
                            st.markdown("**Content:**")
                            st.text(source['content'])
                    
                    # Display metadata
                    if show_metadata:
                        st.divider()
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Reranking", "✓" if result['used_reranking'] else "✗")
                        with col2:
                            st.metric("Web Search", "✓" if result['used_web_search'] else "✗")
                        with col3:
                            st.metric("Results", len(result['sources']))
                        st.caption(
                            "Query expansion: "
                            + ("on" if result.get('used_query_expansion') else "off")
                        )
                
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please enter a question")

with tab2:
    # Collections management
    st.header("Collections Management")
    
    if collections:
        # Display collections as cards
        for name, info in collections.items():
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.subheader(f"📚 {name}")
                st.write(f"**Description:** {info.get('description', 'N/A')}")
                st.write(f"**Created:** {info.get('created_at', 'N/A')[:10]}")
                st.write(f"**Documents:** {info.get('doc_count', 0)}")
            
            with col2:
                if st.button("Delete", key=f"delete_{name}"):
                    manager.delete_collection(name)
                    init_manager.clear()
                    init_rag_chain.clear()
                    st.success("Collection deleted!")
                    st.rerun()
    else:
        st.info("No collections found. Create one from the sidebar.")

with tab3:
    # Prompt templates
    st.header("Prompt Templates")
    st.write("Available prompt templates for different query types:")
    
    # Display templates
    template_descriptions = {
        'qa': 'Answer questions based on context',
        'summarize': 'Summarize content into key points',
        'explain': 'Explain concepts in simple terms',
        'compare': 'Compare and contrast topics',
        'quiz': 'Generate quiz questions',
        'custom': 'Use custom template'
    }
    
    for template_name in PromptTemplates.list_templates():
        with st.expander(f"📝 {template_name.upper()}"):
            st.write(f"**Description:** {template_descriptions.get(template_name, 'N/A')}")
            
            # Show template preview
            try:
                template_preview = PromptTemplates.get_prompt(template_name)
                st.code(template_preview[:300] + "...", language="text")
            except Exception as exc:
                st.warning(f"Template preview unavailable: {exc}")
                st.write("Template not available")

with tab4:
    # Analytics
    st.header("System Analytics")
    
    manager = init_manager()
    vector_store = init_rag_chain(current_collection).vectorstore
    index_manager = IndexManager(vector_store)
    
    # Get statistics
    stats = index_manager.get_collection_stats()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Total Documents",
            stats.get('total_docs', 0),
            help="Number of documents in the collection"
        )
    
    with col2:
        st.metric(
            "System Status",
            "✓ Ready" if stats.get('indexed') else "✗ Not Ready",
            help="System status"
        )
    
    with col3:
        st.metric(
            "Embedding Model",
            stats.get('embedding_model', 'Unknown')[:20],
            help="Embedding model in use"
        )
    
    st.divider()
    
    # Collection statistics
    st.subheader("Collection Statistics")
    
    collections_data = []
    for name, info in manager.list_collections().items():
        collections_data.append({
            'Collection': name,
            'Documents': info.get('doc_count', 0),
            'Created': info.get('created_at', 'N/A')[:10]
        })
    
    if collections_data:
        df = pd.DataFrame(collections_data)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No collections to display")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #999; font-size: 0.9rem;'>
    <p>EduSmart RAG System v1.0 | Powered by LangChain + ChromaDB + Streamlit</p>
</div>
""", unsafe_allow_html=True)
