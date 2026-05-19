"""
PDF Ingestion Script for EduSmart
Loads PDFs, chunks them, and stores in ChromaDB collections
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chroma_manager import ChromaCollectionManager
from config import PDF_FOLDER, CHUNK_SIZE, CHUNK_OVERLAP, DEFAULT_COLLECTION
import os

def ingest_pdfs(collection_name=DEFAULT_COLLECTION, folder=PDF_FOLDER):
    """
    Ingest PDFs from folder into a specific collection
    
    Args:
        collection_name: Name of the ChromaDB collection
        folder: Folder containing PDFs to ingest
    """
    
    # Initialize collection manager
    manager = ChromaCollectionManager()
    
    # Create or get collection
    vector_store = manager.get_or_create_collection(collection_name)
    
    # Load all PDF documents
    documents = []
    
    if not os.path.exists(folder):
        print(f"Error: Folder '{folder}' does not exist")
        return
    
    pdf_files = [f for f in os.listdir(folder) if f.endswith(".pdf")]
    
    if not pdf_files:
        print(f"No PDF files found in {folder}")
        return
    
    for file in pdf_files:
        pdf_path = os.path.join(folder, file)
        print(f"Loading {file}...")
        
        try:
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            
            # Add metadata to track source
            for doc in docs:
                doc.metadata['source_file'] = file
                if 'collection' not in doc.metadata:
                    doc.metadata['collection'] = collection_name
            
            documents.extend(docs)
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    print(f"\n[OK] Loaded {len(documents)} pages from {len(pdf_files)} files")
    
    if not documents:
        print("No documents to process")
        return
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"[OK] Created {len(chunks)} chunks")
    
    # Add chunks to collection
    vector_store.add_documents(chunks)
    
    # Update metadata
    manager.update_doc_count(collection_name, vector_store._collection.count())
    
    print(f"\n[OK] Successfully ingested into collection '{collection_name}'")
    print(f"  Total documents in collection: {vector_store._collection.count()}")


if __name__ == "__main__":
    import sys
    
    collection = DEFAULT_COLLECTION
    if len(sys.argv) > 1:
        collection = sys.argv[1]
    
    ingest_pdfs(collection_name=collection)
