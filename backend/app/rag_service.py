"""
RAG Service for document analysis.
Uses PostgreSQL with pgvector for vector storage and similarity search.
Supports both local (Ollama) and remote (Groq) LLM providers.
"""

from typing import List, Dict, Any, Optional
import logging
from pathlib import Path
from app.config import settings
from app.embedding_client import embedding_client
from app.pgvector_service import pgvector_service

logger = logging.getLogger(__name__)


class RAGService:
    """
    Enhanced RAG Service for ReAct-based legal document analysis.
    Creates separate collections per document for isolated retrieval.
    Uses PostgreSQL with pgvector for vector operations.
    """
    
    def __init__(self):
        try:
            self.embedding_service = embedding_client
            
            # Initialize pgvector service
            pgvector_service.initialize()
            logger.info("RAG service initialized with pgvector")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {str(e)}")
            raise

    async def process_document(
        self, 
        document_path: str = None, 
        collection_name: str = None, 
        document_id: str = None,
        ocr_text: str = None,
        page_count: int = None
    ) -> bool:
        """
        Process document and store in pgvector.
        Can accept either document_path for fresh extraction, or ocr_text for reuse.
        
        Args:
            document_path: Path to the PDF/image file (optional if ocr_text provided)
            collection_name: Unique collection name for this document
            document_id: Document identifier
            ocr_text: Pre-extracted OCR text (optional, will extract if not provided)
            page_count: Number of pages (optional, will extract if not provided)
            
        Returns:
            bool: Success status
        """
        try:
            logger.info(f"Processing document {document_id} into collection {collection_name}")
            
            # Import here to avoid circular dependency
            from app.document_service import DocumentService
            doc_service = DocumentService()
            
            # Step 1: Get text - either use provided OCR text or extract from document
            if ocr_text:
                text = ocr_text
                if page_count is None:
                    page_count = 1
                logger.info(f"Using pre-extracted OCR text ({len(text)} characters, {page_count} pages)")
            else:
                if not document_path:
                    raise ValueError("Either document_path or ocr_text must be provided")
                
                logger.info(f"Extracting text from document: {document_path}")
                file_ext = Path(document_path).suffix.lower()
                
                if file_ext == '.pdf':
                    text, page_count, confidence = doc_service.extract_text_from_pdf(document_path)
                elif file_ext in ['.png', '.jpg', '.jpeg', '.tiff']:
                    text, page_count, confidence = doc_service.extract_text_from_image(document_path)
                else:
                    raise ValueError(f"Unsupported file type: {file_ext}")
                
                logger.info(f"Extracted {len(text)} characters from {page_count} pages")
            
            # Step 2: Chunk the text
            chunks = doc_service.chunk_text(
                text,
                chunk_size=settings.CHUNK_SIZE,
                overlap=settings.CHUNK_OVERLAP
            )
            
            logger.info(f"Created {len(chunks)} chunks")
            
            # Step 3: Prepare chunks and metadata
            chunk_texts = []
            metadatas = []
            
            for i, chunk_text in enumerate(chunks):
                if not chunk_text.strip():
                    continue
                
                estimated_page = min(int((i / len(chunks)) * page_count) + 1, page_count)
                
                chunk_texts.append(chunk_text)
                metadatas.append({
                    "document_id": document_id,
                    "chunk_index": i,
                    "page": estimated_page,
                    "total_pages": page_count
                })
            
            if not chunk_texts:
                logger.error(f"No valid chunks for document {document_id}")
                return False
            
            # Step 4: Add to pgvector
            success = pgvector_service.add_documents(
                document_id=str(document_id),
                chunks=chunk_texts,
                metadatas=metadatas,
                collection_name=collection_name
            )
            
            if success:
                logger.info(f"Successfully added {len(chunk_texts)} chunks to pgvector for document {document_id}")
            else:
                logger.error(f"Failed to add chunks to pgvector for document {document_id}")
                return False
            
            # Step 5: Also index in Elasticsearch for hybrid search
            try:
                from app.elasticsearch_service import elasticsearch_service
                from datetime import datetime
                
                es_chunks = []
                for i, chunk_text in enumerate(chunk_texts):
                    if i < len(metadatas):
                        es_chunks.append({
                            'text': chunk_text,
                            'chunk_index': metadatas[i].get('chunk_index', i),
                            'page': metadatas[i].get('page', 1),
                            'total_pages': metadatas[i].get('total_pages', page_count),
                            'metadata': metadatas[i]
                        })
                
                es_success = elasticsearch_service.index_document_chunks(
                    document_id=document_id,
                    chunks=es_chunks,
                    original_filename=Path(document_path).name if document_path else None,
                    uploaded_at=datetime.now().isoformat()
                )
                
                if es_success:
                    logger.info(f"Successfully indexed {len(es_chunks)} chunks in Elasticsearch")
                else:
                    logger.warning(f"Elasticsearch indexing failed, but pgvector indexing succeeded")
            except Exception as e:
                logger.warning(f"Could not index in Elasticsearch (continuing with pgvector only): {e}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing document {document_id}: {str(e)}", exc_info=True)
            return False

    async def query_with_rag(
        self, 
        query: str, 
        document_id: Optional[str] = None,
        collection_name: str = "documents",
        k: int = 5,
        use_llm: bool = True,
        use_hybrid: bool = True
    ) -> Dict[str, Any]:
        """
        Query documents using RAG (Retrieval-Augmented Generation).
        Uses hybrid search (vector + keyword) by default for better accuracy.
        """
        try:
            # Step 1: Search for relevant documents
            if use_hybrid:
                try:
                    from app.hybrid_search_service import hybrid_search_service
                    search_results = await hybrid_search_service.hybrid_search(
                        query=query,
                        document_id=document_id,
                        collection_name=collection_name,
                        k=k
                    )
                    from types import SimpleNamespace
                    search_results = [
                        SimpleNamespace(
                            page_content=r.get('text', ''),
                            metadata={
                                'document_id': r.get('document_id', ''),
                                'page': r.get('page', 0),
                                'chunk_index': r.get('chunk_index', 0),
                                'similarity_score': r.get('combined_score', r.get('similarity_score', 0.0)),
                                'vector_score': r.get('vector_score', 0.0),
                                'keyword_score': r.get('keyword_score', 0.0)
                            }
                        )
                        for r in search_results
                    ]
                    logger.info(f"Hybrid search returned {len(search_results)} results")
                except Exception as e:
                    logger.warning(f"Hybrid search failed, falling back to vector search: {e}")
                    search_results = self.search_document(
                        query=query,
                        document_id=document_id or '',
                        collection_name=collection_name,
                        k=k
                    )
            else:
                search_results = self.search_document(
                    query=query,
                    document_id=document_id or '',
                    collection_name=collection_name,
                    k=k
                )
            
            if not search_results:
                return {
                    "answer": "I couldn't find any relevant information in the documents.",
                    "sources": [],
                    "query": query
                }
            
            # Step 2: Generate answer with LLM if requested
            if use_llm:
                context = "\n\n".join([
                    f"[Document {i+1}] {doc.page_content}" 
                    for i, doc in enumerate(search_results)
                ])
                
                prompt = f"""Based on the following context from administrative documents, answer the question. Focus on practical information such as approvals, action items, deadlines, and key personnel.
If the answer is not in the context, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
                
                try:
                    from app.llm_service import llm_service
                    
                    if not llm_service._initialized:
                        await llm_service.initialize()
                    
                    llm = await llm_service.get_chat_llm()
                    response = await llm.ainvoke(prompt)
                    answer = response.content
                    
                    provider = "local (Ollama)" if llm_service.is_local else "remote (Groq)"
                    logger.info(f"RAG answer generated using {provider} provider")
                    
                except Exception as e:
                    logger.error(f"LLM generation failed: {e}")
                    try:
                        if hasattr(settings, 'GROQ_API_KEY') and settings.GROQ_API_KEY:
                            from langchain_groq import ChatGroq
                            llm = ChatGroq(
                                model=settings.GROQ_ANALYSIS_MODEL,
                                temperature=0.1,
                                max_tokens=32768,
                                api_key=settings.GROQ_API_KEY
                            )
                            response = await llm.ainvoke(prompt)
                            answer = response.content
                        else:
                            answer = f"Retrieved {len(search_results)} relevant passages, but could not generate answer."
                    except Exception as fallback_error:
                        logger.error(f"Groq fallback also failed: {fallback_error}")
                        answer = f"Retrieved {len(search_results)} relevant passages, but could not generate answer."
            else:
                answer = f"Found {len(search_results)} relevant passages."
            
            # Step 3: Format sources
            sources = []
            for doc in search_results:
                sources.append({
                    "document_id": doc.metadata.get("document_id"),
                    "text": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "page_number": doc.metadata.get("page", 1),
                    "similarity_score": doc.metadata.get("similarity_score", 0.0)
                })
            
            return {
                "answer": answer,
                "sources": sources,
                "query": query
            }
            
        except Exception as e:
            logger.error(f"Error in query_with_rag: {str(e)}", exc_info=True)
            return {
                "answer": f"Error processing query: {str(e)}",
                "sources": [],
                "query": query
            }

    def search_document(
        self, 
        query: str, 
        document_id: str, 
        collection_name: str, 
        k: int = 5
    ) -> List[Any]:
        """
        Search within a specific document using pgvector.
        """
        try:
            logger.info(f"Searching '{query}' in collection {collection_name}")
            
            results = pgvector_service.search(
                query=query,
                document_id=document_id if document_id else None,
                collection_name=collection_name,
                k=k
            )
            
            # Convert to Document-like objects for compatibility
            documents = []
            for result in results:
                doc = type('Document', (), {
                    'page_content': result.get('text', ''),
                    'metadata': {
                        'document_id': result.get('document_id', ''),
                        'page': result.get('page', 0),
                        'chunk_index': result.get('chunk_index', 0),
                        'similarity_score': result.get('similarity_score', 0.0)
                    }
                })()
                documents.append(doc)
            
            logger.info(f"Found {len(documents)} results for query")
            return documents
            
        except Exception as e:
            logger.error(f"Error searching document: {str(e)}", exc_info=True)
            return []

    def add_documents(self, document_id: int, chunks: List[Dict[str, Any]]) -> bool:
        """Add document chunks to vector database with per-document collection."""
        try:
            # Use per-document collection name to match chat service search pattern
            collection_name = f"doc_{document_id}"
            logger.info(f"add_documents called for document {document_id} with {len(chunks)} chunks (collection: {collection_name})")
            
            chunk_texts = []
            metadatas = []
            
            for chunk in chunks:
                if not chunk.get('text') or not chunk['text'].strip():
                    continue
                
                chunk_texts.append(chunk['text'])
                metadatas.append({
                    'document_id': str(document_id),
                    'chunk_index': chunk['chunk_index'],
                    'page': chunk['page_number'],
                    'total_pages': chunk.get('total_pages', 1)
                })
            
            if not chunk_texts:
                logger.error(f"No valid chunks to add for document {document_id}")
                return False
            
            success = pgvector_service.add_documents(
                document_id=str(document_id),
                chunks=chunk_texts,
                metadatas=metadatas,
                collection_name=collection_name  # Use per-document collection
            )
            
            logger.info(f"Added {len(chunk_texts)} chunks for document {document_id} to collection {collection_name}")
            return success
            
        except Exception as e:
            logger.error(f"Error adding documents to vector DB: {str(e)}")
            return False

    def search(self, query: str, limit: int = 10) -> list:
        """Legacy method: Search in main collection."""
        try:
            results = pgvector_service.search(
                query=query,
                collection_name="documents",
                k=limit
            )
            
            documents = []
            for result in results:
                documents.append({
                    'text': result.get('text', ''),
                    'document_id': result.get('document_id', ''),
                    'page_number': result.get('page', 0),
                    'similarity_score': result.get('similarity_score', 0.0)
                })
            
            return documents
            
        except Exception as e:
            logger.error(f"Error searching vector DB: {str(e)}")
            return []


# Create singleton instance
rag_service = RAGService()
