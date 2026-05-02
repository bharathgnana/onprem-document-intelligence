"""
PGVector Service for vector storage and similarity search.
Uses PostgreSQL with pgvector extension for vector operations.
"""

from typing import List, Dict, Any, Optional
import logging
from sqlalchemy import text
from sqlalchemy.orm import Session
from app.database import engine, SessionLocal
from app.config import settings

logger = logging.getLogger(__name__)

# Use embedding microservice client
def _get_embedding_service():
    """Get embedding service client"""
    from app.embedding_client import embedding_client
    logger.info("Using embedding microservice client")
    return embedding_client


class PGVectorService:
    """
    Vector storage and search service using PostgreSQL with pgvector.
    Replaces ChromaDB for vector operations.
    """
    
    def __init__(self):
        self.embedding_service = _get_embedding_service()
        self._initialized = False
        self._is_client = hasattr(self.embedding_service, 'embed')  # Client has async embed method
    
    def _generate_embedding(self, text: str) -> list:
        """Generate embedding using the appropriate method (sync or async)"""
        if self._is_client:
            # Use async client with event loop
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If already in async context, use new task
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        future = pool.submit(asyncio.run, self.embedding_service.embed(text))
                        return future.result()
                else:
                    return loop.run_until_complete(self.embedding_service.embed(text))
            except RuntimeError:
                return asyncio.run(self.embedding_service.embed(text))
        else:
            return self.embedding_service.generate_embedding(text)
        
    def initialize(self) -> bool:
        """Initialize pgvector extension and create necessary tables"""
        try:
            with engine.connect() as conn:
                # Create pgvector extension
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.commit()
                
                # Check if table exists with wrong dimensions and fix it
                # Get embedding dimension from config
                embedding_dim = settings.EMBEDDING_DIMENSION
                
                try:
                    result = conn.execute(text("""
                        SELECT a.atttypmod 
                        FROM pg_attribute a
                        JOIN pg_class c ON a.attrelid = c.oid
                        WHERE c.relname = 'document_vectors' AND a.attname = 'embedding'
                    """))
                    row = result.fetchone()
                    if row:
                        current_dim = row[0]
                        # pgvector stores dimension as atttypmod
                        if current_dim != embedding_dim and current_dim > 0:
                            logger.warning(f"Dimension mismatch detected ({current_dim} vs {embedding_dim}), recreating table...")
                            conn.execute(text("DROP TABLE IF EXISTS document_vectors CASCADE"))
                            conn.commit()
                except Exception as e:
                    logger.debug(f"Could not check table dimensions: {e}")
                
                # Create document_vectors table if not exists
                # Using dimension from settings (default: 384 for all-MiniLM-L6-v2)
                conn.execute(text(f"""
                    CREATE TABLE IF NOT EXISTS document_vectors (
                        id SERIAL PRIMARY KEY,
                        document_id VARCHAR NOT NULL,
                        chunk_id VARCHAR UNIQUE NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        page INTEGER DEFAULT 1,
                        total_pages INTEGER DEFAULT 1,
                        content TEXT NOT NULL,
                        embedding vector({embedding_dim}),
                        collection_name VARCHAR DEFAULT 'documents',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """))
                conn.commit()
                
                # Create indexes for efficient search
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS idx_document_vectors_document_id 
                    ON document_vectors(document_id)
                """))
                conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS idx_document_vectors_collection 
                    ON document_vectors(collection_name)
                """))
                conn.commit()
                
                # Create vector index for similarity search (IVFFlat for faster search)
                try:
                    conn.execute(text("""
                        CREATE INDEX IF NOT EXISTS idx_document_vectors_embedding 
                        ON document_vectors 
                        USING ivfflat (embedding vector_cosine_ops)
                        WITH (lists = 100)
                    """))
                    conn.commit()
                except Exception as e:
                    # IVFFlat requires some data first, fall back to HNSW or no index
                    logger.warning(f"Could not create IVFFlat index (might need more data): {e}")
                    try:
                        conn.execute(text("""
                            CREATE INDEX IF NOT EXISTS idx_document_vectors_embedding_hnsw
                            ON document_vectors 
                            USING hnsw (embedding vector_cosine_ops)
                        """))
                        conn.commit()
                    except Exception as e2:
                        logger.warning(f"Could not create HNSW index: {e2}")
                
                self._initialized = True
                logger.info("PGVector service initialized successfully")
                return True
                
        except Exception as e:
            logger.error(f"Failed to initialize PGVector: {e}")
            return False
    
    def add_documents(
        self,
        document_id: str,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        collection_name: str = "documents"
    ) -> bool:
        """
        Add document chunks with embeddings to the vector store.
        
        Args:
            document_id: Unique document identifier
            chunks: List of text chunks
            metadatas: List of metadata dicts for each chunk
            collection_name: Collection/namespace for the document
            
        Returns:
            bool: Success status
        """
        try:
            if not self._initialized:
                self.initialize()
            
            with SessionLocal() as session:
                for i, (chunk_text, metadata) in enumerate(zip(chunks, metadatas)):
                    if not chunk_text.strip():
                        continue
                    
                    # Generate embedding
                    embedding = self._generate_embedding(chunk_text)
                    if not embedding or len(embedding) == 0:
                        logger.warning(f"Empty embedding for chunk {i}, skipping")
                        continue
                    
                    chunk_id = f"{document_id}_chunk_{i}"
                    page = metadata.get('page', 1)
                    total_pages = metadata.get('total_pages', 1)
                    
                    # Insert or update chunk
                    session.execute(text("""
                        INSERT INTO document_vectors 
                        (document_id, chunk_id, chunk_index, page, total_pages, content, embedding, collection_name)
                        VALUES (:doc_id, :chunk_id, :chunk_idx, :page, :total_pages, :content, :embedding, :collection)
                        ON CONFLICT (chunk_id) 
                        DO UPDATE SET 
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding,
                            page = EXCLUDED.page,
                            total_pages = EXCLUDED.total_pages
                    """), {
                        'doc_id': document_id,
                        'chunk_id': chunk_id,
                        'chunk_idx': i,
                        'page': page,
                        'total_pages': total_pages,
                        'content': chunk_text,
                        'embedding': str(embedding),  # pgvector accepts string format
                        'collection': collection_name
                    })
                
                session.commit()
                logger.info(f"Added {len(chunks)} chunks for document {document_id} to pgvector")
                return True
                
        except Exception as e:
            logger.error(f"Error adding documents to pgvector: {e}")
            return False
    
    def search(
        self,
        query: str,
        document_id: Optional[str] = None,
        collection_name: str = "documents",
        k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents using cosine similarity.
        
        Args:
            query: Search query
            document_id: Optional filter by document ID
            collection_name: Collection to search in (use "documents" or None for global search)
            k: Number of results to return
            
        Returns:
            List of matching documents with scores
        """
        try:
            if not self._initialized:
                self.initialize()
            
            # Generate query embedding
            query_embedding = self._generate_embedding(query)
            if not query_embedding:
                logger.error("Failed to generate query embedding")
                return []
            
            # Format embedding as PostgreSQL vector string
            embedding_str = '[' + ','.join(str(x) for x in query_embedding) + ']'
            
            with SessionLocal() as session:
                # Build query with optional document filter
                # Note: Using string interpolation for the vector since SQLAlchemy 
                # has issues with ::vector cast syntax in parameters
                
                # Determine if we should search globally (all collections) or specific collection
                is_global_search = collection_name in (None, "documents", "")
                
                if document_id:
                    # Convert document_id to string for consistent matching
                    doc_id_str = str(document_id)
                    logger.info(f"PGVector search: doc_id={doc_id_str}, collection={collection_name}, k={k}")
                    
                    sql = text(f"""
                        SELECT 
                            document_id,
                            chunk_id,
                            chunk_index,
                            page,
                            total_pages,
                            content,
                            1 - (embedding <=> '{embedding_str}'::vector) as similarity_score
                        FROM document_vectors
                        WHERE document_id = :doc_id AND collection_name = :collection
                        ORDER BY embedding <=> '{embedding_str}'::vector
                        LIMIT :limit
                    """)
                    params = {
                        'doc_id': doc_id_str,
                        'collection': collection_name,
                        'limit': k
                    }
                elif is_global_search:
                    # Global search - search across ALL collections (all doc_* collections)
                    sql = text(f"""
                        SELECT 
                            document_id,
                            chunk_id,
                            chunk_index,
                            page,
                            total_pages,
                            content,
                            1 - (embedding <=> '{embedding_str}'::vector) as similarity_score
                        FROM document_vectors
                        ORDER BY embedding <=> '{embedding_str}'::vector
                        LIMIT :limit
                    """)
                    params = {
                        'limit': k
                    }
                else:
                    # Specific collection search
                    sql = text(f"""
                        SELECT 
                            document_id,
                            chunk_id,
                            chunk_index,
                            page,
                            total_pages,
                            content,
                            1 - (embedding <=> '{embedding_str}'::vector) as similarity_score
                        FROM document_vectors
                        WHERE collection_name = :collection
                        ORDER BY embedding <=> '{embedding_str}'::vector
                        LIMIT :limit
                    """)
                    params = {
                        'collection': collection_name,
                        'limit': k
                    }
                
                result = session.execute(sql, params)
                rows = result.fetchall()
                
                documents = []
                for row in rows:
                    documents.append({
                        'document_id': row.document_id,
                        'chunk_id': row.chunk_id,
                        'chunk_index': row.chunk_index,
                        'page': row.page,
                        'total_pages': row.total_pages,
                        'text': row.content,
                        'similarity_score': float(row.similarity_score) if row.similarity_score else 0.0
                    })
                
                logger.info(f"PGVector search returned {len(documents)} results")
                return documents
                
        except Exception as e:
            logger.error(f"Error searching pgvector: {e}")
            return []
    
    def delete_document(self, document_id: str, collection_name: str = None) -> bool:
        """
        Delete all vectors for a document.
        If collection_name is None, deletes from ALL collections for this document.
        """
        try:
            if not self._initialized:
                self.initialize()
                
            with SessionLocal() as session:
                if collection_name:
                    # Delete from specific collection
                    session.execute(text("""
                        DELETE FROM document_vectors 
                        WHERE document_id = :doc_id AND collection_name = :collection
                    """), {'doc_id': document_id, 'collection': collection_name})
                else:
                    # Delete from ALL collections for this document
                    session.execute(text("""
                        DELETE FROM document_vectors 
                        WHERE document_id = :doc_id
                    """), {'doc_id': document_id})
                
                session.commit()
                logger.info(f"Deleted vectors for document {document_id}")
                return True
        except Exception as e:
            logger.error(f"Error deleting document vectors: {e}")
            return False
    
    def get_collection_stats(self, collection_name: str = "documents") -> Dict[str, Any]:
        """Get statistics for a collection"""
        try:
            with SessionLocal() as session:
                result = session.execute(text("""
                    SELECT 
                        COUNT(*) as total_chunks,
                        COUNT(DISTINCT document_id) as total_documents
                    FROM document_vectors
                    WHERE collection_name = :collection
                """), {'collection': collection_name})
                row = result.fetchone()
                
                return {
                    'collection_name': collection_name,
                    'total_chunks': row.total_chunks if row else 0,
                    'total_documents': row.total_documents if row else 0
                }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'collection_name': collection_name, 'total_chunks': 0, 'total_documents': 0}


# Singleton instance
pgvector_service = PGVectorService()
