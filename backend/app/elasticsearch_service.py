"""
Elasticsearch Service for keyword-based document indexing and search.
Provides fast keyword search capabilities to complement vector search.
"""
import logging
from typing import List, Dict, Any, Optional
from app.config import settings

logger = logging.getLogger(__name__)

# Try to import elasticsearch - gracefully degrade if not available
try:
    from elasticsearch import Elasticsearch
    from elasticsearch.helpers import bulk
    ES_AVAILABLE = True
except ImportError:
    logger.warning("elasticsearch package not installed - keyword search disabled")
    Elasticsearch = None
    bulk = None
    ES_AVAILABLE = False


class ElasticsearchService:
    """
    Elasticsearch service for keyword-based document indexing and search.
    Complements ChromaDB vector search with fast keyword/phrase matching.
    """
    
    def __init__(self):
        """Initialize Elasticsearch client"""
        self.client = None
        
        if not ES_AVAILABLE:
            logger.warning("Elasticsearch not available - keyword search disabled")
            return
            
        try:
            es_host = getattr(settings, 'ELASTICSEARCH_HOST', 'elasticsearch')
            es_port = int(getattr(settings, 'ELASTICSEARCH_PORT', 9200))
            
            self.client = Elasticsearch(
                [f"http://{es_host}:{es_port}"],
                request_timeout=30,
                max_retries=3,
                retry_on_timeout=True
            )
            
            # Test connection
            if not self.client.ping():
                raise ConnectionError("Cannot connect to Elasticsearch")
            
            logger.info(f"Connected to Elasticsearch at {es_host}:{es_port}")
            self._create_index_template()
            
        except Exception as e:
            logger.warning(f"Elasticsearch not available (keyword search disabled): {str(e)}")
            self.client = None
    
    def _create_index_template(self):
        """Create index template for document chunks"""
        try:
            template_name = "documents_template"
            template_body = {
                "index_patterns": ["doc_*"],
                "template": {
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0,
                        "analysis": {
                            "analyzer": {
                                "custom_text_analyzer": {
                                    "type": "custom",
                                    "tokenizer": "standard",
                                    "filter": [
                                        "lowercase",
                                        "stop",
                                        "snowball"
                                    ]
                                }
                            }
                        }
                    },
                    "mappings": {
                        "properties": {
                            "document_id": {"type": "keyword"},
                            "chunk_index": {"type": "integer"},
                            "page": {"type": "integer"},
                            "total_pages": {"type": "integer"},
                            "text": {
                                "type": "text",
                                "analyzer": "custom_text_analyzer",
                                "fields": {
                                    "keyword": {"type": "keyword"},
                                    "raw": {"type": "text", "analyzer": "keyword"}
                                }
                            },
                            "original_filename": {"type": "keyword"},
                            "document_type": {"type": "keyword"},
                            "uploaded_at": {"type": "date"},
                            "metadata": {"type": "object", "enabled": True}
                        }
                    }
                }
            }
            
            self.client.indices.put_index_template(
                name=template_name,
                body=template_body
            )
            logger.info("Elasticsearch index template created")
            
        except Exception as e:
            logger.warning(f"Could not create index template: {e}")
    
    def index_document_chunks(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        original_filename: str = None,
        document_type: str = None,
        uploaded_at: str = None
    ) -> bool:
        """
        Index document chunks in Elasticsearch.
        
        Args:
            document_id: Document identifier
            chunks: List of chunk dictionaries with 'text', 'chunk_index', 'page'
            original_filename: Original filename
            document_type: Type of document
            uploaded_at: Upload timestamp
            
        Returns:
            bool: Success status
        """
        if not self.client:
            logger.warning("Elasticsearch client not available")
            return False
        
        try:
            index_name = f"doc_{document_id}"
            
            # Create index if it doesn't exist
            if not self.client.indices.exists(index=index_name):
                self.client.indices.create(index=index_name)
                logger.info(f"Created Elasticsearch index: {index_name}")
            
            # Prepare documents for bulk indexing
            actions = []
            for chunk in chunks:
                action = {
                    "_index": index_name,
                    "_id": f"{document_id}_chunk_{chunk.get('chunk_index', 0)}",
                    "_source": {
                        "document_id": str(document_id),
                        "chunk_index": chunk.get('chunk_index', 0),
                        "page": chunk.get('page', 0),
                        "total_pages": chunk.get('total_pages', 1),
                        "text": chunk.get('text', ''),
                        "original_filename": original_filename or '',
                        "document_type": document_type or '',
                        "uploaded_at": uploaded_at or '',
                        "metadata": chunk.get('metadata', {})
                    }
                }
                actions.append(action)
            
            # Bulk index
            if actions:
                success, failed = bulk(self.client, actions, chunk_size=100, request_timeout=60)
                logger.info(f"Indexed {success} chunks in Elasticsearch for document {document_id}")
                if failed:
                    logger.warning(f"Failed to index {len(failed)} chunks")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error indexing document {document_id} in Elasticsearch: {str(e)}")
            return False
    
    def search_keywords(
        self,
        query: str,
        document_id: Optional[str] = None,
        k: int = 10,
        boost_exact_match: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search documents using keyword matching.
        
        Args:
            query: Search query string
            document_id: Optional specific document ID to search
            k: Number of results to return
            boost_exact_match: Whether to boost exact phrase matches
            
        Returns:
            List of search results with text, metadata, and relevance score
        """
        if not self.client:
            logger.warning("Elasticsearch client not available")
            return []
        
        try:
            # Build query
            if document_id:
                # Search in specific document index
                index_name = f"doc_{document_id}"
                if not self.client.indices.exists(index=index_name):
                    return []
                indices = [index_name]
            else:
                # Search across all document indices
                indices = ["doc_*"]
            
            # Build Elasticsearch query with multiple strategies
            should_clauses = []
            
            # 1. Exact phrase match (highest boost)
            if boost_exact_match:
                should_clauses.append({
                    "match_phrase": {
                        "text": {
                            "query": query,
                            "boost": 3.0
                        }
                    }
                })
            
            # 2. Multi-match with phrase prefix
            should_clauses.append({
                "multi_match": {
                    "query": query,
                    "fields": ["text^2", "text.raw"],
                    "type": "best_fields",
                    "boost": 2.0,
                    "fuzziness": "AUTO"
                }
            })
            
            # 3. Match query for individual terms
            should_clauses.append({
                "match": {
                    "text": {
                        "query": query,
                        "operator": "and",  # All terms must match
                        "boost": 1.5
                    }
                }
            })
            
            # 4. Match query with OR operator (lower boost)
            should_clauses.append({
                "match": {
                    "text": {
                        "query": query,
                        "operator": "or",
                        "boost": 1.0
                    }
                }
            })
            
            # 5. Wildcard search for partial matches
            query_terms = query.split()
            for term in query_terms:
                if len(term) > 3:  # Only for terms longer than 3 chars
                    should_clauses.append({
                        "wildcard": {
                            "text": {
                                "value": f"*{term}*",
                                "boost": 0.5
                            }
                        }
                    })
            
            es_query = {
                "bool": {
                    "should": should_clauses,
                    "minimum_should_match": 1
                }
            }
            
            # Execute search
            response = self.client.search(
                index=indices,
                body={
                    "query": es_query,
                    "size": k,
                    "_source": ["text", "document_id", "chunk_index", "page", "total_pages", "original_filename", "metadata"],
                    "highlight": {
                        "fields": {
                            "text": {
                                "fragment_size": 150,
                                "number_of_fragments": 3
                            }
                        }
                    }
                }
            )
            
            # Format results
            results = []
            for hit in response['hits']['hits']:
                source = hit['_source']
                results.append({
                    'text': source.get('text', ''),
                    'document_id': source.get('document_id'),
                    'chunk_index': source.get('chunk_index', 0),
                    'page': source.get('page', 0),
                    'score': hit['_score'],
                    'highlights': hit.get('highlight', {}).get('text', []),
                    'original_filename': source.get('original_filename', ''),
                    'metadata': source.get('metadata', {})
                })
            
            logger.info(f"Elasticsearch found {len(results)} results for query: {query}")
            return results
            
        except Exception as e:
            logger.error(f"Error searching Elasticsearch: {str(e)}", exc_info=True)
            return []
    
    def delete_document_index(self, document_id: str) -> bool:
        """
        Delete all indices for a specific document.
        
        Args:
            document_id: Document identifier
            
        Returns:
            bool: Success status
        """
        if not self.client:
            return False
        
        try:
            index_name = f"doc_{document_id}"
            if self.client.indices.exists(index=index_name):
                self.client.indices.delete(index=index_name)
                logger.info(f"Deleted Elasticsearch index: {index_name}")
            return True
        except Exception as e:
            logger.error(f"Error deleting Elasticsearch index for document {document_id}: {str(e)}")
            return False
    
    def get_document_stats(self, document_id: str) -> Dict[str, Any]:
        """
        Get statistics about indexed document.
        
        Args:
            document_id: Document identifier
            
        Returns:
            Dictionary with statistics
        """
        if not self.client:
            return {}
        
        try:
            index_name = f"doc_{document_id}"
            if not self.client.indices.exists(index=index_name):
                return {}
            
            stats = self.client.indices.stats(index=index_name)
            return {
                'total_chunks': stats['indices'][index_name]['total']['docs']['count'],
                'index_size': stats['indices'][index_name]['total']['store']['size_in_bytes']
            }
        except Exception as e:
            logger.error(f"Error getting Elasticsearch stats: {str(e)}")
            return {}


# Create singleton instance
elasticsearch_service = ElasticsearchService()

