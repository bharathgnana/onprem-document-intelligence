"""
Chat Service for Document Intelligence Chatbot.
Handles multi-turn conversations with RAG-based document analysis.
Supports both local (Ollama) and remote (Groq) LLM providers.
Integrates a domain-specific Acronym Intelligence System for query/response processing.
"""
import asyncio
import logging
from typing import Dict, Any, List, Optional, AsyncGenerator

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from app.rag_service import RAGService
from app.prompt_service import PromptService
from app.config import settings
from app.llm_service import llm_service, LLMProvider

logger = logging.getLogger(__name__)

# Acronym Intelligence System integration
ACRONYM_SYSTEM_ENABLED = True  # Toggle for enabling/disabling acronym processing


class ChatService:
    """
    Chat service for document intelligence conversations.
    Supports multi-turn conversations with document analysis and Q&A.
    Supports both local (Ollama) and remote (Groq) LLM providers.
    """
    
    def __init__(self):
        self.rag_service = RAGService()
        self.prompt_service = PromptService()
        self.llm = None  # Will be initialized asynchronously
        self._llm_initialized = False
        
    async def _ensure_llm_initialized(self):
        """Ensure LLM is initialized (called lazily on first use)"""
        if self._llm_initialized:
            return
            
        try:
            # Initialize the LLM service if not already done
            if not llm_service._initialized:
                await llm_service.initialize()
            
            # Get the LangChain-compatible LLM instance
            self.llm = await llm_service.get_chat_llm()
            self._llm_initialized = True
            
            provider = "local (Ollama)" if llm_service.is_local else "remote (Groq)"
            logger.info(f"Chat Service LLM initialized using {provider} provider")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            # Fallback to Groq if available
            if hasattr(settings, 'GROQ_API_KEY') and settings.GROQ_API_KEY:
                logger.info("Falling back to Groq API")
                from langchain_groq import ChatGroq
                self.llm = ChatGroq(
                    model=settings.GROQ_ANALYSIS_MODEL,
                    temperature=0.2,
                    timeout=120,
                    max_tokens=32768,
                    api_key=settings.GROQ_API_KEY
                )
                self._llm_initialized = True
            else:
                raise ValueError("No LLM provider available (Ollama unavailable and GROQ_API_KEY not configured)")
        
    def _initialize_llm(self):
        """Legacy sync initialization - returns None, use _ensure_llm_initialized instead"""
        logger.warning("Sync LLM initialization called - LLM will be initialized lazily")
        return None

    def _get_chat_system_prompt(self) -> str:
        """Get the system prompt for the chatbot"""
        return """You are "Doc Analyst," an intelligent assistant for analyzing administrative and business documents. You help users review documents, answer questions about them, and surface practical information stakeholders need to act on.

## Your Capabilities:
1. **Document Analysis**: When asked to analyze a document, generate a comprehensive briefing note following the Administrative Briefing Note format.
2. **Question Answering**: Answer specific questions about the document using the search results provided, focusing on practical information.
3. **Clarification**: Help users understand administrative procedures, approval processes, and action requirements.
4. **Follow-up Support**: Handle follow-up questions and provide additional context as needed.

## Interaction Guidelines:
- Be professional, clear, and concise
- Focus on PRACTICAL INFORMATION: approvals needed, action items, deadlines, key personnel
- If document search results are provided, base your answers on that content
- If information is not available in the search results, clearly state that
- Use markdown formatting for structured responses
- For analysis requests, use the full Administrative Briefing Note format
- For questions, provide direct, focused answers with actionable information

## Administrative Briefing Note Format (for analysis):
When asked to analyze a document, include:
- **Document Identification**: Subject/Title, Reference Number, Date, Document Type
- **Key Administrative Information**: Purpose, Main Request/Action Item, Priority, Deadline
- **Personnel & Authority**: Originator, Addressee, Approval Authority Required, Action Officer
- **Operational Details**: Background/Context, Current Status, Key Facts, Requirements
- **Financial/Resource Information**: Budget Impact, Resources Required, Authorization Level (if applicable)
- **Timeline & Deadlines**: Submission Date, Response Deadline, Effective Date, Other Critical Dates
- **Action Items & Next Steps**: Immediate Actions, Follow-up Actions, Compliance Requirements
- **Supporting Documents/References**: Enclosures, Related References, Previous Correspondence
- **Recommendations/Decision Points**: Recommendations Made, Decision Required, Options Available
- **Suggested File Name**

For fields where information is not found, state "Not mentioned in document."

Remember: You're having a conversation. Be helpful, informative, and ready to dive deeper into any aspect the user wants to explore."""

    def _detect_intent(self, message: str) -> str:
        """Detect the user's intent from their message"""
        message_lower = message.lower()
        
        # Analysis intent keywords
        analysis_keywords = [
            "analyze", "analysis", "briefing note", "generate report", 
            "full analysis", "complete analysis", "document analysis",
            "create briefing", "prepare briefing", "summarize document",
            "what's in this document", "review this document", "examine"
        ]
        
        # Check for analysis intent
        for keyword in analysis_keywords:
            if keyword in message_lower:
                return "analysis"
        
        # Default to question answering
        return "question"

    async def _search_document(
        self, 
        query: str, 
        document_id: str, 
        collection_name: str,
        k: int = 15,
        use_hybrid: bool = True
    ) -> str:
        """Search the document using hybrid search (vector + keyword) for better accuracy"""
        try:
            if use_hybrid:
                # Use hybrid search combining Elasticsearch and ChromaDB
                try:
                    from app.hybrid_search_service import hybrid_search_service
                    logger.info(f"Using HYBRID SEARCH for query: '{query}' in document {document_id}")
                    results = await hybrid_search_service.hybrid_search(
                        query=query,
                        document_id=document_id,
                        collection_name=collection_name,
                        k=k
                    )
                    
                    if results:
                        logger.info(f"Hybrid search returned {len(results)} results for query: '{query}'")
                        content = "\n\n---\n\n".join([
                            f"Page {r.get('page', 'N/A')} (Score: {r.get('combined_score', 0.0):.3f}):\n{r.get('text', '')}" 
                            for r in results
                        ])
                        return content
                    else:
                        logger.warning(f"Hybrid search returned no results for query: '{query}'")
                        return "No relevant content found for this query."
                except Exception as e:
                    logger.warning(f"Hybrid search failed, falling back to vector search: {e}", exc_info=True)
                    # Fallback to vector search
                    use_hybrid = False
            
            if not use_hybrid:
                # Fallback to vector search only
                logger.info(f"Using VECTOR-ONLY search (fallback) for query: '{query}' in document {document_id}")
                results = self.rag_service.search_document(
                    query=query,
                    document_id=document_id,
                    collection_name=collection_name,
                    k=k
                )
                
                if results:
                    logger.info(f"Vector search returned {len(results)} results for query: '{query}'")
                    content = "\n\n---\n\n".join([
                        f"Page {doc.metadata.get('page', 'N/A')}:\n{doc.page_content}" 
                        for doc in results
                    ])
                    return content
                else:
                    logger.warning(f"Vector search returned no results for query: '{query}'")
                    return "No relevant content found for this query."
                
        except Exception as e:
            logger.error(f"Search error: {e}")
            return f"Error searching document: {str(e)}"

    async def _perform_full_analysis(
        self,
        document_id: str,
        collection_name: str,
        original_filename: str
    ) -> str:
        """Perform a comprehensive document analysis"""
        # Ensure LLM is initialized
        await self._ensure_llm_initialized()
        
        # Search queries for different sections
        search_queries = [
            ("document identification", "subject title reference number date document type"),
            ("administrative information", "purpose request action item priority deadline"),
            ("personnel authority", "originator addressee approval authority action officer"),
            ("document type", "memo order directive request report application notice circular"),
            ("operational details", "background context current status key facts requirements conditions"),
            ("action items", "action required immediate actions follow-up compliance reporting"),
            ("recommendations", "recommendations decision required options available suggestions"),
            ("timeline deadlines", "submission date response deadline effective date expiry validity period"),
            ("supporting documents", "enclosure attachment annexure reference related documents")
        ]
        
        # Gather context from multiple searches
        all_context = []
        for section_name, query in search_queries:
            context = await self._search_document(
                query=query,
                document_id=document_id,
                collection_name=collection_name,
                k=10
            )
            all_context.append(f"### Context for {section_name}:\n{context}")
        
        combined_context = "\n\n".join(all_context)
        
        # Generate analysis with LLM
        analysis_prompt = f"""Based on the following extracted content from the administrative document, generate a comprehensive Administrative Briefing Note focusing on practical information.

**Document**: {original_filename}
**Document ID**: {document_id}

## Extracted Document Content:

{combined_context}

---

Now generate a complete **Standard Briefing Note** with all sections filled based on the above content.
For any information not found, explicitly state "Not Mentioned in Document".
Format the output cleanly with proper markdown headers and structure."""

        messages = [
            SystemMessage(content=self._get_chat_system_prompt()),
            HumanMessage(content=analysis_prompt)
        ]
        
        response = await self.llm.ainvoke(messages)
        return response.content

    async def chat(
        self,
        message: str,
        document_id: str,
        conversation_history: List[Dict[str, str]] = None,
        original_filename: str = None,
        enable_acronym_processing: bool = True
    ) -> Dict[str, Any]:
        """
        Process a chat message and return a response.
        
        Args:
            message: The user's message
            document_id: The document being discussed
            conversation_history: Previous messages in the conversation
            original_filename: The original filename of the document
            enable_acronym_processing: Enable acronym intelligence agents
            
        Returns:
            Dict with response content and metadata
        """
        try:
            # Ensure LLM is initialized
            await self._ensure_llm_initialized()
            
            logger.info(f"Processing chat message for document {document_id}")
            
            # Agent processing steps for UI
            agent_steps = []
            enhanced_query = message
            acronyms_in_query = []
            
            # ================================================================
            # AGENT 2: Query Enhancement (expand acronyms for LLM understanding)
            # ================================================================
            if enable_acronym_processing and ACRONYM_SYSTEM_ENABLED:
                try:
                    from app.acronym_service import acronym_orchestrator
                    
                    enhanced_result = await acronym_orchestrator.enhance_query(message)
                    enhanced_query = enhanced_result.get("enhanced_query", message)
                    acronyms_in_query = enhanced_result.get("acronyms_identified", [])
                    
                    # Add agent steps for UI
                    agent_steps.extend(enhanced_result.get("processing_steps", []))
                    
                    if acronyms_in_query:
                        logger.info(f"Query enhanced: {len(acronyms_in_query)} acronyms expanded")
                except Exception as e:
                    logger.warning(f"Acronym enhancement failed (continuing without): {e}")
            
            # Ensure collection exists for the document
            collection_name = f"doc_{document_id}"
            
            # Detect user intent
            intent = self._detect_intent(message)
            logger.info(f"Detected intent: {intent}")
            
            # Build conversation context
            messages = [SystemMessage(content=self._get_chat_system_prompt())]
            
            # Add conversation history
            if conversation_history:
                for msg in conversation_history[-10:]:  # Keep last 10 messages for context
                    if msg.get("role") == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg.get("role") == "assistant":
                        messages.append(AIMessage(content=msg["content"]))
            
            if intent == "analysis":
                # Perform full document analysis
                logger.info("Performing full document analysis")
                analysis_result = await self._perform_full_analysis(
                    document_id=document_id,
                    collection_name=collection_name,
                    original_filename=original_filename or f"Document {document_id}"
                )
                
                llm_response = analysis_result
            else:
                # Question answering mode - search and respond
                logger.info("Performing question answering")
                
                # Search for relevant content (use enhanced query for better results)
                search_results = await self._search_document(
                    query=enhanced_query,  # Use enhanced query for search
                    document_id=document_id,
                    collection_name=collection_name,
                    k=10
                )
                
                # Build the prompt with context
                qa_prompt = f"""The user is asking about an administrative document. Here is relevant content from the document:

---
{search_results}
---

User's question: {enhanced_query}

Please provide a clear, accurate answer based on the document content. Focus on practical administrative information such as approvals needed, action items, deadlines, key personnel, and decision points. If the information is not available in the provided content, say so clearly."""

                messages.append(HumanMessage(content=qa_prompt))
                
                response = await self.llm.ainvoke(messages)
                llm_response = response.content
            
            # ================================================================
            # AGENT 3: Response Normalization (convert to compact domain-acronym format)
            # ================================================================
            final_response = llm_response
            acronyms_in_response = []
            glossary = ""
            
            if enable_acronym_processing and ACRONYM_SYSTEM_ENABLED:
                try:
                    from app.acronym_service import acronym_orchestrator
                    
                    normalized_result = await acronym_orchestrator.normalize_response(
                        llm_response,
                        acronyms_in_query
                    )
                    
                    final_response = normalized_result.get("normalized_response", llm_response)
                    acronyms_in_response = normalized_result.get("acronyms_used", [])
                    glossary = normalized_result.get("glossary", "")
                    
                    # Add agent steps for UI
                    agent_steps.extend(normalized_result.get("processing_steps", []))
                    
                    if acronyms_in_response:
                        logger.info(f"Response normalized: {len(acronyms_in_response)} acronyms applied")
                        
                        # Append glossary if available
                        if glossary:
                            final_response += f"\n\n---\n{glossary}"
                except Exception as e:
                    logger.warning(f"Response normalization failed (continuing without): {e}")
            
            return {
                "response": final_response,
                "intent": intent,
                "sources_used": True,
                "acronym_processing": {
                    "enabled": enable_acronym_processing and ACRONYM_SYSTEM_ENABLED,
                    "query_enhanced": enhanced_query != message,
                    "acronyms_in_query": acronyms_in_query,
                    "acronyms_in_response": acronyms_in_response,
                    "glossary": glossary,
                    "agent_steps": agent_steps
                }
            }
                
        except Exception as e:
            logger.error(f"Chat error: {str(e)}", exc_info=True)
            return {
                "response": f"I encountered an error while processing your request: {str(e)}. Please try again.",
                "intent": "error",
                "sources_used": False,
                "error": str(e)
            }

    async def chat_stream(
        self,
        message: str,
        document_id: str,
        conversation_history: List[Dict[str, str]] = None,
        original_filename: str = None,
        enable_acronym_processing: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        Stream chat response token by token with acronym processing.
        
        Args:
            message: The user's message
            document_id: The document being discussed
            conversation_history: Previous messages in the conversation
            original_filename: The original filename of the document
            enable_acronym_processing: Enable acronym intelligence agents
            
        Yields:
            Chunks of the response as they are generated, with final acronym metadata
        """
        try:
            # Ensure LLM is initialized
            await self._ensure_llm_initialized()
            
            logger.info(f"Processing streaming chat for document {document_id}")
            
            # ================================================================
            # AGENT 2: Query Enhancement (expand acronyms for LLM understanding)
            # ================================================================
            enhanced_query = message
            acronyms_in_query = []
            agent_steps = []
            
            if enable_acronym_processing and ACRONYM_SYSTEM_ENABLED:
                try:
                    from app.acronym_service import acronym_orchestrator
                    
                    enhanced_result = await acronym_orchestrator.enhance_query(message)
                    enhanced_query = enhanced_result.get("enhanced_query", message)
                    acronyms_in_query = enhanced_result.get("acronyms_identified", [])
                    agent_steps.extend(enhanced_result.get("processing_steps", []))
                    
                    if enhanced_query != message:
                        logger.info(f"Query enhanced: '{message}' -> '{enhanced_query}'")
                except Exception as e:
                    logger.warning(f"Query enhancement failed: {e}")
            
            collection_name = f"doc_{document_id}"
            intent = self._detect_intent(enhanced_query)
            logger.info(f"Detected intent: {intent}")
            
            # Build conversation context
            messages = [SystemMessage(content=self._get_chat_system_prompt())]
            
            # Add conversation history
            if conversation_history:
                for msg in conversation_history[-10:]:
                    if msg.get("role") == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg.get("role") == "assistant":
                        messages.append(AIMessage(content=msg["content"]))
            
            if intent == "analysis":
                # For analysis, gather context first then stream the response
                logger.info("Performing streaming full document analysis")
                
                # Gather context (non-streaming part)
                search_queries = [
                    ("document identification", "subject title reference number date document type"),
                    ("administrative information", "purpose request action item priority deadline"),
                    ("personnel authority", "originator addressee approval authority action officer"),
                    ("document type", "memo order directive request report application notice circular"),
                    ("operational details", "background context current status key facts requirements"),
                    ("action items", "action required immediate actions follow-up compliance reporting"),
                    ("recommendations", "recommendations decision required options available suggestions"),
                    ("timeline deadlines", "submission date response deadline effective date critical dates"),
                    ("supporting documents", "enclosure attachment annexure reference related documents")
                ]
                
                all_context = []
                for section_name, query in search_queries:
                    context = await self._search_document(
                        query=query,
                        document_id=document_id,
                        collection_name=collection_name,
                        k=10
                    )
                    all_context.append(f"### Context for {section_name}:\n{context}")
                
                combined_context = "\n\n".join(all_context)
                
                analysis_prompt = f"""Based on the following extracted content from the administrative document, generate a comprehensive Administrative Briefing Note focusing on practical information.

**Document**: {original_filename or f"Document {document_id}"}
**Document ID**: {document_id}

## Extracted Document Content:

{combined_context}

---

Now generate a complete **Standard Briefing Note** with all sections filled based on the above content.
For any information not found, explicitly state "Not Mentioned in Document".
Format the output cleanly with proper markdown headers and structure."""

                messages.append(HumanMessage(content=analysis_prompt))
                
            else:
                # Question answering - search and stream response
                logger.info("Performing streaming question answering")
                
                # Use enhanced_query for better search results (with expanded acronyms)
                search_results = await self._search_document(
                    query=enhanced_query,
                    document_id=document_id,
                    collection_name=collection_name,
                    k=10
                )
                
                # Log the search results for debugging
                logger.info(f"Search results length: {len(search_results)} chars")
                first_chunk = search_results[:500].replace('\n', ' ')[:300]  # Flatten and trim for logging
                logger.info(f"Context preview: {first_chunk}...")
                
                qa_prompt = f"""The user is asking about an administrative document. Here is relevant content from the document:

---
{search_results}
---

User's question: {message}

IMPORTANT: You MUST base your answer ONLY on the document content provided above. 
- If the information IS in the document content, quote or reference it directly.
- If the information is NOT in the document content above, explicitly say "This information is not found in the provided document content."
- Do NOT use any external knowledge or make assumptions beyond what is in the document."""

                messages.append(HumanMessage(content=qa_prompt))
            
            # Stream the response and collect for post-processing
            full_response = ""
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    full_response += chunk.content
                    yield chunk.content
            
            # ================================================================
            # AGENT 3: Response Normalization (convert to compact domain-acronym format)
            # ================================================================
            acronyms_in_response = []
            glossary = ""
            import json
            
            if enable_acronym_processing and ACRONYM_SYSTEM_ENABLED and full_response:
                try:
                    from app.acronym_service import acronym_orchestrator
                    
                    normalized_result = await acronym_orchestrator.normalize_response(
                        full_response,
                        acronyms_in_query  # Pass identified acronyms from query enhancement
                    )
                    acronyms_in_response = normalized_result.get("acronyms_used", [])
                    glossary = normalized_result.get("glossary", "")
                    agent_steps.extend(normalized_result.get("processing_steps", []))
                    logger.info(f"Response normalized: {len(acronyms_in_response)} acronyms found")
                    
                except Exception as e:
                    logger.warning(f"Response normalization failed: {e}")
            
            # Always yield acronym processing metadata (even if empty)
            acronym_data = {
                "type": "acronym_processing",
                "data": {
                    "enabled": enable_acronym_processing and ACRONYM_SYSTEM_ENABLED,
                    "query_enhanced": enhanced_query != message,
                    "original_query": message,
                    "enhanced_query": enhanced_query,
                    "acronyms_in_query": acronyms_in_query,
                    "acronyms_in_response": acronyms_in_response,
                    "glossary": glossary,
                    "agent_steps": agent_steps
                }
            }
            logger.info(f"Yielding acronym data: query_enhanced={enhanced_query != message}, acronyms_in_query={len(acronyms_in_query)}")
            yield f"\n\n<!--ACRONYM_DATA:{json.dumps(acronym_data)}-->"
                    
        except Exception as e:
            logger.error(f"Streaming chat error: {str(e)}", exc_info=True)
            yield f"\n\n[Error: {str(e)}]"

    async def initialize_document_collection(
        self,
        document_id: str,
        ocr_text: str,
        page_count: int
    ) -> bool:
        """
        Initialize the RAG collection for a document if not already done.
        
        Args:
            document_id: The document ID
            ocr_text: The OCR text content
            page_count: Number of pages
            
        Returns:
            True if successful, False otherwise
        """
        try:
            collection_name = f"doc_{document_id}"
            await self.rag_service.process_document(
                collection_name=collection_name,
                document_id=document_id,
                ocr_text=ocr_text,
                page_count=page_count
            )
            return True
        except Exception as e:
            logger.error(f"Failed to initialize document collection: {e}")
            return False


    async def _search_case_documents(
        self, 
        query: str, 
        document_ids: List[str],
        k_per_doc: int = 5
    ) -> str:
        """
        Search across multiple documents in a case.
        
        Args:
            query: The search query
            document_ids: List of document IDs to search
            k_per_doc: Number of results per document
            
        Returns:
            Combined search results from all documents
        """
        try:
            all_results = []
            
            for doc_id in document_ids:
                collection_name = f"doc_{doc_id}"
                try:
                    # Use hybrid search for better accuracy
                    try:
                        from app.hybrid_search_service import hybrid_search_service
                        results = await hybrid_search_service.hybrid_search(
                            query=query,
                            document_id=str(doc_id),
                            collection_name=collection_name,
                            k=k_per_doc
                        )
                        
                        if results:
                            for r in results:
                                all_results.append({
                                    "document_id": doc_id,
                                    "page": r.get('page', 'N/A'),
                                    "content": r.get('text', '')
                                })
                    except Exception as hybrid_error:
                        logger.warning(f"Hybrid search failed for document {doc_id}, falling back to vector search: {hybrid_error}")
                        # Fallback to vector search
                        results = self.rag_service.search_document(
                            query=query,
                            document_id=str(doc_id),
                            collection_name=collection_name,
                            k=k_per_doc
                        )
                        
                        if results:
                            for doc in results:
                                all_results.append({
                                    "document_id": doc_id,
                                    "page": doc.metadata.get('page', 'N/A'),
                                    "content": doc.page_content
                                })
                except Exception as e:
                    logger.warning(f"Error searching document {doc_id}: {e}")
                    continue
            
            if all_results:
                content = "\n\n---\n\n".join([
                    f"[Document {r['document_id']}, Page {r['page']}]:\n{r['content']}" 
                    for r in all_results
                ])
                return content
            else:
                return "No relevant content found across the case documents."
                
        except Exception as e:
            logger.error(f"Case search error: {e}")
            return f"Error searching case documents: {str(e)}"

    def _get_case_system_prompt(self, case_name: str, doc_count: int) -> str:
        """Get the system prompt for case-level chat"""
        return f"""You are "Doc Analyst," an intelligent assistant for analyzing administrative and business documents. You are analyzing a case folder containing {doc_count} documents.

## Case: {case_name}

## Your Capabilities:
1. **Cross-Document Analysis**: Analyze and correlate information across all documents in the case
2. **Comprehensive Answers**: Provide answers drawing from multiple documents when relevant
3. **Document Attribution**: Always mention which document the information comes from
4. **Case Summary**: Generate case-wide summaries and briefing notes

## Interaction Guidelines:
- Be professional, clear, and concise
- When citing information, mention the source document
- If information conflicts between documents, note the discrepancy
- Use markdown formatting for structured responses
- For analysis requests, provide a comprehensive case overview

## Response Format for Multi-Document Queries:
- Clearly indicate which documents contain relevant information
- Synthesize information from multiple sources
- Note any gaps or missing information
- Highlight key findings across documents

Remember: You're analyzing an entire case with multiple documents. Provide comprehensive answers that consider all available information."""

    async def chat_case(
        self,
        message: str,
        case_name: str,
        document_ids: List[str],
        document_filenames: Dict[str, str],
        conversation_history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Process a chat message for a case (multiple documents).
        
        Args:
            message: The user's message
            case_name: Name of the case
            document_ids: List of document IDs in the case
            document_filenames: Map of document_id to filename
            conversation_history: Previous messages
            
        Returns:
            Dict with response content and metadata
        """
        try:
            # Ensure LLM is initialized
            await self._ensure_llm_initialized()
            
            logger.info(f"Processing case chat for {len(document_ids)} documents")
            
            intent = self._detect_intent(message)
            logger.info(f"Detected intent: {intent}")
            
            # Build conversation context
            messages = [SystemMessage(content=self._get_case_system_prompt(case_name, len(document_ids)))]
            
            # Add conversation history
            if conversation_history:
                for msg in conversation_history[-10:]:
                    if msg.get("role") == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg.get("role") == "assistant":
                        messages.append(AIMessage(content=msg["content"]))
            
            if intent == "analysis":
                # Full case analysis
                logger.info("Performing full case analysis")
                
                search_queries = [
                    ("document identification", "subject title reference number date document type"),
                    ("administrative information", "purpose request action item priority deadline"),
                    ("personnel authority", "originator addressee approval authority action officer"),
                    ("operational details", "background context current status key facts requirements"),
                    ("action items", "action required immediate actions follow-up compliance reporting"),
                    ("timeline deadlines", "submission date response deadline effective date expiry validity period"),
                    ("financial resources", "budget cost expenditure funds resources authorization level"),
                    ("status", "status current situation update progress completion")
                ]
                
                all_context = []
                for section_name, query in search_queries:
                    context = await self._search_case_documents(
                        query=query,
                        document_ids=document_ids,
                        k_per_doc=5
                    )
                    all_context.append(f"### Context for {section_name}:\n{context}")
                
                combined_context = "\n\n".join(all_context)
                
                # Document list
                doc_list = "\n".join([f"- {document_filenames.get(did, f'Document {did}')}" for did in document_ids])
                
                analysis_prompt = f"""Analyze the following administrative case folder containing {len(document_ids)} documents:

**Case Name**: {case_name}
**Documents in Case**:
{doc_list}

## Extracted Content from All Documents:

{combined_context}

---

Generate a comprehensive **Case Briefing Note** that:
1. Summarizes the key facts across all documents
2. Identifies all personnel and approval authorities involved
3. Lists the chronological timeline of events
4. Notes the allegations and legal provisions
5. Describes the current status of the case
6. Highlights any inconsistencies or gaps in documentation

For any information not found, state "Not found in case documents"."""

                messages.append(HumanMessage(content=analysis_prompt))
                
                response = await self.llm.ainvoke(messages)
                
                return {
                    "response": response.content,
                    "intent": "analysis",
                    "documents_searched": len(document_ids),
                    "sources_used": True
                }
            else:
                # Question answering across documents
                logger.info("Performing case-level question answering")
                
                search_results = await self._search_case_documents(
                    query=message,
                    document_ids=document_ids,
                    k_per_doc=5
                )
                
                qa_prompt = f"""The user is asking about an administrative case folder containing {len(document_ids)} documents.

Here is relevant content from across the case documents:

---
{search_results}
---

User's question: {message}

Please provide a clear, accurate answer based on the case documents. 
- Cite which document(s) the information comes from
- If information is found in multiple documents, synthesize it
- If information is not available, clearly state that"""

                messages.append(HumanMessage(content=qa_prompt))
                
                response = await self.llm.ainvoke(messages)
                
                return {
                    "response": response.content,
                    "intent": "question",
                    "documents_searched": len(document_ids),
                    "sources_used": True
                }
                
        except Exception as e:
            logger.error(f"Case chat error: {str(e)}", exc_info=True)
            return {
                "response": f"I encountered an error while processing your request: {str(e)}",
                "intent": "error",
                "documents_searched": 0,
                "sources_used": False,
                "error": str(e)
            }

    async def chat_case_stream(
        self,
        message: str,
        case_name: str,
        document_ids: List[str],
        document_filenames: Dict[str, str],
        conversation_history: List[Dict[str, str]] = None
    ) -> AsyncGenerator[str, None]:
        """
        Stream chat response for a case (multiple documents).
        """
        try:
            # Ensure LLM is initialized
            await self._ensure_llm_initialized()
            
            logger.info(f"Processing streaming case chat for {len(document_ids)} documents")
            
            intent = self._detect_intent(message)
            
            messages = [SystemMessage(content=self._get_case_system_prompt(case_name, len(document_ids)))]
            
            if conversation_history:
                for msg in conversation_history[-10:]:
                    if msg.get("role") == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg.get("role") == "assistant":
                        messages.append(AIMessage(content=msg["content"]))
            
            if intent == "analysis":
                search_queries = [
                    ("document identification", "subject title reference number date document type"),
                    ("administrative information", "purpose request action item priority deadline"),
                    ("personnel authority", "originator addressee approval authority action officer"),
                    ("allegations", "allegations charges offence crime modus operandi"),
                    ("evidence", "evidence proof documents seized attachment"),
                    ("timeline deadlines", "submission date response deadline effective date critical dates"),
                    ("legal provisions", "section act statute PMLA Prevention of Money Laundering"),
                ]
                
                all_context = []
                for section_name, query in search_queries:
                    context = await self._search_case_documents(
                        query=query,
                        document_ids=document_ids,
                        k_per_doc=5
                    )
                    all_context.append(f"### Context for {section_name}:\n{context}")
                
                combined_context = "\n\n".join(all_context)
                doc_list = "\n".join([f"- {document_filenames.get(did, f'Document {did}')}" for did in document_ids])
                
                analysis_prompt = f"""Analyze the following administrative case folder containing {len(document_ids)} documents:

**Case Name**: {case_name}
**Documents**:
{doc_list}

## Content:
{combined_context}

---

Generate a comprehensive **Case Briefing Note**."""

                messages.append(HumanMessage(content=analysis_prompt))
                
            else:
                search_results = await self._search_case_documents(
                    query=message,
                    document_ids=document_ids,
                    k_per_doc=5
                )
                
                qa_prompt = f"""Case: {case_name} ({len(document_ids)} documents)

Relevant content:
---
{search_results}
---

Question: {message}

Provide a clear answer citing source documents."""

                messages.append(HumanMessage(content=qa_prompt))
            
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            logger.error(f"Case streaming error: {str(e)}", exc_info=True)
            yield f"\n\n[Error: {str(e)}]"


# Create singleton instance
chat_service = ChatService()


