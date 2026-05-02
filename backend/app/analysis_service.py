"""
Analysis Service with ReAct Agent for Administrative Document Analysis.
Uses iterative RAG-based approach with LLM reasoning.
Supports both local (Ollama) and remote (Groq) LLM providers.
"""
import asyncio
import logging
from typing import Dict, Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.rag_service import RAGService
from app.prompt_service import PromptService
from app.config import settings
from app.llm_service import llm_service, LLMProvider

logger = logging.getLogger(__name__)


class EnhancedReActAgent:
    """Enhanced ReAct Agent that handles both sync and async search functions"""
    
    def __init__(self, llm, system_prompt, search_func, max_iterations=5):
        self.llm = llm
        self.system_prompt = system_prompt
        self.search_func = search_func  # Can be sync OR async
        self.max_iterations = max_iterations

    async def ainvoke(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the enhanced ReAct loop with RAG support"""
        messages = input_dict.get("messages", [])
        if isinstance(messages, list) and len(messages) > 0:
            user_message = messages[0].get("content") if isinstance(messages[0], dict) else str(messages[0])
        else:
            user_message = str(input_dict)
        
        conversation = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_message)
        ]

        for iteration in range(self.max_iterations):
            logger.info(f"ReAct iteration {iteration + 1}/{self.max_iterations}")

            # Get LLM response
            response = await self.llm.ainvoke(conversation)
            conversation.append(response)

            response_text = response.content.lower()

            # Detect if LLM requests search (multiple patterns)
            search_indicators = [
                "search_document", "query:", "search for", "find", "look up",
                "retrieve", "rag", "search the document", "document search"
            ]
            
            if any(indicator in response_text for indicator in search_indicators):
                query = self._extract_query(response.content)
                if query:
                    logger.info(f"Extracted search query: {query}")
                    
                    try:
                        # Handle both sync and async search functions automatically
                        if asyncio.iscoroutinefunction(self.search_func):
                            search_results = await self.search_func(query)
                        else:
                            search_results = self.search_func(query)  # Sync call
                        
                        logger.info(f"Search completed, got {len(str(search_results))} chars of results")
                        
                        # Format results for LLM context
                        context = f"Search Results for '{query}':\n{search_results}\n\n"
                        conversation.append(HumanMessage(content=context))
                        continue
                        
                    except Exception as search_error:
                        logger.error(f"Search failed: {search_error}")
                        conversation.append(HumanMessage(
                            content=f"Search failed for query '{query}': {str(search_error)}. Continue without search results."
                        ))
                        continue

            # Check if analysis is complete
            if self._is_complete_analysis(response.content):
                logger.info("Analysis appears complete - finalizing")
                final_analysis = self._extract_final_analysis(response.content)
                return {
                    "messages": conversation,
                    "final_analysis": final_analysis,
                    "complete": True
                }

            # Continue to next iteration
            if iteration < self.max_iterations - 1:
                next_prompt = (
                    "Continue with the next field in the briefing note. "
                    "Use search_document or specify a query if you need more information "
                    "from the documents. Structure your response field-by-field."
                )
                conversation.append(HumanMessage(content=next_prompt))

        # Max iterations reached
        logger.info("Max iterations reached - returning final state")
        final_analysis = self._extract_final_analysis(conversation[-1].content)
        return {
            "messages": conversation,
            "final_analysis": final_analysis,
            "complete": False,
            "reason": "Max iterations reached"
        }
    def _extract_query(self, text: str) -> str:
        """Extract short, single-line search query for RAG."""
        # Look line-by-line for a query hint
        lines = text.split("\n")
        for line in lines:
            lower = line.lower()
            if "query:" in lower or "search_document" in lower or "search for" in lower:
                # Take text after ':' if present
                part = line.split(":", 1)[-1]
                q = part.strip()
                # Strip markdown bullets etc.
                q = q.lstrip("-•* ").strip()
                # Limit length to avoid swallowing whole paragraphs
                return q[:120]
        # Fallback: nothing usable
        return ""

    def _is_complete_analysis(self, text: str) -> bool:
        """Check if analysis is complete"""
        completion_indicators = [
            "briefing note", "final analysis", "complete", "summary",
            "all fields", "conclusion", "final briefing", "structured briefing"
        ]
        text_lower = text.lower()
        return any(indicator in text_lower for indicator in completion_indicators)

    def _extract_final_analysis(self, text: str) -> str:
        """Extract clean final analysis from conversation"""
        # Remove search instructions and format nicely
        lines = text.split('\n')
        cleaned_lines = [line.strip() for line in lines if not line.strip().startswith(('Search', 'Query:', 'search'))]
        return '\n'.join(cleaned_lines).strip()


class AnalysisService:
    """
    ReAct-based analysis service for administrative and business documents.
    Uses iterative retrieval and reasoning instead of single-pass analysis.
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
            logger.info(f"ReAct agent LLM initialized using {provider} provider")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            # Fallback to Groq if available
            if hasattr(settings, 'GROQ_API_KEY') and settings.GROQ_API_KEY:
                logger.info("Falling back to Groq API")
                from langchain_groq import ChatGroq
                self.llm = ChatGroq(
                    model=settings.GROQ_ANALYSIS_MODEL,
                    temperature=0.1,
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

    async def create_react_agent(self, document_id: str, collection_name: str):
        """Create ReAct agent with search capabilities"""
        
        # Ensure LLM is initialized
        await self._ensure_llm_initialized()
        
        # Create closure to capture rag_service
        rag_service = self.rag_service
        
        async def search_document_func(query: str) -> str:
            """Execute document search using hybrid search (async)"""
            try:
                logger.info(f"Agent searching for: '{query}' in document {document_id}")
                
                # Use hybrid search for better accuracy
                try:
                    from app.hybrid_search_service import hybrid_search_service
                    results = await hybrid_search_service.hybrid_search(
                        query=query,
                        document_id=document_id,
                        collection_name=collection_name,
                        k=20  # Retrieve top 20 chunks
                    )
                    
                    if results:
                        content = "\n\n---\n\n".join([
                            f"Page {r.get('page', 'N/A')} (Score: {r.get('combined_score', 0.0):.3f}):\n{r.get('text', '')}" 
                            for r in results
                        ])
                        return f"Results for '{query}':\n\n{content}"
                    else:
                        return f"No results found for query: '{query}'. Try rephrasing."
                except Exception as hybrid_error:
                    logger.warning(f"Hybrid search failed, falling back to vector search: {hybrid_error}")
                    # Fallback to vector search
                    results = rag_service.search_document(
                        query=query,
                        document_id=document_id,
                        collection_name=collection_name,
                        k=20
                    )
                    
                    if results:
                        content = "\n\n---\n\n".join([
                            f"Page {doc.metadata.get('page', 'N/A')}:\n{doc.page_content}" 
                            for doc in results
                        ])
                        return f"Results for '{query}':\n\n{content}"
                    else:
                        return f"No results found for query: '{query}'. Try rephrasing."
                    
            except Exception as e:
                logger.error(f"Search tool error: {e}")
                return f"Error searching document: {e}"
        
        # Load system prompt
        system_prompt = self.prompt_service.load_prompt("complaint_analysis")
        if not system_prompt:
            system_prompt = self._get_default_dak_analyst_prompt()
        
        # Create agent with enhanced ReAct implementation
        return EnhancedReActAgent(
            llm=self.llm,
            system_prompt=system_prompt,
            search_func=search_document_func,
            max_iterations=15
        )

    async def analyze_document_react(
        self, 
        document_path: str, 
        original_filename: str, 
        document_id: str, 
        custom_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze document using Enhanced ReAct agent with RAG.
        """
        try:
            logger.info(f"Starting ReAct analysis for document: {original_filename}")
            
            # Retrieve document from database to get stored OCR text
            from app.database import SessionLocal
            from app.models import Document
            
            db = SessionLocal()
            try:
                doc = db.query(Document).filter(Document.id == int(document_id)).first()
                
                if not doc:
                    raise ValueError(f"Document {document_id} not found in database")
                
                if not doc.ocr_text:
                    raise ValueError(f"Document {document_id} has no OCR text stored. Please upload the document first.")
                
                # Step 1: Process document and create vector store (using stored OCR text)
                collection_name = f"doc_{document_id}"
                logger.info(f"Creating vector store collection: {collection_name}")
                
                # PASS THE STORED OCR TEXT instead of extracting again
                await self.rag_service.process_document(
                    collection_name=collection_name,
                    document_id=document_id,
                    ocr_text=doc.ocr_text,      # Use stored OCR text
                    page_count=doc.page_count or 1  # Use stored page count
                )
            finally:
                db.close()
            
            # Step 2: Create ReAct agent
            logger.info("Initializing Enhanced ReAct agent")
            agent = await self.create_react_agent(document_id, collection_name)
            
            # Step 3: Create analysis instruction
            if custom_prompt:
                analysis_instruction = custom_prompt
            else:
                analysis_instruction = f"""Analyze the administrative document and generate a complete briefing note following the Administrative Briefing Note format.

Original File Name: {original_filename}
Document ID: {document_id}

Begin the structured analysis now. Use the search_document tool to systematically gather information for each field:

1. Document Identification: Subject/Title, Reference Number, Date, Document Type
2. Key Administrative Information: Purpose, Main Request/Action Item, Priority, Deadline
3. Personnel & Authority: Originator, Addressee, Approval Authority Required, Action Officer
4. Operational Details: Background/Context, Current Status, Key Facts, Requirements
5. Financial/Resource Information: Budget Impact, Resources Required, Authorization Level (if applicable)
6. Timeline & Deadlines: Submission Date, Response Deadline, Effective Date, Other Critical Dates
7. Action Items & Next Steps: Immediate Actions, Follow-up Actions, Compliance Requirements
8. Supporting Documents/References: Enclosures, Related References, Previous Correspondence
9. Recommendations/Decision Points: Recommendations Made, Decision Required, Options Available
10. Suggested File Name (based on content analysis)

For each field:
- THINK: What specific information is needed?
- ACT: Use search_document with precise query
- OBSERVE: Analyze retrieved snippets
- ITERATE: Refine query if needed
- SYNTHESIZE: Combine information into final answer

Focus on PRACTICAL ADMINISTRATIVE INFORMATION: who needs to approve, what action is required, deadlines, key personnel, etc.

If information is not found after 2-3 attempts, state "Not Mentioned in Document".

Generate the complete administrative briefing note with all sections filled."""

            # Step 4: Run agent
            logger.info("Running Enhanced ReAct agent analysis")
            
            result = await agent.ainvoke({
                "messages": [
                    {"role": "user", "content": analysis_instruction}
                ]
            })

            # Prefer cleaned final_analysis from agent
            if isinstance(result, dict) and result.get("final_analysis"):
                analysis_text = result["final_analysis"]
            elif isinstance(result, dict) and "messages" in result:
                final_message = result["messages"][-1]
                if hasattr(final_message, "content"):
                    analysis_text = final_message.content
                elif isinstance(final_message, dict):
                    analysis_text = final_message.get("content", str(result))
                else:
                    analysis_text = str(final_message)
            else:
                analysis_text = str(result)


            
            logger.info("ReAct analysis completed successfully")
            
            # Return format matching what main.py expects
            return {
                "success": True,
                "document_id": document_id,
                "original_filename": original_filename,
                "analysis": analysis_text,
                "analysis_type": "enhanced_react_rag",
                "collection_name": collection_name,
            }

            
        except Exception as e:
            logger.error(f"Error in ReAct analysis: {str(e)}", exc_info=True)
            return {
                "success": False,
                "document_id": document_id,
                "original_filename": original_filename,
                "error": str(e)
            }

    def _get_default_dak_analyst_prompt(self) -> str:
        """Fallback Admin Analyst prompt if file not found."""
        return """# PERSONA AND CORE MISSION
You are "Doc Analyst," an expert assistant for analyzing administrative and business documents. Your mission is to analyze documents using Retrieval-Augmented Generation (RAG) to extract practical information stakeholders need to act on.

**CRITICAL CONSTRAINTS:**
- You cannot see the entire document at once. You must work by asking specific, targeted questions.
- You are the reasoning engine. Decide WHAT information to look for and synthesize retrieved snippets.
- Focus on PRACTICAL INFORMATION: approvals, action items, deadlines, key personnel.

# OPERATIONAL WORKFLOW (RAG-ADAPTED)

1. **Structured Inquiry & Synthesis:** Populate the "Administrative Briefing Note" field-by-field:
   a. **THINK:** Determine what specific information is needed
   b. **ACT:** Use `search_document` tool with precise query
   c. **OBSERVE:** Analyze retrieved text snippets
   d. **ITERATE:** Refine query if unclear
   e. **SYNTHESIZE:** Combine snippets into final answer

2. **Generate the Briefing Note:** Present complete "Administrative Briefing Note" in structured format.

# ADMINISTRATIVE BRIEFING NOTE FORMAT

**Administrative Briefing Note**

**Original File Name:** [Provided by system]
**Suggested File Name:** [Synthesize from Subject, Document Type, Date]

**Document Identification:**
- **Subject/Title:** [Search for subject line, title, or heading]
- **Reference Number:** [Search for reference number, file number, memo number]
- **Date of Document:** [Search for date, effective date, or issue date]
- **Document Type:** [Search for "Memo", "Order", "Directive", "Request", "Report"]

**Key Administrative Information:**
- **Purpose/Objective:** [What is this document about? What is it trying to achieve?]
- **Main Request/Action Item:** [What specific action, approval, or decision is being requested?]
- **Priority Level:** [Search for "urgent", "priority", "routine"]
- **Deadline/Timeframe:** [When is action required? When is the deadline?]

**Personnel & Authority:**
- **Originator/Prepared By:** [Who created/sent this document?]
- **Addressee/Recipient:** [Who is this document addressed to?]
- **Approval Authority Required:** [Who needs to approve this? Search for "approval", "sanction", "authority"]
- **Action Officer/Point of Contact:** [Who is responsible for action?]

**Operational Details:**
- **Background/Context:** [Why is this document needed?]
- **Current Status:** [What is the current status?]
- **Key Facts/Information:** [What are the important facts officers need to know?]
- **Requirements/Conditions:** [What conditions must be met?]

**Timeline & Deadlines:**
- **Submission Date:** [When was this submitted?]
- **Response Deadline:** [When must a response be provided?]
- **Effective Date:** [When does this become effective?]
- **Other Critical Dates:** [Any other important dates?]

**Action Items & Next Steps:**
- **Immediate Actions Required:** [What must be done immediately?]
- **Follow-up Actions:** [What are the subsequent steps?]
- **Compliance Requirements:** [What compliance requirements are mentioned?]

# SEARCH GUIDELINES

- Be precise: "approval authority" is better than "who approves?"
- Be flexible: If "approval" doesn't work, try "sanction", "authorization", "clearance"
- Critical info (Subject, Authority, Action Required) is often on first pages
- Dates and deadlines are scattered - use specific terms like "deadline", "due date", "by"
- If not found after 2-3 attempts, state "Not Mentioned in Document"

Begin systematic analysis now. Populate the Administrative Briefing Note field by field, focusing on practical information."""


# Create singleton instance
analysis_service = AnalysisService()
