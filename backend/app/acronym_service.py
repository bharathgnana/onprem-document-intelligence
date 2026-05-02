"""
Domain Acronym Intelligence System - Three-Agent Architecture.

A pluggable, extensible glossary engine for any vertical that uses heavy
domain terminology (legal, medical, finance, defense, etc.). Seed it with
your own dictionary and it will:

Agent 1: Database Builder      - Ingest a glossary file and populate the database
Agent 2: Query Enhancement     - Expand acronyms in user queries so the LLM understands them
Agent 3: Response Normalization- Convert verbose LLM responses back into compact domain notation

Uses smaller/faster models or rule-based logic for speed.
"""
import re
import asyncio
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from functools import lru_cache
import json

from sqlalchemy import select, func, or_
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Acronym
from app.config import settings

logger = logging.getLogger(__name__)

# Import async_session with fallback
try:
    from app.database import async_session
    if async_session is None:
        raise ImportError("async_session is None")
except ImportError:
    async_session = None
    logger.warning("Async database session not available - acronym service may have limited functionality")


# ============================================================================
# Data Classes for Agent Communication
# ============================================================================

@dataclass
class AcronymEntry:
    """Single acronym entry"""
    abvn: str
    fullword: str
    category: str = "general"
    description: str = ""
    context_hint: str = ""
    confidence: float = 1.0


@dataclass
class EnhancedQuery:
    """Result from Query Enhancement Agent"""
    original_query: str
    enhanced_query: str
    acronyms_identified: List[Dict[str, Any]] = field(default_factory=list)
    ambiguities: List[Dict[str, Any]] = field(default_factory=list)
    not_found: List[str] = field(default_factory=list)
    processing_confidence: float = 1.0
    context_for_llm: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NormalizedResponse:
    """Result from Response Normalization Agent"""
    original_response: str
    normalized_response: str
    full_response_with_expansions: str
    acronyms_used: List[Dict[str, Any]] = field(default_factory=list)
    glossary: str = ""
    quality_score: float = 1.0
    processing_notes: str = ""


@dataclass
class AgentProcessingStep:
    """Represents a single processing step for UI display"""
    agent_name: str
    step_name: str
    status: str  # "processing", "completed", "error"
    details: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0


# ============================================================================
# AGENT 1: Database Builder Agent
# ============================================================================

class DatabaseBuilderAgent:
    """
    Parses a glossary document and populates the acronym database.

    The default implementation expects a pipe-separated `FULLWORD | ABBREVIATION`
    format (one entry per line) but the parser is easy to swap for any
    structured glossary source you have for your domain.
    """
    
    # Category inference keywords
    CATEGORY_KEYWORDS = {
        "formation": ["brigade", "battalion", "division", "corps", "regiment", "company", "platoon", "section", "army", "command"],
        "logistics": ["supply", "transport", "ordnance", "depot", "stores", "ration", "fuel", "ammunition"],
        "equipment": ["vehicle", "weapon", "gun", "tank", "aircraft", "missile", "radar", "radio"],
        "staff": ["officer", "commander", "general", "colonel", "major", "captain", "adjutant", "staff"],
        "operations": ["operation", "attack", "defence", "advance", "reconnaissance", "patrol", "mission"],
        "medical": ["medical", "hospital", "ambulance", "doctor", "casualty", "wounded", "health"],
        "signals": ["signal", "communication", "wireless", "telephone", "radio", "transmission"],
        "engineering": ["engineer", "bridge", "construction", "mine", "demolition", "road"],
        "awards": ["medal", "award", "chakra", "star", "decoration", "gallantry"],
        "administration": ["administration", "administrative", "leave", "pay", "allowance", "record"]
    }
    
    def __init__(self):
        self.stats = {
            "total_parsed": 0,
            "inserted": 0,
            "conflicts": 0,
            "errors": 0
        }
    
    def _infer_category(self, fullword: str) -> str:
        """Infer category from fullword using keyword matching"""
        fullword_lower = fullword.lower()
        
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                if keyword in fullword_lower:
                    return category
        
        return "general"
    
    def _generate_description(self, fullword: str, category: str) -> str:
        """Generate a brief description based on fullword and category.

        These are generic fallback labels. For a real deployment, replace these
        with category labels appropriate to your domain (legal, medical, etc.)
        and seed your glossary file with full descriptions.
        """
        category_templates = {
            "formation": f"Organizational unit: {fullword}",
            "logistics": f"Logistics element: {fullword}",
            "equipment": f"Equipment: {fullword}",
            "staff": f"Staff position/role: {fullword}",
            "operations": f"Operational term: {fullword}",
            "medical": f"Medical term: {fullword}",
            "signals": f"Signals/communications: {fullword}",
            "engineering": f"Engineering element: {fullword}",
            "awards": f"Award/decoration: {fullword}",
            "administration": f"Administrative term: {fullword}",
            "general": fullword
        }
        return category_templates.get(category, fullword)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove special characters but keep hyphens and parentheses
        text = re.sub(r'[^\w\s\-\(\)\/\.]', '', text)
        return text
    
    def parse_appx_c_document(self, document_text: str) -> List[AcronymEntry]:
        """
        Parse a glossary document and extract acronym entries.

        Supports a two-column format that, when extracted with pdftotext, looks like:
        - FULLWORD header -> fullword items
        - ABVN header     -> abbreviation items (corresponding to above fullwords)
        Or a pipe-separated `FULLWORD | ABVN` format (one entry per line).

        Replace this parser with one that fits your glossary source if needed.
        """
        entries = []
        seen_pairs = set()  # Track (fullword, abvn) to avoid duplicates
        lines = document_text.split('\n')
        
        # Skip these common header/noise words
        skip_words = {'FULLWORD', 'ABVN', 'ABBREVIATION', 'ABBREVIATIONS', 'NEW', 'BY', 'FOR', 'OF', 
                      'HANDOUT', 'MAJ', 'KUMAR', 'RITESH', 'OFFRS', 'SCOUTS', 'NUNNU', 'FIRST'}
        
        # Pattern for APPX-C table format: FULLWORD | ABVN (pipe-separated)
        table_pattern = re.compile(r'^\s*(.+?)\s*\|\s*([A-Za-z0-9\-\/]+(?:\([A-Za-z]+\))?)\s*$')
        
        # First pass: try table pattern (pipe-separated)
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('---'):
                continue
            
            match = table_pattern.match(line)
            if match:
                fullword = self._clean_text(match.group(1))
                abvn = match.group(2).strip()
                self._add_entry(entries, seen_pairs, fullword, abvn, skip_words)
        
        # Second pass: Parse using FULLWORD/ABVN headers as section delimiters
        # The structure is: FULLWORD -> items -> ABVN -> items -> FULLWORD -> ...
        sections = []
        current_section = {'type': None, 'items': []}
        
        for line in lines:
            line = line.strip()
            
            if line == 'FULLWORD':
                if current_section['items']:
                    sections.append(current_section)
                current_section = {'type': 'fullword', 'items': []}
                continue
            elif line == 'ABVN':
                if current_section['items']:
                    sections.append(current_section)
                current_section = {'type': 'abvn', 'items': []}
                continue
            
            # Skip noise
            if not line or line in skip_words or line.isdigit() or len(line) < 2:
                continue
            
            if current_section['type']:
                current_section['items'].append(line)
        
        # Don't forget the last section
        if current_section['items']:
            sections.append(current_section)
        
        logger.info(f"Found {len(sections)} sections")
        
        # Now pair up fullword sections with their following abvn sections
        i = 0
        while i < len(sections) - 1:
            if sections[i]['type'] == 'fullword' and sections[i + 1]['type'] == 'abvn':
                fw_items = sections[i]['items']
                ab_items = sections[i + 1]['items']
                
                # Align by position
                min_len = min(len(fw_items), len(ab_items))
                for j in range(min_len):
                    fullword = self._clean_text(fw_items[j])
                    abvn = ab_items[j].strip()
                    self._add_entry(entries, seen_pairs, fullword, abvn, skip_words)
                
                i += 2  # Skip both sections
            else:
                i += 1
        
        logger.info(f"Parsed {len(entries)} acronym entries from document")
        return entries
    
    def _add_entry(self, entries: List[AcronymEntry], seen_pairs: set, 
                   fullword: str, abvn: str, skip_words: set) -> bool:
        """
        Add an entry if it passes validation.
        Returns True if entry was added, False otherwise.
        """
        # Validate entry
        if len(abvn) < 2 or len(abvn) > 15:
            return False
        if len(fullword) < 3:
            return False
        
        # Skip if abvn looks like a header or invalid
        if abvn.upper() in skip_words:
            return False
        if fullword.upper() in skip_words:
            return False
        
        # Skip if already seen
        pair_key = (fullword.lower(), abvn.upper())
        if pair_key in seen_pairs:
            return False
        seen_pairs.add(pair_key)
        
        category = self._infer_category(fullword)
        description = self._generate_description(fullword, category)
        
        entry = AcronymEntry(
            abvn=abvn,
            fullword=fullword,
            category=category,
            description=description,
            context_hint=f"{category}_primary"
        )
        entries.append(entry)
        self.stats["total_parsed"] += 1
        return True
    
    async def load_to_database(self, entries: List[AcronymEntry]) -> Dict[str, Any]:
        """Load parsed entries to PostgreSQL database"""
        if async_session is None:
            raise RuntimeError("Async database session not available. Install asyncpg package.")
        
        async with async_session() as session:
            try:
                for entry in entries:
                    # Check for existing entry
                    existing = await session.execute(
                        select(Acronym).where(
                            Acronym.abvn == entry.abvn,
                            Acronym.fullword == entry.fullword
                        )
                    )
                    existing_entry = existing.scalar_one_or_none()
                    
                    if existing_entry:
                        # Update frequency
                        existing_entry.frequency += 1
                        self.stats["conflicts"] += 1
                    else:
                        # Insert new entry
                        new_acronym = Acronym(
                            abvn=entry.abvn,
                            fullword=entry.fullword,
                            category=entry.category,
                            description=entry.description,
                            context_hint=entry.context_hint,
                            frequency=1
                        )
                        session.add(new_acronym)
                        self.stats["inserted"] += 1
                
                await session.commit()
                
            except Exception as e:
                await session.rollback()
                logger.error(f"Database error: {e}")
                self.stats["errors"] += 1
                raise
        
        return self.stats
    
    async def build_database(self, document_text: str) -> Dict[str, Any]:
        """Complete workflow: parse and load"""
        import time
        start = time.time()
        
        entries = self.parse_appx_c_document(document_text)
        result = await self.load_to_database(entries)
        
        result["processing_time_ms"] = (time.time() - start) * 1000
        result["sample_entries"] = [
            {"abvn": e.abvn, "fullword": e.fullword, "category": e.category}
            for e in entries[:5]
        ]
        
        return result


# ============================================================================
# AGENT 2: Query Enhancement Agent (LLM-Based for Typo Tolerance)
# ============================================================================

class QueryEnhancementAgent:
    """
    Scans user queries, identifies acronyms (even with typos), expands them for LLM understanding.
    Uses a small/fast LLM (qwen3:8b) for robust acronym identification.
    Falls back to rule-based if LLM unavailable.
    """
    
    # Pattern to match domain acronyms (2-8 uppercase letters, with optional numbers/hyphens)
    ACRONYM_PATTERN = re.compile(r'\b([A-Z][A-Za-z0-9\-]{1,7})\b')
    
    # Common English words to exclude (not acronyms)
    EXCLUDE_WORDS = {
        'I', 'A', 'AN', 'THE', 'AND', 'OR', 'BUT', 'FOR', 'TO', 'OF', 'IN', 'ON',
        'AT', 'BY', 'AS', 'IF', 'SO', 'NO', 'YES', 'NOT', 'ALL', 'ANY', 'ARE',
        'BE', 'DO', 'HAS', 'HAD', 'WAS', 'IS', 'IT', 'UP', 'MY', 'ME', 'HE',
        'WE', 'US', 'WHO', 'WHAT', 'WHEN', 'WHERE', 'WHY', 'HOW', 'WILL', 'CAN'
    }
    
    # LLM prompt for acronym extraction
    EXTRACTION_PROMPT = """You are a domain-acronym identifier. Given a user query, identify ALL domain-specific acronyms or abbreviations, even if they contain typos or are written informally.

User Query: "{query}"

Instructions:
1. Find all domain acronyms/abbreviations (even with typos like "ASc" instead of "ASC")
2. For each acronym found, provide the corrected standard form
3. Return ONLY a JSON array, no other text

Examples:
- "ASC" or "asc" or "ASc" → "ASC" (Army Service Corps)
- "Bde" or "bde" or "BDE" → "Bde" (Brigade)
- "HQ" or "hq" or "Hq" → "HQ" (Headquarters)
- "amn" or "AMN" → "amn" (ammunition)

Return format (JSON array only):
[{{"found": "ASc", "corrected": "ASC"}}, {{"found": "bde", "corrected": "Bde"}}]

If no acronyms found, return: []

JSON Response:"""

    def __init__(self):
        self._cache: Dict[str, List[Dict]] = {}  # Cache for frequent lookups
        self._llm_available = None  # Will be checked on first use
        self._small_model = "qwen3:8b"  # Fast model for acronym extraction
    
    async def _check_llm_available(self) -> bool:
        """Check if small LLM is available for acronym extraction"""
        if self._llm_available is not None:
            return self._llm_available
        
        try:
            import httpx
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"http://{settings.OLLAMA_HOST}:{settings.OLLAMA_PORT}/api/tags")
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    model_names = [m.get("name", "") for m in models]
                    # Check if small model is available
                    self._llm_available = any(self._small_model in name for name in model_names)
                    if not self._llm_available:
                        logger.info(f"Small model {self._small_model} not found, using rule-based extraction")
                else:
                    self._llm_available = False
        except Exception as e:
            logger.warning(f"Could not check LLM availability: {e}")
            self._llm_available = False
        
        return self._llm_available
    
    async def _extract_acronyms_with_llm(self, query: str) -> List[Dict[str, str]]:
        """Use small LLM to extract acronyms (handles typos)"""
        try:
            import httpx
            
            prompt = self.EXTRACTION_PROMPT.format(query=query)
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"http://{settings.OLLAMA_HOST}:{settings.OLLAMA_PORT}/api/generate",
                    json={
                        "model": self._small_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.1,
                            "num_predict": 200
                        }
                    }
                )
                
                if response.status_code == 200:
                    result = response.json().get("response", "").strip()
                    # Parse JSON response
                    # Clean up potential formatting issues
                    result = result.replace("```json", "").replace("```", "").strip()
                    
                    try:
                        acronyms = json.loads(result)
                        if isinstance(acronyms, list):
                            return acronyms
                    except json.JSONDecodeError:
                        logger.warning(f"Could not parse LLM acronym response: {result[:100]}")
                        
        except Exception as e:
            logger.warning(f"LLM acronym extraction failed: {e}")
        
        return []
    
    def _identify_potential_acronyms_rule_based(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Fallback: Find all potential acronyms using regex.
        Returns list of (acronym, start_pos, end_pos)
        """
        acronyms = []
        for match in self.ACRONYM_PATTERN.finditer(text):
            candidate = match.group(1)
            if candidate.upper() not in self.EXCLUDE_WORDS:
                acronyms.append((candidate, match.start(), match.end()))
        return acronyms
    
    async def _lookup_acronym(self, abvn: str, context: str = "") -> List[Dict[str, Any]]:
        """Look up acronym in database with optional context disambiguation"""
        
        # Check cache first
        cache_key = abvn.lower()
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        results = []
        
        if async_session is None:
            logger.warning("Async session not available, returning empty results")
            return results
        
        async with async_session() as session:
            # Exact match (case-insensitive)
            query = select(Acronym).where(
                func.lower(Acronym.abvn) == abvn.lower()
            ).order_by(Acronym.frequency.desc())
            
            result = await session.execute(query)
            acronyms = result.scalars().all()
            
            for acr in acronyms:
                results.append({
                    "abvn": acr.abvn,
                    "fullword": acr.fullword,
                    "category": acr.category,
                    "description": acr.description or "",
                    "context_hint": acr.context_hint or "",
                    "frequency": acr.frequency or 0
                })
        
        # Cache result
        self._cache[cache_key] = results
        return results
    
    async def _fuzzy_lookup_acronym(self, abvn: str) -> List[Dict[str, Any]]:
        """Fuzzy lookup for acronyms with typos using similarity matching"""
        results = []
        
        if async_session is None:
            return results
        
        async with async_session() as session:
            # Get all acronyms and do fuzzy matching in Python
            # (For production, consider using PostgreSQL's pg_trgm extension)
            all_acronyms = await session.execute(
                select(Acronym).order_by(Acronym.frequency.desc()).limit(500)
            )
            acronyms = all_acronyms.scalars().all()
            
            abvn_lower = abvn.lower()
            
            for acr in acronyms:
                acr_lower = acr.abvn.lower()
                
                # Calculate simple similarity (Levenshtein-like)
                if len(abvn_lower) >= 2 and len(acr_lower) >= 2:
                    # Check if similar enough (allows 1 character difference)
                    if self._is_similar(abvn_lower, acr_lower, max_distance=1):
                        results.append({
                            "abvn": acr.abvn,
                            "fullword": acr.fullword,
                            "category": acr.category,
                            "description": acr.description or "",
                            "context_hint": acr.context_hint or "",
                            "frequency": acr.frequency or 0,
                            "was_fuzzy_match": True
                        })
        
        return results[:5]  # Return top 5 fuzzy matches
    
    def _is_similar(self, s1: str, s2: str, max_distance: int = 1) -> bool:
        """Check if two strings are similar (within edit distance)"""
        if abs(len(s1) - len(s2)) > max_distance:
            return False
        
        if s1 == s2:
            return True
        
        # Simple edit distance check for short strings
        if len(s1) <= 5 and len(s2) <= 5:
            differences = sum(1 for a, b in zip(s1, s2) if a != b)
            differences += abs(len(s1) - len(s2))
            return differences <= max_distance
        
        return False
    
    def _disambiguate_by_context(
        self, 
        candidates: List[Dict], 
        surrounding_text: str
    ) -> Dict[str, Any]:
        """Choose best meaning based on surrounding context"""
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        
        # Score each candidate based on context keywords
        surrounding_lower = surrounding_text.lower()
        scored = []
        
        for candidate in candidates:
            score = candidate.get("frequency", 0)
            category = candidate.get("category", "").lower()
            
            # Boost score if category keywords appear in context
            category_boosts = {
                "logistics": ["supply", "transport", "stores", "depot", "ammunition"],
                "formation": ["brigade", "battalion", "division", "unit", "command"],
                "operations": ["operation", "mission", "attack", "defense", "advance"],
                "equipment": ["vehicle", "weapon", "tank", "gun", "aircraft"],
                "signals": ["signal", "radio", "communication", "frequency"],
                "medical": ["hospital", "medical", "casualty", "ambulance"],
                "awards": ["award", "medal", "gallantry", "decoration"]
            }
            
            for keyword in category_boosts.get(category, []):
                if keyword in surrounding_lower:
                    score += 10
            
            scored.append((score, candidate))
        
        # Return highest scored
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]
    
    async def enhance_query(self, query: str) -> EnhancedQuery:
        """
        Main method: Identify and expand acronyms in user query.
        Uses LLM for robust extraction (handles typos), falls back to rule-based.
        """
        import time
        start = time.time()
        
        acronyms_identified = []
        not_found = []
        ambiguities = []
        enhanced_query = query
        use_llm = False
        
        # Try LLM-based extraction first (handles typos)
        if await self._check_llm_available():
            llm_acronyms = await self._extract_acronyms_with_llm(query)
            use_llm = True
            
            if llm_acronyms:
                # Process LLM-identified acronyms
                for item in llm_acronyms:
                    found = item.get("found", "")
                    corrected = item.get("corrected", found)
                    
                    if not corrected:
                        continue
                    
                    # Look up the corrected acronym
                    matches = await self._lookup_acronym(corrected, query)
                    
                    if not matches:
                        # Try fuzzy lookup
                        matches = await self._fuzzy_lookup_acronym(corrected)
                    
                    if matches:
                        best_match = self._disambiguate_by_context(matches, query)
                        
                        # Replace in query (case-insensitive)
                        pattern = re.compile(re.escape(found), re.IGNORECASE)
                        replacement = f"{best_match['fullword']} ({best_match['abvn']})"
                        enhanced_query = pattern.sub(replacement, enhanced_query, count=1)
                        
                        acronyms_identified.append({
                            "acronym": best_match["abvn"],
                            "original_in_query": found,
                            "expansion": best_match["fullword"],
                            "category": best_match["category"],
                            "confidence": 0.9 if found.lower() != corrected.lower() else 1.0,
                            "description": best_match["description"],
                            "was_corrected": found.lower() != corrected.lower(),
                            "is_first_mention": True
                        })
                        
                        if len(matches) > 1:
                            ambiguities.append({
                                "acronym": best_match["abvn"],
                                "possible_meanings": [m["fullword"] for m in matches[:3]],
                                "selected": best_match["fullword"]
                            })
                    else:
                        not_found.append(found)
        
        # Fallback to rule-based if LLM not available or found nothing
        if not use_llm or (not acronyms_identified and not not_found):
            potential_acronyms = self._identify_potential_acronyms_rule_based(query)
            
            # Build enhanced query with expansions
            enhanced_parts = []
            last_end = 0
            
            for abvn, start_pos, end_pos in potential_acronyms:
                enhanced_parts.append(query[last_end:start_pos])
                
                matches = await self._lookup_acronym(abvn, query)
                
                if matches:
                    best_match = self._disambiguate_by_context(matches, query)
                    expansion = f"{best_match['fullword']} ({abvn})"
                    enhanced_parts.append(expansion)
                    
                    acronyms_identified.append({
                        "acronym": abvn,
                        "expansion": best_match["fullword"],
                        "category": best_match["category"],
                        "confidence": 1.0 if len(matches) == 1 else 0.8,
                        "description": best_match["description"],
                        "is_first_mention": True
                    })
                    
                    if len(matches) > 1:
                        ambiguities.append({
                            "acronym": abvn,
                            "possible_meanings": [m["fullword"] for m in matches[:3]],
                            "selected": best_match["fullword"]
                        })
                else:
                    enhanced_parts.append(abvn)
                    not_found.append(abvn)
                
                last_end = end_pos
            
            enhanced_parts.append(query[last_end:])
            enhanced_query = "".join(enhanced_parts)
        
        # Determine detected categories
        categories = list(set(a["category"] for a in acronyms_identified if a.get("category")))
        
        processing_time = (time.time() - start) * 1000
        
        return EnhancedQuery(
            original_query=query,
            enhanced_query=enhanced_query,
            acronyms_identified=acronyms_identified,
            ambiguities=ambiguities,
            not_found=not_found,
            processing_confidence=0.95 if use_llm else (0.99 if not not_found else 0.8),
            context_for_llm={
                "domain": "administrative",
                "detected_categories": categories,
                "nomenclature_style": "domain-glossary canonical form",
                "acronym_count": len(acronyms_identified),
                "processing_time_ms": processing_time,
                "extraction_method": "llm" if use_llm else "rule_based"
            }
        )


# ============================================================================
# AGENT 3: Response Normalization Agent (Rule-Based)
# ============================================================================

class ResponseNormalizationAgent:
    """
    Converts LLM plain-text responses into compact domain-acronym format.
    Uses rule-based text replacement (no LLM needed).
    """
    
    def __init__(self):
        self._expansion_to_acronym: Dict[str, Dict] = {}  # Cache: fullword -> acronym info
        self._loaded = False
    
    async def _load_expansion_map(self):
        """Load all acronyms into memory for fast lookup"""
        if self._loaded:
            return
        
        if async_session is None:
            logger.warning("Async session not available, expansion map not loaded")
            self._loaded = True  # Mark as loaded to avoid repeated attempts
            return
        
        async with async_session() as session:
            result = await session.execute(
                select(Acronym).order_by(Acronym.frequency.desc())
            )
            acronyms = result.scalars().all()
            
            for acr in acronyms:
                fullword_lower = acr.fullword.lower()
                # Store with lowercase key for case-insensitive matching
                if fullword_lower not in self._expansion_to_acronym:
                    self._expansion_to_acronym[fullword_lower] = {
                        "abvn": acr.abvn,
                        "fullword": acr.fullword,
                        "category": acr.category,
                        "description": acr.description or ""
                    }
        
        self._loaded = True
        logger.info(f"Loaded {len(self._expansion_to_acronym)} acronym expansions for normalization")
    
    def _find_expansions_in_text(self, text: str) -> List[Tuple[str, int, int, Dict]]:
        """
        Find all expandable terms in text.
        Returns list of (matched_text, start, end, acronym_info)
        """
        found = []
        text_lower = text.lower()
        
        # Sort by length (longest first) to match multi-word phrases first
        sorted_expansions = sorted(
            self._expansion_to_acronym.items(),
            key=lambda x: len(x[0]),
            reverse=True
        )
        
        # Track already matched positions
        matched_positions = set()
        
        for fullword_lower, info in sorted_expansions:
            # Skip very short matches (< 4 chars) to avoid false positives
            if len(fullword_lower) < 4:
                continue
            
            # Find all occurrences
            start = 0
            while True:
                pos = text_lower.find(fullword_lower, start)
                if pos == -1:
                    break
                
                end = pos + len(fullword_lower)
                
                # Check if this position overlaps with existing match
                overlap = any(p in matched_positions for p in range(pos, end))
                if not overlap:
                    # Check word boundaries
                    before_ok = pos == 0 or not text[pos-1].isalnum()
                    after_ok = end == len(text) or not text[end].isalnum()
                    
                    if before_ok and after_ok:
                        found.append((text[pos:end], pos, end, info))
                        matched_positions.update(range(pos, end))
                
                start = end
        
        # Sort by position
        found.sort(key=lambda x: x[1])
        return found
    
    async def normalize_response(
        self,
        llm_response: str,
        identified_acronyms: List[Dict] = None
    ) -> NormalizedResponse:
        """
        Main method: Convert LLM response to compact domain-acronym format.

        Rules:
        - First mention: "expansion (ACRONYM)"
        - Subsequent mentions: ACRONYM only
        """
        import time
        start = time.time()
        
        await self._load_expansion_map()
        
        # Find all expansions in response
        expansions = self._find_expansions_in_text(llm_response)
        
        if not expansions:
            return NormalizedResponse(
                original_response=llm_response,
                normalized_response=llm_response,
                full_response_with_expansions=llm_response,
                acronyms_used=[],
                glossary="",
                quality_score=1.0,
                processing_notes="No acronym expansions found in response."
            )
        
        # Track mentions
        mention_tracker: Dict[str, int] = {}  # abvn -> count
        acronyms_used = []
        
        # Build normalized response
        normalized_parts = []
        full_expansion_parts = []
        last_end = 0
        
        for matched_text, start_pos, end_pos, info in expansions:
            # Add text before this expansion
            normalized_parts.append(llm_response[last_end:start_pos])
            full_expansion_parts.append(llm_response[last_end:start_pos])
            
            abvn = info["abvn"]
            fullword = info["fullword"]
            
            if abvn not in mention_tracker:
                # First mention: keep expansion, append acronym
                normalized_parts.append(f"{matched_text} ({abvn})")
                full_expansion_parts.append(f"{fullword} ({abvn})")
                mention_tracker[abvn] = 1
                
                acronyms_used.append({
                    "acronym": abvn,
                    "fullword": fullword,
                    "mentions": 1,
                    "description": info.get("description", ""),
                    "first_mention": True,
                    "category": info.get("category", "general")
                })
            else:
                # Subsequent mention: use acronym only
                normalized_parts.append(abvn)
                full_expansion_parts.append(abvn)
                mention_tracker[abvn] += 1
                
                # Update mention count
                for acr in acronyms_used:
                    if acr["acronym"] == abvn:
                        acr["mentions"] += 1
                        break
            
            last_end = end_pos
        
        # Add remaining text
        normalized_parts.append(llm_response[last_end:])
        full_expansion_parts.append(llm_response[last_end:])
        
        normalized_response = "".join(normalized_parts)
        full_response = "".join(full_expansion_parts)
        
        # Generate glossary if 3+ acronyms used
        glossary = ""
        if len(acronyms_used) >= 3:
            glossary_entries = [
                f"{a['acronym']}={a['fullword']}"
                for a in acronyms_used[:10]  # Max 10 entries
            ]
            glossary = "ACRONYMS: " + ", ".join(glossary_entries)
        
        processing_time = (time.time() - start) * 1000
        
        return NormalizedResponse(
            original_response=llm_response,
            normalized_response=normalized_response,
            full_response_with_expansions=full_response,
            acronyms_used=acronyms_used,
            glossary=glossary,
            quality_score=0.95 if acronyms_used else 1.0,
            processing_notes=f"Processed {len(expansions)} expansions in {processing_time:.1f}ms"
        )


# ============================================================================
# Orchestrator: Coordinates All Three Agents
# ============================================================================

class AcronymIntelligenceOrchestrator:
    """
    Coordinates the three agents for complete query→response pipeline.
    Provides processing steps for UI display.
    """
    
    def __init__(self):
        self.db_builder = DatabaseBuilderAgent()
        self.query_enhancer = QueryEnhancementAgent()
        self.response_normalizer = ResponseNormalizationAgent()
        self._processing_steps: List[AgentProcessingStep] = []
    
    def get_processing_steps(self) -> List[Dict[str, Any]]:
        """Get processing steps for UI display"""
        return [
            {
                "agent": step.agent_name,
                "step": step.step_name,
                "status": step.status,
                "details": step.details,
                "duration_ms": step.duration_ms
            }
            for step in self._processing_steps
        ]
    
    def _add_step(self, agent: str, step: str, status: str, details: Dict = None, duration: float = 0):
        """Add a processing step"""
        self._processing_steps.append(AgentProcessingStep(
            agent_name=agent,
            step_name=step,
            status=status,
            details=details or {},
            duration_ms=duration
        ))
    
    def clear_steps(self):
        """Clear processing steps"""
        self._processing_steps = []
    
    async def build_acronym_database(self, document_text: str) -> Dict[str, Any]:
        """
        Build acronym database from a glossary document.
        Agent 1 workflow.
        """
        self.clear_steps()

        import time
        start = time.time()

        self._add_step("Database Builder", "Starting glossary parsing", "processing")
        
        try:
            result = await self.db_builder.build_database(document_text)
            
            duration = (time.time() - start) * 1000
            self._add_step(
                "Database Builder", 
                "Database built successfully", 
                "completed",
                {
                    "entries_parsed": result.get("total_parsed", 0),
                    "entries_inserted": result.get("inserted", 0),
                    "conflicts": result.get("conflicts", 0)
                },
                duration
            )
            
            return {
                "success": True,
                "stats": result,
                "processing_steps": self.get_processing_steps()
            }
            
        except Exception as e:
            self._add_step("Database Builder", f"Error: {str(e)}", "error")
            return {
                "success": False,
                "error": str(e),
                "processing_steps": self.get_processing_steps()
            }
    
    async def enhance_query(self, query: str) -> Dict[str, Any]:
        """
        Enhance user query with acronym expansions.
        Agent 2 workflow.
        """
        self.clear_steps()
        
        import time
        start = time.time()
        
        self._add_step("Query Enhancer", "Scanning for acronyms", "processing")
        
        try:
            result = await self.query_enhancer.enhance_query(query)
            
            duration = (time.time() - start) * 1000
            
            # Add detailed steps
            if result.acronyms_identified:
                self._add_step(
                    "Query Enhancer",
                    f"Found {len(result.acronyms_identified)} acronyms",
                    "completed",
                    {
                        "acronyms": [
                            {"abbr": a["acronym"], "expansion": a["expansion"]}
                            for a in result.acronyms_identified
                        ]
                    },
                    duration
                )
            else:
                self._add_step(
                    "Query Enhancer",
                    "No acronyms found in query",
                    "completed",
                    {},
                    duration
                )
            
            if result.ambiguities:
                self._add_step(
                    "Query Enhancer",
                    "Resolved ambiguities",
                    "completed",
                    {"ambiguities": result.ambiguities}
                )
            
            return {
                "original_query": result.original_query,
                "enhanced_query": result.enhanced_query,
                "acronyms_identified": result.acronyms_identified,
                "ambiguities": result.ambiguities,
                "not_found": result.not_found,
                "confidence": result.processing_confidence,
                "context": result.context_for_llm,
                "processing_steps": self.get_processing_steps()
            }
            
        except Exception as e:
            self._add_step("Query Enhancer", f"Error: {str(e)}", "error")
            return {
                "original_query": query,
                "enhanced_query": query,
                "error": str(e),
                "processing_steps": self.get_processing_steps()
            }
    
    async def normalize_response(
        self, 
        llm_response: str,
        identified_acronyms: List[Dict] = None
    ) -> Dict[str, Any]:
        """
        Normalize LLM response to compact domain-acronym format.
        Agent 3 workflow.
        """
        import time
        start = time.time()

        self._add_step("Response Normalizer", "Converting to compact format", "processing")
        
        try:
            result = await self.response_normalizer.normalize_response(
                llm_response, 
                identified_acronyms
            )
            
            duration = (time.time() - start) * 1000
            
            self._add_step(
                "Response Normalizer",
                f"Applied {len(result.acronyms_used)} acronyms",
                "completed",
                {
                    "acronyms_applied": [
                        {"abbr": a["acronym"], "fullword": a["fullword"], "mentions": a["mentions"]}
                        for a in result.acronyms_used
                    ],
                    "has_glossary": bool(result.glossary)
                },
                duration
            )
            
            return {
                "original_response": result.original_response,
                "normalized_response": result.normalized_response,
                "full_response": result.full_response_with_expansions,
                "acronyms_used": result.acronyms_used,
                "glossary": result.glossary,
                "quality_score": result.quality_score,
                "processing_notes": result.processing_notes,
                "processing_steps": self.get_processing_steps()
            }
            
        except Exception as e:
            self._add_step("Response Normalizer", f"Error: {str(e)}", "error")
            return {
                "original_response": llm_response,
                "normalized_response": llm_response,
                "error": str(e),
                "processing_steps": self.get_processing_steps()
            }
    
    async def process_full_pipeline(
        self,
        user_query: str,
        llm_response: str
    ) -> Dict[str, Any]:
        """
        Complete pipeline: Query Enhancement → (LLM already called) → Response Normalization
        
        Returns all processing steps for UI display.
        """
        self.clear_steps()
        
        # Step 1: Enhance query
        enhanced = await self.enhance_query(user_query)
        
        # Step 2: Normalize response  
        normalized = await self.normalize_response(
            llm_response,
            enhanced.get("acronyms_identified", [])
        )
        
        return {
            "input_query": user_query,
            "enhanced_query": enhanced.get("enhanced_query", user_query),
            "acronyms_in_query": enhanced.get("acronyms_identified", []),
            "original_llm_response": llm_response,
            "normalized_response": normalized.get("normalized_response", llm_response),
            "glossary": normalized.get("glossary", ""),
            "acronyms_in_response": normalized.get("acronyms_used", []),
            "processing_steps": self.get_processing_steps(),
            "confidence": min(
                enhanced.get("confidence", 1.0),
                normalized.get("quality_score", 1.0)
            )
        }


# ============================================================================
# Singleton Instances
# ============================================================================

acronym_orchestrator = AcronymIntelligenceOrchestrator()


# ============================================================================
# Utility Functions
# ============================================================================

async def get_acronym_stats() -> Dict[str, Any]:
    """Get statistics about the acronym database"""
    if async_session is None:
        return {
            "total_acronyms": 0,
            "categories": {},
            "top_by_frequency": [],
            "error": "Async database session not available"
        }
    
    async with async_session() as session:
        # Total count
        total = await session.execute(select(func.count(Acronym.id)))
        total_count = total.scalar()
        
        # Category breakdown
        categories = await session.execute(
            select(Acronym.category, func.count(Acronym.id))
            .group_by(Acronym.category)
        )
        category_counts = {row[0]: row[1] for row in categories}
        
        # Top acronyms by frequency
        top_acronyms = await session.execute(
            select(Acronym.abvn, Acronym.fullword, Acronym.frequency)
            .order_by(Acronym.frequency.desc())
            .limit(10)
        )
        top = [{"abvn": r[0], "fullword": r[1], "frequency": r[2]} for r in top_acronyms]
        
        return {
            "total_acronyms": total_count,
            "categories": category_counts,
            "top_by_frequency": top
        }
