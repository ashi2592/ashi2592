import logging
import json
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

# Configuration
MAX_AGENT_RETRIES = 3
MIN_CONFIDENCE_THRESHOLD = 0.7
COMPREHENSIVE_SEARCH_THRESHOLD = 0.5


class ExtractionStrategy(Enum):
    """Different strategies the agent can use for extraction"""
    SEMANTIC = "semantic"  # Use semantic similarity
    KEYWORD = "keyword"  # Use keyword matching
    EXHAUSTIVE = "exhaustive"  # Search all chunks
    CONTEXTUAL = "contextual"  # Use surrounding context


@dataclass
class AgentState:
    """Tracks the agent's progress and learning"""
    field_name: str
    original_description: str
    current_description: str
    attempt: int
    strategies_tried: List[ExtractionStrategy]
    chunks_examined: List[str]
    pages_searched: List[int]
    best_result: Optional[Dict[str, Any]]
    feedback_history: List[str]


class AgenticExtractionService:
    """
    Agentic extraction service that:
    1. Dynamically refines field descriptions based on extraction results
    2. Tries multiple extraction strategies
    3. Comprehensively searches all pages and chunks
    4. Learns from failed attempts to improve subsequent tries
    """

    MAX_REFERENCES = 5

    def __init__(self, retriever, llm_service, neo4j_handler):
        self.retriever = retriever
        self.llm_service = llm_service
        self.neo4j_handler = neo4j_handler
        self._executor = ThreadPoolExecutor(max_workers=3)

    def _analyze_extraction_failure(
        self,
        agent_state: AgentState,
        result: Dict[str, Any],
        all_chunks: List[Dict[str, Any]]
    ) -> Tuple[str, Optional[ExtractionStrategy]]:
        """
        Analyze why extraction failed and generate feedback for next attempt.
        Uses LLM to understand what went wrong and how to improve.
        """
        value = result.get("value")
        confidence = result.get("confidence", 0.0)
        references = result.get("references", [])

        # Gather context about the failure
        failure_context = {
            "field_name": agent_state.field_name,
            "current_description": agent_state.current_description,
            "value_found": value,
            "confidence": confidence,
            "num_references": len(references),
            "chunks_examined": len(agent_state.chunks_examined),
            "pages_searched": agent_state.pages_searched,
            "total_pages": len(set(c.get("page_num", 1) for c in all_chunks))
        }

        # Use LLM to analyze the failure
        analysis_prompt = f"""Analyze this extraction failure and suggest improvements:

Field: {agent_state.field_name}
Current Description: {agent_state.current_description}
Result: {value if value else "No value found"}
Confidence: {confidence}
Pages Searched: {agent_state.pages_searched}
Total Pages Available: {failure_context['total_pages']}

Previous Feedback: {agent_state.feedback_history}

Based on this information, provide:
1. Why the extraction likely failed
2. A refined, more specific description for this field that would help find it
3. Specific keywords or patterns to look for
4. Which pages or sections might contain this information

Return JSON format:
{{
    "failure_reason": "...",
    "refined_description": "...",
    "search_keywords": ["...", "..."],
    "suggested_pages": [1, 2, 3],
    "strategy": "semantic|keyword|exhaustive|contextual"
}}
"""

        try:
            response = self.llm_service._get_llm().invoke(analysis_prompt)
            content = response.content.strip()

            # Robust JSON parsing
            if "{" in content:
                content = content[content.find("{"):]

            try:
                analysis = json.loads(content)
            except json.JSONDecodeError as e:
                analysis = json.loads(content[:e.pos])

            # Update agent state with new insights
            agent_state.feedback_history.append(analysis.get("failure_reason", "Unknown"))

            refined_desc = analysis.get("refined_description", agent_state.current_description)
            suggested_strat_raw = analysis.get("strategy")
            suggested_strat = None
            if suggested_strat_raw:
                try:
                    suggested_strat = ExtractionStrategy(suggested_strat_raw.lower())
                except ValueError:
                    pass

            return refined_desc, suggested_strat

        except Exception as e:
            logger.warning(f"Failed to analyze extraction failure: {e}")
            # Fallback: simple refinement
            return f"{agent_state.current_description} (more specific details, exact wording, or alternative terms)", None

    def _get_comprehensive_chunks(
        self,
        field_name: str,
        description: str,
        doc_id: str,
        all_chunks: List[Dict[str, Any]],
        strategy: ExtractionStrategy,
        parent_chunks: Optional[List[Dict[str, Any]]] = None,
        parent_context: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Get chunks using different strategies based on agent's learning.
        """
        if strategy == ExtractionStrategy.EXHAUSTIVE:
            # Search ALL chunks across ALL pages
            logger.info(f"Using EXHAUSTIVE strategy: examining all {len(all_chunks)} chunks")
            return all_chunks

        elif strategy == ExtractionStrategy.KEYWORD:
            # Extract keywords and find chunks containing them
            keywords = field_name.replace("_", " ").split() + description.split()
            matching_chunks = []

            for chunk in all_chunks:
                chunk_text = chunk.get("text", "").lower()
                if any(kw.lower() in chunk_text for kw in keywords):
                    matching_chunks.append(chunk)

            logger.info(f"Using KEYWORD strategy: found {len(matching_chunks)} matching chunks")
            return matching_chunks if matching_chunks else all_chunks

        elif strategy == ExtractionStrategy.CONTEXTUAL:
            # 1. Get base semantic chunks
            base_chunks = self.retriever.retrieve(
                field_name=field_name,
                field_desc=description,
                doc_id=doc_id,
                all_chunks=all_chunks,
                parent_chunks=parent_chunks,
                parent_context=parent_context
            )

            # 2. Expand with neighbors from all_chunks
            chunk_id_to_index = {c.get("id"): i for i, c in enumerate(all_chunks)}
            contextual_chunks = []

            for chunk in base_chunks:
                idx = chunk_id_to_index.get(chunk.get("id"))
                if idx is not None:
                    # Add previous, current, and next
                    if idx > 0:
                        contextual_chunks.append(all_chunks[idx-1])
                    contextual_chunks.append(all_chunks[idx])
                    if idx < len(all_chunks) - 1:
                        contextual_chunks.append(all_chunks[idx+1])
                else:
                    # If for some reason the chunk is not in all_chunks
                    contextual_chunks.append(chunk)

            # 3. Remove duplicates while preserving order
            seen = set()
            unique_chunks = []
            for chunk in contextual_chunks:
                cid = chunk.get("id")
                if cid not in seen:
                    seen.add(cid)
                    unique_chunks.append(chunk)

            logger.info(f"Using CONTEXTUAL strategy: {len(unique_chunks)} chunks with context (from {len(base_chunks)} base chunks)")
            return unique_chunks

        else:  # SEMANTIC (default)
            # Use retriever's semantic search
            return self.retriever.retrieve(
                field_name=field_name,
                field_desc=description,
                doc_id=doc_id,
                all_chunks=all_chunks,
                parent_chunks=parent_chunks,
                parent_context=parent_context
            )

    def _extract_with_strategy(
        self,
        field: Dict[str, Any],
        doc_id: str,
        token: Optional[str],
        all_chunks: List[Dict[str, Any]],
        description: str,
        strategy: ExtractionStrategy,
        parent_chunks: Optional[List[Dict[str, Any]]] = None,
        parent_context: str = ""
    ) -> Dict[str, Any]:
        """
        Extract field using a specific strategy.
        """
        field_name = field.get("name", "")
        field_type = field.get("type", "string").lower()

        # Get chunks based on strategy
        active_chunks = self._get_comprehensive_chunks(
            field_name=field_name,
            description=description,
            doc_id=doc_id,
            all_chunks=all_chunks,
            strategy=strategy,
            parent_chunks=parent_chunks,
            parent_context=parent_context
        )

        # Perform extraction based on field type
        if field_type == "array" and field.get("children"):
            result = self.llm_service.extract_array_of_objects(
                field_name=field_name,
                field_desc=description,
                children_schema=field["children"],
                chunks=active_chunks,
                token=token
            )
        elif field_type == "array":
            result = self.llm_service.extract_single_field(
                field_name=field_name,
                field_desc=description,
                chunks=active_chunks,
                token=token
            )
            # Convert to array format
            raw = result.get("value")
            value = (
                [v.strip("-• ").strip() for v in raw.split("\n") if v.strip()]
                if isinstance(raw, str)
                else raw if isinstance(raw, list)
                else []
            )
            result["value"] = value
        else:
            result = self.llm_service.extract_single_field(
                field_name=field_name,
                field_desc=description,
                chunks=active_chunks,
                token=token
            )

        # Truncate references if they exceed MAX_REFERENCES
        if "references" in result and isinstance(result["references"], list):
            result["references"] = result["references"][:self.MAX_REFERENCES]

        # Add metadata about extraction
        result["_extraction_meta"] = {
            "strategy": strategy.value,
            "chunks_used": len(active_chunks),
            "chunk_ids": [c.get("id") for c in active_chunks if c.get("id")],
            "pages_covered": list(set(c.get("page_num", 1) for c in active_chunks))
        }

        return result

    def extract_field_agentic(
        self,
        field: Dict[str, Any],
        doc_id: str,
        token: Optional[str],
        all_chunks: List[Dict[str, Any]],
        parent_chunks: Optional[List[Dict[str, Any]]] = None,
        parent_context: str = ""
    ) -> Dict[str, Any]:
        """
        Agentic extraction with dynamic description refinement and multi-strategy attempts.
        """
        field_name = field.get("name", "")
        original_desc = field.get("description", field_name)
        field_type = field.get("type", "string").lower()
        children = field.get("children", [])

        # Handle nested objects with children
        if field_type == "object" and children:
            return self._extract_object_agentic(
                field, doc_id, token, all_chunks, parent_chunks, parent_context
            )

        # Initialize agent state
        agent_state = AgentState(
            field_name=field_name,
            original_description=original_desc,
            current_description=original_desc,
            attempt=0,
            strategies_tried=[],
            chunks_examined=[],
            pages_searched=[],
            best_result=None,
            feedback_history=[]
        )

        # Strategy order: start with semantic, then try others if needed
        strategy_order = [
            ExtractionStrategy.SEMANTIC,
            ExtractionStrategy.KEYWORD,
            ExtractionStrategy.CONTEXTUAL,
            ExtractionStrategy.EXHAUSTIVE
        ]

        logger.info(f"Starting agentic extraction for field '{field_name}'")

        # Agent retry loop
        suggested_strategy = None
        while agent_state.attempt < MAX_AGENT_RETRIES:
            agent_state.attempt += 1

            # Select strategy for this attempt
            if suggested_strategy:
                strategy = suggested_strategy
                suggested_strategy = None # Reset for next retry if any
            elif agent_state.attempt <= len(strategy_order):
                strategy = strategy_order[agent_state.attempt - 1]
            else:
                strategy = ExtractionStrategy.EXHAUSTIVE

            logger.info(
                f"Agent attempt {agent_state.attempt}/{MAX_AGENT_RETRIES} for '{field_name}' "
                f"using {strategy.value} strategy with description: '{agent_state.current_description}'"
            )

            # Extract with current strategy and description
            result = self._extract_with_strategy(
                field=field,
                doc_id=doc_id,
                token=token,
                all_chunks=all_chunks,
                description=agent_state.current_description,
                strategy=strategy,
                parent_chunks=parent_chunks,
                parent_context=parent_context
            )

            # Track what we've examined
            meta = result.get("_extraction_meta", {})
            agent_state.strategies_tried.append(strategy)

            # Track pages and chunks
            agent_state.pages_searched.extend(meta.get("pages_covered", []))
            agent_state.pages_searched = list(sorted(set(agent_state.pages_searched)))

            agent_state.chunks_examined.extend(meta.get("chunk_ids", []))
            agent_state.chunks_examined = list(set(agent_state.chunks_examined))

            # Check if extraction succeeded
            value = result.get("value")
            confidence = result.get("confidence", 0.0)

            # Update best result if this is better
            if agent_state.best_result is None or confidence > agent_state.best_result.get("confidence", 0.0):
                agent_state.best_result = result

            # Success criteria
            if value not in [None, "", []] and confidence >= MIN_CONFIDENCE_THRESHOLD:
                logger.info(
                    f"✓ Successfully extracted '{field_name}' on attempt {agent_state.attempt} "
                    f"with confidence {confidence:.2f} using {strategy.value} strategy"
                )
                return result

            # If not successful and retries remain, refine description
            if agent_state.attempt < MAX_AGENT_RETRIES:
                # If confidence is very low, we might want to skip to a more comprehensive strategy
                if confidence < COMPREHENSIVE_SEARCH_THRESHOLD and strategy == ExtractionStrategy.SEMANTIC:
                    logger.info(f"Confidence {confidence:.2f} is below threshold {COMPREHENSIVE_SEARCH_THRESHOLD}, considering more aggressive strategy.")

                logger.info(
                    f"✗ Extraction failed (confidence: {confidence:.2f}), "
                    f"refining description for next attempt..."
                )

                # Analyze failure and refine description
                agent_state.current_description, suggested_strategy = self._analyze_extraction_failure(
                    agent_state=agent_state,
                    result=result,
                    all_chunks=all_chunks
                )

                logger.info(f"Refined description: '{agent_state.current_description}'")
                if suggested_strategy:
                    logger.info(f"LLM suggested strategy change to: {suggested_strategy.value}")

        # All retries exhausted, return best result found
        logger.warning(
            f"All {MAX_AGENT_RETRIES} attempts exhausted for '{field_name}'. "
            f"Returning best result (confidence: {agent_state.best_result.get('confidence', 0.0):.2f})"
        )

        return agent_state.best_result or {
            "value": None,
            "references": [],
            "confidence": 0.0,
            "_agent_note": f"Failed to extract after {MAX_AGENT_RETRIES} attempts with strategies: {[s.value for s in agent_state.strategies_tried]}"
        }

    def _extract_object_agentic(
        self,
        field: Dict[str, Any],
        doc_id: str,
        token: Optional[str],
        all_chunks: List[Dict[str, Any]],
        parent_chunks: Optional[List[Dict[str, Any]]],
        parent_context: str
    ) -> Dict[str, Any]:
        """
        Agentic extraction for object fields with children.
        """
        field_name = field.get("name", "")
        children = field.get("children", [])

        result = {}
        child_confidences = []
        new_parent_context = f"{parent_context} {field_name}".strip()

        # Get context chunks for this object
        active_chunks = self.retriever.retrieve(
            field_name=field_name,
            field_desc=field.get("description", field_name),
            doc_id=doc_id,
            all_chunks=all_chunks,
            parent_chunks=parent_chunks,
            parent_context=parent_context
        )

        # Extract each child using agentic approach
        logger.info(f"Extracting {len(children)} children for object '{field_name}'")

        for child in children:
            child_name = child.get("name", "")
            logger.info(f"Starting agentic extraction for child '{field_name}.{child_name}'")

            child_data = self.extract_field_agentic(
                field=child,
                doc_id=doc_id,
                token=token,
                all_chunks=all_chunks,
                parent_chunks=active_chunks,
                parent_context=new_parent_context
            )

            result[child_name] = child_data

            if isinstance(child_data, dict) and "confidence" in child_data:
                child_confidences.append(child_data["confidence"])

        # Calculate average confidence
        avg_conf = sum(child_confidences) / len(child_confidences) if child_confidences else 0.0
        result["_confidence"] = round(avg_conf, 2)

        return result

    def extract_schema_agentic(
        self,
        schema_fields: List[Dict[str, Any]],
        doc_id: str,
        token: Optional[str],
        all_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Extract all fields in schema using agentic approach with parallel processing.
        """
        extracted_schema = {}

        def _extract_field_task(field):
            field_name = field.get("name", "")
            logger.info(f"Starting parallel extraction for field: {field_name}")
            return field_name, self.extract_field_agentic(
                field=field,
                doc_id=doc_id,
                token=token,
                all_chunks=all_chunks
            )

        # Use the existing ThreadPoolExecutor for parallel processing
        results = list(self._executor.map(_extract_field_task, schema_fields))

        for field_name, field_data in results:
            extracted_schema[field_name] = field_data

        return extracted_schema
