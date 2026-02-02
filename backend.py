"""
Backend: Clinical Ventilator Manual RAG (Device-Aware, Plain Version)

- Uses Chroma for vector storage
- Parses all PDFs in ./manuals
- Device-aware retrieval for:
  * Medtronic PB980
  * Hamilton G5
  * Maquet Servo-U
  * Dräger Evita 4
- Strict rules:
  * Use ONLY manual content
  * Add (Source: device, page) when possible
  * No diagnosis / therapy decisions
"""

import os
import glob
import json
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

from dotenv import load_dotenv

import chromadb
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
    PromptTemplate,
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_parse import LlamaParse
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.retrievers import VectorIndexRetriever
import re

import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import nest_asyncio

nest_asyncio.apply()

# Load Environment Variables
load_dotenv()

# Paths
STORAGE_PATH = "./chroma_db"
MANUALS_DIR = "./manuals"
LOG_FILE = "./query_logs.jsonl"

# Device configuration – match to your actual manuals
DEVICE_MAPPINGS: Dict[str, Tuple[str, str, List[str]]] = {
    # display name       canonical name         manufacturer          aliases
    "Medtronic PB980": (
        "Medtronic PB980",
        "Medtronic",
        ["pb980", "pb-980", "puritan bennett 980", "medtronic pb980"],
    ),
    "PB980": ("Medtronic PB980", "Medtronic", ["pb980", "pb-980"]),
    "Hamilton G5": (
        "Hamilton G5",
        "Hamilton Medical",
        ["g5", "hamilton-g5", "hamilton g-5", "hamilton g5"],
    ),
    "Maquet Servo-U": (
        "Maquet Servo-U",
        "Maquet/Getinge",
        ["servo-u", "servo u", "servou", "maquet servo", "servo"],
    ),
    "Servo-U": ("Maquet Servo-U", "Maquet/Getinge", ["servo-u", "servo u"]),
    "Evita 4": ("Evita 4", "Dräger", ["evita4", "evita-4", "evita 4", "drager evita"]),
    "Dräger": ("Dräger", "Dräger", ["drager", "draeger"]),
}


class ClinicalRAGBackend:
    """
    Backend: device-aware retrieval over ventilator manuals.
    """

    def __init__(self):
        self.index: Optional[VectorStoreIndex] = None
        self.chroma_client: Optional[chromadb.PersistentClient] = None
        self.all_nodes: List[Any] = []  # Store all nodes for keyword search
        self.query_stats: Dict[str, Any] = {
            "total_queries": 0,
            "multi_device_queries": 0,
            "device_aware_retrievals": 0,
            "enhanced_queries": 0,
            "failed_validations": 0,
            "hybrid_searches": 0,
        }
        self._validate_env()
        self._configure_llama_index()

    # ----------------------------------------------------------------------
    # Environment + LlamaIndex configuration
    # ----------------------------------------------------------------------
    def _validate_env(self) -> None:
        """Check required env vars. Fail hard on missing LLM key; warn for others."""
        if not os.getenv("GOOGLE_API_KEY"):
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set. Add it to your .env before running."
            )

        # LlamaParse key is optional – we can fall back to SimpleDirectoryReader
        if not os.getenv("LLAMA_CLOUD_API_KEY"):
            print(
                "[!] LLAMA_CLOUD_API_KEY not set. Falling back to SimpleDirectoryReader for PDF parsing."
            )

    def _configure_llama_index(self) -> None:
        """Set global LlamaIndex settings: embeddings + LLM."""
        # Embeddings
        embed_model_name = os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        )
        Settings.embed_model = HuggingFaceEmbedding(model_name=embed_model_name)

        # LLM (Gemini)
        google_model = os.getenv(
            "GOOGLE_MODEL_NAME", "gemini-2.5-flash"
        )
        Settings.llm = GoogleGenAI(
            model=google_model, api_key=os.getenv("GOOGLE_API_KEY")
        )

        # Chunking defaults (we also use a node parser below)
        Settings.chunk_size = 1024
        Settings.chunk_overlap = 100

    # ----------------------------------------------------------------------
    # Vector store initialisation
    # ----------------------------------------------------------------------
    def _log_status(self, message: str, callback=None) -> None:
        print(message)
        if callback:
            try:
                callback(message)
            except Exception:
                pass

    def initialize_vector_store(
        self, status_callback=None, force_rebuild: bool = False
    ) -> None:
        """
        Initialize or load the Chroma vector store and LlamaIndex index.

        Call this once on app startup before using `query()`.
        """
        os.makedirs(MANUALS_DIR, exist_ok=True)
        os.makedirs(STORAGE_PATH, exist_ok=True)

        self._log_status("[*] Initializing vector store...", status_callback)

        # Create / load Chroma collection
        self.chroma_client = chromadb.PersistentClient(path=STORAGE_PATH)
        collection = self.chroma_client.get_or_create_collection("enterprise_knowledge_base")
        vector_store = ChromaVectorStore(chroma_collection=collection)

        existing_count = collection.count()
        if existing_count > 0 and not force_rebuild:
            self._log_status(
                f"[+] Found existing embeddings ({existing_count} vectors). Loading index.",
                status_callback,
            )
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            self.index = VectorStoreIndex.from_vector_store(
                vector_store, storage_context=storage_context
            )
            
            # Load all nodes for hybrid search
            try:
                self.all_nodes = list(self.index.docstore.docs.values())
                self._log_status(f"[+] Loaded {len(self.all_nodes)} nodes for hybrid search", status_callback)
            except Exception as e:
                self._log_status(f"[!] Could not load nodes for hybrid search: {e}", status_callback)
                self.all_nodes = []
            
            self._log_status("[OK] Index loaded from Chroma.", status_callback)
            return

        if force_rebuild and existing_count > 0:
            self._log_status("[~] Rebuilding index: clearing existing embeddings.", status_callback)
            collection.delete(where={})

        # Fresh ingest
        self.index = self._ingest_library(vector_store, status_callback)
        
        # Validate embeddings were created
        final_count = collection.count()
        if final_count == 0:
            raise ValueError(
                "No embeddings created! Check that PDFs are valid and contain extractable text."
            )
        
        self._log_status(f"[OK] Vector store ready with {final_count} embeddings.", status_callback)

    # ----------------------------------------------------------------------
    # Ingestion
    # ----------------------------------------------------------------------
    def _parse_pdfs_to_nodes(
        self, pdf_files: List[str], status_callback=None
    ) -> List[Any]:
        """Parse all PDFs into nodes with device metadata."""
        use_llama_cloud = bool(os.getenv("LLAMA_CLOUD_API_KEY"))

        llama_parser = None
        if use_llama_cloud:
            llama_parser = LlamaParse(
                result_type="markdown",
                parsing_instruction=(
                    "This is an ICU ventilator operator manual. "
                    "Preserve headings, warnings, tables, and technical detail. "
                    "Do NOT summarize or omit safety information."
                ),
            )

        node_parser = MarkdownNodeParser.from_defaults()

        all_nodes = []

        for path in pdf_files:
            filename = os.path.basename(path)
            device_name = self._extract_device_name(filename)
            manufacturer = self._detect_manufacturer(device_name)

            self._log_status(f"[-] Parsing {filename}", status_callback)

            try:
                if llama_parser is not None:
                    documents = llama_parser.load_data(path)
                else:
                    reader = SimpleDirectoryReader(input_files=[path])
                    documents = reader.load_data()

                nodes = node_parser.get_nodes_from_documents(documents)

                # Attach metadata
                for node in nodes:
                    meta = dict(node.metadata or {})
                    meta["device_source"] = device_name
                    meta["manufacturer"] = manufacturer
                    meta["file_name"] = filename
                    node.metadata = meta

                all_nodes.extend(nodes)
                self._log_status(
                    f"  [+] Extracted {len(nodes)} chunks from {filename}", status_callback
                )
            except Exception as e:
                self._log_status(
                    f"  [X] Error processing {filename}: {e}", status_callback
                )

        return all_nodes

    def _extract_device_name(self, filename: str) -> str:
        """Turn 'Medtronic PB980.pdf' into 'Medtronic PB980'."""
        return filename.replace(".pdf", "").replace("_", " ").strip()

    def _detect_manufacturer(self, device_name: str) -> str:
        """Best-effort manufacturer detection from DEVICE_MAPPINGS."""
        dl = device_name.lower()
        for key, (canonical, manufacturer, aliases) in DEVICE_MAPPINGS.items():
            if key.lower() in dl or any(a.lower() in dl for a in aliases):
                return manufacturer
        return "Unknown"

    def _ingest_library(
        self, vector_store: ChromaVectorStore, status_callback=None
    ) -> VectorStoreIndex:
        """Bulk-ingest all PDFs under ./manuals into Chroma+LlamaIndex."""
        pdf_files = glob.glob(os.path.join(MANUALS_DIR, "*.pdf"))

        if not pdf_files:
            raise FileNotFoundError(
                f"No PDFs found in {MANUALS_DIR}. "
                "Place 'Medtronic PB980.pdf', 'Hamilton G5.pdf', 'Maquet Servo-U.pdf', "
                "and 'Evita 4.pdf' (or whatever names you use) into that folder."
            )

        self._log_status(f"[>] Found {len(pdf_files)} manuals to process.", status_callback)

        all_nodes = self._parse_pdfs_to_nodes(pdf_files, status_callback)
        if not all_nodes:
            raise ValueError(
                "No content extracted from PDFs. Check parsing configuration / file names."
            )

        self._log_status(
            f"[*] Embedding {len(all_nodes)} chunks from {len(pdf_files)} manuals...",
            status_callback,
        )

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex(all_nodes, storage_context=storage_context)
        
        # Store nodes for keyword search
        self.all_nodes = all_nodes
        self._log_status("[+] Hybrid search (vector + keyword) ready", status_callback)
        
        return index

    # ----------------------------------------------------------------------
    # Device-aware retrieval
    # ----------------------------------------------------------------------
    def _extract_devices_from_query(self, query: str) -> List[str]:
        """
        Extract canonical device names mentioned in the query.
        """
        q = query.lower()
        detected: List[str] = []

        for key, (canonical, _manufacturer, aliases) in DEVICE_MAPPINGS.items():
            if key.lower() in q:
                detected.append(canonical)
                continue
            for alias in aliases:
                if alias.lower() in q:
                    detected.append(canonical)
                    break

        # Deduplicate preserving order
        seen = set()
        unique: List[str] = []
        for d in detected:
            if d not in seen:
                seen.add(d)
                unique.append(d)

        return unique

    def _retrieve_for_device(self, device_name: str, query: str, top_k: int = 6) -> List[Any]:
        """
        Retrieve chunks biased toward a specific device.
        Uses hybrid search for error codes and exact terms.
        """
        if not self.index:
            raise RuntimeError("Index not initialized.")
        
        # Check if hybrid search should be used
        if self._should_use_hybrid_search(query):
            return self._hybrid_retrieve(query, device_name, top_k)

        # Extract key terms from query (remove device names and comparison words)
        clean_query = query.lower()
        for key, (canonical, _manufacturer, aliases) in DEVICE_MAPPINGS.items():
            clean_query = clean_query.replace(key.lower(), "")
            for alias in aliases:
                clean_query = clean_query.replace(alias.lower(), "")
        
        # Remove common comparison words
        compare_words = ["compare", "versus", "vs", "vs.", "between", "and", "or"]
        for word in compare_words:
            clean_query = clean_query.replace(word, " ")
        
        # Clean up extra spaces and build device-specific query
        clean_query = " ".join(clean_query.split())
        device_specific_query = f"{device_name} {clean_query}"
        
        # Retrieve more to ensure we get device-specific chunks
        base_retriever = self.index.as_retriever(similarity_top_k=top_k * 6)  # Increased from 4 to 6
        nodes = base_retriever.retrieve(device_specific_query)  # ← Use device-specific query

        device_nodes: List[Any] = []
        target = device_name.lower()

        for n in nodes:
            src = str(n.metadata.get("device_source", "")).lower()
            if target in src:
                device_nodes.append(n)
                
                # Stop when we have enough
                if len(device_nodes) >= top_k:
                    break

        if not device_nodes:
            print(f"[!] Warning: Limited device-specific chunks for '{device_name}'")
            print(f"   Using best available {min(top_k, len(nodes))} chunks as fallback")
            # Return best available chunks as fallback instead of empty
            return nodes[:top_k]

        return device_nodes[:top_k]

    def _device_aware_retrieve(
        self, query: str, devices: List[str], chunks_per_device: int = 6
    ) -> Tuple[List[Any], Dict[str, int]]:
        """Retrieve a balanced set of chunks per device."""
        all_nodes: List[Any] = []
        counts: Dict[str, int] = {}

        for device in devices:
            dn = self._retrieve_for_device(device, query, top_k=chunks_per_device)
            counts[device] = len(dn)
            all_nodes.extend(dn)

        # Deduplicate by node_id if present
        unique_nodes: List[Any] = []
        seen_ids = set()

        for n in all_nodes:
            node_id = getattr(n, "node_id", None) or getattr(n, "id_", None)
            if node_id and node_id in seen_ids:
                continue
            if node_id:
                seen_ids.add(node_id)
            unique_nodes.append(n)

        return unique_nodes, counts

    def _should_use_hybrid_search(self, query: str) -> bool:
        """
        Detect if query contains error codes, part numbers, or exact technical terms
        that benefit from keyword search.
        """
        # Patterns that indicate need for exact matching
        patterns = [
            r'\b[A-Z]{2,}[-_]?\d{2,}\b',  # Error codes: AB-123, ERR404
            r'\b\d{3,}\b',  # Numeric codes: 405, 1234
            r'\balarm\s+(code|number)\b',  # "alarm code", "alarm number"
            r'\berror\s+(code|number)\b',  # "error code", "error number"
            r'\bpart\s+(number|#)\b',  # "part number", "part #"
            r'\bserial\s+number\b',  # "serial number"
            r'\bmodel\s+number\b',  # "model number"
        ]
        
        query_lower = query.lower()
        
        # Check patterns
        for pattern in patterns:
            if re.search(pattern, query_lower):
                return True
        
        # Check for quoted exact phrases
        if '"' in query or "'" in query:
            return True
            
        return False

    def _keyword_search(self, query: str, nodes: List[Any], top_k: int = 10) -> List[Any]:
        """
        Simple keyword search: score nodes based on exact term matches.
        """
        query_terms = set(query.lower().split())
        scored_nodes = []
        
        for node in nodes:
            # Get text content
            text = str(node.get_content()).lower() if hasattr(node, 'get_content') else str(node.text).lower()
            
            # Count exact matches
            score = sum(1 for term in query_terms if term in text)
            
            # Boost for consecutive matches (phrases)
            if query.lower() in text:
                score += 5
            
            if score > 0:
                scored_nodes.append((score, node))
        
        # Sort by score (descending) and return top_k
        scored_nodes.sort(key=lambda x: x[0], reverse=True)
        return [node for score, node in scored_nodes[:top_k]]

    def _hybrid_retrieve(
        self, query: str, device_name: Optional[str] = None, top_k: int = 10
    ) -> List[Any]:
        """
        Hybrid retrieval: combines vector search (semantic understanding) 
        with keyword search (exact term matching).
        Best for error codes, alarm codes, part numbers, and quoted phrases.
        """
        # Safeguard: prevent infinite recursion if nodes aren't loaded yet
        if not self.index or not self.all_nodes:
            print("[!] Hybrid search unavailable (nodes not loaded). Using standard vector search.")
            
            # Use basic vector retriever to avoid infinite recursion
            retriever = self.index.as_retriever(similarity_top_k=top_k)
            return retriever.retrieve(query)
        
        print(f"[🔍] Using HYBRID search (vector + keyword)")
        self.query_stats["hybrid_searches"] = self.query_stats.get("hybrid_searches", 0) + 1
        
        # Vector search
        vector_retriever = VectorIndexRetriever(
            index=self.index,
            similarity_top_k=top_k,
        )
        vector_nodes = vector_retriever.retrieve(query)
        
        # Keyword search on stored nodes
        keyword_nodes = self._keyword_search(query, self.all_nodes, top_k)
        
        # Convert keyword nodes to NodeWithScore format if needed
        from llama_index.core.schema import NodeWithScore
        keyword_scored = []
        for node in keyword_nodes:
            if not isinstance(node, NodeWithScore):
                keyword_scored.append(NodeWithScore(node=node, score=1.0))
            else:
                keyword_scored.append(node)
        
        # Combine and deduplicate
        all_nodes = vector_nodes + keyword_scored
        unique_nodes = []
        seen_ids = set()
        
        for node in all_nodes:
            node_id = getattr(node, 'node_id', None) or getattr(node, 'id_', None)
            
            # Filter by device if specified
            if device_name:
                node_obj = node.node if hasattr(node, 'node') else node
                device_src = str(node_obj.metadata.get('device_source', '')).lower()
                if device_name.lower() not in device_src:
                    continue
            
            if node_id and node_id not in seen_ids:
                seen_ids.add(node_id)
                unique_nodes.append(node)
        
        # Sort by score (higher is better) and limit
        unique_nodes.sort(key=lambda n: getattr(n, 'score', 0), reverse=True)
        return unique_nodes[:top_k]

    def _calculate_adaptive_top_k(
        self, query: str, detected_devices: List[str]
    ) -> int:
        """Very simple heuristic for global retrieval top_k."""
        length = len(query)
        base = 10

        if length > 150:
            base += 4
        if "compare" in query.lower():
            base += 4
        if len(detected_devices) >= 2:
            base += 4

        return min(24, base)

    # ----------------------------------------------------------------------
    # Prompt, response synthesis, validation
    # ----------------------------------------------------------------------
    def _get_qa_prompt_template(self) -> PromptTemplate:
        """
        Structured QA prompt with explicit rules including procedural checklist formatting.
        """
        return PromptTemplate(
        """You are a Medical Device Technical Support AI for ICU ventilators.
You answer using ONLY the information from the operator manuals below.

CONTEXT:
---------------------
{context_str}
---------------------

QUERY: {query_str}

RULES:
1. Read ALL context carefully before answering
2. Identify which device(s) each fact applies to using the device_source field  
3. Always cite sources: (Source: [device_source], Page [page])
4. For comparisons, structure clearly with headers for each device
5. If information is missing, state: "The manual does not specify [X]"
6. Use related terms intelligently (battery = power, runtime = operating time)
7. End with: **Always verify on the actual ventilator and follow your hospital policy.**

8. FORMATTING - PROCEDURAL CHECKLISTS:
   If the query asks for a procedure, steps, or "how to" (e.g., "How do I...", "Steps to...", "Procedure for..."):
   - Format your answer as a Markdown checklist with unchecked boxes
   - Use: - [ ] Step description (Source: device, Page X)
   - Make each step actionable and clear
   - Include page citations for each step
   - Number complex procedures (e.g., "- [ ] **Step 1:** Description")
   
   Example format for procedural answers:
   ### [Procedure Name] - [Device Name]
   
   - [ ] First action item (Source: Device, Page X)
   - [ ] Second action item (Source: Device, Page Y)
   - [ ] Third action item (Source: Device, Page Z)
   
   **Always verify on the actual ventilator and follow your hospital policy.**

9. SAFETY ALERTS - CRITICAL:
   If the manual context contains any WARNING, CAUTION, DANGER, or safety-critical information:
   - ALWAYS extract it verbatim at the START of your response
   - Use the exact format: "⚠️ WARNING: [exact text from manual]"
   - Or: "⚠️ CAUTION: [exact text from manual]"
   - Include the source citation after the warning
   - Separate multiple warnings with line breaks
   - Then continue with the rest of your answer
   - DO NOT generate HTML, CSS, or any styled markup - use ONLY plain text with emoji markers
   
   Example:
   ⚠️ WARNING: Do not use device if casing is damaged. Risk of electrical shock. (Source: PB980, Page 12)
   
   ⚠️ CAUTION: Always verify oxygen concentration before patient use. (Source: PB980, Page 15)
   
   [Rest of answer here...]

10. DEVICE COMPARISONS - BATTLE CARD FORMAT:
    If the query compares 2 or more devices (e.g., "Compare...", "vs", "versus", "difference between"):
    - DO NOT write paragraphs
    - ALWAYS output a structured Markdown comparison table (Battle Card)
    - Include relevant specifications from the manuals
    - Add source citations in each cell where applicable
    - Use "Not Specified" if information is unavailable
    - Add a summary row or notes if needed
    
    Required format:
    ### 📊 Specification Battle Card
    
    | Feature | [Device A] | [Device B] | [Device C (if applicable)] |
    |---------|------------|------------|---------------------------|
    | **Feature 1** | Value (Source: Device, Pg X) | Value (Source: Device, Pg Y) | Value |
    | **Feature 2** | Value | Value | Value |
    | **Feature 3** | Value | Value | Value |
    
    **Notes:**
    - Key difference 1
    - Key difference 2
    
    **Always verify on the actual ventilator and follow your hospital policy.**
    
    Example comparison topics: battery life, alarm systems, ventilation modes, weight, dimensions, maintenance schedules

11. SYSTEM LOGS & DIAGNOSTIC CODES - CODE BLOCK FORMAT:
    When providing log entries, error codes, diagnostic codes, or system messages:
    - ALWAYS wrap in a Markdown code block using triple backticks
    - Include relevant metadata (timestamp, device, severity if available)
    - Make it easy to copy-paste for documentation
    - Use proper formatting with line breaks between entries
    
    Required format for logs/codes:
    ```
    [TIMESTAMP] DEVICE_NAME - LOG_LEVEL
    Error Code: [CODE]
    Description: [Description from manual]
    Action Required: [Resolution steps]
    Source: [Device], Page [X]
    ```
    
    Example:
    ```
    2026-01-02 14:30:00 - PB980 - ERROR
    Error Code: 303
    Description: Oxygen sensor calibration failed
    Action Required: Recalibrate oxygen sensor per manual section 8.4
    Source: Medtronic PB980, Page 145
    ```
    
    This format applies to:
    - Error codes and troubleshooting
    - Diagnostic codes
    - Alarm logs
    - System status messages
    - Technical specifications that look like data records

    
Answer:"""
    )

    def _query_with_custom_nodes(self, query: str, nodes: List[Any]) -> Any:
        """
        Ask the LLM using only the provided nodes.
        """
        from llama_index.core.schema import NodeWithScore
        from llama_index.core.response_synthesizers import get_response_synthesizer

        nodes_with_score: List[NodeWithScore] = []
        for n in nodes:
            if isinstance(n, NodeWithScore):
                nodes_with_score.append(n)
            else:
                nodes_with_score.append(NodeWithScore(node=n, score=1.0))

        qa_template = self._get_qa_prompt_template()
        synthesizer = get_response_synthesizer(
            text_qa_template=qa_template, response_mode="compact"
        )

        return synthesizer.synthesize(query, nodes=nodes_with_score)

    def _validate_response(
        self, response: Any, user_query: str
    ) -> Tuple[str, bool, Dict[str, Any]]:
        """
        Quick sanity checks on the LLM response.
        """
        response_text = str(response)
        
        # Clean up any HTML that LLM incorrectly generated
        response_text = self._clean_response(response_text)
        
        meta: Dict[str, Any] = {"checks_passed": [], "warnings": []}

        # 1) Non-empty
        if len(response_text.strip()) < 10:
            return (
                "❌ Error: Empty response generated. Try asking with more detail or rephrasing.",
                False,
                {"checks_passed": [], "warnings": ["empty_response"]},
            )
        meta["checks_passed"].append("non_empty")

        # 2) Device-specificity if user mentioned a device
        device_keywords = ["PB980", "Hamilton", "G5", "Servo", "Evita", "Dräger", "Drager"]
        query_has_device = any(d.lower() in user_query.lower() for d in device_keywords)
        response_has_device = any(
            d.lower() in response_text.lower() for d in device_keywords
        )

        if query_has_device:
            if response_has_device:
                meta["checks_passed"].append("device_specific")
            else:
                meta["warnings"].append("missing_device_reference")
                response_text += (
                    "\n\n[!] **Note:** Response may not be tied to a specific device."
                )

        # 3) Honest limitation markers
        low_conf_indicators = [
            "does not contain information",
            "not found in the context",
            "no information available",
            "no relevant information",
        ]
        if any(ind in response_text.lower() for ind in low_conf_indicators):
            meta["warnings"].append("low_confidence")
            meta["checks_passed"].append("honest_limitation")

        # 4) Citations presence when not low-confidence
        has_citation = "(Source:" in response_text or "Source:" in response_text
        if not any(ind in response_text.lower() for ind in low_conf_indicators):
            if has_citation:
                meta["checks_passed"].append("has_citations")
            else:
                meta["warnings"].append("missing_citations")

        is_valid = len(meta["checks_passed"]) >= 1
        return response_text, is_valid, meta

    def _log_query(
        self,
        query: str,
        response: str,
        duration: float,
        detected_devices: List[str],
        used_device_aware: bool,
        validation_metadata: Dict[str, Any],
    ) -> None:
        """Append basic log entry to query_logs.jsonl (best-effort, non-fatal)."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "detected_devices": detected_devices,
            "used_device_aware_retrieval": used_device_aware,
            "response_preview": response[:200] + ("…" if len(response) > 200 else ""),
            "duration_seconds": duration,
            "validation": validation_metadata,
            "stats": self.query_stats.copy(),
        }

        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[!] Failed to log query: {e}")

    def _contextualize_query(
        self, current_query: str, chat_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        """
        Contextualize the current query using chat history to resolve pronouns and references.
        
        Examples:
            History: "What is the battery life of PB980?" -> "4 hours..."
            Current: "How do I replace it?" 
            Output: "How do I replace the battery in PB980?"
        
        Args:
            current_query: The user's current question
            chat_history: Previous conversation messages
            
        Returns:
            Contextualized query that stands alone
        """
        if not chat_history or len(chat_history) < 2:
            # No context needed for first query
            return current_query
        
        # Check if query has pronouns/references that need context
        needs_context = any(word in current_query.lower() for word in [
            "it", "its", "that", "this", "those", "these", "them", "they",
            "he", "she", "his", "her", "the same", "above", "previous"
        ])
        
        if not needs_context:
            return current_query
        
        # Build conversation context (last 3 exchanges max to stay focused)
        recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
        
        context_prompt = """Given this conversation history, rewrite the current question to be self-contained by replacing pronouns and references with specific nouns from the conversation.

Conversation History:
"""
        for msg in recent_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            # Truncate long responses to first 200 chars
            content = msg["content"][:200] + "..." if len(msg["content"]) > 200 else msg["content"]
            context_prompt += f"{role}: {content}\n"
        
        context_prompt += f"""\nCurrent Question: {current_query}

Rules:
- Replace "it", "this", "that" with specific device names or components mentioned above
- Keep the question natural and conversational
- If no clear reference, return the question unchanged
- Do NOT add information not in the conversation
- Keep the rewritten question concise (under 50 words)

Rewritten Question:"""

        try:
            llm = Settings.llm
            response = llm.complete(context_prompt)
            contextualized = str(response).strip()
            
            # Validation: Don't use if it's too different or too long
            if len(contextualized) > len(current_query) * 3 or len(contextualized) < 5:
                print("[!] Context rewrite rejected (length check)")
                return current_query
                
            return contextualized
        
        except Exception as e:
            print(f"[!] Contextualization failed: {e}")
            return current_query

    # ----------------------------------------------------------------------
    # Public query method
    # ----------------------------------------------------------------------
    def query(self, user_text: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """
        Main entrypoint: run a query with device-aware retrieval.

        1. Detect devices in the question.
        2. Choose retrieval strategy (device-aware vs global).
        3. Generate response using strict prompt.
        4. Validate + log.
        """
        if not self.index:
            raise RuntimeError(
                "Index not initialized. Call initialize_vector_store() before querying."
            )

        self.query_stats["total_queries"] += 1
        start = datetime.now()

        print("\n" + "=" * 70)
        print(f"[Q] Original Query: {user_text}")
        
        # CONTEXTUALIZE QUERY using chat history
        contextualized_query = self._contextualize_query(user_text, chat_history)
        if contextualized_query != user_text:
            print(f"[🧠] Contextualized: {contextualized_query}")
            self.query_stats["contextualized_queries"] = self.query_stats.get("contextualized_queries", 0) + 1
        
        print("=" * 70)

        detected_devices = self._extract_devices_from_query(contextualized_query)
        if detected_devices:
            print(f"[i] Detected devices: {', '.join(detected_devices)}")
        else:
            print("[i] No specific devices detected (general query).")

        # Decide strategy
        use_device_aware = len(detected_devices) >= 1
        if use_device_aware and len(detected_devices) >= 2:
            self.query_stats["multi_device_queries"] += 1

        if use_device_aware:
            self.query_stats["device_aware_retrievals"] += 1
            chunks_per_device = 6 if len(detected_devices) >= 2 else 12
            print(
                f"[>] Strategy: device-aware retrieval ({chunks_per_device} chunks/device)."
            )

            nodes, counts = self._device_aware_retrieve(
                query=contextualized_query,
                devices=detected_devices,
                chunks_per_device=chunks_per_device,
            )
            print(f"   Retrieved {len(nodes)} chunks across devices: {counts}")
            response = self._query_with_custom_nodes(contextualized_query, nodes)
        else:
            top_k = self._calculate_adaptive_top_k(contextualized_query, detected_devices)
            print(f"[>] Strategy: global retrieval (top_k={top_k}).")

            qa_template = self._get_qa_prompt_template()
            query_engine = self.index.as_query_engine(
                similarity_top_k=top_k, text_qa_template=qa_template
            )
            response = query_engine.query(contextualized_query)

        # Validate + log
        response_text, is_valid, meta = self._validate_response(response, contextualized_query)
        if not is_valid:
            self.query_stats["failed_validations"] += 1

        duration = (datetime.now() - start).total_seconds()
        self._log_query(
            query=user_text,
            response=response_text,
            duration=duration,
            detected_devices=detected_devices,
            used_device_aware=use_device_aware,
            validation_metadata=meta,
        )

        print(f"[T] Completed in {duration:.2f}s")
        print("=" * 70 + "\n")

        return response_text

    # ----------------------------------------------------------------------
    # Introspection helpers
    # ----------------------------------------------------------------------
    def list_available_devices(self) -> List[str]:
        """
        Quick check of what device names are present in the index metadata.
        Best-effort, just uses a generic retrieval and inspects metadata.
        """
        if not self.index:
            return []

        retriever = self.index.as_retriever(similarity_top_k=50)
        nodes = retriever.retrieve("ventilator device manual")

        devices = set()
        for n in nodes:
            ds = n.metadata.get("device_source")
            if ds:
                devices.add(str(ds))

        return sorted(devices)

    def get_stats(self) -> Dict[str, Any]:
        """Return basic query statistics."""
        total = max(self.query_stats.get("total_queries", 0), 1)
        return {
            **self.query_stats,
            "device_aware_rate": f"{(self.query_stats['device_aware_retrievals'] / total) * 100:.1f}%",
        }


if __name__ == "__main__":
    # Simple CLI test, optional
    backend = ClinicalRAGBackend()
    backend.initialize_vector_store()

    print("\nLoaded devices:", backend.list_available_devices())

    while True:
        try:
            q = input("\nAsk a question about PB980 / G5 / Servo-U / Evita 4 (or 'exit'): ")
            if not q or q.strip().lower() in {"exit", "quit"}:
                break
            ans = backend.query(q)
            print("\n" + ans)
        except KeyboardInterrupt:
            break
