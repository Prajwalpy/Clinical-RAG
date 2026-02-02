"""
Frontend Module - C.E.R.A: Clinical Equipment Retrieval Assistant
Professional medical device knowledge base with clean, modern UI

Features:
- Multi-device comparison support
- Device-aware retrieval
- Citation tracking
- Query logging
"""

import streamlit as st
from backend import ClinicalRAGBackend
from datetime import datetime
import time


class ClinicalRAGFrontend:

    def __init__(self):
        self.backend = None
        self.configure_page()

    # ======================== PAGE CONFIG ======================== #

    def configure_page(self):
        st.set_page_config(
            page_title="C.E.R.A - Clinical Equipment Retrieval Assistant",
            page_icon="\u2695",
            layout="wide",
            initial_sidebar_state="collapsed"
        )

    # ======================== PROFESSIONAL CSS ======================== #

    def render_global_css(self):
        st.markdown("""
        <style>
        /* ===== PAGE CONFIG & BRANDING ===== */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton {display:none;}
        header {visibility: visible;}
        header[data-testid="stHeader"] {
            background: transparent;
        }
        button[kind="header"] {
            color: #2563eb;
        }
        
        /* ===== ACCESSIBILITY ===== */
        * {
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
        }
        
        *:focus {
            outline: 2px solid #2563eb;
            outline-offset: 2px;
        }

        /* ===== MAIN CONTENT ===== */
        .main {
            display: flex;
            justify-content: center;
            overflow: hidden !important;
            height: 100vh !important;
        }

        /* ===== SCROLLABLE LAYOUT FOR CHAT ===== */
        html, body, #root, [data-testid="stAppViewContainer"] {
            height: 100vh !important;
            max-height: 100vh !important;
        }
        
        /* Main content area - scrollable with padding for fixed input */
        .main .block-container {
            padding: 1rem 1rem 140px 1rem !important;
            min-height: 100vh !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
        }
        
        /* Custom scrollbar for main content */
        .main .block-container::-webkit-scrollbar {
            width: 8px !important;
        }
        
        .main .block-container::-webkit-scrollbar-track {
            background: #f1f1f1 !important;
        }
        
        .main .block-container::-webkit-scrollbar-thumb {
            background: #888 !important;
            border-radius: 4px !important;
        }
        
        .main .block-container::-webkit-scrollbar-thumb:hover {
            background: #555 !important;
        }
        
        /* Smooth scrolling */
        html {
            scroll-behavior: smooth;
        }
        

        /* ===== WELCOME HEADER ===== */
        .welcome-header {
            text-align: center;
            margin-bottom: 0.5rem;
        }
        .welcome-title {
            font-size: 2.5rem;
            font-weight: 600;
            color: #111827;
            margin-bottom: 1rem;
            letter-spacing: -0.02em;
        }

        /* ===== ENHANCED CHAT INPUT WITH SEND ARROW ===== */
        
        /* Main chat input container at bottom of page */
        section[data-testid="stBottom"] {
            position: fixed !important;
            bottom: 0 !important;
            left: 0 !important;
            right: 0 !important;
            z-index: 999 !important;
            background: linear-gradient(to top, rgba(255,255,255,0.98) 0%, rgba(255,255,255,0.95) 100%) !important;
            backdrop-filter: blur(8px) !important;
            border-top: 1px solid #e5e7eb !important;
            padding: 1rem 0 !important;
        }
        
        /* Chat input wrapper - controls overall width */
        div[data-testid="stChatInput"] {
            max-width: 50rem !important;
            margin: 0 auto !important;
            position: relative !important;
        }
        
        /* Input container with relative positioning for absolute arrow placement */
        div[data-testid="stChatInput"] > div {
            position: relative !important;
            background-color: #ffffff !important;
            border: 2px solid #d1d5db !important;
            border-radius: 28px !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08), 0 2px 4px rgba(0, 0, 0, 0.06) !important;
            padding: 0.875rem 4rem 0.875rem 1.5rem !important;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
            min-height: 60px !important;
        }
        
        /* Send arrow button - absolutely positioned at right, vertically centered */
        div[data-testid="stChatInput"] button[kind="primary"] {
            position: absolute !important;
            right: 0.5rem !important;
            top: 40% !important;
            transform: translateY(-50%) !important;
            
            /* SIZE: Larger icon for visibility */
            width: 44px !important;
            height: 44px !important;
            min-width: 44px !important;
            min-height: 44px !important;
            padding: 0 !important;
            
            /* STYLING: Cohesive design with brand colors */
            background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
            border: none !important;
            border-radius: 50% !important;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.3) !important;
            
            /* Arrow icon styling */
            font-size: 1.5rem !important;
            color: #ffffff !important;
            line-height: 1 !important;
            
            cursor: pointer !important;
            transition: all 0.2s ease-in-out !important;
            
            /* Remove default button styles */
            font-weight: 400 !important;
            text-align: center !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }
        
        /* Hover state - enhanced visual feedback */
        div[data-testid="stChatInput"] button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.4) !important;
            transform: translateY(-50%) scale(1.08) !important;
        }
        
        /* Active state - pressed effect */
        div[data-testid="stChatInput"] button[kind="primary"]:active {
            background: linear-gradient(135deg, #1e40af 0%, #1e3a8a 100%) !important;
            transform: translateY(-50%) scale(0.98) !important;
            box-shadow: 0 2px 4px rgba(37, 99, 235, 0.3) !important;
        }
        
        /* Disabled state - when input is empty */
        div[data-testid="stChatInput"] button[kind="primary"]:disabled {
            background: #e5e7eb !important;
            color: #9ca3af !important;
            cursor: not-allowed !important;
            box-shadow: none !important;
            opacity: 0.6 !important;
        }
        
        /* Text input field */
        div[data-testid="stChatInput"] textarea {
            font-size: 1rem !important;
            line-height: 1.5 !important;
            color: #111827 !important;
            background: transparent !important;
            border: none !important;
            outline: none !important;
            resize: none !important;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif !important;
            padding-right: 0.5rem !important;
        }
        

         /* Text input field */
        div[data-testid="stChatInput"] textarea {
            font-size: 1rem !important;
            line-height: 1.5 !important;
            color: #111827 !important;
            background: transparent !important;
            background-color: transparent !important;  /* ADD THIS LINE */
            border: none !important;
            outline: none !important;
            resize: none !important;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif !important;
            padding-right: 0.5rem !important;
        }
        
        /* ADD THIS ENTIRE NEW BLOCK HERE (after line 187) */
        /* Remove grey box from all nested input wrappers */
        div[data-testid="stChatInput"] div,
        div[data-testid="stChatInput"] > div > div {
            background: transparent !important;
            background-color: transparent !important;
        }
        
        /* Placeholder text styling */
        div[data-testid="stChatInput"] textarea::placeholder {
            color: #9ca3af !important;
            font-weight: 400 !important;
        }
        
        /* Focus visible for keyboard navigation */
        div[data-testid="stChatInput"] button[kind="primary"]:focus-visible {
            outline: 3px solid #2563eb !important;
            outline-offset: 3px !important;
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.4), 0 0 0 3px rgba(37, 99, 235, 0.2) !important;
        }
        
        /* High contrast mode support */
        @media (prefers-contrast: high) {
            div[data-testid="stChatInput"] > div {
                border-width: 3px !important;
                border-color: #000000 !important;
            }
            
            div[data-testid="stChatInput"] button[kind="primary"] {
                border: 2px solid #000000 !important;
            }
        }
        
        /* Reduced motion for accessibility */
        @media (prefers-reduced-motion: reduce) {
            div[data-testid="stChatInput"] button[kind="primary"],
            div[data-testid="stChatInput"] > div {
                transition: none !important;
            }
        }
        
        /* ===== RESPONSIVE DESIGN ===== */
        
        /* Tablet adjustments (768px - 1024px) */
        @media (max-width: 1024px) {
            div[data-testid="stChatInput"] {
                max-width: 90% !important;
            }
        }
        
        /* Mobile adjustments (< 768px) */
        @media (max-width: 768px) {
            section[data-testid="stBottom"] {
                left: 0 !important;
                padding: 0.75rem 0.5rem !important;
            }
            
            div[data-testid="stChatInput"] {
                width: 100% !important;
                max-width: 100% !important;
                padding: 0 0.5rem !important;
            }
            
            div[data-testid="stChatInput"] > div {
                padding: 0.75rem 3.5rem 0.75rem 1rem !important;
                min-height: 52px !important;
                border-radius: 26px !important;
            }
            
            div[data-testid="stChatInput"] button[kind="primary"] {
                width: 40px !important;
                height: 40px !important;
                min-width: 40px !important;
                min-height: 40px !important;
                right: 0.375rem !important;
                font-size: 1.25rem !important;
            }
            
            div[data-testid="stChatInput"] textarea {
                font-size: 16px !important;
            }
        }
        
        /* Small mobile (< 480px) */
        @media (max-width: 480px) {
            div[data-testid="stChatInput"] > div {
                padding: 0.625rem 3rem 0.625rem 0.875rem !important;
                min-height: 48px !important;
            }
            
            div[data-testid="stChatInput"] button[kind="primary"] {
                width: 38px !important;
                height: 38px !important;
                min-width: 38px !important;
                min-height: 38px !important;
                font-size: 1.125rem !important;
            }
        }
        
        /* Large screens (> 1440px) */
        @media (min-width: 1440px) {
            div[data-testid="stChatInput"] {
                max-width: 60rem !important;
            }
        }

        /* ===== MESSAGES ===== */
        .stChatMessage {
            border: none;
            padding: 1.5rem 0;
        }

        [data-testid="stChatMessageContent"] {
            font-size: 1rem;
            line-height: 1.7;
            color: #111827;
        }

        .stChatMessage[data-testid*="assistant"] {
            background: transparent;
        }
        
        .stChatMessage p, .stChatMessage li, .stChatMessage div {
            color: #111827;
            font-size: 1rem;
        }
        
        .stChatMessage code {
            background: #f3f4f6;
            color: #1f2937;
            padding: 0.125rem 0.375rem;
            border-radius: 4px;
            font-size: 0.9em;
        }
        
        .stChatMessage pre {
            background: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem;
        }

        /* ===== THINKING INDICATOR ===== */
        .thinking-indicator {
            color: #737373;
            font-size: 0.9rem;
            padding: 1rem 0;
        }
        .thinking-dots {
            display: inline-block;
            width: 1.2rem;
        }
        .thinking-dots span {
            animation: blink 1.4s infinite;
            opacity: 0.3;
        }
        .thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
        .thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes blink {
            0%, 100% { opacity: 0.3; }
            50% { opacity: 1; }
        }

        /* ===== SIDEBAR ===== */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8f9fa 0%, #ffffff 100%);
            border-right: 1px solid #e0e0e0;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        .sidebar-header {
            padding: 1rem 0;
            border-bottom: 2px solid #2563eb;
            margin-bottom: 1.5rem;
        }
        .sidebar-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #1a1a1a;
            margin-bottom: 0.25rem;
        }
        .sidebar-subtitle {
            font-size: 0.8rem;
            color: #666;
            font-weight: 400;
        }

        /* ===== INFO CARDS ===== */
        .info-card {
            background: white;
            border: 1px solid #e5e5e5;
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .info-card-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: #374151;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
        }
        .info-card-content {
            font-size: 0.8rem;
            color: #6b7280;
            line-height: 1.5;
        }
        .device-item {
            padding: 0.5rem;
            margin: 0.25rem 0;
            background: #f9fafb;
            border-left: 3px solid #2563eb;
            border-radius: 4px;
            font-size: 0.85rem;
        }
        .stat-badge {
            display: inline-block;
            background: #eff6ff;
            color: #2563eb;
            padding: 0.25rem 0.75rem;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            margin: 0.25rem 0.25rem 0.25rem 0;
        }

        /* ===== BUTTONS ===== */
        .stButton button {
            border-radius: 12px;
            border: 1px solid #e5e7eb;
            background: #ffffff;
            color: #374151;
            font-weight: 400;
            padding: 1rem 1.25rem;
            text-align: left;
            transition: all 0.2s ease;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
            height: auto;
            min-height: 3rem;
            margin-bottom: 1rem !important;
        }
        .stButton button:hover {
            background: #f9fafb;
            border-color: #d1d5db;
            transform: translateY(-2px);
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.07);
        }
        .stButton button:active {
            transform: translateY(0);
        }
        
        .stButton button[kind="primary"] {
            border: 1.5px solid #2563eb;
            background: #ffffff;
            color: #2563eb;
            font-weight: 500;
        }
        .stButton button[kind="primary"]:hover {
            background: #eff6ff;
            border-color: #1d4ed8;
            color: #1d4ed8;
        }
        
        </style>
        """, unsafe_allow_html=True)

    # ======================== BACKEND ======================== #

    def initialize_backend(self):
        """Initialize backend once and cache"""
        @st.cache_resource(show_spinner=False)
        def load_backend():
            backend = ClinicalRAGBackend()
            backend.initialize_vector_store()
            return backend
        
        return load_backend()

    # ======================== SIDEBAR - PROFESSIONAL ======================== #

    def render_sidebar(self):
        with st.sidebar:
            # Professional Header
            st.markdown("""
            <div class="sidebar-header">
                <div class="sidebar-title">     C.E.R.A</div>
                <div class="sidebar-subtitle">Clinical Equipment Retrieval Assistant</div>
            </div>
            """, unsafe_allow_html=True)
            
            # New Chat Button - Primary Action
            if st.button("+ New Conversation", use_container_width=True, type="primary"):
                st.session_state.messages = []
                st.session_state.query_history = []
                st.rerun()
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            
            # Available Devices - Dropdown
            with st.expander("Available Devices", expanded=False):
                # Hardcoded list of all available manuals
                manuals = [
                    "Medtronic PB980",
                    "Hamilton G5",
                    "Maquet Servo-U",
                    "Dräger Evita 4"
                ]
                
                for manual in manuals:
                    st.markdown(f'<div class="device-item">• {manual}</div>', unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Help & Information
            with st.expander("How to Use"):
                st.markdown("""
                **Query Types:**
                - Single device queries
                - Multi-device comparisons
                - Troubleshooting assistance
                - Specification lookups
                
                **Tips:**
                - Mention device names explicitly
                - Ask specific questions
                - Request page citations
                - Compare multiple devices
                """)
            
            with st.expander("Important Notice!"):
                st.markdown("""
                This system provides **reference information only** from device manuals.
                
                - Always verify on actual equipment
                - Follow your hospital protocols
                - Consult qualified personnel
                - Not for clinical decisions
                """)
            
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("---")
            st.caption("Secure v1.0")


# ======================== WELCOME SCREEN ======================== #

    def render_suggestions(self):
        """Suggested queries for welcome screen - beautifully aligned and spaced"""
        # MUST BE FIRST - Exit immediately if there are messages
        if st.session_state.messages:
            return None
        
        # Center-aligned title with better spacing
        st.markdown("""
        <div style="text-align: center; padding: 2rem 0 2.5rem 0; max-width: 900px; margin: 0 auto;">
            <h1 style="font-size: 4rem; font-weight: 700; margin-bottom: 0.5rem; color: #1f2937; letter-spacing: 0.08em;">
                C.E.R.A
            </h1>
            <p style="font-size: 1.25rem; color: #2563eb; margin-bottom: 1rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.15em;">
                Clinical Equipment Retrieval Assistant
            </p>
            <p style="font-size: 1.125rem; color: #6b7280; margin-bottom: 3rem; font-weight: 400; line-height: 1.6;">
                AI-powered knowledge base for ICU ventilator devices
            </p>
            <h3 style="font-size: 1.25rem; font-weight: 600; color: #374151; margin-bottom: 2rem; text-transform: uppercase; letter-spacing: 0.05em;">
                Suggested Queries
            </h3>
        </div>
        """, unsafe_allow_html=True)
        
        suggestions = [
            "Compare ventilation modes between PB980 and Hamilton G5",
            "How long is the battery backup on Servo-U?",
            "What are the alarm types available on Evita 4?",
            "Explain PEEP settings across all devices"
        ]
        
        # Better space utilization with proper centering
        col_spacer_left, col_content, col_spacer_right = st.columns([0.5, 5, 0.5])
        
        with col_content:
            # Create a 2x2 grid with proper spacing
            row1_col1, row1_col2 = st.columns(2, gap="large")
            row2_col1, row2_col2 = st.columns(2, gap="large")
            
            all_cols = [row1_col1, row1_col2, row2_col1, row2_col2]
            
            for i, suggestion in enumerate(suggestions):
                with all_cols[i]:
                    if st.button(f"{suggestion}", key=f"sug_{i}", use_container_width=True):
                        return suggestion
        
        # Add bottom spacing
        st.markdown("<div style='padding-bottom: 2rem;'></div>", unsafe_allow_html=True)
        
        return None

    def render_welcome(self):
        """Welcome screen with suggested queries only"""
        # Suggested queries
        suggestion = self.render_suggestions()
        if suggestion:
            return suggestion
        
        return None

    # ======================== CHAT ======================== #

    def render_chat_history(self):
        """Render messages cleanly with compacted safety warnings."""
        for idx, msg in enumerate(st.session_state.messages):
            role_label = "User" if msg["role"] == "user" else "Assistant"
            with st.chat_message(msg["role"]):
                content = msg["content"]
                
                # Check for AI response with safety keywords
                if msg["role"] == "assistant" and ("⚠️" in content or "🚨" in content or "WARNING" in content):
                    
                    lines = content.split('\n')
                    warnings = []
                    main_content_lines = []
                    
                    for line in lines:
                        clean = line.strip()
                        # Skip decorative headers
                        if clean in ["⚠️ SAFETY ALERT", "⚠️ SAFETY ALERTS", "🚨 SAFETY ALERT"]:
                            continue
                            
                        # Detect valid warning lines
                        is_warning = (
                            clean.startswith("⚠️") or 
                            clean.startswith("🚨") or 
                            clean.upper().startswith("WARNING:") or 
                            clean.upper().startswith("CAUTION:") or
                            clean.upper().startswith("DANGER:")
                        )
                        
                        if is_warning:
                            warnings.append(clean)
                        else:
                            main_content_lines.append(line)
                    
                    # 1. RENDER WARNINGS (If any exist)
                    if warnings:
                        # Build the inner HTML items
                        warning_items = ""
                        for w in warnings:
                            if "DANGER" in w.upper() or "🚨" in w:
                                icon = "🚨"
                                color = "#7f1d1d"
                            elif "CAUTION" in w.upper():
                                icon = "⚠️"
                                color = "#92400E"
                            else:
                                icon = "⚠️"
                                color = "#991B1B"

                            text = w.replace("⚠️", "").replace("🚨", "").strip()
                            
                            # Note: No indentation in the string below to avoid Markdown code blocks
                            warning_items += f"""<div style="border-bottom: 1px solid #fee2e2; padding: 6px 0; display: flex; gap: 8px; align-items: start;"><span style="font-size: 1.1em; line-height: 1.2;">{icon}</span><span style="color: {color}; font-size: 0.9em; font-weight: 600; line-height: 1.4;">{text}</span></div>"""

                        # Render the Main Container
                        # CRITICAL: unsafe_allow_html=True must be present
                        st.markdown(
                            f"""<div style="background-color: #FEF2F2; border-left: 4px solid #EF4444; border-radius: 4px; margin-bottom: 12px; box-shadow: 0 1px 2px rgba(0,0,0,0.05);"><div style="background-color: #FEE2E2; padding: 8px 12px; font-weight: bold; color: #991B1B; font-size: 0.85em; border-bottom: 1px solid #FECACA; display: flex; align-items: center; gap: 6px;"><span>🛡️</span> SAFETY ALERTS ({len(warnings)})</div><div style="padding: 4px 12px; max-height: 120px; overflow-y: auto;">{warning_items}</div></div>""",
                            unsafe_allow_html=True
                        )

                    # 2. RENDER MAIN CONTENT
                    main_text = "\n".join(main_content_lines).strip()
                    if main_text:
                        st.markdown(main_text, unsafe_allow_html=True)

                else:
                    # Regular message
                    st.markdown(content, unsafe_allow_html=True)

    def render_thinking(self):
        """Professional thinking indicator"""
        placeholder = st.empty()
        with placeholder.container():
            with st.chat_message("assistant"):
                st.markdown(
                    '<div class="thinking-indicator">'
                    '🔍 Searching device manuals and analyzing context<span class="thinking-dots">...</span>'
                    '</div>',
                    unsafe_allow_html=True
                )
                # Add progress bar
                progress = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress.progress(i + 1)
        return placeholder
    
    def render_stats_bar(self):
        """Show system statistics bar"""
        if not self.backend:
            return
        
        try:
            stats = self.backend.get_stats()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("📊 Total Queries", stats.get("total_queries", 0))
            
            with col2:
                st.metric("🏥 Devices", "4 Manuals")
            
            with col3:
                device_aware = stats.get("device_aware_retrievals", 0)
                total = max(stats.get("total_queries", 1), 1)
                st.metric("🎯 Device-Aware", f"{(device_aware/total)*100:.0f}%")
            
            with col4:
                multi = stats.get("multi_device_queries", 0)
                st.metric("🔀 Comparisons", multi)
            
            st.markdown("---")
        except Exception as e:
            print(f"Stats error: {e}")

    # ======================== MESSAGE HANDLING ======================== #

    def add_user_message(self, text: str):
        """Add message to history"""
        text = (text or "").strip()
        if not text:
            return
        
        st.session_state.messages.append({
            "role": "user",
            "content": text
        })
        st.session_state.needs_response = True

    # ======================== MAIN LOOP ======================== #

    def run(self):
        # Init session state
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "query_history" not in st.session_state:
            st.session_state.query_history = []
        if "needs_response" not in st.session_state:
            st.session_state.needs_response = False

        # Apply styles
        self.render_global_css()
        
        # Initialize backend with error boundary
        if not self.backend:
            with st.spinner("Initializing..."):
                try:
                    self.backend = self.initialize_backend()
                except Exception as e:
                    st.error("⚠️ **System Initialization Failed**")
                    st.error(f"**Error:** {str(e)}")
                    st.info(
                        "**Possible causes:**\n"
                        "- Missing or invalid API keys in .env file\n"
                        "- No PDF manuals found in ./manuals directory\n"
                        "- ChromaDB database corruption\n"
                        "- Network connectivity issues\n\n"
                        "**Solutions:**\n"
                        "1. Check .env file contains GOOGLE_API_KEY and LLAMA_CLOUD_API_KEY\n"
                        "2. Verify PDF files exist in ./manuals directory\n"
                        "3. Try deleting ./chroma_db folder to rebuild index\n"
                        "4. Restart the application"
                    )
                    import traceback
                    with st.expander("🔍 Technical Details"):
                        st.code(traceback.format_exc())
                    st.stop()
        else:
            try:
                self.backend = self.initialize_backend()
            except Exception as e:
                st.error(f"⚠️ Backend reinitialization failed: {str(e)}")
                st.stop()
        
        # Render sidebar
        self.render_sidebar()

        # Main content
        # Render landing + chat into the same placeholder so landing elements
        # cannot linger behind the loading state.
        main_area = st.empty()
        prompt = None

        with main_area.container():
            if not st.session_state.messages:
                # Dashboard home with quick actions and suggestions
                welcome_query = self.render_welcome()
                if welcome_query:
                    prompt = welcome_query
            else:
                self.render_chat_history()
        
        # Chat input ALWAYS at bottom - unified for welcome and chat screens
        if not prompt:
            prompt = st.chat_input(
                "Ask about device specifications, procedures, comparisons, or troubleshooting...",
                key="chat_input_main"
            )

        if prompt:
            self.add_user_message(prompt)
            st.rerun()

        # Generate response
        if st.session_state.needs_response:
            thinking = self.render_thinking()

            user_msg = st.session_state.messages[-1]["content"]
            
            try:
                start_time = time.time()
                
                # Pass chat history (exclude current message, keep last 10 messages for context)
                history_for_context = [
                    {"role": msg["role"], "content": msg["content"]} 
                    for msg in st.session_state.messages[:-1]  # Exclude the current user message
                ][-10:]  # Keep only last 10 messages to avoid token limits
                
                response = self.backend.query(user_msg, chat_history=history_for_context)
                result = str(response)
                duration = time.time() - start_time
                
                # Add response time footer
                result += f"\n\n---\n*Response generated in {duration:.2f}s*"
                
            except Exception as e:
                result = (
                    "**⚠️ System Error**\n\n"
                    f"I encountered an error: `{str(e)}`\n\n"
                    "**Try these steps:**\n"
                    "- Rephrase your question more specifically\n"
                    "- Verify device names (PB980, G5, Servo-U, Evita 4)\n"
                    "- Break complex queries into smaller parts\n"
                    "- Check your network connection\n\n"
                    "**Still having issues?**\n"
                    "Contact your system administrator with this error code.\n\n"
                    f"*Error timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
                )
                print(f"[ERROR] {datetime.now()}: {e}")
                import traceback
                traceback.print_exc()

            thinking.empty()

            # Save to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": result
            })

            # Track query history
            if "query_history" not in st.session_state:
                st.session_state.query_history = []
            st.session_state.query_history.append(user_msg)

            st.session_state.needs_response = False
            st.rerun()


def main():
    frontend = ClinicalRAGFrontend()
    frontend.run()


if __name__ == "__main__":
    main()
