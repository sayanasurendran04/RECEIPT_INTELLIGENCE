"""
ui/app.py
=========
Streamlit UI for the Receipt Extraction & QA System.

Features:
  • Upload a receipt image or paste OCR text
  • View extracted structured data in a clean card layout
  • Ask natural language questions and see instant answers
  • Browse previously processed receipts

Run:
  streamlit run ui/app.py
"""

import streamlit as st
import requests
import json
from PIL import Image
import io

API_BASE = "http://localhost:8000"

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Receipt Intelligence",
    page_icon="🧾",
    layout="wide",
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧾 Receipt Intelligence")
    st.markdown("**Extract · Store · Query**")
    st.divider()

    qa_mode = st.selectbox(
        "QA Mode",
        ["rule", "openai", "ollama"],
        help=(
            "rule   → fast, offline, no API key\n"
            "openai → GPT-3.5 (requires key below)\n"
            "ollama → local Mistral (requires Ollama running)"
        ),
    )
    openai_key = ""
    if qa_mode == "openai":
        openai_key = st.text_input("OpenAI API Key", type="password")

    ollama_model = "mistral"
    if qa_mode == "ollama":
        ollama_model = st.text_input("Ollama model", value="mistral")

    st.divider()
    st.caption("API: " + API_BASE)

    # Health check
    try:
        r = requests.get(f"{API_BASE}/health", timeout=2)
        st.success("API connected ✓")
    except Exception:
        st.error("API offline — start with:\nuvicorn api.main:app --reload")


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📤 Extract", "💬 Query", "📋 History"])


# ─── TAB 1: Extract ───────────────────────────────────────────────────────────
with tab1:
    st.header("Extract receipt information")

    input_mode = st.radio("Input type", ["Image upload", "Paste text"], horizontal=True)

    file_bytes = None
    text_input = ""
    preview_image = None

    if input_mode == "Image upload":
        uploaded = st.file_uploader(
            "Upload receipt image (JPG / PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded:
            preview_image = Image.open(uploaded)
            file_bytes = uploaded.getvalue()
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(preview_image, caption="Uploaded receipt", use_column_width=True)
    else:
        text_input = st.text_area(
            "Paste receipt text (OCR output or typed)",
            height=200,
            placeholder="PARIS BAGUETTE\nDate: 2024-03-15\nCoffee  $3.50\nCroissant $2.75\nTOTAL $6.25",
        )

    extract_btn = st.button("🔍 Extract", type="primary", use_container_width=True)

    if extract_btn:
        with st.spinner("Running extraction..."):
            try:
                if input_mode == "Image upload" and file_bytes:
                    resp = requests.post(
                        f"{API_BASE}/extract",
                        files={"file": ("receipt.jpg", file_bytes, "image/jpeg")},
                        timeout=60,
                    )
                elif input_mode == "Paste text" and text_input.strip():
                    resp = requests.post(
                        f"{API_BASE}/extract",
                        data={"text": text_input},
                        timeout=60,
                    )
                else:
                    st.warning("Please provide an image or text first.")
                    st.stop()

                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state["last_receipt"] = data
                    st.success(f"✓ Extraction complete — Receipt ID: `{data['receipt_id']}`")

                    # Display extracted fields
                    st.subheader("Extracted information")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Vendor", data["vendor"] or "—")
                    col2.metric("Date",   data["date"]   or "—")
                    col3.metric("Total",  data["total"]  or "—")

                    if data["items"]:
                        st.subheader("Line items")
                        items = data["items"]
                        prices = data["prices"]
                        for i, item in enumerate(items):
                            price = prices[i] if i < len(prices) else "—"
                            st.write(f"• **{item}** — {price}")

                    # Raw JSON toggle
                    with st.expander("Raw JSON output"):
                        st.json(data)
                else:
                    st.error(f"API error {resp.status_code}: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure it's running on port 8000.")


# ─── TAB 2: Query ─────────────────────────────────────────────────────────────
with tab2:
    st.header("Ask a question about a receipt")

    # Pre-fill receipt ID from last extraction
    default_id = st.session_state.get("last_receipt", {}).get("receipt_id", "")
    receipt_id = st.text_input("Receipt ID", value=default_id)

    # Suggested questions
    st.caption("Suggested questions:")
    suggestions = [
        "What is the total amount?",
        "What is the date of this receipt?",
        "Which vendor issued this receipt?",
        "What items were purchased?",
    ]
    cols = st.columns(2)
    for i, s in enumerate(suggestions):
        if cols[i % 2].button(s, key=f"sugg_{i}"):
            st.session_state["question_input"] = s

    question = st.text_input(
        "Your question",
        value=st.session_state.get("question_input", ""),
        placeholder="What is the total amount?",
    )

    ask_btn = st.button("💬 Ask", type="primary", use_container_width=True)

    if ask_btn and receipt_id and question:
        with st.spinner("Generating answer..."):
            try:
                payload = {
                    "receipt_id": receipt_id,
                    "question": question,
                    "mode": qa_mode,
                    "ollama_model": ollama_model,
                }
                if qa_mode == "openai" and openai_key:
                    payload["api_key"] = openai_key

                resp = requests.post(f"{API_BASE}/query", json=payload, timeout=60)

                if resp.status_code == 200:
                    result = resp.json()
                    st.info(f"**Q:** {result['question']}")
                    st.success(f"**A:** {result['answer']}")
                elif resp.status_code == 404:
                    st.error("Receipt not found. Extract it first or check the ID.")
                else:
                    st.error(f"API error: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API.")

    if ask_btn and not receipt_id:
        st.warning("Enter a receipt ID first (found after extraction).")


# ─── TAB 3: History ───────────────────────────────────────────────────────────
with tab3:
    st.header("Recent receipts")

    refresh = st.button("🔄 Refresh")
    if refresh or "receipts_cache" not in st.session_state:
        try:
            resp = requests.get(f"{API_BASE}/receipts?limit=30", timeout=5)
            st.session_state["receipts_cache"] = resp.json() if resp.status_code == 200 else []
        except Exception:
            st.session_state["receipts_cache"] = []

    receipts = st.session_state.get("receipts_cache", [])

    if not receipts:
        st.info("No receipts stored yet. Go to the Extract tab to process one.")
    else:
        for r in receipts:
            with st.expander(f"🧾 {r.get('vendor', 'Unknown vendor')} — {r.get('date', '—')} — {r.get('total', '—')}"):
                col1, col2 = st.columns(2)
                col1.write(f"**ID:** `{r['id']}`")
                col2.write(f"**File:** {r.get('filename', '—')}")

                items  = r.get("items", [])
                prices = r.get("prices", [])
                if items:
                    st.write("**Items:**")
                    for i, item in enumerate(items):
                        price = prices[i] if i < len(prices) else "—"
                        st.write(f"  • {item} — {price}")

                if st.button("Use this receipt for QA", key=f"use_{r['id']}"):
                    st.session_state["last_receipt"] = r
                    st.session_state["question_input"] = ""
                    st.success("Receipt loaded! Switch to the Query tab.")
