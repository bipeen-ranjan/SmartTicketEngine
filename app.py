import time
from datetime import datetime
from typing import Dict, List

import pandas as pd
import streamlit as st

from src import llm_client, nlp_utils, rag_engine, slack_notifier, storage
from src.config import APP_NAME, FAISS_INDEX_FILE

st.set_page_config(page_title=APP_NAME, layout="wide", page_icon="🧠")


@st.cache_resource
def get_embedder():
    """Cache the SentenceTransformer model across Streamlit reruns."""
    return rag_engine.load_embedder()


embedder = get_embedder()

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Configuration")
available_models = llm_client.get_available_models()
st.sidebar.info(f"🤖 Found {len(available_models)} Ollama model(s)")

selected_model = st.sidebar.selectbox("Select Model", available_models, index=0)
top_k = st.sidebar.slider("🔍 Top K Results", 1, 10, 3)
timeout = st.sidebar.slider("⏱️ Query Timeout (s)", 30, 180, 90)

st.sidebar.markdown("---")
st.sidebar.header("📂 Knowledge Base Index")
lang_option = st.sidebar.selectbox(
    "Language Filter (for cleaning)",
    ["en", "All"],
    help="Choose 'en' for English-only indexing or 'All' to keep all languages.",
)
upload_file = st.sidebar.file_uploader("Upload Ticket CSV", type=["csv"])

if upload_file is not None:
    try:
        raw_df = pd.read_csv(upload_file)
        st.sidebar.success(f"📄 Loaded {len(raw_df)} raw rows")
        if st.sidebar.button("🔨 Clean & Build FAISS Index"):
            progress_bar = st.sidebar.progress(0)
            stats = rag_engine.build_index(
                raw_df,
                embedder,
                language_filter=lang_option,
                progress_callback=lambda p: progress_bar.progress(p),
            )
            progress_bar.empty()
            st.sidebar.success(
                f"✅ Indexed {stats['final_rows']} clean tickets!\n"
                f"(Dropped: {stats['dropped_blanks']} blank, "
                f"{stats['dropped_other_lang']} other lang, "
                f"{stats['dropped_duplicates']} duplicates)"
            )
            st.rerun()
    except Exception as exc:
        st.sidebar.error(f"❌ Error building index: {exc}")

if FAISS_INDEX_FILE.exists():
    index, metadata = rag_engine.load_index()
    st.sidebar.success(f"✅ Index loaded: {index.ntotal} vectors")
else:
    st.sidebar.info("⬆️ Upload a CSV above to build your FAISS index")
    index, metadata = None, []

st.sidebar.markdown("---")
st.sidebar.header("🎯 Search Filters")
queues = sorted({m.get("queue", "") for m in metadata if m.get("queue")})
languages = sorted({m.get("language", "") for m in metadata if m.get("language")})

filter_queue = st.sidebar.selectbox("Queue Filter", ["All"] + queues)
filter_priority = st.sidebar.selectbox("Priority Filter", ["All", "High", "Medium", "Low"])
filter_language = st.sidebar.selectbox("Language Filter", ["All"] + languages)

filters: Dict[str, str] = {}
if filter_queue != "All":
    filters["queue"] = filter_queue
if filter_priority != "All":
    filters["priority"] = filter_priority
if filter_language != "All":
    filters["language"] = filter_language

# ---------------- MAIN TABS ----------------
tab1, tab2, tab3 = st.tabs(["🔍 Query Assistant", "📊 Analytics Dashboard", "🕘 History"])

# TAB 1: QUERY ASSISTANT
with tab1:
    st.header(f"🧠 {APP_NAME}")

    col1, col2 = st.columns([2, 1])
    with col1:
        subject = st.text_input("📧 Subject", placeholder="Brief ticket subject...")
        body = st.text_area(
            "📝 Description", height=180, placeholder="Detailed issue description..."
        )
    with col2:
        requester_email = st.text_input(
            "📧 Requester Email (optional)", placeholder="user@company.com"
        )
        st.info(
            "**Pipeline:**\n\n"
            "🎯 Sentiment & Language\n"
            "🏷️ Auto Topic Tagging\n"
            "🧩 FAISS RAG + Gap Reuse\n"
            "⚡ Priority Boosting"
        )

    if st.button("🚀 Retrieve & Analyze", type="primary"):
        if not subject.strip() and not body.strip():
            st.warning("⚠️ Please enter a subject or description.")
        elif index is None:
            st.error("❌ No FAISS index found. Upload a CSV and build the index first.")
        else:
            start_time = time.time()
            combined_text = f"{subject} {body}"

            # 1. NLP Enrichment
            sentiment, polarity = nlp_utils.detect_sentiment(combined_text)
            detected_lang = nlp_utils.detect_language(combined_text)
            topics = nlp_utils.extract_topics(combined_text)

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                s_emoji = (
                    "😊" if sentiment == "Positive" else "😟" if sentiment == "Negative" else "😐"
                )
                st.metric("Sentiment", f"{sentiment} {s_emoji}", f"{polarity:.2f}")
            with col_b:
                st.metric("Language", detected_lang.upper())
            with col_c:
                st.metric("Topics", ", ".join(topics[:2]))

            # 2. FAISS Retrieval
            query_text = f"Subject: {subject}\nBody: {body}"
            results = rag_engine.search_similar_tickets(
                index, metadata, embedder, query_text, top_k=top_k, filters=filters
            )
            gap_flag = (not results) or (len(body.strip()) < 10)

            context_parts: List[str] = []
            with st.expander("🧩 Retrieved Context", expanded=True):
                if not results:
                    st.warning("No matching tickets found. Knowledge gap will be flagged.")
                else:
                    for i, r in enumerate(results, 1):
                        st.markdown(
                            f"**Example {i}** *(L2 distance: {r.get('distance', 'N/A')})*\n\n"
                            f"**Subject:** {r['subject']}\n\n"
                            f"**Answer:** {r['answer'][:220]}...\n\n"
                            f"**Queue:** {r.get('queue', '-')} | **Priority:** {r.get('priority', '-')} "
                            f"| **Language:** {r.get('language', '-')}"
                        )
                        st.markdown("---")
                        context_parts.append(
                            f"Example {i}:\n"
                            f"Subject: {r['subject']}\n"
                            f"Body: {r['body']}\n"
                            f"Solution: {r['answer']}\n"
                            f"Queue: {r.get('queue', '')}\n"
                            f"Priority: {r.get('priority', '')}\n"
                        )

            # 3. Reuse previously filled KB Gaps matching the same topics
            gap_overlays = storage.get_matching_gap_fills(topics, limit=3)
            for overlay in gap_overlays:
                context_parts.append(
                    f"KB_Gap_Fill (from ticket {overlay['ticket_id']}):\n{overlay['text']}\n"
                )

            # 4. LLM Generation via Ollama
            if context_parts:
                prompt = llm_client.build_support_prompt(
                    subject=subject,
                    body=body,
                    retrieved_context="\n---\n".join(context_parts),
                    sentiment=sentiment,
                    polarity=polarity,
                    topics=topics,
                )
                with st.spinner(f"🤖 Querying {selected_model}..."):
                    raw_answer = llm_client.query_ollama(
                        selected_model, prompt, timeout=timeout
                    )
            else:
                raw_answer = (
                    '{"priority":"Low","category":"General",'
                    '"reply":"Acknowledged. Please share more details so we can assist you."}'
                )

            elapsed = time.time() - start_time
            parsed_priority, parsed_reply, parsed_category = llm_client.parse_llm_response(
                raw_answer
            )

            # 5. Sentiment-based priority boost
            if parsed_priority:
                orig_prio = parsed_priority
                parsed_priority = nlp_utils.adjust_priority_by_sentiment(
                    parsed_priority, sentiment, polarity
                )
                if orig_prio != parsed_priority:
                    st.info(
                        f"🎯 Priority boosted from **{orig_prio}** to **{parsed_priority}** "
                        "due to negative sentiment."
                    )

            st.markdown("### 🎯 Analysis Results")
            col_x, col_y, col_z = st.columns(3)
            with col_x:
                p_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(
                    parsed_priority, "⚪"
                )
                st.metric("Priority", f"{p_emoji} {parsed_priority or 'Unknown'}")
            with col_y:
                st.metric("Category", parsed_category or "General")
            with col_z:
                st.metric("Response Time", f"{elapsed:.1f}s")

            if not parsed_reply:
                parsed_reply = (
                    "Thanks for reaching out. Could you share more details "
                    "(steps to reproduce, screenshots, timestamps) so we can assist quickly?"
                )
            st.markdown("**Suggested Reply:**")
            st.info(parsed_reply)

            with st.expander("🔍 Raw LLM Output"):
                st.code(raw_answer, language="json")

            # 6. Save ticket record
            ticket_id = storage.generate_short_id(9)
            record = {
                "ticket_id": ticket_id,
                "ticket_status": "Open",
                "timestamp": time.time(),
                "updated_at": time.time(),
                "subject": subject,
                "body": body,
                "requester_email": requester_email.strip(),
                "sentiment": sentiment,
                "polarity": polarity,
                "language": detected_lang,
                "topics": topics,
                "retrieved": results,
                "raw_answer": raw_answer,
                "parsed_priority": parsed_priority,
                "parsed_category": parsed_category,
                "parsed_reply": parsed_reply,
                "response_time": round(elapsed, 2),
                "model": selected_model,
                "knowledge_gap": {
                    "flagged": bool(gap_flag),
                    "gap_reason": "No good retrievals or short description" if gap_flag else "",
                    "kb_fill_text": "",
                    "filled_by": "",
                    "filled_at": None,
                },
            }
            storage.append_ticket(record)
            st.success(f"✅ Saved to history • Ticket ID: `{ticket_id}`")

            # 7. Slack Notification (only if configured and triggered)
            should_notify = (
                gap_flag or parsed_priority == "High" or sentiment == "Negative"
            )
            if should_notify:
                ok, msg = slack_notifier.send_ticket_alert(record)
                if ok:
                    st.caption(f"🔔 {msg}")

# TAB 2: ANALYTICS DASHBOARD
with tab2:
    st.header("📊 Analytics Dashboard")
    hist_data = storage.load_history()
    if not hist_data:
        st.info("📭 No tickets analyzed yet. Process a ticket in Tab 1 to see analytics!")
    else:
        hist_df = pd.DataFrame(hist_data)
        hist_df["datetime"] = pd.to_datetime(hist_df["timestamp"], unit="s")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📨 Total Tickets", len(hist_df))
        c2.metric("⏱️ Avg Response Time", f"{hist_df['response_time'].mean():.1f}s")
        c3.metric(
            "🔴 High Priority",
            int((hist_df.get("parsed_priority") == "High").sum()),
        )
        c4.metric(
            "😟 Negative Sentiment",
            int((hist_df.get("sentiment") == "Negative").sum()),
        )

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("🎯 Priority Distribution")
            if "parsed_priority" in hist_df:
                st.bar_chart(hist_df["parsed_priority"].value_counts())
        with col_b:
            st.subheader("😊 Sentiment Distribution")
            if "sentiment" in hist_df:
                st.bar_chart(hist_df["sentiment"].value_counts())

        st.subheader("📈 Ticket Volume Over Time")
        daily_counts = hist_df.groupby(hist_df["datetime"].dt.date).size()
        st.line_chart(daily_counts)

        if "topics" in hist_df:
            st.subheader("🏷️ Top Topics")
            all_topics = [
                t
                for row in hist_df["topics"]
                for t in (row if isinstance(row, list) else [row])
            ]
            if all_topics:
                st.bar_chart(pd.Series(all_topics).value_counts().head(10))

# TAB 3: TICKET HISTORY
with tab3:
    st.header("🕘 Ticket History")
    hist_data = storage.load_history()
    if not hist_data:
        st.info("No history records yet.")
    else:
        hist_df = pd.DataFrame(hist_data)
        hist_df["datetime"] = pd.to_datetime(hist_df["timestamp"], unit="s")

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            hp = st.selectbox("Priority", ["All", "High", "Medium", "Low"], key="h_prio")
        with f2:
            hs = st.selectbox(
                "Sentiment", ["All", "Positive", "Negative", "Neutral"], key="h_sent"
            )
        with f3:
            hst = st.selectbox("Status", ["All", "Open", "Closed"], key="h_stat")
        with f4:
            limit = st.slider("Last N records", 5, 50, 10, key="h_lim")

        view_df = hist_df.copy()
        if hp != "All":
            view_df = view_df[view_df["parsed_priority"] == hp]
        if hs != "All":
            view_df = view_df[view_df["sentiment"] == hs]
        if hst != "All":
            view_df = view_df[view_df["ticket_status"] == hst]

        view_df = view_df.tail(limit).sort_values("datetime", ascending=False)
        cols = [
            c
            for c in [
                "datetime",
                "ticket_id",
                "ticket_status",
                "subject",
                "parsed_priority",
                "sentiment",
                "parsed_category",
                "response_time",
                "model",
            ]
            if c in view_df.columns
        ]
        st.dataframe(view_df[cols], use_container_width=True)

        st.download_button(
            label="📥 Download Filtered History (CSV)",
            data=view_df.to_csv(index=False),
            file_name=f"ticket_history_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )