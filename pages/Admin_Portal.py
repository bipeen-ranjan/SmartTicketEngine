import hmac
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv

from src import slack_notifier, storage
from src.config import ADMIN_NAME, APP_NAME

load_dotenv(override=True)

st.set_page_config(
    page_title=f"Admin Portal - {APP_NAME}", layout="wide", page_icon="🛠️"
)


def get_secret(key: str, default: str = "") -> str:
    """Read from environment (.env) first, then safely fall back to Streamlit Secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        return str(st.secrets[key])
    except Exception:
        return default


def require_admin_auth() -> None:
    if st.session_state.get("admin_authenticated"):
        if st.sidebar.button("Log out"):
            st.session_state["admin_authenticated"] = False
            st.rerun()
        return

    st.title("Admin Portal Login")
    st.caption("Restricted to authorized support administrators.")

    with st.form("admin_login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        expected_user = get_secret("ADMIN_USERNAME", "admin")
        expected_pass = get_secret("ADMIN_PASSWORD", "")

        if not expected_pass:
            st.error("ADMIN_PASSWORD is not configured in .env or Streamlit Secrets.")
        elif hmac.compare_digest(username, expected_user) and hmac.compare_digest(
            password, expected_pass
        ):
            st.session_state["admin_authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid username or password.")

    st.stop()


require_admin_auth()


def handle_status_change(ticket_id: str, status: str) -> bool:
    """Update ticket status and send an optional Slack confirmation."""
    updated = storage.update_ticket_status(ticket_id, status)
    if updated:
        slack_notifier.send_admin_update(
            f"*Ticket `{ticket_id}`* status set to *{status}* by {ADMIN_NAME}"
        )
    return updated


def handle_fill_gap(ticket_id: str, kb_text: str) -> bool:
    """Save a Knowledge Gap fill and send an optional Slack confirmation."""
    updated = storage.fill_knowledge_gap(ticket_id, kb_text, filled_by=ADMIN_NAME)
    if updated:
        slack_notifier.send_admin_update(
            f"🧩 Knowledge Gap filled for *`{ticket_id}`* by {ADMIN_NAME}"
        )
    return updated


# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("Admin Controls")
tid_param = st.sidebar.text_input("Ticket ID", key="adm_tid")
act = st.sidebar.selectbox(
    "Action", ["None", "Open", "Close", "Fill Gap"], key="adm_action"
)
if st.sidebar.button("Apply", key="adm_apply"):
    if tid_param and act != "None":
        if act in ("Open", "Close"):
            status = "Open" if act == "Open" else "Closed"
            if handle_status_change(tid_param, status):
                st.sidebar.success(f"Updated {tid_param} -> {status}")
            else:
                st.sidebar.error("Ticket ID not found.")
        elif act == "Fill Gap":
            st.session_state["prefill_tid"] = tid_param
    else:
        st.sidebar.warning("Enter a Ticket ID and select an action.")

# ---------------- DEEP-LINK HANDLING ----------------
qs = st.query_params
qp_tid = qs.get("ticket_id")
qp_act = qs.get("action")
if isinstance(qp_tid, list):
    qp_tid = qp_tid[0]
if isinstance(qp_act, list):
    qp_act = qp_act[0]

if qp_tid and qp_act in ("open", "close", "fill_gap"):
    st.info(f"Deep-link action: **{qp_act}** for `{qp_tid}`")
    if qp_act == "open" and handle_status_change(qp_tid, "Open"):
        st.success(f"Marked `{qp_tid}` as Open.")
    elif qp_act == "close" and handle_status_change(qp_tid, "Closed"):
        st.success(f"Marked `{qp_tid}` as Closed.")
    elif qp_act == "fill_gap":
        st.session_state["prefill_tid"] = qp_tid

# ---------------- MAIN CONTENT ----------------
st.title("🛠️ Admin Portal")
st.caption("Manage ticket statuses, fill knowledge gaps, and monitor support analytics.")

history = storage.load_history()
if not history:
    st.info("No tickets yet. Analyze a ticket in `app.py` first.")
    st.stop()

df = pd.DataFrame(history)
df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
if "updated_at" in df.columns:
    df["updated_dt"] = pd.to_datetime(df["updated_at"], unit="s")
else:
    df["updated_dt"] = df["datetime"]

# Filters
col1, col2, col3 = st.columns(3)
with col1:
    f_status = st.selectbox("Filter Status", ["All", "Open", "Closed"])
with col2:
    f_priority = st.selectbox("Filter Priority", ["All", "High", "Medium", "Low"])
with col3:
    f_text = st.text_input("Search Subject / Body")

filtered = df.copy()
if f_status != "All" and "ticket_status" in filtered.columns:
    filtered = filtered[filtered["ticket_status"] == f_status]
if f_priority != "All" and "parsed_priority" in filtered.columns:
    filtered = filtered[filtered["parsed_priority"] == f_priority]
if f_text:
    mask = filtered["subject"].str.contains(f_text, case=False, na=False) | filtered[
        "body"
    ].str.contains(f_text, case=False, na=False)
    filtered = filtered[mask]

st.subheader("Tickets")
show_cols = [
    c
    for c in [
        "ticket_id",
        "ticket_status",
        "datetime",
        "subject",
        "parsed_priority",
        "sentiment",
        "parsed_category",
        "requester_email",
    ]
    if c in filtered.columns
]
st.dataframe(filtered[show_cols], use_container_width=True)

st.markdown("---")
st.subheader("🧩 Fill Knowledge Gap")
prefill_tid = st.session_state.get("prefill_tid", "")
tid = st.text_input("Ticket ID", value=prefill_tid, key="fill_tid")
kb_text = st.text_area(
    "Verified Solution / Knowledge Base Article",
    height=150,
    placeholder="Enter the verified solution to reuse in future RAG searches...",
    key="fill_kb_text",
)

if st.button("Save Knowledge Gap Fix", key="save_kb_btn"):
    if tid.strip() and kb_text.strip():
        if handle_fill_gap(tid.strip(), kb_text.strip()):
            st.success(f"Knowledge Gap saved for `{tid.strip()}`!")
            st.session_state.pop("prefill_tid", None)
        else:
            st.error("Ticket ID not found.")
    else:
        st.warning("Please enter both a Ticket ID and the verified solution.")

# ---------------- ANALYTICS ----------------
st.markdown("---")
st.subheader("📊 Support Analytics")

a_col1, a_col2 = st.columns(2)

with a_col1:
    if "parsed_priority" in df.columns:
        fig, ax = plt.subplots(figsize=(5, 3))
        prio_counts = df["parsed_priority"].fillna("Unknown").value_counts()
        sns.barplot(x=prio_counts.index, y=prio_counts.values, ax=ax, palette="viridis")
        ax.set_title("Tickets by Priority")
        ax.set_xlabel("Priority")
        ax.set_ylabel("Count")
        st.pyplot(fig)

with a_col2:
    if "sentiment" in df.columns and "ticket_status" in df.columns:
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.countplot(data=df, x="sentiment", hue="ticket_status", ax=ax, palette="Set2")
        ax.set_title("Sentiment by Ticket Status")
        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Count")
        st.pyplot(fig)