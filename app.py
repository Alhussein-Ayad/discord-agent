"""Bonus 2: a Streamlit chat app for the Discord docs agent.

Run from the project folder (chroma_db/ must exist; build it with discord_rag.ipynb):
    streamlit run app.py
"""
import json
import uuid
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Discord Docs Agent", page_icon="💬", layout="centered")

TOOL_LABELS = {
    "search_discord_docs": "📚 search_discord_docs",
    "get_time": "🕒 get_time",
    "check_discord_status": "🟢 check_discord_status",
    "search_discord_images": "🖼️ search_discord_images",
}
IMAGES_ROOT = Path("data/discord-api-docs")
EXAMPLES = [
    "My embedded app gets blocked by the Content Security Policy when it calls my backend API. How do I fix it?",
    "What are Linked Roles in Discord?",
    "What's today's date?",
    "Is Discord having any problems right now?",
    "Show me where to configure URL mappings in the developer portal.",
]


@st.cache_resource(show_spinner="Loading the agent and the vector DB...")
def load_agent():
    """Import agent.py once per server: it opens chroma_db and builds the LangGraph graph."""
    import agent
    return agent


def new_conversation():
    st.session_state.thread_id = str(uuid.uuid4())   # a new thread = a fresh short-term memory
    st.session_state.history = []


def show_tool_calls(tool_calls):
    """One expandable box per tool call: the tool, its arguments, and what it returned."""
    for tc in tool_calls:
        args = json.dumps(tc["args"], ensure_ascii=False)
        with st.expander(f"{TOOL_LABELS.get(tc['tool'], tc['tool'])}({args})"):
            st.text(tc.get("result", "(no result)")[:4000])


def show_images(tool_calls):
    """Display the pictures returned by search_discord_images (lines like 'Image: /images/x.png | caption | ...')."""
    found = []
    for tc in tool_calls:
        if tc["tool"] != "search_discord_images":
            continue
        for line in tc.get("result", "").splitlines():
            if line.startswith("Image: "):
                path, caption = (line[len("Image: "):].split(" | ") + [""])[:2]
                file = IMAGES_ROOT / path.strip().lstrip("/")
                if file.exists() and file.suffix != ".svg":
                    found.append((str(file), caption.split(": ")[-1]))
    if found:
        columns = st.columns(len(found))
        for column, (file, caption) in zip(columns, found):
            column.image(file, caption=caption)


if "thread_id" not in st.session_state:
    new_conversation()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Discord Docs Agent")
    st.write("A LangGraph agent over the Discord **Activities guides** and **developer Tutorials**.")
    st.markdown(
        "**Tools**\n"
        "- 📚 `search_discord_docs`: RAG over the docs (Chroma + nomic-embed)\n"
        "- 🕒 `get_time`: current date and time\n"
        "- 🟢 `check_discord_status`: live status from discordstatus.com\n"
        "- 🖼️ `search_discord_images`: screenshots and diagrams from the docs"
    )
    if st.button("🗑️ New conversation", width="stretch"):
        new_conversation()
        st.rerun()
    st.caption(f"Conversation id: `{st.session_state.thread_id[:8]}`")

    st.subheader("Try an example")
    for i, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example-{i}", width="stretch"):
            st.session_state.pending = example

# ---------------------------------------------------------------- chat
st.title("💬 Discord Docs Agent")
st.caption("Ask about building Discord Activities, the developer tutorials, today's date, or Discord's live status. "
           "Answers about Discord come only from the official docs, with sources.")

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_tool_calls(message["tool_calls"])
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_images(message["tool_calls"])

prompt = st.chat_input("Ask a question...") or st.session_state.pop("pending", None)

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            agent = load_agent()
            with st.spinner("Thinking... (searching the docs / calling tools)"):
                trace = agent.ask(prompt, thread=st.session_state.thread_id, show=False)
        except Exception as e:
            st.error(f"Something went wrong: {str(e)[:300]}")
            st.info("If it says 503 or 429, Gemini's free tier is busy: wait a minute and try again.")
        else:
            show_tool_calls(trace["tool_calls"])
            st.markdown(trace["answer"])
            show_images(trace["tool_calls"])
            st.session_state.history.append(
                {"role": "assistant", "content": trace["answer"], "tool_calls": trace["tool_calls"]}
            )