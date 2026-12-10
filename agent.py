"""Discord docs agent: a LangGraph agent with two tools.

- search_discord_docs(query): RAG over the Discord Activities guides and Tutorials (Chroma, built by discord_rag.ipynb)
- get_time(timezone):          the current date and time

Run `python agent.py` to draw the graph (graph.png) and run the sample questions (traces.md, traces.json).
"""
import json
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_nomic import NomicEmbeddings
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy

load_dotenv()

# ---------------------------------------------------------------- settings
DB_DIR = "chroma_db"
COLLECTION = "discord_docs"
MIN_SCORE = 0.65          # relevance cutoff, chosen in discord_rag.ipynb section 6
TOP_K = 4
LLM_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.7-flash"]
SUMMARIZE_AFTER = 12      # messages kept before old ones are summarized (context management)

# ---------------------------------------------------------------- vector DB (built by the notebook)
vectorstore = Chroma(
    collection_name=COLLECTION,
    embedding_function=NomicEmbeddings(model="nomic-embed-text-v1.5"),
    persist_directory=DB_DIR,
    collection_metadata={"hnsw:space": "cosine"},
)
if vectorstore._collection.count() == 0:
    raise RuntimeError("chroma_db is empty: run discord_rag.ipynb first to build it.")


def section_text(doc):
    """If the chunk is one part of a split section, return all parts of that section in order."""
    if "(part " not in doc.page_content.split("\n", 1)[0]:
        return doc.page_content
    got = vectorstore._collection.get(
        where={"$and": [{"source": {"$eq": doc.metadata["source"]}},
                        {"section": {"$eq": doc.metadata["section"]}}]},
        include=["documents", "metadatas"],
    )
    parts = sorted(zip(got["metadatas"], got["documents"]), key=lambda p: p[0]["chunk_id"])
    return "\n\n".join(text for _, text in parts)


def retrieve(query, k=TOP_K, min_score=MIN_SCORE):
    """Relevant chunks (expanded to full sections) with their sources, or NO_RELEVANT_RESULTS."""
    hits = [(d, s) for d, s in vectorstore.similarity_search_with_relevance_scores(query, k=k) if s >= min_score]
    if not hits:
        return ("NO_RELEVANT_RESULTS: the indexed docs (Discord Activities guides and Tutorials) "
                "do not cover this topic.")
    blocks, seen = [], set()
    for doc, score in hits:
        key = (doc.metadata["source"], doc.metadata["section"])
        if key in seen:
            continue
        seen.add(key)
        blocks.append(f"Source: {doc.metadata['source']} (score {score:.2f})\n{section_text(doc)}")
    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------- tools
@tool
def search_discord_docs(query: str) -> str:
    """Search the official Discord developer documentation: the Activities guides (Embedded App SDK,
    building an Activity, networking and the Discord proxy, URL mappings, CSP, local development,
    multiplayer, layout, mobile, user actions, growth) and the developer Tutorials (Linked Roles,
    user-installable apps, hosting on Cloudflare Workers, community invites).
    Use it for ANY question about building on Discord. Write `query` as a short search phrase."""
    return retrieve(query)


@tool
def get_time(timezone: str = "UTC") -> str:
    """Get the current date and time. Use it whenever the answer depends on today's date or the time.
    `timezone` is an IANA name such as 'UTC', 'Africa/Cairo' or 'America/New_York'."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Unknown timezone '{timezone}'. Use an IANA name such as 'UTC' or 'Europe/London'."
    return now.strftime(f"%A %d %B %Y, %H:%M:%S ({timezone})")


TOOLS = [search_discord_docs, get_time]

# ---------------------------------------------------------------- LLM (with fallbacks for busy free-tier models)
def make_llm(name):
    return ChatGoogleGenerativeAI(model=name, max_retries=1, timeout=60)


llm = make_llm(LLM_MODELS[0]).with_fallbacks([make_llm(m) for m in LLM_MODELS[1:]])
llm_with_tools = make_llm(LLM_MODELS[0]).bind_tools(TOOLS).with_fallbacks(
    [make_llm(m).bind_tools(TOOLS) for m in LLM_MODELS[1:]]
)

SYSTEM_PROMPT = """You are a helpful assistant for developers building Discord Activities and following the
official Discord developer tutorials.

Tools:
- search_discord_docs: search the Discord Activities guides and developer Tutorials.
- get_time: the current date and time.

Rules:
1. For ANY question about Discord development, call search_discord_docs first. Answer ONLY from what it
   returns and mention the source file(s). Do not answer Discord questions from your own memory.
2. If the search returns NO_RELEVANT_RESULTS, or the results don't contain the answer, say that the
   Activities and Tutorials docs you can search don't cover it. Do not guess.
3. For anything that depends on today's date or the time, call get_time. Never guess the date.
4. Greetings and questions about what you can do need no tool: answer directly.
5. Keep answers clear and practical. Use code blocks for code and config files."""


# ---------------------------------------------------------------- graph
class State(MessagesState):
    summary: str   # summary of older messages (context management, lab section 7)


def agent(state: State):
    system = SYSTEM_PROMPT
    if state.get("summary"):
        system += f"\n\nSummary of the earlier conversation: {state['summary']}"
    return {"messages": [llm_with_tools.invoke([SystemMessage(system)] + state["messages"])]}


def summarize(state: State):
    """Compress everything before the latest question into a summary, then delete those messages."""
    messages = state["messages"]
    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    old = messages[:last_human]
    if not old:
        return {}
    instruction = ("Summarize the conversation above in a few sentences. Keep the topics, tutorials and "
                   "facts that were discussed."
                   + (f" Merge it with this earlier summary: {state['summary']}" if state.get("summary") else ""))
    summary = llm.invoke(old + [HumanMessage(instruction)]).text
    return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old]}


def route(state: State):
    if state["messages"][-1].tool_calls:
        return "tools"
    return "summarize" if len(state["messages"]) > SUMMARIZE_AFTER else END


def is_temporary(error):
    """Free-tier errors worth waiting for: busy model (503), rate limit (429), timeouts."""
    text = str(error)
    return any(s in text for s in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "timed out", "Timeout"))


# If every model in the fallback chain is busy, wait and try the node again: 15s, 30s, 60s
LLM_RETRY = RetryPolicy(max_attempts=4, initial_interval=15, backoff_factor=2, retry_on=is_temporary)


def build_agent():
    builder = StateGraph(State)
    builder.add_node("agent", agent, retry_policy=LLM_RETRY)                   # the brain
    builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))        # RAG + time
    builder.add_node("summarize", summarize, retry_policy=LLM_RETRY)           # context management
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, ["tools", "summarize", END])
    builder.add_edge("tools", "agent")                                         # the ReAct loop
    builder.add_edge("summarize", END)
    return builder.compile(checkpointer=InMemorySaver())                       # short-term memory per thread


graph = build_agent()


# ---------------------------------------------------------------- running + tracing
def ask(question, thread="1", show=True):
    """Send one message in a conversation thread. Returns a trace: tool calls, their args, final answer."""
    config = {"configurable": {"thread_id": thread}}
    messages = graph.invoke({"messages": [HumanMessage(question)]}, config)["messages"]
    start = max(i for i, m in enumerate(messages) if m.type == "human")
    turn = messages[start:]

    tool_calls, by_id = [], {}
    for m in turn:
        if m.type == "ai":
            for call in m.tool_calls:
                entry = {"tool": call["name"], "args": call["args"]}
                tool_calls.append(entry)
                by_id[call["id"]] = entry
        elif m.type == "tool" and m.tool_call_id in by_id:
            by_id[m.tool_call_id]["result"] = m.content if isinstance(m.content, str) else str(m.content)
    answer = turn[-1].text

    if show:
        print(f"\nYOU: {question}")
        for tc in tool_calls:
            preview = tc["result"].splitlines()[0][:110] if tc.get("result") else ""
            print(f"  -> {tc['tool']}({json.dumps(tc['args'], ensure_ascii=False)})  =>  {preview}")
        if not tool_calls:
            print("  -> (no tool)")
        print(f"AGENT: {answer}")
    return {"thread": thread, "question": question, "tool_calls": tool_calls, "answer": answer}


def save_graph_picture(path="graph.png"):
    try:
        with open(path, "wb") as f:
            f.write(graph.get_graph().draw_mermaid_png())
        print(f"saved {path}")
    except Exception as e:                       # draw_mermaid_png needs internet (mermaid.ink)
        with open("graph.mmd", "w", encoding="utf-8") as f:
            f.write(graph.get_graph().draw_mermaid())
        print(f"could not render PNG ({str(e)[:60]}); saved graph.mmd instead (paste it into mermaid.live)")


SAMPLE_QUESTIONS = [
    # (needs, thread, question)
    ("Docs only", "csp", "My embedded web app inside Discord gets blocked by the browser's Content Security Policy "
                         "whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?"),
    ("Docs only", "shard", "What is the Gateway Close Event code for Invalid Shard, and can you reconnect?"),
    ("Time only", "date", "What's today's date?"),
    ("Both tools (turn 1)", "linked-roles", "What are Linked Roles in Discord?"),
    ("Both tools (turn 2)", "linked-roles", "Give me the .env variables needed for that tutorial, with a comment header containing today's date."),
    ("No tool", "hello", "Hi, what can you help me with?"),
]


def write_traces(traces, md_path="traces.md", json_path="traces.json"):
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2, ensure_ascii=False)
    lines = ["# Agent traces\n"]
    for t in traces:
        lines.append(f"## {t['needs']}: {t['question']}\n")
        lines.append(f"Thread: `{t['thread']}`\n")
        if t.get("error"):
            lines.append(f"**Failed:** {t['error']}\n\n---\n")
            continue
        if t["tool_calls"]:
            lines.append("| # | Tool | Arguments |\n|---|---|---|")
            for i, tc in enumerate(t["tool_calls"], 1):
                lines.append(f"| {i} | `{tc['tool']}` | `{json.dumps(tc['args'], ensure_ascii=False)}` |")
        else:
            lines.append("**Tools called:** none")
        lines.append(f"\n**Final answer:**\n\n{t['answer']}\n\n---\n")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def load_traces(json_path="traces.json"):
    try:
        with open(json_path, encoding="utf-8") as f:
            return {(t["thread"], t["question"]): t for t in json.load(f)}
    except FileNotFoundError:
        return {}


if __name__ == "__main__":
    # python agent.py                -> draw the graph and run every sample question
    # python agent.py linked-roles   -> run only the questions of these threads (others keep their saved traces)
    only = set(sys.argv[1:])
    if not only:
        save_graph_picture()
    saved = load_traces() if only else {}

    for needs, thread, question in SAMPLE_QUESTIONS:
        if only and thread not in only:
            continue
        try:
            trace = ask(question, thread=thread)
        except Exception as e:
            print(f"\nFAILED ({thread}): {str(e)[:150]}")
            trace = {"thread": thread, "question": question, "tool_calls": [], "answer": "", "error": str(e)[:300]}
        trace["needs"] = needs
        saved[(thread, question)] = trace
        ordered = [saved[(t, q)] for _, t, q in SAMPLE_QUESTIONS if (t, q) in saved]
        write_traces(ordered)          # saved after every question, so nothing is lost if one fails
        time.sleep(2)                  # be gentle with the free-tier rate limits

    failed = [t["thread"] for t in saved.values() if t.get("error")]
    print("\nsaved traces.md and traces.json")
    if failed:
        print("Some questions failed. Re-run only those with:  python agent.py " + " ".join(sorted(set(failed))))