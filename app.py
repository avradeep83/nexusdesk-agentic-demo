"""NexusDesk — Agentic Workplace Assistant (Streamlit UI).

Run with:  streamlit run app.py
"""

import os

import streamlit as st

import agents
import mcp_client
from rag import EMBED_MODEL, load_chunks

st.set_page_config(page_title="NexusDesk — Agentic Workplace Assistant", layout="wide")

# Portable text tags instead of emoji: they render identically on every machine.
STEP_TAGS = {
    "route": "[ROUTE]",
    "agent": "[AGENT]",
    "rag": "[RAG]",
    "tool": "[MCP >]",
    "tool_result": "[MCP <]",
    "llm": "[GEMINI]",
    "answer": "[DONE]",
    "info": "[NOTE]",
    "warn": "[WARN]",
}

SAMPLE_QUERIES = [
    "How many days of maternity leave do we get?",
    "My VPN is not working, please raise a ticket",
    "What is my leave balance?",
    "I forgot my password, please reset it",
    "Book the Hooghly meeting room on 2026-12-01 at 15:00",
    "What is the hotel limit in metro cities?",
    "Find Priya in the directory",
]


def render_steps(container, steps):
    for s in steps:
        tag = STEP_TAGS.get(s["kind"], "[STEP]")
        container.markdown(f"`{tag}` **{s['title']}**")
        if s["detail"]:
            container.caption(s["detail"])


@st.cache_data(ttl=60)
def cached_tools():
    try:
        return mcp_client.list_tools(), None
    except Exception as exc:  # MCP server failed to start
        return [], str(exc)


def validate_key(key):
    """Cheap live check so a bad key can never look like a working Gemini run."""
    cache = st.session_state.setdefault("_keycheck", {})
    if key in cache:
        return cache[key]
    try:
        from google import genai

        client = genai.Client(api_key=key)
        client.models.embed_content(model=EMBED_MODEL, contents="connection check")
        cache[key] = (True, None)
    except Exception as exc:
        cache[key] = (False, str(exc)[:300])
    return cache[key]


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Setup")
    env_key = os.environ.get("GOOGLE_API_KEY", "")
    key_input = st.text_input(
        "Google API key",
        type="password",
        value="",
        placeholder="AIza...",
        help="From aistudio.google.com/api-keys. Checked live before use; session-only, never stored. "
             "You can also set the GOOGLE_API_KEY environment variable.",
    )
    raw_key = key_input.strip() or env_key.strip()
    api_key = None
    if raw_key:
        ok, err = validate_key(raw_key)
        if ok:
            api_key = raw_key
            st.success(f"Key verified — Gemini live mode ({agents.MODEL} + {EMBED_MODEL}).")
        else:
            st.error("Key rejected by Google — running in DEMO mode "
                     "(deterministic planner + local embeddings), NOT Gemini.")
            with st.expander("Error detail"):
                st.code(err or "unknown error")
    else:
        st.warning("Demo mode (no API key): same agents, MCP tools and RAG run on a deterministic planner.")

    st.divider()
    st.subheader("MCP server")
    tools, tools_err = cached_tools()
    if tools_err:
        st.error(f"MCP server not reachable: {tools_err}")
    else:
        st.caption(f"Connected over stdio · {len(tools)} tools exposed")
        for t in tools:
            st.markdown(f"- `{t['name']}`")
    if st.button("Refresh tool list"):
        cached_tools.clear()
        st.rerun()

    st.divider()
    st.subheader("RAG knowledge base")
    chunks = load_chunks()
    docs = {}
    for c in chunks:
        docs[c["doc"]] = docs.get(c["doc"], 0) + 1
    st.caption(f"{len(chunks)} chunks across {len(docs)} documents")
    for name, count in docs.items():
        st.markdown(f"- `{name}` ({count} chunks)")

    st.divider()
    st.subheader("Try these")
    for qtext in SAMPLE_QUERIES:
        if st.button(qtext, use_container_width=True):
            st.session_state.pending_query = qtext

# ---------------------------------------------------------------- main area
st.title("NexusDesk — Agentic Workplace Assistant")
st.caption("A coordinator agent routes your request to specialist agents that use **MCP tools** and "
           "**RAG** over company documents. The Agent Activity panel shows every routing decision, "
           "retrieval and tool call as it happens.")

chat_col, activity_col = st.columns([3, 2], gap="large")

with activity_col:
    st.subheader("Agent Activity")
    activity_slot = st.empty()
    with activity_slot.container():
        if st.session_state.get("last_steps"):
            render_steps(st, st.session_state.last_steps)
        else:
            st.info("Ask something on the left and watch the agents work here.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant",
         "content": "Hi! I'm the NexusDesk assistant. Ask me about HR policies, raise IT tickets, "
                    "check leave balances or book meeting rooms.",
         "steps": []}
    ]

with chat_col:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("steps"):
                with st.expander("How the agents handled this"):
                    render_steps(st, msg["steps"])

    typed = st.chat_input("Ask the workplace assistant...")
    pending = st.session_state.pop("pending_query", None)
    query = pending or typed

    if query:
        st.session_state.messages.append({"role": "user", "content": query, "steps": []})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            status = st.status("Agents working…", expanded=True)

            def on_step(entry):
                tag = STEP_TAGS.get(entry["kind"], "[STEP]")
                status.write(f"`{tag}` **{entry['title']}**")
                if entry["detail"]:
                    status.caption(entry["detail"])
                if entry["kind"] == "route" and "routed to" in entry["title"]:
                    status.update(label=entry["title"].replace("Coordinator routed to: ", "Working: "))

            try:
                answer, steps = agents.run_query(query, api_key=api_key, on_step=on_step)
                status.update(label="Done", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Request failed — see the error below", state="error")
                answer = (f"That request failed: {exc}\n\n"
                          "No answer was produced. If you entered a Google API key, check the sidebar status.")
                steps = [{"kind": "warn", "title": "Request failed — nothing was answered with stale or fake data",
                          "detail": str(exc)[:300]}]
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
        st.session_state.last_steps = steps
        with activity_slot.container():
            render_steps(st, steps)
