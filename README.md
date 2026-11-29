# NexusDesk — Agentic Workplace Assistant

A runnable demo of **AI agents that use MCP tools and RAG**, built with Python and
Streamlit, and powered by a **Google API key** (Gemini) when you provide one.

You chat with a workplace assistant. Behind the scenes a **coordinator agent**
routes every request to a specialist agent, and you watch them work live in the
**Agent Activity** panel — routing decisions, RAG retrievals and MCP tool calls.

## The agents

| Agent | How it works | Example requests |
|---|---|---|
| Coordinator | Classifies each request (Gemini, or a deterministic planner in demo mode) and routes it | every request |
| HR Policy Agent | **RAG** over the sample company documents in `docs/` | "How many days of maternity leave do we get?", "What is the hotel limit in metro cities?" |
| IT Support Agent | **MCP tools**: raise/check tickets, password resets | "My VPN is not working, please raise a ticket", "I forgot my password" |
| People Ops Agent | **MCP tools**: directory lookup, leave balance, meeting rooms | "What is my leave balance?", "Book the Hooghly meeting room on 2026-12-01 at 15:00" |

## How to run

### macOS / Linux

```bash
unzip agentic-workplace-demo.zip
cd agentic-workplace-demo

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (optional) provide your Google API key - or paste it into the app sidebar
export GOOGLE_API_KEY="AIza..."

streamlit run app.py
```

### Windows (PowerShell)

```powershell
# unzip the ZIP and open PowerShell in the extracted folder
cd agentic-workplace-demo

py -m venv .venv
.venv\Scripts\Activate.ps1
# if activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt

# (optional) provide your Google API key - or paste it into the app sidebar
$env:GOOGLE_API_KEY = "AIza..."

streamlit run app.py
```

Windows Command Prompt (cmd.exe) uses `.venv\Scripts\activate.bat` and
`set GOOGLE_API_KEY=AIza...` instead.

Open the URL Streamlit prints (usually http://localhost:8501). Try the sample
questions in the sidebar and watch the Agent Activity panel on the right.

### Invoking the agents with your Google API key

Two ways to supply the key — either:

- paste it into the **Google API key** field in the sidebar (session-only, never stored), or
- set `GOOGLE_API_KEY` before starting the app (step 3 above).

With a key, the coordinator classifies requests with Gemini, the tool agents use
Gemini **function calling** to choose MCP tools and arguments, and the HR agent
answers with **Gemini grounded on the retrieved chunks** (embeddings via
`gemini-embedding-2`). Without a key the app still runs end to end in **demo
mode**: the same agents, MCP server and RAG pipeline execute on a deterministic
planner and a local hashing embedder, clearly labelled in the UI.

The key is **validated live** when you enter it: the sidebar shows either
"Key verified — Gemini live mode" or "Key rejected by Google — running in DEMO
mode", so a bad key can never look like a working Gemini run.

Defaults (both overridable): chat model `gemini-3.5-flash-lite`
(`$env:GEMINI_MODEL` / `export GEMINI_MODEL=...`), embeddings
`gemini-embedding-2` (`GEMINI_EMBED_MODEL`). These are the current names from
ai.google.dev/gemini-api/docs/models and .../docs/embeddings as of 29 Nov 2026:
Google recommends "Gemini 4 Hydrogen or 3.5 Flash-Lite" for new projects;
`gemini-2.5-flash` is deprecated (routes to `gemini-3.5-flash-lite` from
1 Dec 2026) and `text-embedding-004` was shut down on 14 Jan 2026. The app
retries temporary 503 high-demand spikes; if demand persists, switch models,
e.g. `GEMINI_MODEL=gemini-4-hydrogen` or `gemini-3.8-flash`.

## How it is wired

- `app.py` — Streamlit UI: chat, live Agent Activity panel, MCP tool catalogue, KB browser
- `agents.py` — coordinator + specialist agents, Gemini function-calling loop, demo planner
- `mcp_server.py` — MCP server (stdio) exposing 7 workplace tools via the official MCP SDK
- `mcp_client.py` — spawns the server per call and invokes tools over an MCP session
- `rag.py` — document chunking + retrieval (Gemini embeddings, or local hashing fallback)
- `docs/` — sample policy documents the RAG agent retrieves from
- `data/` — JSON files where ticket and room-booking state persists between calls

## Notes

- All data is synthetic sample data; tickets and bookings persist locally in `data/*.json`.
- Password resets and emails are simulated — nothing leaves your machine.
- The API key is read from the sidebar field or environment only; it is never written to disk.
