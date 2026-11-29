"""Multi-agent orchestration for NexusDesk.

Coordinator agent -> routes each user query to a specialist agent:
  - HR Policy Agent   : answers from company documents using RAG
  - IT Support Agent  : acts through MCP tools (tickets, password resets)
  - People Ops Agent  : acts through MCP tools (directory, leave, rooms)

With a Google API key the coordinator and agents are driven by Gemini
(function calling for MCP tools, grounded generation for RAG). Without a
key the same agents, tools and retrieval run on a deterministic planner so
the demo works end to end offline (clearly labelled in the UI).

Every step is reported through the `on_step` callback so the UI can show
the agents working live.
"""

import os
import re

import mcp_client
from rag import KnowledgeBase

# One of Google's two recommended models for new projects
# (ai.google.dev/gemini-api/docs/models: "Gemini 4 Hydrogen or 3.5 Flash-Lite").
# Flash models can return 503 under high demand; this is the most available.
# Override with GEMINI_MODEL, e.g. gemini-4-hydrogen or gemini-3.8-flash.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
PERSONA = "Arjun Mehta"  # the demo's signed-in sample employee

_KB_CACHE = {}


def _knowledge_base(api_key):
    """One KnowledgeBase per key per process: embedding 28 docs per query is wasteful."""
    cache_key = api_key or "demo"
    if cache_key not in _KB_CACHE:
        _KB_CACHE[cache_key] = KnowledgeBase(api_key=api_key)
    return _KB_CACHE[cache_key]


ROUTE_LABELS = {
    "HR_POLICY": "HR Policy Agent (RAG)",
    "IT_SUPPORT": "IT Support Agent (MCP tools)",
    "PEOPLE_OPS": "People Ops Agent (MCP tools)",
    "GENERAL": "General Assistant",
}


class Trace:
    def __init__(self, on_step=None):
        self.steps = []
        self.on_step = on_step

    def add(self, kind, title, detail=""):
        entry = {"kind": kind, "title": title, "detail": detail}
        self.steps.append(entry)
        if self.on_step:
            self.on_step(entry)


def _with_retry(fn, attempts=3, wait=6):
    """Retry transient 503 high-demand spikes, then give up honestly."""
    import time

    from google.genai import errors

    for i in range(attempts):
        try:
            return fn()
        except errors.ServerError:
            if i == attempts - 1:
                raise
            time.sleep(wait)


class LLM:
    """Optional Gemini client. Everything degrades gracefully without a key."""

    def __init__(self, api_key):
        self.api_key = (api_key or "").strip()
        self.client = None
        self.error = None
        if self.api_key:
            try:
                from google import genai

                self.client = genai.Client(api_key=self.api_key)
            except Exception as exc:  # library missing, bad key, no network
                self.error = str(exc)

    @property
    def live(self):
        return self.client is not None

    def generate(self, prompt, system=None):
        config = {"system_instruction": system} if system else None
        resp = _with_retry(lambda: self.client.models.generate_content(
            model=MODEL, contents=prompt, config=config))
        return (resp.text or "").strip()

    def generate_with_tools(self, query, system, tools, on_tool_call, max_iters=5):
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=t["name"], description=t["description"], parameters=t["schema"]
            )
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system, tools=[types.Tool(function_declarations=decls)]
        )
        contents = [query]
        for _ in range(max_iters):
            resp = _with_retry(lambda: self.client.models.generate_content(
                model=MODEL, contents=contents, config=config))
            parts = resp.candidates[0].content.parts
            calls = [p.function_call for p in parts if p.function_call]
            if not calls:
                return "".join(p.text or "" for p in parts).strip()
            contents.append(resp.candidates[0].content)
            response_parts = []
            for fc in calls:
                args = dict(fc.args) if fc.args else {}
                result = on_tool_call(fc.name, args)
                response_parts.append(
                    types.Part.from_function_response(name=fc.name, response={"result": result})
                )
            contents.append(types.Content(role="user", parts=response_parts))
        return "I reached the tool-call limit for this request. Please narrow the question."


# ---------------------------------------------------------------- routing

HR_KEYWORDS = [
    "policy", "policies", "maternity", "paternity", "reimburse", "expense", "hotel",
    "travel", "insurance", "claim", "gratuity", "provident", "pf ", "referral",
    "benefit", "wfh", "work from home", "security", "phishing", "mfa", "holiday",
    "encash", "allowance", "learning budget", "sick leave", "casual leave", "earned leave",
    "how many days", "what is the rule", "password rule", "password must",
]


def _keyword_route(query):
    q = query.lower()
    if re.search(r"\binc-[0-9a-f]{4,}", q) or "ticket status" in q:
        return "IT_SUPPORT"
    if "password" in q and any(w in q for w in ["reset", "forgot", "locked", "change", "expire"]):
        return "IT_SUPPORT"
    if any(w in q for w in ["raise a ticket", "create a ticket", "log a ticket", "laptop", "vpn", "wifi", "not working", "broken"]):
        return "IT_SUPPORT"
    if "leave balance" in q or "leaves left" in q or "leave left" in q:
        return "PEOPLE_OPS"
    if "meeting room" in q or "book a room" in q or "book the" in q and "room" in q:
        return "PEOPLE_OPS"
    if any(w in q for w in ["who is", "find ", "contact of", "email of", "phone of", "directory"]):
        return "PEOPLE_OPS"
    if any(w in q for w in HR_KEYWORDS):
        return "HR_POLICY"
    return "GENERAL"


def _llm_route(llm, query, trace):
    prompt = (
        "Classify the employee request below into exactly one label. Reply with the label only.\n"
        "HR_POLICY = questions about company policies, benefits, leave rules, expenses, insurance, security rules.\n"
        "IT_SUPPORT = requests to raise or check IT tickets, fix hardware/software/VPN, password resets.\n"
        "PEOPLE_OPS = employee directory lookups, leave balances, meeting room booking.\n"
        "GENERAL = anything else.\n\n"
        f"Request: {query}"
    )
    label = llm.generate(prompt).upper()
    for key in ROUTE_LABELS:
        if key in label:
            return key
    return _keyword_route(query)


# ---------------------------------------------------------------- specialist agents

def _hr_agent(query, llm, kb, trace):
    trace.add("agent", "HR Policy Agent picked up the request", "Searching the knowledge base with RAG.")
    chunks = kb.retrieve(query, k=3, api_key=llm.api_key)
    for i, c in enumerate(chunks, 1):
        preview = c["text"].split("\n")[0][:90]
        trace.add("rag", f"RAG retrieved chunk {i}: {c['doc']} (score {c['score']})", preview)
    context = "\n\n---\n\n".join(f"[{c['doc']}]\n{c['text']}" for c in chunks)
    if llm.live:
        trace.add("llm", f"Gemini ({MODEL}) drafting a grounded answer", "Generation is constrained to the retrieved chunks.")
        system = (
            "You are the HR Policy Agent at NexusDesk. Answer the employee's question using ONLY "
            "the context below from company documents. Cite the document name in brackets. "
            "If the context does not cover the question, say so plainly. Keep the answer under 120 words.\n\n"
            f"CONTEXT:\n{context}"
        )
        return llm.generate(query, system=system)
    top = chunks[0]
    trace.add("info", "Demo mode answer composed from the top retrieved chunk", "Add a Google API key for a fully generated answer.")
    return (
        f"From **{top['doc']}** (retrieved by RAG, score {top['score']}):\n\n"
        f"{top['text']}\n\n"
        f"_Demo mode (no API key): the paragraph above is the exact retrieved policy text. "
        f"With a Google API key, Gemini summarises the top chunks into a direct answer._"
    )


def _tool_agent(query, agent_name, system, llm, tools, trace, demo_handler):
    trace.add("agent", f"{agent_name} picked up the request", "Will act through MCP tools.")

    def on_tool_call(name, args):
        arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
        trace.add("tool", f"MCP tool call: {name}({arg_str})", "Sent to the NexusDesk MCP server over stdio.")
        result = mcp_client.call_tool(name, args)
        trace.add("tool_result", f"{name} returned", _compact(result))
        return result

    if llm.live:
        trace.add("llm", f"Gemini ({MODEL}) choosing tools and arguments", "Function calling via the MCP tool catalogue.")
        return llm.generate_with_tools(query, system, tools, on_tool_call)
    trace.add("info", "Demo mode planner selecting the tool", "Add a Google API key for free-form tool choice.")
    return demo_handler(query, on_tool_call)


def _compact(result, limit=320):
    text = str(result)
    return text if len(text) <= limit else text[:limit] + " ..."


def _it_agent(query, llm, tools, trace):
    system = (
        f"You are the IT Support Agent at NexusDesk. The signed-in employee is {PERSONA}. "
        "Use the available tools to fulfil the request (raise tickets, check ticket status, reset passwords). "
        "Pick sensible priorities. Confirm the outcome briefly, quoting ticket IDs when created."
    )

    def demo(q, call):
        low = q.lower()
        m = re.search(r"\b(inc-[0-9a-f]{4,})\b", low)
        if m or "ticket status" in low:
            ticket_id = m.group(1).upper() if m else "INC-000000"
            result = call("get_ticket_status", {"ticket_id": ticket_id})
            if result.get("found"):
                t = result["ticket"]
                return (f"Ticket **{t['id']}** ({t['title']}) is currently **{t['status']}** "
                        f"with priority {t['priority']}, created {t['created_at']}.")
            return result.get("message", "Ticket not found.")
        if any(w in low for w in ["password", "locked out"]):
            result = call("request_password_reset", {"employee_name": PERSONA})
            return (f"Password reset triggered for **{result['employee']}**. A reset link was sent to "
                    f"{result['sent_to']} and expires in {result['expires_in_minutes']} minutes. "
                    f"({result['note']})")
        priority = "high" if any(w in low for w in ["urgent", "asap", "critical", "down"]) else "medium"
        title = q if len(q) <= 80 else q[:77] + "..."
        result = call("create_it_ticket", {"title": title, "description": q, "priority": priority})
        t = result["ticket"]
        return (f"IT ticket **{t['id']}** created with {t['priority']} priority: \"{t['title']}\". "
                f"The support team will pick it up.")

    return _tool_agent(query, "IT Support Agent", system, llm, tools, trace, demo)


def _people_agent(query, llm, tools, trace):
    system = (
        f"You are the People Ops Agent at NexusDesk. The signed-in employee is {PERSONA}. "
        "Use the available tools for directory lookups, leave balances and meeting room bookings. "
        "If the employee does not name a person for their own balance or reset, use the signed-in employee. "
        "Confirm outcomes briefly with the key numbers."
    )

    def demo(q, call):
        low = q.lower()
        if "leave balance" in low or "leaves left" in low or "leave left" in low:
            name = _name_in(q) or PERSONA
            result = call("get_leave_balance", {"employee_name": name})
            if not result.get("found"):
                return result["message"]
            b = result["leave_balance"]
            return (f"**{result['employee']}** ({result['id']}) has "
                    f"**{b['casual']} casual**, **{b['earned']} earned** and **{b['sick']} sick** days left.")
        if "meeting room" in low or ("book" in low and "room" in low):
            if "book" in low:
                room = "Hooghly"
                for r in ["Ganges", "Hooghly", "Sundarbans"]:
                    if r.lower() in low:
                        room = r
                date_m = re.search(r"\b(20\d\d-\d\d-\d\d)\b", q)
                time_m = re.search(r"\b(\d{1,2}:\d{2})\b", q)
                date = date_m.group(1) if date_m else "2026-12-01"
                time = time_m.group(1) if time_m else "15:00"
                result = call("book_meeting_room",
                              {"room": room, "date": date, "time": time, "booked_by": PERSONA})
                if result.get("booked"):
                    b = result["booking"]
                    return (f"Booked **{b['room']}** on {b['date']} at {b['time']} for {b['booked_by']}.")
                return result["message"]
            result = call("list_meeting_rooms", {})
            lines = [f"- {r['room']}: {', '.join(r['features'])}" for r in result["rooms"]]
            return "Available meeting rooms:\n" + "\n".join(lines)
        name = _name_in(q) or q.split()[-1]
        result = call("lookup_employee", {"name": name})
        if not result.get("found"):
            return f"No employee found matching '{name}'."
        lines = [f"- **{e['name']}** ({e['id']}), {e['role']}, {e['department']}, {e['location']} — {e['email']}"
                 for e in result["matches"]]
        return "Directory matches:\n" + "\n".join(lines)

    return _tool_agent(query, "People Ops Agent", system, llm, tools, trace, demo)


def _name_in(query):
    for name in ["Ananya", "Vikram", "Arjun", "Priya", "Rohan"]:
        if name.lower() in query.lower():
            return name
    return None


# ---------------------------------------------------------------- entry point

def run_query(query, api_key=None, on_step=None):
    trace = Trace(on_step)
    llm = LLM(api_key)
    if llm.api_key and not llm.live:
        trace.add("warn", "Google API key present but Gemini client failed to initialise", llm.error or "")
    trace.add("route", "Coordinator agent analysing the request")
    route = _llm_route(llm, query, trace) if llm.live else _keyword_route(query)
    trace.add("route", f"Coordinator routed to: {ROUTE_LABELS[route]}",
              "Routing decided by Gemini" if llm.live else "Routing decided by the demo planner")

    if route == "HR_POLICY":
        kb = _knowledge_base(llm.api_key if llm.live else None)
        if kb.embed_error:
            trace.add("warn", "Gemini embeddings failed; fell back to local embeddings (demo quality)", kb.embed_error)
        trace.add("rag", f"Knowledge base ready: {len(kb.chunks)} chunks, embeddings via {kb.embedder}")
        answer = _hr_agent(query, llm, kb, trace)
    elif route == "IT_SUPPORT":
        tools = mcp_client.list_tools()
        trace.add("tool", f"MCP server connected: {len(tools)} tools available",
                  ", ".join(t["name"] for t in tools))
        answer = _it_agent(query, llm, tools, trace)
    elif route == "PEOPLE_OPS":
        tools = mcp_client.list_tools()
        trace.add("tool", f"MCP server connected: {len(tools)} tools available",
                  ", ".join(t["name"] for t in tools))
        answer = _people_agent(query, llm, tools, trace)
    else:
        trace.add("agent", "General Assistant picked up the request")
        if llm.live:
            answer = llm.generate(query, system="You are a helpful workplace assistant. Keep answers under 120 words.")
        else:
            answer = ("I'm the general assistant in demo mode. Try a policy question (RAG), an IT request "
                      "like 'my VPN is not working' (MCP tools), or 'what is my leave balance'. "
                      "Add a Google API key in the sidebar for free-form conversation.")
    trace.add("answer", "Final answer ready")
    return answer, trace.steps
