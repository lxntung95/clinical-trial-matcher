"""A side panel that shows the context: the exact message list sent to the model each turn.

To add it to a web agent that keeps a `sessions` dict:
    app.py:      add_context_panel(app, sessions)
    index.html:  <script src="/context-panel.js"></script>
                 then call showContext(sessionId) whenever the session changes
Delete those lines to remove it.

Several agents: store an AgentContexts in sessions instead of a message list, and record each
agent's context with set() and add(). showContext(sessionId) then draws a timeline: a column per
agent and a row per moment, so you can see who ran when and who waited on whom.

With the OpenAI Agents SDK, pass PanelHooks(contexts, emit) as Runner.run's hooks: it records every
agent's context for you, and calls emit with an event for each change.
"""

import json
from pathlib import Path

from agents import RunHooks
from fastapi.responses import FileResponse


def add_context_panel(app, sessions):
    @app.get("/context")
    def context(session_id: str, after: int = 0):
        session = sessions.get(session_id, [])
        if isinstance(session, AgentContexts):
            return {"events": session.events[after:]}
        return session

    @app.get("/context-panel.js")
    def script():
        return FileResponse(Path(__file__).parent / "context-panel.js", headers={"Cache-Control": "no-cache"})


class AgentContexts:
    """Several agents' contexts, and when each message entered them.

    events is the timeline the panel draws, in the order things happened:
      {"type": "message", "agent", "message"}  a message entered the agent's context
      {"type": "context", "agent", "total"}    the agent started a fresh context, not a grown one
    """

    def __init__(self):
        self.contexts: dict[str, list[dict]] = {}
        self.events: list[dict] = []

    def set(self, agent: str, messages: list[dict]) -> None:
        """Record the whole context an agent sends to the model."""
        old = self.contexts.get(agent)
        grown = bool(old) and messages[: len(old)] == old
        self.contexts[agent] = list(messages)
        if not grown:
            self._log(agent, "context", total=len(messages))
        for message in messages[len(old) if grown else 0 :]:
            self._log(agent, "message", message=message)

    def add(self, agent: str, messages: list[dict]) -> None:
        """Record the model's reply, appended to the agent's context."""
        self.set(agent, self.contexts.get(agent, []) + list(messages))

    def _log(self, agent: str, kind: str, **fields) -> None:
        self.events.append({"seq": len(self.events), "agent": agent, "type": kind, **fields})


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # [{"type": "output_text", "text": ...}, ...]
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return json.dumps(content)


def _arguments(raw):
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def from_agents_sdk(system_prompt: str | None, items: list[dict]) -> list[dict]:
    """Agents SDK input or output items -> the panel's {role, content, tool_calls} messages."""
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            call = {"name": item.get("name"), "arguments": _arguments(item.get("arguments"))}
            if messages and messages[-1].get("tool_calls") is not None:
                messages[-1]["tool_calls"].append(call)  # parallel calls share one assistant turn
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            messages.append({"role": "tool", "content": _text(item.get("output"))})
        elif kind == "reasoning":
            continue
        elif "role" in item:
            messages.append({"role": item["role"], "content": _text(item.get("content"))})
    return messages


# --- OpenAI Agents SDK ---


def _plain(value):
    """Make SDK items (TypedDicts and pydantic models) JSON-safe."""
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    return json.loads(json.dumps(value, default=str))


def _first_line(text, limit: int = 120) -> str:
    line = str(text).strip().splitlines()[0] if str(text).strip() else ""
    return line if len(line) <= limit else line[:limit] + "..."


class PanelHooks(RunHooks):
    """Records each agent's context in contexts, exactly as the model saw it: on_llm_start gets the
    system prompt and every input item, and on_llm_end gets the reply. emit gets an event per change:
        {"type": "context", "agent"}            a context changed: call showContext() on the page
        {"type": "activity", "agent", "text"}   one line per step: started, called a tool
    Subclass it to emit events of your own."""

    def __init__(self, contexts: AgentContexts, emit):
        self.contexts = contexts
        self.emit = emit

    def activity(self, agent: str, text: str) -> None:
        self.emit({"type": "activity", "agent": agent, "text": text})

    async def on_agent_start(self, context, agent):
        self.activity(agent.name, "started")

    async def on_llm_start(self, context, agent, system_prompt, input_items):
        self.contexts.set(agent.name, from_agents_sdk(system_prompt, [_plain(i) for i in input_items]))
        self.emit({"type": "context", "agent": agent.name})

    async def on_llm_end(self, context, agent, response):
        self.contexts.add(agent.name, from_agents_sdk(None, [_plain(i) for i in response.output]))
        self.emit({"type": "context", "agent": agent.name})

    async def on_tool_start(self, context, agent, tool):
        self.activity(agent.name, f"called {tool.name}")

    async def on_agent_end(self, context, agent, output):
        self.activity(agent.name, f"finished: {_first_line(output)}")
