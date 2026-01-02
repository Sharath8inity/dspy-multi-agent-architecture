# Ingredient Analyzer: Multi-Agent DSPy Research CLI 🧪

A multi-agent research assistant built with [DSPy](https://github.com/stanfordnlp/dspy), instrumented end-to-end with Langfuse tracing and a modular handoff router. The CLI lets you brainstorm, look up recent news, or fetch nutrition data, all while keeping a structured JSONL transcript for downstream analytics.

---

## Architecture Overview

```mermaid
flowchart LR
    UserCLI{{Research CLI}}
    Router([TopLevelModule])
    CatchAll(CatchAllModule)
    Food(FoodModule<br/>+ OpenFoodFacts tool)
    Literature(LiteratureModule)
    News(NewsModule<br/>+ Web search tool)

    UserCLI --> Router
    Router --> CatchAll
    Router --> Food
    Router --> Literature
    Router --> News

    CatchAll -.handoff.-> Food
    CatchAll -.handoff.-> Literature
    CatchAll -.handoff.-> News
```

1. **ResearchCLI (`main.py`)** – runs the event loop, announces the active agent, and logs each turn to `data.jsonl`.
2. **TopLevelModule (`agents/main.py`)** – wraps each specialist as a DSPy module, orchestrates handoffs, and enriches router responses with the final `active_module` + `handoff_agent`.
3. **Router (`routing.py`)** – executes the current module, follows a single handoff if requested, and returns the prediction plus the updated module pointer.
4. **Specialist Agents** – each sub-agent owns its prompt/behavior:
   - `CatchAllModule`: greetings, thumbs-ups, off-topic chatter.
   - `FoodModule`: recipes + ingredient lookups via `load_product_details`.
   - `LiteratureModule`: citations/prior-art framing.
   - `NewsModule`: current events (ReAct + `web_search_tool`).
5. **Tools (`tools.py`)** – Exa-powered news search and an OpenFoodFacts product lookup helper.

---

## Research CLI Loop

```python
# main.py (excerpt)
response = self.chatbot(
    user_input=query,
    history=self.history,
    active_module_name=self.chatbot.active_module_name,
)

handoff_agent = response.get("handoff_agent") or ""
if handoff_agent:
    source_module = response.get("active_module") or "router"
    print(f"↪ Handoff requested to {handoff_agent} (from {source_module}).")

self.history.messages.append(
    {
        "user_input": query,
        "response_to_user": assistant_reply,
        "handoff_agent": handoff_agent,
    }
)

with open("data.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"session_id": self.session_id,
                        "messages": self.history.messages}, ensure_ascii=False) + "\n")
```

Features:
- **Langfuse tracing** via `langfuse_tracing` context manager.
- Deterministic session IDs per CLI run.
- JSONL log stores the *entire* `history` after each turn so analytics has full context.

---

## Router & Top-Level Module

```python
# routing.py
def route_with_handoff(...):
    if active_module_name is None:
        raise ValueError("active_module_name must be provided by the router.")
    current_module = active_module_name
    current_module, prediction = _call_module(current_module)

    requested = (getattr(prediction, "handoff_agent", "") or "").strip()
    if requested and requested != current_module and requested in modules:
        current_module, prediction = _call_module(requested)

    response_text = getattr(prediction, "response_to_user", "")
    continuation = not bool(getattr(prediction, "handoff_agent", "").strip())

    updated_module = current_module if response_text else active_module_name
    return {"response_to_user": response_text,
            "continuation": continuation}, updated_module
```

```python
# agents/main.py
result, updated_module = route_with_handoff(...)
self.active_module_name = updated_module
active_module = updated_module or previous_module

handoff_agent = ""
if previous_module and updated_module and updated_module != previous_module:
    handoff_agent = updated_module

enriched_result = dict(result)
enriched_result["active_module"] = active_module
enriched_result["handoff_agent"] = handoff_agent
return enriched_result
```

Why this layering?
- `TopLevelModule` always controls the default agent (first module in the registry).
- Router stays focused on execution + single handoff, while `TopLevelModule` tracks provenance and forwards metadata to the CLI/history.

---

## Specialist Agents

### Catch-all

```python
class CatchAllAgent(dspy.Signature):
    user_input: str = dspy.InputField(...)
    response_to_user: str = dspy.OutputField(
        desc="Friendly acknowledgement or clarification..."
    )
    handoff_agent: str = dspy.OutputField(
        desc="Return one of {'food','literature','news'}..."
    )
```

When the message is purely social, CatchAll responds directly; otherwise it sets `handoff_agent` so the router immediately replays the turn with a more suitable module.

### Food module + OpenFoodFacts

```python
def load_product_details(query: str) -> Dict[str, Any]:
    params = {
        "search_terms": query.strip(),
        "fields": "code,product_name,brands,ingredients_text",
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": 10,
    }
    url = "https://world.openfoodfacts.org/cgi/search.pl?" + urlencode(params, safe=",")
    ...
```

```python
class FoodModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.tools = [dspy.Tool(load_product_details)]
        self.strategy = dspy.ReAct(FoodAgent, tools=self.tools, max_iters=1)
```

- ReAct trace lets the food agent invoke `load_product_details("parle monaco")` mid-conversation.
- `max_iters=1` keeps interactions snappy while still enabling tool augmentation.

### News module + Exa

```python
def web_search_tool(query: str) -> dict:
    exa = Exa(api_key=os.getenv("EXA_API_KEY"))
    return {
        "results": exa.search_and_contents(
            query, livecrawl="never", num_results=3,
            text={"max_characters": 1000}, type="auto",
        )
    }

class NewsModule(dspy.Module):
    self.strategy = dspy.ReAct(NewsAgent,
                               tools=[dspy.Tool(web_search_tool)],
                               max_iters=1)
```

- Summaries include snippets + URLs, empowering up-to-date answers without training new weights.

---

## Logging & Observability

- **Langfuse** captures DSPy call graphs (see `observability/langfuse_tracing.py`) so you can inspect CatchAll → Food handoffs visually.
- **JSONL transcripts** include every turn, enabling offline analytics / fine-tuning.
- **`dspy.inspect_history()`** runs after each turn for local debugging.

---

## Running the CLI

```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=...
export EXA_API_KEY=...
python main.py
```

Sample interaction:

```
🧪 Research CLI ready. Type 'exit' to quit.
🎯 Active agent: catchall
🧑 You: hi!
🤖 Bot: Hello there! How can I help you with food, cooking, recipes, or nutrition today?

🎯 Active agent: catchall
🧑 You: what's in Frooti?
↪ Handoff requested to food (from catchall).
🤖 Bot: Frooti’s label lists: Mango Pulp (19%), Water, Sugar, Acidity Regulators (330, 296), Antioxidant (300)...
```

---

## Extending the System

1. **Add a new agent**  
   - Create `agents/sub_agents/<name>.py` with a DSPy `Signature` + `Module`.
   - Register it in `agents/main.py`’s `self.modules`.
   - Document when other agents should hand off to it.

2. **Expose more tools**  
   - Drop helper functions into `tools.py`.
   - Wrap each as `dspy.Tool` in the relevant module’s `__init__`.

3. **Customize logging**  
   - Modify `_process_response` to push extra metadata into `self.history.messages`.
   - Send JSONL to your analytics pipeline or sync with Langfuse datasets.

---

## Key Takeaways

- **Layered orchestration** keeps routing logic clean: router handles execution while TopLevelModule handles provenance.
- **DSPy ReAct + tools** make it easy to bolt external APIs (OpenFoodFacts, Exa) onto language agents without fine-tuning.
- **Structured logging** (Langfuse + JSONL) provides replayable traces, perfect for post-hoc analysis or dataset generation.

Happy researching! If you build a new agent or integrate another knowledge source, drop it into `agents/sub_agents/` and keep the handoff conventions up to date.
