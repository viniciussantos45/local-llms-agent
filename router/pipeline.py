from langchain_core.runnables import RunnableLambda

from router.classifier import classify_query
from router.search import run_search
from router.models import invoke_fast, invoke_reasoning
from prompts.simple_answer import simple_answer_prompt
from prompts.deep_reasoning import deep_reasoning_prompt
from config import SEARCH_KEYWORDS, UNCERTAINTY_PHRASES, FAST_MODEL, REASONING_MODEL


# ---------------------------------------------------------------------------
# Stage 1: Classification
# ---------------------------------------------------------------------------

def _classify_stage(state: dict) -> dict:
    query = state["query"]
    classification = classify_query(query)
    return {**state, "classification": classification}


# ---------------------------------------------------------------------------
# Stage 2: Conditional Search
# ---------------------------------------------------------------------------

def _search_stage(state: dict) -> dict:
    classification = state["classification"]
    query = state["query"]

    keyword_triggered = any(kw in query.lower() for kw in SEARCH_KEYWORDS)
    should_search = (classification == "search") or keyword_triggered

    search_data = run_search(query) if should_search else None
    return {**state, "search_results": search_data}


# ---------------------------------------------------------------------------
# Stage 3: Route to Model
# ---------------------------------------------------------------------------

def _detect_uncertainty(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in UNCERTAINTY_PHRASES)


def _build_search_context_str(search_data: dict | None) -> str:
    if search_data is None or search_data.get("failed") or not search_data.get("context_str"):
        return ""
    return search_data["context_str"]


def _route_stage(state: dict) -> dict:
    classification = state["classification"]
    query = state["query"]
    search_data = state.get("search_results")
    search_context = _build_search_context_str(search_data)

    answer = ""
    model_used = ""
    thinking_enabled = False
    fallback_used = False
    escalated = False

    if classification in ("trivial", "search"):
        prompt_value = simple_answer_prompt.invoke({
            "query": query,
            "search_context": search_context,
        })
        answer, escalated = invoke_fast(prompt_value)
        model_used = REASONING_MODEL if escalated else FAST_MODEL

        # Uncertainty escalation
        if not escalated and _detect_uncertainty(answer):
            print(f"[Router] Fast model expressed uncertainty. Escalating to {REASONING_MODEL}.")
            deep_prompt = deep_reasoning_prompt.invoke({
                "query": query,
                "search_context": search_context,
            })
            try:
                answer, fallback_used = invoke_reasoning(deep_prompt)
                model_used = FAST_MODEL if fallback_used else REASONING_MODEL
                thinking_enabled = not fallback_used
                escalated = True
            except Exception as e:
                print(f"[Warning] Escalation failed: {e}. Keeping fast model answer.")

    elif classification == "complex":
        deep_prompt = deep_reasoning_prompt.invoke({
            "query": query,
            "search_context": search_context,
        })
        answer, fallback_used = invoke_reasoning(deep_prompt)
        model_used = FAST_MODEL if fallback_used else REASONING_MODEL
        thinking_enabled = not fallback_used

    return {
        **state,
        "answer": answer,
        "model_used": model_used,
        "thinking_enabled": thinking_enabled,
        "fallback_used": fallback_used,
        "escalated": escalated,
    }


# ---------------------------------------------------------------------------
# Stage 4: Format Output
# ---------------------------------------------------------------------------

def _format_stage(state: dict) -> dict:
    classification = state["classification"]
    search_data = state.get("search_results")
    model_used = state["model_used"]
    thinking_enabled = state["thinking_enabled"]
    fallback_used = state.get("fallback_used", False)
    escalated = state.get("escalated", False)
    answer = state["answer"]

    model_label = model_used
    if thinking_enabled:
        model_label += " (thinking)"
    if fallback_used:
        model_label += " [fallback]"
    if escalated and not fallback_used:
        model_label += " [escalated]"

    search_triggered = search_data is not None
    if not search_triggered:
        search_status = "no"
    elif search_data.get("failed"):
        search_status = "failed"
    else:
        search_status = "yes"

    router_line = (
        f"[Router] Classification: {classification} | "
        f"Search: {search_status} | "
        f"Model: {model_label}"
    )

    lines = [router_line]

    if search_triggered and not search_data.get("failed"):
        num = search_data.get("num_results", 0)
        lines.append(f'[Search] Found {num} results for "{state["query"]}"')
    elif search_triggered and search_data.get("failed"):
        lines.append(f'[Search] Search failed: {search_data.get("error", "unknown error")}')

    lines.append("[Answer]")
    lines.append(answer)

    return {**state, "formatted_output": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Pipeline Assembly
# ---------------------------------------------------------------------------

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = (
            RunnableLambda(_classify_stage)
            | RunnableLambda(_search_stage)
            | RunnableLambda(_route_stage)
            | RunnableLambda(_format_stage)
        )
    return _pipeline


def run_query(query: str) -> dict:
    """Public entry point. Returns full state dict; use state['formatted_output'] to display."""
    return get_pipeline().invoke({"query": query})
