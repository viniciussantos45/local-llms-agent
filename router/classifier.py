from typing import TypedDict, Literal
from prompts.classify import classify_prompt
from router.models import get_classifier_llm
from config import SEARCH_KEYWORDS


class QueryCategory(TypedDict):
    category: Literal["trivial", "complex", "search"]


_classify_chain = None


def get_classify_chain():
    global _classify_chain
    if _classify_chain is None:
        llm = get_classifier_llm()
        structured_llm = llm.with_structured_output(QueryCategory)
        _classify_chain = classify_prompt | structured_llm
    return _classify_chain


def _keyword_override(query: str) -> str | None:
    lower = query.lower()
    for kw in SEARCH_KEYWORDS:
        if kw in lower:
            return "search"
    return None


def classify_query(query: str) -> str:
    """Returns 'trivial', 'complex', or 'search'. Keyword match takes priority."""
    keyword_result = _keyword_override(query)
    if keyword_result:
        return keyword_result

    try:
        result: QueryCategory = get_classify_chain().invoke({"query": query})
        return result["category"]
    except Exception as e:
        print(f"[Warning] Classifier failed: {e}. Defaulting to 'complex'.")
        return "complex"
