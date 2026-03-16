from langchain_community.tools import DuckDuckGoSearchResults
from config import SEARCH_MAX_RESULTS, SEARCH_CONTEXT_SNIPPETS


def run_search(query: str) -> dict:
    """
    Run a DuckDuckGo search. Returns:
    {
        "results": list,
        "context_str": str,   # formatted for prompt injection
        "num_results": int,
        "failed": bool,
        "error": str | None,
    }
    """
    try:
        searcher = DuckDuckGoSearchResults(num_results=SEARCH_MAX_RESULTS)
        raw_results = searcher.invoke(query)

        # DuckDuckGoSearchResults returns a string representation of a list
        if isinstance(raw_results, str):
            context_str = (
                "Use the following search results as context:\n\n" + raw_results
                if raw_results.strip()
                else ""
            )
            return {
                "results": [raw_results],
                "context_str": context_str,
                "num_results": 1,
                "failed": False,
                "error": None,
            }

        results = raw_results[:SEARCH_CONTEXT_SNIPPETS]
        context_parts = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            snippet = r.get("snippet", r.get("body", "No snippet"))
            link = r.get("link", r.get("href", ""))
            context_parts.append(f"[{i}] {title}\n{snippet}\nSource: {link}")

        context_str = (
            "Use the following search results as context to answer the question:\n\n"
            + "\n\n".join(context_parts)
        ) if context_parts else ""

        return {
            "results": raw_results,
            "context_str": context_str,
            "num_results": len(raw_results),
            "failed": False,
            "error": None,
        }

    except Exception as e:
        return {
            "results": [],
            "context_str": "",
            "num_results": 0,
            "failed": True,
            "error": str(e),
        }
