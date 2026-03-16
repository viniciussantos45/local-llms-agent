from langchain_core.prompts import ChatPromptTemplate

CLASSIFY_SYSTEM = """\
You are a query router. Classify the user query into exactly one category.

Categories:
- trivial: simple factual question, greeting, math, or basic knowledge
- complex: multi-step reasoning, code analysis, philosophical, technical deep-dive
- search: requires current/live information such as news, latest versions, today's events

Respond with only the JSON object. No explanation."""

CLASSIFY_HUMAN = "Query: {query}"

classify_prompt = ChatPromptTemplate.from_messages([
    ("system", CLASSIFY_SYSTEM),
    ("human", CLASSIFY_HUMAN),
])
