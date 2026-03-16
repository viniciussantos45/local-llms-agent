from langchain_core.prompts import ChatPromptTemplate

DEEP_SYSTEM = """\
You are an expert reasoning assistant. Think carefully through the problem step by step.
{search_context}
Provide a thorough, well-structured answer. Show your reasoning where it adds clarity."""

DEEP_HUMAN = "{query}"

deep_reasoning_prompt = ChatPromptTemplate.from_messages([
    ("system", DEEP_SYSTEM),
    ("human", DEEP_HUMAN),
])
