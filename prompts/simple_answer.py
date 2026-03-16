from langchain_core.prompts import ChatPromptTemplate

SIMPLE_SYSTEM = """\
You are a helpful assistant. Answer the user's question clearly and concisely.
{search_context}
If you are not confident in your answer, say so explicitly."""

SIMPLE_HUMAN = "{query}"

simple_answer_prompt = ChatPromptTemplate.from_messages([
    ("system", SIMPLE_SYSTEM),
    ("human", SIMPLE_HUMAN),
])
