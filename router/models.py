from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage
from config import (
    FAST_MODEL,
    REASONING_MODEL,
    OLLAMA_BASE_URL,
    FAST_MODEL_TEMPERATURE,
    REASONING_MODEL_TEMPERATURE,
    CLASSIFIER_TEMPERATURE,
    CLASSIFIER_NUM_PREDICT,
)


def get_classifier_llm() -> ChatOllama:
    return ChatOllama(
        model=FAST_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=CLASSIFIER_TEMPERATURE,
        num_predict=CLASSIFIER_NUM_PREDICT,
    )


def get_fast_llm() -> ChatOllama:
    return ChatOllama(
        model=FAST_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=FAST_MODEL_TEMPERATURE,
    )


def get_reasoning_llm() -> ChatOllama:
    return ChatOllama(
        model=REASONING_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=REASONING_MODEL_TEMPERATURE,
        reasoning=True,
    )


def get_reasoning_llm_no_think() -> ChatOllama:
    return ChatOllama(
        model=REASONING_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=REASONING_MODEL_TEMPERATURE,
        reasoning=False,
    )


def invoke_fast(prompt_value) -> tuple[str, bool]:
    """
    Invoke llama3.2:3b. Returns (answer_text, escalated).
    escalated=True means we fell back to qwen3.5:2b.
    """
    try:
        llm = get_fast_llm()
        response: AIMessage = llm.invoke(prompt_value)
        return response.content, False
    except Exception as fast_err:
        print(f"[Warning] {FAST_MODEL} failed: {fast_err}. Escalating to {REASONING_MODEL}.")
        try:
            llm = get_reasoning_llm_no_think()
            response: AIMessage = llm.invoke(prompt_value)
            return response.content, True
        except Exception as qwen_err:
            raise RuntimeError(
                f"Both models failed. Fast error: {fast_err}. Reasoning error: {qwen_err}"
            )


def invoke_reasoning(prompt_value) -> tuple[str, bool]:
    """
    Invoke qwen3.5:2b with thinking. Returns (answer_text, fallback_used).
    Retries once before falling back to llama3.2:3b.
    """
    last_err = None
    for attempt in range(2):
        try:
            llm = get_reasoning_llm()
            response: AIMessage = llm.invoke(prompt_value)
            return response.content, False
        except Exception as err:
            last_err = err
            if attempt == 0:
                print(f"[Warning] {REASONING_MODEL} attempt {attempt + 1} failed: {err}. Retrying...")

    print(f"[Warning] {REASONING_MODEL} failed twice. Falling back to {FAST_MODEL}.")
    try:
        llm = get_fast_llm()
        response: AIMessage = llm.invoke(prompt_value)
        return response.content, True
    except Exception as fast_err:
        raise RuntimeError(
            f"All models failed. Reasoning error: {last_err}. Fast error: {fast_err}"
        )
