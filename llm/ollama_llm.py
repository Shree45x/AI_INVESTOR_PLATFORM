from langchain_ollama import ChatOllama

from config import settings


def get_structured_completion(prompt, response_model):

    # Initialize Ollama language model
    llm = ChatOllama(
        model=settings.OLLAMA_LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.LLM_TEMPERATURE,
    )

    # Tell the model to return structured output
    structured_llm = llm.with_structured_output(
        response_model,
        method="json_schema",
    )

    # Generate structured financial output
    return structured_llm.invoke(prompt)