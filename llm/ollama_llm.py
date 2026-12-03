
from langchain_ollama import ChatOllama


def get_structured_completion(prompt, response_model):

    # Initialize Ollama language model
    llm = ChatOllama(
        model="qwen2.5:7b",
        temperature=0
    )

    # Tell the model to return structured output
    structured_llm = llm.with_structured_output(
        response_model,
        method="json_schema"
    )

    # Generate structured financial output
    result = structured_llm.invoke(prompt)

    return result
