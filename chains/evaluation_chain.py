import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import Config

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "evaluation_prompt.txt")


def _load_prompt() -> str:
    with open(os.path.normpath(_PROMPT_PATH), "r") as f:
        return f.read()


def evaluate_answer_chain(retriever):
    prompt = ChatPromptTemplate.from_template(_load_prompt())
    llm = ChatOllama(
        model=Config.LLM_MODEL_NAME,
        temperature=0.2,   # low temp for consistent, repeatable scoring
        base_url=Config.OLLAMA_BASE_URL,
    )

    def format_docs(docs) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    def build_inputs(inputs: dict) -> dict:
        docs = retriever.invoke(inputs.get("question", ""))
        return {
            "context": format_docs(docs),
            "question": inputs["question"],
            "answer": inputs["answer"],
        }

    return build_inputs | prompt | llm | StrOutputParser()
