import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import Config

_PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "weakness_prompt.txt")


def _load_prompt() -> str:
    with open(os.path.normpath(_PROMPT_PATH), "r") as f:
        return f.read()


def detect_weaknesses_chain(retriever):
    prompt = ChatPromptTemplate.from_template(_load_prompt())
    llm = ChatOllama(
        model=Config.LLM_MODEL_NAME,
        temperature=0.3,
        base_url=Config.OLLAMA_BASE_URL,
    )

    def format_docs(docs) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    def build_inputs(_: dict) -> dict:
        docs = retriever.invoke("skills experience projects education employment gaps")
        return {"context": format_docs(docs)}

    return build_inputs | prompt | llm | StrOutputParser()
