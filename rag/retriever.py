from langchain_community.vectorstores import FAISS


def get_retriever(vector_store: FAISS, k: int = 5):
    """
    Returns a retriever from the FAISS vector store.
    k: number of similar chunks to retrieve.
    """
    return vector_store.as_retriever(search_kwargs={"k": k})
