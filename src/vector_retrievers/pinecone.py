from vector_retrievers.base import BaseVectorRetriever
from config import env

from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings

import logging


pc = Pinecone(env.PINECONE_API_KEY)

index = pc.Index(env.PINECONE_INDEX)


class PineconeVectorRetriever(BaseVectorRetriever):
    """
    Pinecone embedding model for text search.

    This class extends the BaseVectorRetriever class and implements the
    search_text method to perform text search operations using Pinecone.

    Attributes:
        index (Pinecone.Index): The Pinecone index to perform searches on.
    """

    def __init__(self):
        self.index = index
        self.vectorstore = self.initialize_vectorstore()

    def initialize_vectorstore(self) -> PineconeVectorStore:
        """
        Initialize the vector store using Pinecone and the specified embedding model provider.

        Returns:
            PineconeVectorStore: Initialized vector store.
        """

        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vectorstore = PineconeVectorStore(embedding=embeddings, index=index)
        return vectorstore

    def search_text(self, text: str, top_k: int = 2) -> list[str]:
        """
        Searches for text in the Pinecone index.

        Args:
            text (str): The text to search for.
        Returns:
            list[str]: A list of retrieved contexts or search results.
        """
        results = index.search(
            namespace="",
            query={"inputs": {"text": text}, "top_k": top_k},
        )

        results = results.to_dict()
        hits = results.get("result", {}).get("hits", [])
        retrieved_contexts = (
            [
                hit.get("fields", {}).get("text", "")
                for hit in hits
                if hit.get("fields", {}).get("text")
            ]
            if hits
            else []
        )

        logging.debug(f"Search results for {text}: {results}")

        return retrieved_contexts

    def similarity_search(self, text: str, k: int = 2) -> list[str]:
        """
        Performs a similarity search in the Pinecone index.

        Args:
            text (str): The text to search for.
            k (int): The number of results to return.
        Returns:
            list[str]: A list of retrieved contexts or search results.
        """
        results = self.vectorstore.similarity_search(text, k=k)
        retrieved_contexts = [result.page_content for result in results]

        logging.debug(f"Similarity search results for {text}: {retrieved_contexts}")
        return retrieved_contexts
