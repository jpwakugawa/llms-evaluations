from embeddings.base import BaseEmbedding
from embeddings.pinecone import PineconeEmbedding
from config import env

from langchain_community.chat_models import ChatMaritalk
from ragas.llms import LangchainLLMWrapper
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithoutReference


class Evaluator:
    """
    Evaluator class for performing evaluations using a specified embedding model and LLM.

    This class is designed to evaluate the context precision of responses based on user input and retrieved contexts.
    """

    def __init__(self):
        """
        Initializes the Evaluator instance.
        """
        self.embedding: BaseEmbedding = PineconeEmbedding()
        self.maritalk_llm = ChatMaritalk(
            model=env.MARITALK_MODEL,
            api_key=env.MARITALK_API_KEY,
            temperature=0.7,
            max_tokens=100,
        )
        self.evaluator_llm = LangchainLLMWrapper(self.maritalk_llm)
        self.context_precision = LLMContextPrecisionWithoutReference(
            llm=self.evaluator_llm
        )

    async def get_single_turn_ascore(self, user_input: str, response: str) -> float:
        retrieved_contexts = self.embedding.search_text(user_input)

        sample = SingleTurnSample(
            user_input=user_input,
            response=response,
            retrieved_contexts=retrieved_contexts,
        )

        score = await self.context_precision.single_turn_ascore(sample)
        return score
