from evaluators.base import BaseEvaluator
from config import env

from langchain_community.chat_models import ChatMaritalk
from ragas.llms import LangchainLLMWrapper
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall


class MaritalkEvaluator(BaseEvaluator):
    """
    Evaluator class for performing evaluations using a specified embedding model and LLM.

    This class is designed to evaluate the context precision of responses based on user input and retrieved contexts.
    """

    def __init__(self):
        """
        Initializes the Evaluator instance.
        """
        self.maritalk_llm = ChatMaritalk(
            model=env.MARITALK_MODEL,
            api_key=env.MARITALK_API_KEY,
            temperature=0.7,
            max_tokens=100,
        )
        self.evaluator_llm = LangchainLLMWrapper(self.maritalk_llm)

    async def get_context_precision(
        self, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> float:
        sample = SingleTurnSample(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )

        context_precision = LLMContextPrecisionWithReference(llm=self.evaluator_llm)

        score = await context_precision.single_turn_ascore(sample)
        return score

    async def get_context_recall(
        self, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> float:
        sample = SingleTurnSample(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )

        context_recall = LLMContextRecall(llm=self.evaluator_llm)
        score = await context_recall.single_turn_ascore(sample)
        return score
