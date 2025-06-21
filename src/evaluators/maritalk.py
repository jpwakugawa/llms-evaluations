from evaluators.base import BaseEvaluator
from config import env

from langchain_community.chat_models import ChatMaritalk
from ragas.llms import LangchainLLMWrapper
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel


class MaritalkEvaluator(BaseEvaluator):
    """
    Evaluator class for Maritalk LLMs.

    This class is designed to evaluate with RAGAS metrics using Maritalk's LLMs.
    """

    def __init__(self):
        self.llm = self.get_llm()
        self.evaluator_llm = LangchainLLMWrapper(self.llm)

    def get_llm(self) -> BaseLanguageModel[BaseMessage]:
        """
        Initializes the Maritalk LLM client.

        Returns:
            ChatMaritalk: An instance of the Maritalk model.
        """
        return ChatMaritalk(
            model=env.MARITALK_MODEL,
            api_key=env.MARITALK_API_KEY,
            temperature=0.7,
            max_tokens=100,
        )

    async def get_context_precision(
        self, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> float:
        """
        Calculates the context precision score for a single turn sample.

        Args:
            user_input (str): The user's input text.
            reference (str): The expected output or reference text.
            retrieved_contexts (list[str]): List of retrieved contexts relevant to the user input.
        Returns:
            float: The context precision score.
        """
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
        """
        Calculates the context recall score for a single turn sample.

        Args:
            user_input (str): The user's input text.
            reference (str): The expected output or reference text.
            retrieved_contexts (list[str]): List of retrieved contexts relevant to the user input.
        Returns:
            float: The context recall score.
        """
        sample = SingleTurnSample(
            user_input=user_input,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )

        context_recall = LLMContextRecall(llm=self.evaluator_llm)
        score = await context_recall.single_turn_ascore(sample)
        return score
