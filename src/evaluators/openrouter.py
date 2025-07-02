from evaluators.base import BaseEvaluator
from config import env

from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel


class OpenRouterEvaluator(BaseEvaluator):
    """
    Evaluator class for OpenRouter API LLMs.

    This class is designed to evaluate with RAGAS metrics using OpenRouter API LLMs.
    """

    def __init__(self):
        self.llm = self.get_llm()
        self.evaluator_llm = LangchainLLMWrapper(self.llm)

    def get_llm(self) -> BaseLanguageModel[BaseMessage]:
        """
        Initializes OpenRouter LLM client.

        Returns:
            ChatOpenAi: An instance of the OpenAI client using the OpenRouter endpoint.
        """
        return ChatOpenAI(
            model=env.OPENROUTER_MODEL_NAME,
            temperature=0.3,
            openai_api_base=env.OPENROUTER_ENDPOINT,
            openai_api_key=env.OPENROUTER_API_KEY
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
