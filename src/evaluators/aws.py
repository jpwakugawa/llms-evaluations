from evaluators.base import BaseEvaluator
from config import env

from ragas.llms import LangchainLLMWrapper
from ragas import SingleTurnSample
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel
from langchain_aws import ChatBedrock
import boto3


class AWSEvaluator(BaseEvaluator):
    """
    Evaluator class for AWS Bedrock LLMs.

    This class is designed to evaluate with RAGAS metrics using AWS Bedrock's LLMs.
    """

    def __init__(self):
        self.llm = self.get_llm()
        self.evaluator_llm = LangchainLLMWrapper(self.llm)

    def get_llm(self) -> BaseLanguageModel[BaseMessage]:
        """
        Initializes the AWS Bedrock LLM client.

        Returns:
            ChatBedrock: An instance of the ChatBedrock model.
        """
        bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=env.AWS_REGION,
            aws_access_key_id=env.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=env.AWS_SECRET_ACCESS_KEY,
            aws_session_token=env.AWS_SESSION_TOKEN,
        )

        bedrock_model = ChatBedrock(
            model=env.AWS_MODEL_ID,
            model_kwargs={"temperature": 0.3},
            client=bedrock_client,
        )

        return bedrock_model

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
