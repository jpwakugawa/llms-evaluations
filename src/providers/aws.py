from providers.base import BaseProvider
from config import env

from ragas.llms import LangchainLLMWrapper
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import BaseLanguageModel
from langchain_aws import ChatBedrock
import boto3


class AWSProvider(BaseProvider):
    """
    Provider class for AWS Bedrock LLMs.

    This class is designed to provide access to AWS Bedrock LLMs.
    """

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
